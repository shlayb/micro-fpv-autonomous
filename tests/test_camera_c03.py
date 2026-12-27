"""The virtual FPV camera matches the BETAFPV C03 datasheet."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from air65sim.core.state import RigidBodyState
from air65sim.data.provenance import TrackedParameter
from air65sim.physics import QuadXMotorLayout
from air65sim.sensors import camera as cam
from air65sim.sensors.camera import FPVCameraConfig, VirtualFPVCamera
from air65sim.utils.config import load_vehicle_config
from air65sim.visualization import Panda3DRenderer, RendererConfig
from air65sim.visualization.fpv_camera import fisheye_halves

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _datasheet() -> dict[str, TrackedParameter]:
    path = PROJECT_ROOT / "reference_data" / "camera_reference_c03.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    specs = {**data["specifications"], **data["unmeasured_modeling_parameters"]}
    return {name: TrackedParameter.model_validate(spec) for name, spec in specs.items()}


def test_camera_model_uses_the_datasheet_values() -> None:
    sheet = _datasheet()
    assert cam.C03_FOV_DIAGONAL_DEG == sheet["fov_diagonal_deg"].value
    assert cam.C03_SNR_DB == sheet["snr_db"].value
    assert cam.C03_MIN_ILLUMINATION_LUX == sheet["min_illumination_lux"].value
    assert cam.AGC_ONSET_LUX == sheet["agc_onset_lux"].value
    for vehicle in ("champion", "racing", "freestyle"):
        cfg = load_vehicle_config(PROJECT_ROOT / "configs" / "vehicles" / f"air65_{vehicle}.yaml")
        assert cfg.camera.fov_deg.value == cam.C03_FOV_DIAGONAL_DEG


def test_default_lens_is_the_160_degree_fisheye() -> None:
    cfg = FPVCameraConfig(width=320, height=240)
    assert (cfg.hfov_deg, cfg.vfov_deg) == pytest.approx((128.0, 96.0))
    assert cfg.diagonal_fov_deg == pytest.approx(160.0)
    assert cfg.fps == pytest.approx(59.94, abs=0.001)
    # The lens and sensor on the datasheet reach the listed FOV only across the diagonal
    focal_mm = _datasheet()["lens_focal_length_mm"].value
    assert math.degrees(2.0 * 3.0 / focal_mm) == pytest.approx(cfg.diagonal_fov_deg, rel=0.03)

    with pytest.raises(ValueError, match="hfov_deg is horizontal"):
        FPVCameraConfig(hfov_deg=160.0)


def test_fisheye_mesh_bends_the_image_within_a_tenth_of_a_pixel() -> None:
    """Between mesh points the GPU interpolates linearly; compare cell centres with the lens."""
    cfg = FPVCameraConfig(width=320, height=240)
    for half in fisheye_halves(cfg):
        # Diagonal midpoints lie on the shared edge of a cell's two triangles
        centre = 0.5 * (half.tangent[:-1, 1:] + half.tangent[1:, :-1])
        yaw = math.radians(half.yaw_deg)
        ray = np.stack([centre[..., 0], np.ones(centre.shape[:2]), centre[..., 1]], axis=-1)
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        right = ray[..., 0] * math.cos(yaw) - ray[..., 1] * math.sin(yaw)
        forward = ray[..., 0] * math.sin(yaw) + ray[..., 1] * math.cos(yaw)
        off_axis = np.hypot(right, ray[..., 2])
        r_px = cfg.focal_length_px * np.arctan2(off_axis, forward) / np.maximum(off_axis, 1e-12)
        got = np.stack([right, ray[..., 2]], axis=-1) * r_px[..., None]
        want = 0.5 * (half.ndc[:-1, 1:] + half.ndc[1:, :-1]) * np.array([160.0, 120.0])
        assert float(np.abs(got - want).max()) < 0.1


@pytest.mark.parametrize("projection", ["fisheye_equidistant", "rectilinear"])
def test_rendered_markers_land_where_the_lens_puts_them(projection: str) -> None:
    """Draw small red squares at known angles and find them in the rendered frame."""
    from panda3d.core import CardMaker

    cfg = FPVCameraConfig(
        width=320, height=240, projection=projection, snr_db=None, tilt_deg=0.0
    )
    # (azimuth to the right, elevation) in degrees; both sides of the seam between the two views
    angles = [(0.0, 0.0), (1.5, 30.0), (-1.5, -30.0), (-50.0, 20.0), (55.0, -25.0), (35.0, 38.0)]
    with Panda3DRenderer(
        QuadXMotorLayout.from_wheelbase_mm(65.0), config=RendererConfig(fpv_camera=cfg)
    ) as renderer:
        renderer.visual_rig.root_np.getChildren().hide()  # type: ignore[union-attr]
        renderer._arena_np.hide()
        backend = renderer._fpv_backend
        assert backend is not None
        backend.camera_np.show()
        size = 0.02
        card = CardMaker("marker")
        card.setFrame(-size, size, -size, size)
        for azimuth, elevation in angles:
            az, el = math.radians(azimuth), math.radians(elevation)
            ray = np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)])
            marker = backend.camera_np.attachNewNode(card.generate())
            marker.setPos(*(float(v) for v in ray))
            marker.lookAt(backend.camera_np, 0, 0, 0)
            marker.setTwoSided(True)
            marker.setLightOff(1)
            marker.setFogOff(1)
            marker.setColor(1, 0, 0, 1)
            frame = renderer.capture_fpv(RigidBodyState.zeros(position_w=(0.0, 0.0, 1.0)))
            marker.removeNode()
            assert frame is not None

            red = frame.image.astype(int)
            rows, cols = np.nonzero((red[..., 0] > 200) & (red[..., 1] < 60))
            assert rows.size > 0, (azimuth, elevation)
            got = (float(cols.mean()) + 0.5 - 160.0, 120.0 - float(rows.mean()) - 0.5)

            off_axis = math.hypot(ray[0], ray[2])
            if projection == "rectilinear":
                r_px = cfg.focal_length_px / ray[1]
            else:
                r_px = cfg.focal_length_px * math.atan2(off_axis, ray[1]) / max(off_axis, 1e-12)
            assert got == pytest.approx((ray[0] * r_px, ray[2] * r_px), abs=1.0)


class _GreySource:
    def __init__(self, config: FPVCameraConfig) -> None:
        self.config = config

    def capture(self) -> np.ndarray:
        return np.full(self.config.frame_shape, 128, dtype=np.uint8)


def _grey_frame(lux: float) -> np.ndarray:
    cfg = FPVCameraConfig(width=320, height=240, scene_illuminance_lux=lux)
    return VirtualFPVCamera(_GreySource(cfg), seed=3).capture(0.0).image.astype(float)


def test_sensor_noise_and_exposure_follow_the_datasheet() -> None:
    bright = _grey_frame(300.0)
    # 50 dB at full scale is 0.81 levels; rounding to 8 bits adds 1/sqrt(12) in quadrature
    assert float(bright.std()) == pytest.approx(math.hypot(255.0 / 10**2.5, 1 / math.sqrt(12)), rel=0.03)
    assert float(bright.mean()) == pytest.approx(128.0, abs=0.1)

    # The auto gain holds the brightness down to 0.01 lux at the cost of noise, then gives up
    dim, too_dark = _grey_frame(0.01), _grey_frame(0.001)
    assert float(dim.mean()) == pytest.approx(128.0, abs=0.2)
    assert float(dim.std()) > 5.0 * float(bright.std())
    assert float(too_dark.mean()) < 60.0


def test_camera_noise_repeats_after_reset() -> None:
    camera = VirtualFPVCamera(_GreySource(FPVCameraConfig()), seed=3)
    first = camera.capture(0.0).image
    assert not np.array_equal(camera.capture(0.1).image, first)
    camera.reset()
    assert np.array_equal(camera.capture(0.0).image, first)
