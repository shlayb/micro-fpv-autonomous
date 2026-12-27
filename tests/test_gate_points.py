"""The gate detector reports the 8 corners of the gate's outer and inner square."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from gymnasium import spaces
from numpy.typing import NDArray

from air65sim.perception import (
    GATE_POINT_NAMES,
    GateDetection,
    HSVContourGateDetector,
    YOLOGateDetector,
    draw_detection_overlay,
)
from air65sim.perception.gate_pose import GateGeometry
from air65sim.rl.visual_env import (
    DETECTION_FEATURE_NAMES,
    VirtualEcosystemEnvConfig,
    VirtualEcosystemGymEnv,
    encode_gate_detection_vector,
    gate_detector_obs_history,
)
from air65sim.sensors.camera import FPVCameraConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CAMERA = FPVCameraConfig(width=320, height=240)
SKY, GATE_BLUE, DUCT_BLUE = (165, 199, 235), (36, 134, 214), (60, 140, 215)


def _gate(center: tuple[float, float, float], yaw_deg: float, roll_deg: float = 0.0) -> NDArray:
    """Gate axes (right, up, facing) and centre in camera (right, forward, up) coordinates."""
    yaw, roll = math.radians(yaw_deg), math.radians(roll_deg)
    right = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    right, up = (
        math.cos(roll) * right + math.sin(roll) * up,
        math.cos(roll) * up - math.sin(roll) * right,
    )
    return np.array([right, up, np.cross(right, up), center])


def _draw(gate: NDArray) -> NDArray[np.uint8]:
    """Ray-trace a gate, with the drone's blue ducts in front of it."""
    size = GateGeometry()
    cols, rows = np.meshgrid(np.arange(320) + 0.5, np.arange(240) + 0.5)
    rays = CAMERA.rays_from_pixels(np.stack([cols, rows], axis=-1))
    right, up, facing, center = gate
    image = np.full((240, 320, 3), SKY, dtype=np.uint8)
    for face in np.linspace(-0.5, 0.5, 9) * size.depth_m:
        distance = ((center + face * facing) @ facing) / (rays @ facing)
        hit = rays * distance[..., None] - center
        reach = np.maximum(np.abs(hit @ right), np.abs(hit @ up))
        frame = (reach < 0.5 * size.outer_size_m) & (reach > 0.5 * size.inner_size_m)
        image[frame & (distance > 0.0)] = GATE_BLUE
    image[HSVContourGateDetector().config.drone_mask(320, 240)] = DUCT_BLUE
    return image


def _points_px(det: GateDetection) -> NDArray[np.float64]:
    return (np.array(det.points_norm) + 1.0) * (160.0, 120.0)


@pytest.mark.parametrize(
    ("gate", "least_seen"),
    [
        pytest.param(_gate((0.0, 1.5, 0.1), 0.0), 8, id="whole gate head-on"),
        pytest.param(_gate((0.3, 1.4, 0.2), 35.0, 12.0), 8, id="turned and rolled"),
        pytest.param(_gate((0.25, 0.7, -0.25), 15.0), 3, id="bottom cut off by frame and ducts"),
        pytest.param(_gate((1.0, 0.75, 0.0), -25.0), 2, id="right side off the frame"),
        pytest.param(_gate((0.45, 0.4, -0.2), 5.0), 1, id="only one corner left"),
    ],
)
def test_all_8_points_are_located_even_when_most_are_hidden(gate: NDArray, least_seen: int) -> None:
    det = HSVContourGateDetector().detect(_draw(gate))
    assert det.visible and det.confidence > 0.5
    corners = GateGeometry().corners @ gate[:2] + gate[3]
    truth = CAMERA.pixels_from_rays(corners)
    error = np.linalg.norm(_points_px(det) - np.clip(truth, (-160, -120), (480, 360)), axis=1)
    seen = np.array(det.points_seen)
    assert int(seen.sum()) >= least_seen
    assert float(error[seen].max()) < 3.0
    assert float(error.max()) < 12.0

    inside = np.all((truth > 0.0) & (truth < (320.0, 240.0)), axis=1)
    x, y = np.clip(truth, 0, (319, 239)).astype(int).T
    hidden = ~inside | HSVContourGateDetector().config.drone_mask(320, 240)[y, x]
    assert not np.any(seen & hidden)


def test_a_patch_without_gate_shape_is_only_a_low_confidence_box() -> None:
    image = np.full((240, 320, 3), SKY, dtype=np.uint8)
    image[60:120, 100:140] = GATE_BLUE
    det = HSVContourGateDetector().detect(image)
    assert det.visible and det.confidence < 0.5 and not any(det.points_seen)
    assert (det.cx_norm, det.cy_norm) == pytest.approx((-0.25, -0.25), abs=0.01)


def test_the_drones_own_ducts_are_not_a_gate() -> None:
    env = VirtualEcosystemGymEnv(
        project_root=PROJECT_ROOT,
        config=VirtualEcosystemEnvConfig(takeoff_from_ground=False, randomize_init=False),
    )
    try:
        env.reset(seed=1)
        assert env._last_detection.confidence > 0.5
        assert sum(env._last_detection.points_seen) >= 6
        renderer = env.ecosystem._renderer
        for gate in env.config.gates:
            renderer._arena_np.find(f"**/{gate.name}").hide()
        frame = renderer.capture_fpv(env.ecosystem.sim.state)
        assert HSVContourGateDetector().detect(frame.image) == GateDetection.empty()
    finally:
        env.close()


def test_policy_input_holds_both_squares_and_which_points_were_seen() -> None:
    det = HSVContourGateDetector().detect(_draw(_gate((0.25, 0.7, -0.25), 15.0)))
    features = dict(zip(DETECTION_FEATURE_NAMES, encode_gate_detection_vector(det), strict=True))
    for i, name in enumerate(GATE_POINT_NAMES):
        assert (features[f"{name}_x"], features[f"{name}_y"]) == pytest.approx(det.points_norm[i])
        assert features[f"{name}_seen"] == float(det.points_seen[i])
    assert draw_detection_overlay(np.zeros((240, 320, 3), np.uint8), det).any()


def test_a_policy_from_the_4_corner_detector_is_refused() -> None:
    assert gate_detector_obs_history(spaces.Box(-1.0, 1.0, (500,))) == 10
    with pytest.raises(ValueError, match="train the policy again"):
        gate_detector_obs_history(spaces.Box(-1.0, 1.0, (340,)))


class _Tensor(np.ndarray):
    def cpu(self) -> _Tensor:
        return self

    def numpy(self) -> NDArray:
        return np.asarray(self)


def _yolo(keypoints: NDArray | None) -> YOLOGateDetector:
    def tensor(values: object) -> _Tensor:
        return np.array(values, dtype=np.float64).view(_Tensor)

    class Boxes(SimpleNamespace):
        def __len__(self) -> int:
            return 1

    boxes = Boxes(xyxy=tensor([[80, 60, 240, 180]]), conf=tensor([0.8]), cls=tensor([0]))
    points = None
    if keypoints is not None:
        points = SimpleNamespace(xy=tensor([keypoints]), conf=tensor([[0.9] * 7 + [0.1]]))
    detector = object.__new__(YOLOGateDetector)
    detector.model = SimpleNamespace(
        predict=lambda *_a, **_k: [SimpleNamespace(boxes=boxes, keypoints=points)]
    )
    detector.conf_threshold, detector.target_class_id, detector.device = 0.25, None, None
    return detector


def test_yolo_pose_model_supplies_the_8_points_and_a_box_model_guesses_them() -> None:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    gate = _gate((0.1, 1.5, 0.1), 30.0)
    points = CAMERA.pixels_from_rays(GateGeometry().corners @ gate[:2] + gate[3])
    det = _yolo(points).detect(image)
    assert _points_px(det) == pytest.approx(points)
    assert det.points_seen == (True,) * 7 + (False,)
    assert det.confidence == pytest.approx(0.8)

    guess = _yolo(None).detect(image)
    assert guess.confidence == pytest.approx(0.4) and not any(guess.points_seen)
    assert _points_px(guess)[0] == pytest.approx((80.0, 60.0))
    assert _points_px(guess)[4] == pytest.approx((160 - 80 / 1.5, 120 - 60 / 1.5))


@pytest.mark.parametrize("projection", ["fisheye_equidistant", "rectilinear"])
def test_camera_maps_pixels_to_view_directions_and_back(projection: str) -> None:
    camera = FPVCameraConfig(width=320, height=240, projection=projection)
    pixels = np.array([(160.0, 120.0), (0.0, 0.0), (320.0, 120.0), (37.5, 200.5)])
    rays = camera.rays_from_pixels(pixels)
    assert np.linalg.norm(rays, axis=1) == pytest.approx(np.ones(4))
    assert rays[0] == pytest.approx((0.0, 1.0, 0.0))
    assert camera.pixels_from_rays(2.5 * rays) == pytest.approx(pixels)
    edge = math.degrees(math.atan2(rays[2, 0], rays[2, 1]))
    assert edge == pytest.approx(0.5 * camera.hfov_deg)
