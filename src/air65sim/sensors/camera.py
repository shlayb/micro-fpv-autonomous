"""Virtual FPV camera configuration and sensor wrapper (Phase 5, PRD Section 19 & 30).

Defines `FPVCameraConfig`, `CameraFrame`, and `VirtualFPVCamera` with ZERO
runtime dependency on Panda3D or `air65sim.visualization` so headless sensor/RL
modules stay strictly decoupled from rendering backends.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from air65sim.data.provenance import ProvenanceStatus

ColorOrder = Literal["RGB", "GRAY"]
LensProjection = Literal["fisheye_equidistant", "rectilinear"]

# BETAFPV C03 datasheet values used by the camera model. The full datasheet, with sources, is in
# reference_data/camera_reference_c03.yaml; tests/test_camera_c03.py keeps the two in step.
C03_FOV_DIAGONAL_DEG = 160.0
C03_SNR_DB = 50.0  # listed as ">50 dB", so the noise derived from it is an upper bound
C03_MIN_ILLUMINATION_LUX = 0.01
# On a 4:3 image the half width is 4/5 of the half diagonal, and an equidistant lens keeps
# that ratio in degrees: 160 deg diagonal -> 128 deg horizontal x 96 deg vertical.
C03_HFOV_DEG = C03_FOV_DIAGONAL_DEG * 4.0 / 5.0

# NTSC sends 59.94 interlaced fields/s of 240 active lines, so one 320x240 frame is one field.
NTSC_FIELD_RATE_HZ = 60_000.0 / 1001.0

# Not on the datasheet: light level at which the auto shutter has reached its longest exposure
# (one NTSC field) and the auto gain takes over. Replace once measured on a real C03.
AGC_ONSET_LUX = 1.0
_DISPLAY_GAMMA = 2.2


@dataclass(frozen=True)
class FPVCameraConfig:
    """Virtual C03 FPV camera: mount, lens, capture format, and image-sensor behaviour.

    `hfov_deg` is the HORIZONTAL field of view. The C03 is sold by its diagonal (160 deg): a
    2.1 mm lens on a 1/3" sensor (4.8 x 3.6 mm) only reaches that across the 6.0 mm diagonal,
    and only with a fisheye mapping (2 * 3.0 / 2.1 rad = 164 deg; a rectilinear lens gives 110).
    """

    width: int = 160
    height: int = 120
    hfov_deg: float = C03_HFOV_DEG
    near_clip_m: float = 0.015
    far_clip_m: float = 100.0
    fps: float = NTSC_FIELD_RATE_HZ
    mount_position_body_m: tuple[float, float, float] = (0.020, 0.0, 0.010)
    tilt_deg: float = 20.0
    color_order: ColorOrder = "RGB"
    sky_color_rgba: tuple[float, float, float, float] = (0.65, 0.78, 0.92, 1.0)
    projection: LensProjection = "fisheye_equidistant"
    snr_db: float | None = C03_SNR_DB  # None: noiseless sensor
    scene_illuminance_lux: float = 300.0  # typical indoor lighting
    mount_status: ProvenanceStatus = ProvenanceStatus.ESTIMATED
    notes: str = (
        "Lens and image sensor follow the C03 datasheet. Mount pose and tilt are still "
        "status='estimated'; measure them before vision sim-to-real claims (PRD Section 39)."
    )

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Camera dimensions must be positive, got ({self.width}, {self.height}).")
        if self.projection not in ("fisheye_equidistant", "rectilinear"):
            raise ValueError(f"Unsupported lens projection {self.projection!r}.")
        if not (10.0 <= self.hfov_deg < 175.0):
            raise ValueError(f"hfov_deg must be in [10, 175), got {self.hfov_deg!r}.")
        if self.diagonal_fov_deg >= 190.0:
            raise ValueError(
                f"hfov_deg={self.hfov_deg!r} gives a {self.diagonal_fov_deg:.0f} deg diagonal field "
                "of view, but it must stay below 190. hfov_deg is horizontal; the C03's 160 deg is "
                f"diagonal, which is hfov_deg={C03_HFOV_DEG:g} on a 4:3 frame."
            )
        if self.fps <= 0.0:
            raise ValueError(f"fps must be positive, got {self.fps!r}.")
        if self.snr_db is not None and self.snr_db <= 0.0:
            raise ValueError(f"snr_db must be positive or None, got {self.snr_db!r}.")
        if self.scene_illuminance_lux <= 0.0:
            raise ValueError(
                f"scene_illuminance_lux must be positive, got {self.scene_illuminance_lux!r}."
            )

    @property
    def frame_shape(self) -> tuple[int, ...]:
        """Documented NumPy frame shape."""
        if self.color_order == "RGB":
            return (self.height, self.width, 3)
        return (self.height, self.width)

    @property
    def focal_length_px(self) -> float:
        """Lens scale: pixels per radian (fisheye) or per unit tangent (rectilinear)."""
        half = math.radians(0.5 * self.hfov_deg)
        return 0.5 * self.width / (half if self.projection == "fisheye_equidistant" else math.tan(half))

    def _fov_across_deg(self, extent_px: float) -> float:
        r = 0.5 * extent_px / self.focal_length_px
        return 2.0 * math.degrees(r if self.projection == "fisheye_equidistant" else math.atan(r))

    @property
    def vfov_deg(self) -> float:
        return self._fov_across_deg(self.height)

    @property
    def diagonal_fov_deg(self) -> float:
        return self._fov_across_deg(math.hypot(self.width, self.height))

    def rays_from_pixels(self, xy: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
        """Unit view directions `(right, forward, up)` for image points `(x, y)`, y down."""
        x = xy[..., 0] - 0.5 * self.width
        y = 0.5 * self.height - xy[..., 1]
        r = np.hypot(x, y) / self.focal_length_px
        angle = r if self.projection == "fisheye_equidistant" else np.arctan(r)
        scale = np.sinc(angle / math.pi) * (angle / np.where(r > 0.0, r, 1.0))
        scale = np.where(r > 0.0, scale, 1.0) / self.focal_length_px
        return np.stack([x * scale, np.cos(angle), y * scale], axis=-1)

    def pixels_from_rays(self, rays: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
        """Image points `(x, y)` of `(right, forward, up)` directions; may lie off the frame."""
        off_axis = np.hypot(rays[..., 0], rays[..., 2])
        if self.projection == "fisheye_equidistant":
            r = np.arctan2(off_axis, rays[..., 1])
        else:  # nothing beside or behind a rectilinear lens has an image point
            r = np.where(rays[..., 1] > 0.0, off_axis / np.maximum(rays[..., 1], 1e-9), np.inf)
        scale = self.focal_length_px * r / np.maximum(off_axis, 1e-12)
        return np.stack(
            [0.5 * self.width + rays[..., 0] * scale, 0.5 * self.height - rays[..., 2] * scale],
            axis=-1,
        )

    @property
    def agc_gain(self) -> float:
        """Auto gain: 1 while the auto shutter alone can expose the scene, then rising as it dims.

        It stops at the listed minimum illumination; darker scenes come out underexposed.
        """
        lux = max(self.scene_illuminance_lux, C03_MIN_ILLUMINATION_LUX)
        return max(1.0, AGC_ONSET_LUX / lux)

    @property
    def signal_scale(self) -> float:
        """Brightness of the 8-bit image relative to a well exposed one (1 down to 0.01 lux)."""
        exposure = min(1.0, self.scene_illuminance_lux / C03_MIN_ILLUMINATION_LUX)
        return float(exposure ** (1.0 / _DISPLAY_GAMMA))

    @property
    def noise_std_u8(self) -> float:
        """Sensor noise in 8-bit levels; shot noise makes it grow with the square root of gain."""
        if self.snr_db is None:
            return 0.0
        return 255.0 / 10.0 ** (self.snr_db / 20.0) * math.sqrt(self.agc_gain)


class FrameSource(Protocol):
    """Protocol implemented by `Panda3DFPVCamera` (or mock sources in unit tests)."""

    @property
    def config(self) -> FPVCameraConfig:
        ...

    def capture(self) -> NDArray[np.uint8]:
        ...


@dataclass(frozen=True)
class CameraFrame:
    """Timestamped camera frame with explicit format metadata."""

    image: NDArray[np.uint8]
    timestamp_s: float
    color_order: ColorOrder
    width: int
    height: int


class VirtualFPVCamera:
    """Sensor-layer FPV camera: auto exposure and sensor noise on top of a rendered uint8 frame.

    `noise_std_u8=None` uses the noise the camera config derives from its S/N ratio.
    """

    def __init__(
        self,
        source: FrameSource,
        *,
        noise_std_u8: float | None = None,
        seed: int = 0,
    ) -> None:
        if noise_std_u8 is None:
            noise_std_u8 = source.config.noise_std_u8
        if noise_std_u8 < 0.0:
            raise ValueError(f"noise_std_u8 must be non-negative, got {noise_std_u8!r}.")
        self.source = source
        self.noise_std_u8 = float(noise_std_u8)
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._last_frame: CameraFrame | None = None

    @property
    def config(self) -> FPVCameraConfig:
        return self.source.config

    @property
    def last_frame(self) -> CameraFrame | None:
        return self._last_frame

    def reset(self, *, seed: int | None = None) -> None:
        active_seed = self._seed if seed is None else int(seed)
        self._seed = active_seed
        self._rng = np.random.default_rng(active_seed)
        self._last_frame = None

    def capture(self, sim_time_s: float) -> CameraFrame:
        """Capture one frame at `sim_time_s`, validating shape/dtype and applying exposure and noise."""
        raw = self.source.capture()
        expected_shape = self.config.frame_shape
        if raw.shape != expected_shape:
            raise ValueError(
                f"Camera source returned shape {raw.shape}, expected {expected_shape}."
            )
        if raw.dtype != np.uint8:
            raise ValueError(f"Camera source returned dtype {raw.dtype}, expected uint8.")

        scale = self.config.signal_scale
        if self.noise_std_u8 > 0.0 or scale < 1.0:
            signal = raw.astype(np.float32) * np.float32(scale)
            if self.noise_std_u8 > 0.0:
                noise = self._rng.standard_normal(size=raw.shape, dtype=np.float32)
                noise *= np.float32(self.noise_std_u8)
                signal += noise
            img = np.clip(np.rint(signal, out=signal), 0, 255, out=signal).astype(np.uint8)
        else:
            img = raw.copy()

        img.setflags(write=False)
        frame = CameraFrame(
            image=img,
            timestamp_s=float(sim_time_s),
            color_order=self.config.color_order,
            width=self.config.width,
            height=self.config.height,
        )
        self._last_frame = frame
        return frame
