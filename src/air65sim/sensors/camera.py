"""Virtual FPV camera configuration and sensor wrapper (Phase 5, PRD Section 19 & 30).

Defines `FPVCameraConfig`, `CameraFrame`, and `VirtualFPVCamera` with ZERO
runtime dependency on Panda3D or `air65sim.visualization` so headless sensor/RL
modules stay strictly decoupled from rendering backends.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from air65sim.data.provenance import ProvenanceStatus

ColorOrder = Literal["RGB", "GRAY"]


@dataclass(frozen=True)
class FPVCameraConfig:
    """Configurable virtual C03 FPV camera mount, intrinsics, and capture format."""

    width: int = 160
    height: int = 120
    hfov_deg: float = 120.0
    near_clip_m: float = 0.015
    far_clip_m: float = 100.0
    fps: float = 60.0
    mount_position_body_m: tuple[float, float, float] = (0.020, 0.0, 0.010)
    tilt_deg: float = 20.0
    color_order: ColorOrder = "RGB"
    sky_color_rgba: tuple[float, float, float, float] = (0.65, 0.78, 0.92, 1.0)
    mount_status: ProvenanceStatus = ProvenanceStatus.ESTIMATED
    notes: str = (
        "Provisional C03 camera mount pose, tilt, and FOV with status='estimated'; "
        "measure actual Air65 II camera angle and FOV before vision sim-to-real claims (PRD Section 39)."
    )

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Camera dimensions must be positive, got ({self.width}, {self.height}).")
        if not (10.0 <= self.hfov_deg < 175.0):
            raise ValueError(f"hfov_deg must be in [10, 175), got {self.hfov_deg!r}.")
        if self.fps <= 0.0:
            raise ValueError(f"fps must be positive, got {self.fps!r}.")

    @property
    def frame_shape(self) -> tuple[int, ...]:
        """Documented NumPy frame shape."""
        if self.color_order == "RGB":
            return (self.height, self.width, 3)
        return (self.height, self.width)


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
    """Sensor-layer FPV camera producing documented uint8 frames with optional noise."""

    def __init__(
        self,
        source: FrameSource,
        *,
        noise_std_u8: float = 0.0,
        seed: int = 0,
    ) -> None:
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
        """Capture one frame at `sim_time_s`, validating shape/dtype and adding optional noise."""
        raw = self.source.capture()
        expected_shape = self.config.frame_shape
        if raw.shape != expected_shape:
            raise ValueError(
                f"Camera source returned shape {raw.shape}, expected {expected_shape}."
            )
        if raw.dtype != np.uint8:
            raise ValueError(f"Camera source returned dtype {raw.dtype}, expected uint8.")

        if self.noise_std_u8 > 0.0:
            noise = self._rng.normal(loc=0.0, scale=self.noise_std_u8, size=raw.shape)
            img = np.clip(np.round(raw.astype(np.float32) + noise), 0, 255).astype(np.uint8)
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
