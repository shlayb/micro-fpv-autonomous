"""MAVLink & Virtual Video RL Observation Adapter (Addendum v0.3, Sections 4.2, 10, 21).

STRICT ARCHITECTURAL BOUNDARY:
- This module MUST NEVER import `SimulationCore`, `PhysicsEngine`, `RigidBodyState`,
  or `BetaflightInspiredController`.
- In sim-to-real modes (`telemetry_only`, `telemetry_plus_video`), observations are built
  EXCLUSIVELY from:
  1. Parsed wire messages held by `MAVLinkReceiver`
  2. Received frames held by `VirtualVideoReceiver` (in `telemetry_plus_video`)
  3. Policy-owned context (`prev_action`)
- Passing privileged ground-truth fields into `telemetry_only` or `telemetry_plus_video`
  raises `GroundTruthLeakError`.
- Stale or missing telemetry/video is explicitly marked `valid = 0.0` and zero-masked
  (never silently recycled as fresh data).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from gymnasium import spaces
from numpy.typing import ArrayLike, NDArray

from air65sim.communication.mavlink.receiver import MAVLinkReceiver

ObservationMode = Literal["telemetry_only", "telemetry_plus_video", "privileged_development"]


class GroundTruthLeakError(PermissionError):
    """Raised when privileged ground-truth data is passed into a sim-to-real observation mode."""


class ReceivedVideoFrameProtocol(Protocol):
    """Minimal read-only contract exposed by `VirtualVideoReceiver.get_latest_frame(...)`."""

    @property
    def image(self) -> NDArray[np.uint8] | None: ...

    @property
    def age_ms(self) -> float: ...

    @property
    def valid(self) -> bool: ...


class VideoReceiverProtocol(Protocol):
    """Minimal read-only contract for a laptop-side virtual video receiver."""

    def get_latest_frame(self, current_sim_time_s: float) -> ReceivedVideoFrameProtocol: ...


@dataclass(frozen=True)
class ObservationAdapterConfig:
    """Configuration for `RLObservationAdapter`."""

    mode: ObservationMode = "telemetry_only"
    max_age_ms: float = 1000.0
    video_shape: tuple[int, ...] = (120, 160, 3)  # (H, W, 3) RGB or (H, W) GRAY
    mask_stale_telemetry: bool = True

    @property
    def is_sim_to_real_clean(self) -> bool:
        return self.mode in ("telemetry_only", "telemetry_plus_video")


class RLObservationAdapter:
    """Builds Gymnasium-compatible RL observations strictly from virtual laptop receivers."""

    def __init__(
        self,
        mavlink_receiver: MAVLinkReceiver,
        *,
        video_receiver: VideoReceiverProtocol | None = None,
        config: ObservationAdapterConfig | None = None,
    ) -> None:
        self.config = config or ObservationAdapterConfig()
        if self.config.mode == "telemetry_plus_video" and video_receiver is None:
            raise ValueError(
                "ObservationAdapterConfig(mode='telemetry_plus_video') requires a `video_receiver`."
            )
        self._mavlink_rx = mavlink_receiver
        self._video_rx = video_receiver
        self.space: spaces.Dict = self._build_dict_space()
        self.flat_telemetry_space: spaces.Box = spaces.Box(
            low=np.array(
                [
                    -np.pi, -np.pi, -np.pi,  # roll, pitch, yaw [rad]
                    -40.0, -40.0, -40.0,     # angular rates [rad/s]
                    0.0,                     # telemetry_age_ms
                    0.0,                     # telemetry_valid (0 or 1)
                    0.0,                     # battery_v
                    -1.0, -1.0, -1.0, -1.0,  # prev_action
                ],
                dtype=np.float32,
            ),
            high=np.array(
                [
                    np.pi, np.pi, np.pi,
                    40.0, 40.0, 40.0,
                    float(self.config.max_age_ms),
                    1.0,
                    6.0,
                    1.0, 1.0, 1.0, 1.0,
                ],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )

    def _build_dict_space(self) -> spaces.Dict:
        max_age = float(self.config.max_age_ms)
        subspaces: dict[str, spaces.Space[Any]] = {
            "attitude": spaces.Box(low=-np.pi, high=np.pi, shape=(3,), dtype=np.float32),
            "angular_rate": spaces.Box(low=-40.0, high=40.0, shape=(3,), dtype=np.float32),
            "telemetry_age_ms": spaces.Box(low=0.0, high=max_age, shape=(1,), dtype=np.float32),
            "telemetry_valid": spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
            "battery_v": spaces.Box(low=0.0, high=6.0, shape=(1,), dtype=np.float32),
            "prev_action": spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32),
        }
        if self.config.mode == "telemetry_plus_video":
            subspaces["fpv_frame"] = spaces.Box(
                low=0, high=255, shape=self.config.video_shape, dtype=np.uint8
            )
            subspaces["video_age_ms"] = spaces.Box(low=0.0, high=max_age, shape=(1,), dtype=np.float32)
            subspaces["video_valid"] = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        elif self.config.mode == "privileged_development":
            subspaces["privileged_pos_err_w"] = spaces.Box(
                low=-50.0, high=50.0, shape=(3,), dtype=np.float32
            )
            subspaces["privileged_vel_w"] = spaces.Box(
                low=-50.0, high=50.0, shape=(3,), dtype=np.float32
            )
        return spaces.Dict(subspaces)

    def build_dict(
        self,
        *,
        sim_time_s: float,
        prev_action: ArrayLike = (0.0, 0.0, 0.0, -1.0),
        privileged_pos_err_w: ArrayLike | None = None,
        privileged_vel_w: ArrayLike | None = None,
    ) -> dict[str, NDArray[Any]]:
        """Assemble structured policy observation strictly respecting `self.config.mode`."""
        if self.config.is_sim_to_real_clean and (
            privileged_pos_err_w is not None or privileged_vel_w is not None
        ):
            raise GroundTruthLeakError(
                f"Refusing privileged ground-truth fields in sim-to-real mode='{self.config.mode}'. "
                "Use mode='privileged_development' explicitly for development scaffolds."
            )

        att = self._mavlink_rx.get_attitude(sim_time_s)
        batt = self._mavlink_rx.get_battery_fields(sim_time_s)
        max_age = float(self.config.max_age_ms)
        age_clamped = min(max_age, att.age_ms) if np.isfinite(att.age_ms) else max_age

        if att.valid or (not self.config.mask_stale_telemetry):
            attitude_arr = np.clip(
                np.array([att.roll_rad, att.pitch_rad, att.yaw_rad], dtype=np.float32),
                -np.pi,
                np.pi,
            )
            rate_arr = np.clip(
                np.array([att.rollspeed_rad_s, att.pitchspeed_rad_s, att.yawspeed_rad_s], dtype=np.float32),
                -40.0,
                40.0,
            )
        else:
            # Explicit zero-masking on missing/stale telemetry — never recycle stale angles as valid
            attitude_arr = np.zeros(3, dtype=np.float32)
            rate_arr = np.zeros(3, dtype=np.float32)

        batt_v = float(batt["voltage_v"]) if batt["valid"] else 0.0
        prev_act_arr = np.clip(np.asarray(prev_action, dtype=np.float32), -1.0, 1.0)
        if prev_act_arr.shape != (4,):
            raise ValueError(f"prev_action must have shape (4,), got {prev_act_arr.shape}.")

        obs: dict[str, NDArray[Any]] = {
            "attitude": attitude_arr,
            "angular_rate": rate_arr,
            "telemetry_age_ms": np.array([age_clamped], dtype=np.float32),
            "telemetry_valid": np.array([1.0 if att.valid else 0.0], dtype=np.float32),
            "battery_v": np.array([min(6.0, max(0.0, batt_v))], dtype=np.float32),
            "prev_action": prev_act_arr,
        }

        if self.config.mode == "telemetry_plus_video":
            assert self._video_rx is not None
            vf = self._video_rx.get_latest_frame(sim_time_s)
            v_age = min(max_age, vf.age_ms) if np.isfinite(vf.age_ms) else max_age
            if vf.valid and vf.image is not None and vf.image.shape == self.config.video_shape:
                frame_arr = vf.image.copy()
                v_valid = 1.0
            else:
                frame_arr = np.zeros(self.config.video_shape, dtype=np.uint8)
                v_valid = 0.0
            obs["fpv_frame"] = frame_arr
            obs["video_age_ms"] = np.array([v_age], dtype=np.float32)
            obs["video_valid"] = np.array([v_valid], dtype=np.float32)

        elif self.config.mode == "privileged_development":
            pe = (
                np.zeros(3, dtype=np.float32)
                if privileged_pos_err_w is None
                else np.clip(np.asarray(privileged_pos_err_w, dtype=np.float32), -50.0, 50.0)
            )
            vw = (
                np.zeros(3, dtype=np.float32)
                if privileged_vel_w is None
                else np.clip(np.asarray(privileged_vel_w, dtype=np.float32), -50.0, 50.0)
            )
            obs["privileged_pos_err_w"] = pe
            obs["privileged_vel_w"] = vw

        return obs

    def build_flat_telemetry(
        self,
        *,
        sim_time_s: float,
        prev_action: ArrayLike = (0.0, 0.0, 0.0, -1.0),
    ) -> NDArray[np.float32]:
        """Build 13-D flat `float32` telemetry-only vector directly from parsed MAVLink."""
        d = self.build_dict(sim_time_s=sim_time_s, prev_action=prev_action)
        return np.concatenate(
            (
                d["attitude"],
                d["angular_rate"],
                d["telemetry_age_ms"],
                d["telemetry_valid"],
                d["battery_v"],
                d["prev_action"],
            )
        ).astype(np.float32)
