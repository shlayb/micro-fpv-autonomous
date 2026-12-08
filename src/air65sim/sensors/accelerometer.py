"""Virtual 3-axis accelerometer model measuring specific force in Body FLU (Phase 4).

Specific-force convention (World ENU, Body FLU):
- World gravity is `g_W = [0, 0, -g]`.
- Proper acceleration / specific force at CG in Body FLU is:
    `f_spec_cg_B = R_WB^T @ (a_W - g_W)`
  * Hover / stationary level (`a_W = 0, R_WB = I`): reads `[0, 0, +g]` (`+9.80665 m/s^2`).
  * Pure free-fall (`a_W = g_W`): reads `[0, 0, 0] m/s^2`.
- When mounted at a non-zero offset `r_sensor_B` from the CG:
    `f_spec_B = f_spec_cg_B + alpha_B x r_sensor_B + omega_B x (omega_B x r_sensor_B)`
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.core.state import RigidBodyState
from air65sim.data.units import STANDARD_GRAVITY_M_S2
from air65sim.physics.coordinate_frames import gravity_vector_enu
from air65sim.physics.quaternion import quat_rotate_vector_inverse
from air65sim.sensors.noise import AxisNoiseModelConfig, ThreeAxisSensorChannel


@dataclass(frozen=True)
class AccelerometerConfig:
    """Virtual accelerometer configuration (specific force in Body FLU [m/s^2])."""

    sample_rate_hz: float = 1000.0
    sensor_offset_body_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2
    noise: AxisNoiseModelConfig = field(
        default_factory=lambda: AxisNoiseModelConfig(
            bias=(0.0, 0.0, 0.0),
            noise_std=(0.03, 0.03, 0.03),  # ~3 mg provisional placeholder
            scale_error=(0.0, 0.0, 0.0),
            quantization_lsb=0.0,
            latency_samples=0,
        )
    )

    def __post_init__(self) -> None:
        if self.sample_rate_hz <= 0.0:
            raise ValueError(f"sample_rate_hz must be positive, got {self.sample_rate_hz!r}.")
        if self.gravity_m_s2 <= 0.0:
            raise ValueError(f"gravity_m_s2 must be positive, got {self.gravity_m_s2!r}.")


def compute_true_specific_force_body(
    state: RigidBodyState,
    *,
    linear_accel_w_m_s2: ArrayLike,
    angular_accel_b_rad_s2: ArrayLike = (0.0, 0.0, 0.0),
    sensor_offset_body_m: ArrayLike = (0.0, 0.0, 0.0),
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
) -> NDArray[np.float64]:
    """Compute ideal noise-free specific force `[fx, fy, fz]` [m/s^2] in Body FLU."""
    a_w = np.asarray(linear_accel_w_m_s2, dtype=np.float64)
    alpha_b = np.asarray(angular_accel_b_rad_s2, dtype=np.float64)
    r_b = np.asarray(sensor_offset_body_m, dtype=np.float64)

    g_w = gravity_vector_enu(gravity_m_s2)
    f_cg_b = quat_rotate_vector_inverse(state.quaternion_wb, a_w - g_w)

    if np.any(r_b != 0.0):
        tangential = np.cross(alpha_b, r_b)
        centripetal = np.cross(state.omega_b, np.cross(state.omega_b, r_b))
        return f_cg_b + tangential + centripetal
    return f_cg_b


class VirtualAccelerometer:
    """Virtual 3-axis MEMS accelerometer outputting Body FLU specific force [m/s^2]."""

    def __init__(
        self,
        config: AccelerometerConfig | None = None,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config or AccelerometerConfig()
        self._channel = ThreeAxisSensorChannel(self.config.noise, rng=rng)
        self._offset_b = np.array(self.config.sensor_offset_body_m, dtype=np.float64)
        self._last_reading = np.array([0.0, 0.0, self.config.gravity_m_s2], dtype=np.float64)
        self._last_timestamp_s: float = 0.0

    @property
    def last_reading(self) -> NDArray[np.float64]:
        """Most recent held accelerometer sample [m/s^2] (read-only copy)."""
        return self._last_reading.copy()

    @property
    def last_timestamp_s(self) -> float:
        return self._last_timestamp_s

    def reset(
        self,
        initial_specific_force_b: ArrayLike | None = None,
        *,
        time_s: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> NDArray[np.float64]:
        init = (
            np.array([0.0, 0.0, self.config.gravity_m_s2], dtype=np.float64)
            if initial_specific_force_b is None
            else np.asarray(initial_specific_force_b, dtype=np.float64)
        )
        self._channel.reset(init, rng=rng)
        self._last_reading = init.copy()
        self._last_timestamp_s = float(time_s)
        return self.last_reading

    def sample(
        self,
        state: RigidBodyState,
        *,
        linear_accel_w_m_s2: ArrayLike,
        angular_accel_b_rad_s2: ArrayLike = (0.0, 0.0, 0.0),
    ) -> NDArray[np.float64]:
        """Take one accelerometer measurement from state and instantaneous accelerations."""
        true_spec = compute_true_specific_force_body(
            state,
            linear_accel_w_m_s2=linear_accel_w_m_s2,
            angular_accel_b_rad_s2=angular_accel_b_rad_s2,
            sensor_offset_body_m=self._offset_b,
            gravity_m_s2=self.config.gravity_m_s2,
        )
        self._last_reading = self._channel.corrupt(true_spec)
        self._last_timestamp_s = state.time_s
        return self.last_reading
