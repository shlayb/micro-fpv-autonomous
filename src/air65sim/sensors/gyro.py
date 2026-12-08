"""Virtual 3-axis gyroscope model in Body FLU frame (Phase 4).

Samples true body angular velocity `omega_B = [p, q, r]` [rad/s] at a configurable
`sample_rate_hz` independent of physics and rendering FPS, with configurable gyro
chip variant label (ICM42688P / ICM42622 / BMI270 / LSM6DSK320X), bias, white noise,
scale error, quantization, and sample latency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.core.state import RigidBodyState
from air65sim.sensors.noise import AxisNoiseModelConfig, ThreeAxisSensorChannel


@dataclass(frozen=True)
class GyroConfig:
    """Virtual gyroscope configuration (unit-dependent gyro revision preserved)."""

    gyro_variant: str = "ICM42688P"
    sample_rate_hz: float = 8000.0
    noise: AxisNoiseModelConfig = field(
        default_factory=lambda: AxisNoiseModelConfig(
            bias=(0.0, 0.0, 0.0),
            noise_std=(0.004, 0.004, 0.004),  # ~0.23 deg/s RMS provisional placeholder
            scale_error=(0.0, 0.0, 0.0),
            quantization_lsb=0.0,
            latency_samples=0,
        )
    )

    def __post_init__(self) -> None:
        if self.sample_rate_hz <= 0.0:
            raise ValueError(f"sample_rate_hz must be positive, got {self.sample_rate_hz!r}.")


class VirtualGyroscope:
    """Virtual 3-axis MEMS gyroscope outputting Body FLU angular velocity [rad/s]."""

    def __init__(
        self,
        config: GyroConfig | None = None,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config or GyroConfig()
        self._channel = ThreeAxisSensorChannel(self.config.noise, rng=rng)
        self._last_reading = np.zeros(3, dtype=np.float64)
        self._last_timestamp_s: float = 0.0

    @property
    def last_reading(self) -> NDArray[np.float64]:
        """Most recent held gyroscope sample [rad/s] (read-only copy)."""
        return self._last_reading.copy()

    @property
    def last_timestamp_s(self) -> float:
        return self._last_timestamp_s

    def reset(
        self,
        initial_omega_b: ArrayLike = (0.0, 0.0, 0.0),
        *,
        time_s: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> NDArray[np.float64]:
        init = np.asarray(initial_omega_b, dtype=np.float64)
        self._channel.reset(init, rng=rng)
        self._last_reading = init.copy()
        self._last_timestamp_s = float(time_s)
        return self.last_reading

    def sample(self, state: RigidBodyState) -> NDArray[np.float64]:
        """Take one gyroscope measurement from the authoritative physical state snapshot."""
        return self.sample_raw(state.omega_b, state.time_s)

    def sample_raw(self, omega_b: ArrayLike, time_s: float) -> NDArray[np.float64]:
        """Take one gyroscope measurement directly from `(omega_b, time_s)`."""
        self._last_reading = self._channel.corrupt(omega_b)
        self._last_timestamp_s = float(time_s)
        return self._last_reading.copy()
