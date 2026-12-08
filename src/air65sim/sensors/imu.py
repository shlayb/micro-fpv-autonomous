"""Virtual IMU suite and strict SensorObservation vs PrivilegedState boundary (Phase 4).

Implements PRD Section 19 Observation Separation:
1. `SensorObservation`: noisy/delayed/rate-limited IMU + optional estimated attitude
   and battery voltage/current — what a real FC or policy can plausibly observe.
2. `PrivilegedState`: simulator ground-truth `RigidBodyState` — for diagnostics and
   explicitly opted-in staged RL training only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.core.state import RigidBodyState
from air65sim.sensors.accelerometer import AccelerometerConfig, VirtualAccelerometer
from air65sim.sensors.estimator import AttitudeEstimatorConfig, ComplementaryAttitudeEstimator
from air65sim.sensors.gyro import GyroConfig, VirtualGyroscope


@dataclass(frozen=True)
class SensorObservation:
    """Plausible onboard sensor observation (strictly separated from ground truth)."""

    time_s: float
    gyro_rad_s: NDArray[np.float64]
    accel_m_s2: NDArray[np.float64]
    gyro_timestamp_s: float
    accel_timestamp_s: float
    estimated_quaternion_wb: NDArray[np.float64]
    battery_voltage_v: float
    battery_current_a: float
    gyro_variant: str


@dataclass(frozen=True)
class PrivilegedState:
    """Explicit ground-truth physics snapshot (diagnostics / staged RL only)."""

    state: RigidBodyState


@dataclass(frozen=True)
class IMUSuiteConfig:
    """Configuration bundle for virtual gyro, accelerometer, and attitude estimator."""

    gyro: GyroConfig = field(default_factory=GyroConfig)
    accelerometer: AccelerometerConfig = field(default_factory=AccelerometerConfig)
    estimator: AttitudeEstimatorConfig = field(default_factory=AttitudeEstimatorConfig)


class SensorSuite:
    """Samples ground-truth `RigidBodyState` on independent per-sensor schedules."""

    def __init__(
        self,
        config: IMUSuiteConfig | None = None,
        *,
        seed: int = 0,
    ) -> None:
        self.config = config or IMUSuiteConfig()
        self._base_seed = int(seed)
        gyro_rng, accel_rng = self._make_rngs(self._base_seed)
        self.gyro = VirtualGyroscope(self.config.gyro, rng=gyro_rng)
        self.accelerometer = VirtualAccelerometer(self.config.accelerometer, rng=accel_rng)
        self.estimator = ComplementaryAttitudeEstimator(self.config.estimator)
        self._last_est_time_s: float = 0.0

    @staticmethod
    def _make_rngs(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
        ss = np.random.SeedSequence(seed)
        child_seeds = ss.spawn(2)
        return np.random.default_rng(child_seeds[0]), np.random.default_rng(child_seeds[1])

    def reset(
        self,
        state: RigidBodyState,
        *,
        seed: int | None = None,
        linear_accel_w_m_s2: ArrayLike = (0.0, 0.0, 0.0),
    ) -> SensorObservation:
        """Reset all virtual sensors deterministically from `seed` and initial `state`."""
        active_seed = self._base_seed if seed is None else int(seed)
        self._base_seed = active_seed
        gyro_rng, accel_rng = self._make_rngs(active_seed)

        self.gyro.reset(state.omega_b, time_s=state.time_s, rng=gyro_rng)
        self.accelerometer.reset(
            initial_specific_force_b=None,
            time_s=state.time_s,
            rng=accel_rng,
        )
        # Prime accelerometer reading with clean initial specific force at t=state.time_s
        self.accelerometer.sample(state, linear_accel_w_m_s2=linear_accel_w_m_s2)
        self.estimator.reset(state.quaternion_wb)
        self._last_est_time_s = state.time_s
        return self.observation(state)

    def sample_gyro(self, state: RigidBodyState) -> NDArray[np.float64]:
        """Update gyroscope reading and propagate complementary attitude estimator."""
        return self.sample_gyro_raw(state.omega_b, state.time_s)

    def sample_gyro_raw(self, omega_b: ArrayLike, time_s: float) -> NDArray[np.float64]:
        """Update gyroscope & attitude estimator directly from `(omega_b, time_s)`."""
        reading = self.gyro.sample_raw(omega_b, time_s)
        dt = float(time_s) - self._last_est_time_s
        if dt > 0.0:
            self.estimator.update(reading, self.accelerometer._last_reading, dt)
            self._last_est_time_s = float(time_s)
        return reading

    def sample_accelerometer(
        self,
        state: RigidBodyState,
        *,
        linear_accel_w_m_s2: ArrayLike,
        angular_accel_b_rad_s2: ArrayLike = (0.0, 0.0, 0.0),
    ) -> NDArray[np.float64]:
        """Update accelerometer reading independently of gyro and render rates."""
        return self.accelerometer.sample(
            state,
            linear_accel_w_m_s2=linear_accel_w_m_s2,
            angular_accel_b_rad_s2=angular_accel_b_rad_s2,
        )

    def observation(self, state: RigidBodyState) -> SensorObservation:
        """Build an immutable `SensorObservation` from held sensor outputs."""
        return SensorObservation(
            time_s=state.time_s,
            gyro_rad_s=self.gyro.last_reading,
            accel_m_s2=self.accelerometer.last_reading,
            gyro_timestamp_s=self.gyro.last_timestamp_s,
            accel_timestamp_s=self.accelerometer.last_timestamp_s,
            estimated_quaternion_wb=self.estimator.quaternion_wb,
            battery_voltage_v=state.battery.terminal_voltage_v,
            battery_current_a=state.battery.current_a,
            gyro_variant=self.config.gyro.gyro_variant,
        )

    @staticmethod
    def privileged(state: RigidBodyState) -> PrivilegedState:
        """Expose ground-truth physics state behind an explicit `PrivilegedState` wrapper."""
        return PrivilegedState(state=state)
