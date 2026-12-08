"""Optional Betaflight-inspired setpoint feedforward term (Phase 3).

Computes `F = kf * d(setpoint)/dt` with optional PT1 smoothing on the setpoint
derivative so discrete RC/RL command steps produce bounded anticipatory authority
without single-tick derivative spikes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.controller.filters import ThreeAxisFilterChain


@dataclass(frozen=True)
class FeedforwardConfig:
    """Three-axis feedforward gains `[kf_roll, kf_pitch, kf_yaw]` in `[motor_cmd / (rad/s^2)]`."""

    kf: tuple[float, float, float] = (0.0, 0.0, 0.0)
    smoothing_cutoff_hz: float = 40.0
    output_limit: tuple[float, float, float] = (0.25, 0.25, 0.20)

    def __post_init__(self) -> None:
        if any(k < 0.0 for k in self.kf):
            raise ValueError(f"kf gains must be non-negative, got {self.kf!r}.")
        if any(lim < 0.0 for lim in self.output_limit):
            raise ValueError(f"output_limit must be non-negative, got {self.output_limit!r}.")


class FeedforwardTerm:
    """Separate, independently testable feedforward controller module."""

    def __init__(
        self,
        config: FeedforwardConfig,
        *,
        sample_rate_hz: float,
    ) -> None:
        if sample_rate_hz <= 0.0:
            raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz!r}.")
        self.config = config
        self.sample_rate_hz = float(sample_rate_hz)
        self._kf = np.array(config.kf, dtype=np.float64)
        self._limits = np.array(config.output_limit, dtype=np.float64)
        self._filter = ThreeAxisFilterChain.from_cutoff_spec(
            sample_rate_hz=self.sample_rate_hz,
            pt1_cutoff_hz=config.smoothing_cutoff_hz,
        )
        self._prev_setpoint: NDArray[np.float64] | None = None

    def reset(self, initial_setpoint_rad_s: ArrayLike | None = None) -> None:
        """Reset previous setpoint memory and smoothing filter."""
        self._filter.reset((0.0, 0.0, 0.0))
        if initial_setpoint_rad_s is None:
            self._prev_setpoint = None
        else:
            arr = np.asarray(initial_setpoint_rad_s, dtype=np.float64)
            if arr.shape != (3,):
                raise ValueError(f"Expected 3-vector setpoint, got shape {arr.shape}.")
            self._prev_setpoint = arr.copy()

    def update(self, setpoint_rad_s: ArrayLike, dt_s: float) -> NDArray[np.float64]:
        """Compute feedforward `[f_roll, f_pitch, f_yaw]` for the current setpoint."""
        if dt_s <= 0.0:
            raise ValueError(f"dt_s must be positive, got {dt_s!r}.")
        sp = np.asarray(setpoint_rad_s, dtype=np.float64)
        if sp.shape != (3,):
            raise ValueError(f"setpoint_rad_s must have shape (3,), got {sp.shape}.")

        if self._prev_setpoint is None:
            self._prev_setpoint = sp.copy()
            return np.zeros(3, dtype=np.float64)

        raw_deriv = (sp - self._prev_setpoint) / dt_s
        self._prev_setpoint = sp.copy()

        if np.all(self._kf == 0.0):
            return np.zeros(3, dtype=np.float64)

        smooth_deriv = self._filter.apply(raw_deriv)
        ff = self._kf * smooth_deriv
        return np.clip(ff, -self._limits, self._limits)
