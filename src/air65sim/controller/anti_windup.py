"""PID integrator anti-windup module (Phase 3).

Provides testable anti-windup logic inspired by Betaflight's I-term protection:
1. Per-axis integrator clamping (`[-i_limit, +i_limit]`).
2. Saturation freeze (stops integrating further in the saturating direction when
   the motor mixer is saturated, while still permitting unwinding).
3. Low-throttle / disarmed ground protection (zeroes or freezes I-term when
   disarmed or below `min_throttle_for_i` without airmode).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class AntiWindupConfig:
    """Configuration for 3-axis rate PID anti-windup."""

    i_limit: tuple[float, float, float] = (0.35, 0.35, 0.30)
    min_throttle_for_i: float = 0.05
    freeze_on_saturation: bool = True

    def __post_init__(self) -> None:
        if any(lim < 0.0 for lim in self.i_limit):
            raise ValueError(f"i_limit entries must be non-negative, got {self.i_limit!r}.")
        if not (0.0 <= self.min_throttle_for_i <= 1.0):
            raise ValueError(
                f"min_throttle_for_i must be in [0, 1], got {self.min_throttle_for_i!r}."
            )


class RateAntiWindupIntegrator:
    """Three-axis integrator with clamping and saturation-aware anti-windup."""

    def __init__(self, config: AntiWindupConfig | None = None) -> None:
        self.config = config or AntiWindupConfig()
        self._limits = np.array(self.config.i_limit, dtype=np.float64)
        self._i_term = np.zeros(3, dtype=np.float64)

    @property
    def state(self) -> NDArray[np.float64]:
        """Current 3-axis I-term output (read-only copy)."""
        return self._i_term.copy()

    def reset(self) -> None:
        """Reset all three integrator accumulators to zero."""
        self._i_term.fill(0.0)

    def update(
        self,
        error_rad_s: ArrayLike,
        ki: ArrayLike,
        dt_s: float,
        *,
        throttle: float,
        armed: bool = True,
        airmode: bool = True,
        mixer_saturated: bool = False,
    ) -> NDArray[np.float64]:
        """Advance integrator by `dt_s` with anti-windup protection.

        Args:
            error_rad_s: `[e_p, e_q, e_r]` angular rate error [rad/s].
            ki: `[ki_roll, ki_pitch, ki_yaw]` integral gains [motor_cmd / rad].
            dt_s: Controller timestep [s].
            throttle: Normalized throttle command in `[0, 1]`.
            armed: When False, resets I-term to zero immediately.
            airmode: When True, permits integration at low throttle while armed.
            mixer_saturated: If True and `freeze_on_saturation` is enabled, blocks
                further windup in the direction that increases `|i_term|`.
        """
        if dt_s <= 0.0:
            raise ValueError(f"dt_s must be positive, got {dt_s!r}.")

        if not armed:
            self.reset()
            return self.state

        if (not airmode) and throttle < self.config.min_throttle_for_i:
            return self.state

        err = np.asarray(error_rad_s, dtype=np.float64)
        ki_arr = np.asarray(ki, dtype=np.float64)
        if err.shape != (3,) or ki_arr.shape != (3,):
            raise ValueError("error_rad_s and ki must each have shape (3,).")

        for axis in range(3):
            delta = float(ki_arr[axis]) * float(err[axis]) * dt_s
            cur = float(self._i_term[axis])
            if (
                mixer_saturated
                and self.config.freeze_on_saturation
                and cur * delta > 0.0
            ):
                continue
            updated = cur + delta
            lim = float(self._limits[axis])
            self._i_term[axis] = -lim if updated < -lim else (lim if updated > lim else updated)

        return self.state
