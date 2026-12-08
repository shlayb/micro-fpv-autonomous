"""Drift-free multi-rate periodic scheduler for decoupled simulation loops (Phase 4).

Supports independent periodic tasks (e.g. 10,000 Hz physics, 8,000 Hz gyro,
4,000 Hz controller, 1,000 Hz accelerometer, 50 Hz telemetry) using exact integer
invocation counts (`next_due_s = count / rate_hz`) so both integer and rational
rate ratios execute without cumulative floating-point drift.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PeriodicTrigger:
    """Tracks exact firing deadlines for one periodic subsystem."""

    name: str
    rate_hz: float
    fire_count: int = 0

    def __post_init__(self) -> None:
        if self.rate_hz <= 0.0:
            raise ValueError(f"PeriodicTrigger '{self.name}' rate_hz must be positive, got {self.rate_hz!r}.")

    @property
    def period_s(self) -> float:
        return 1.0 / self.rate_hz

    @property
    def next_due_s(self) -> float:
        return self.fire_count / self.rate_hz

    def should_fire(self, sim_time_s: float, *, tol_s: float = 1e-12) -> bool:
        """Return True if the trigger is due at `sim_time_s`."""
        return sim_time_s + tol_s >= self.next_due_s

    def mark_fired(self) -> int:
        """Increment fire count and return the new total."""
        self.fire_count += 1
        return self.fire_count

    def reset(self, *, start_at_zero: bool = True) -> None:
        """Reset trigger count (`start_at_zero=True` fires immediately at t=0)."""
        self.fire_count = 0 if start_at_zero else 1


class MultiRateScheduler:
    """Manages a named collection of independent `PeriodicTrigger` instances."""

    def __init__(self, rates_hz: dict[str, float]) -> None:
        self._triggers: dict[str, PeriodicTrigger] = {
            name: PeriodicTrigger(name=name, rate_hz=rate)
            for name, rate in rates_hz.items()
        }

    def trigger(self, name: str) -> PeriodicTrigger:
        return self._triggers[name]

    def consume_if_due(self, name: str, sim_time_s: float) -> bool:
        """If task `name` is due at `sim_time_s`, advance its count and return True."""
        trig = self._triggers[name]
        if trig.should_fire(sim_time_s):
            trig.mark_fired()
            return True
        return False

    def counts(self) -> dict[str, int]:
        """Return total invocation counts per registered subsystem."""
        return {name: trig.fire_count for name, trig in self._triggers.items()}

    def reset(self) -> None:
        """Reset all periodic triggers to t = 0."""
        for trig in self._triggers.values():
            trig.reset(start_at_zero=True)
