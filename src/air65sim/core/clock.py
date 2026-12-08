"""Authoritative integer-tick simulation clock (Phase 2).

Uses exact integer step counts (`time_s = step_count * dt_s`) to avoid cumulative
floating-point drift at 10,000 Hz physics integration (dt = 0.0001 s) and cleanly
decouple physics stepping from controller, sensor, RL, and render frequencies.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SimulationClock:
    """Fixed-step simulation clock anchored on physics integration rate."""

    physics_hz: float = 10_000.0
    step_count: int = 0

    def __post_init__(self) -> None:
        if self.physics_hz <= 0.0:
            raise ValueError(f"physics_hz must be positive, got {self.physics_hz!r}.")
        if self.step_count < 0:
            raise ValueError(f"step_count must be non-negative, got {self.step_count!r}.")

    @property
    def dt_s(self) -> float:
        """Fixed physics integration timestep in seconds."""
        return 1.0 / self.physics_hz

    @property
    def time_s(self) -> float:
        """Exact elapsed simulation time in seconds (`step_count / physics_hz`)."""
        return self.step_count / self.physics_hz

    def advance(self, steps: int = 1) -> float:
        """Advance clock by `steps` physics ticks and return the new time [s]."""
        if steps < 0:
            raise ValueError(f"steps must be non-negative, got {steps!r}.")
        self.step_count += steps
        return self.time_s

    def reset(self) -> None:
        """Reset simulation clock to t = 0."""
        self.step_count = 0
