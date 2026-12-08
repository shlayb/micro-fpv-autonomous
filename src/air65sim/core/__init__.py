"""Simulation core orchestration, state, clock, events, and multi-rate scheduler (Phases 2 & 4)."""

from __future__ import annotations

from typing import Any

from air65sim.core.clock import SimulationClock
from air65sim.core.events import SimEvent, SimEventType
from air65sim.core.scheduler import MultiRateScheduler, PeriodicTrigger
from air65sim.core.state import BatteryState, RigidBodyState

__all__ = [
    "BatteryState",
    "ClosedLoopStepResult",
    "MultiRateScheduler",
    "PeriodicTrigger",
    "RigidBodyState",
    "SimEvent",
    "SimEventType",
    "SimulationClock",
    "SimulationCore",
    "SimulationCoreConfig",
]


def __getattr__(name: str) -> Any:
    """Lazy-export SimulationCore symbols to keep core.state import-acyclic below physics."""
    if name in {"ClosedLoopStepResult", "SimulationCore", "SimulationCoreConfig"}:
        from air65sim.core import simulator

        return getattr(simulator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
