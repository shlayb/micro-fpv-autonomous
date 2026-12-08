"""Simulation lifecycle and physics boundary events (Phase 4)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class SimEventType(StrEnum):
    """Structured event categories emitted during closed-loop simulation."""

    GROUND_CONTACT = "ground_contact"
    LOW_BATTERY_WARNING = "low_battery_warning"
    BATTERY_DEPLETED = "battery_depleted"
    MIXER_SATURATED = "mixer_saturated"
    RC_FAILSAFE_ENTERED = "rc_failsafe_entered"
    RC_FAILSAFE_CLEARED = "rc_failsafe_cleared"


@dataclass(frozen=True)
class SimEvent:
    """Immutable timestamped simulation event."""

    time_s: float
    event_type: SimEventType
    message: str
