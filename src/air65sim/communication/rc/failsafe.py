"""RC link failsafe monitor and safe drop-motors policy (Addendum V5, §9.2 & §23).

Never assumes position-hold on RC timeout — Air65 II has no positioning aid.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from air65sim.controller.rc_input import NormalizedRCCommand, RCPulseWidths, rc_us_to_command
from air65sim.data.provenance import ProvenanceStatus


class RCFailsafeAction(StrEnum):
    """Supported FC failsafe actions when RC packets time out."""

    DROP_MOTORS = "drop_motors"


@dataclass(frozen=True)
class RCFailsafeConfig:
    """Configurable RC timeout and reconnect debounce policy."""

    timeout_ms: float = 100.0
    action: RCFailsafeAction = RCFailsafeAction.DROP_MOTORS
    require_valid_packets_to_clear: int = 2
    status: ProvenanceStatus = ProvenanceStatus.DESIGN_CHOICE

    def __post_init__(self) -> None:
        if self.timeout_ms <= 0.0:
            raise ValueError(f"timeout_ms must be positive, got {self.timeout_ms!r}.")
        if self.require_valid_packets_to_clear < 1:
            raise ValueError("require_valid_packets_to_clear must be >= 1.")


@dataclass(frozen=True)
class FailsafeStatus:
    """Read-only snapshot of RC failsafe state."""

    active: bool
    time_since_last_packet_ms: float
    entered_count: int
    cleared_count: int
    last_transition_time_s: float | None


class RCFailsafeMonitor:
    """Tracks packet freshness and enforces safe drop-motors failsafe on RC link timeout."""

    def __init__(self, config: RCFailsafeConfig | None = None) -> None:
        self.config = config or RCFailsafeConfig()
        self._last_rx_time_s: float | None = None
        self._active: bool = False
        self._consecutive_valid: int = 0
        self._entered_count: int = 0
        self._cleared_count: int = 0
        self._last_transition_time_s: float | None = None

    def reset(self) -> None:
        self._last_rx_time_s = None
        self._active = False
        self._consecutive_valid = 0
        self._entered_count = 0
        self._cleared_count = 0
        self._last_transition_time_s = None

    def notify_packet_received(self, sim_time_s: float) -> None:
        self._last_rx_time_s = float(sim_time_s)
        if self._active:
            self._consecutive_valid += 1
            if self._consecutive_valid >= self.config.require_valid_packets_to_clear:
                self._active = False
                self._cleared_count += 1
                self._last_transition_time_s = float(sim_time_s)
                self._consecutive_valid = 0
        else:
            self._consecutive_valid = 0

    def evaluate(self, current_sim_time_s: float) -> FailsafeStatus:
        t_now = float(current_sim_time_s)
        if self._last_rx_time_s is None:
            age_ms = t_now * 1000.0
        else:
            age_ms = max(0.0, (t_now - self._last_rx_time_s) * 1000.0)

        if age_ms > self.config.timeout_ms and not self._active:
            self._active = True
            self._consecutive_valid = 0
            self._entered_count += 1
            self._last_transition_time_s = t_now

        return FailsafeStatus(
            active=self._active,
            time_since_last_packet_ms=age_ms,
            entered_count=self._entered_count,
            cleared_count=self._cleared_count,
            last_transition_time_s=self._last_transition_time_s,
        )

    @staticmethod
    def safe_drop_command() -> NormalizedRCCommand:
        """Neutral sticks + zero throttle (1000 us) safe failsafe command."""
        return rc_us_to_command(
            RCPulseWidths(roll_us=1500.0, pitch_us=1500.0, yaw_us=1500.0, throttle_us=1000.0)
        )
