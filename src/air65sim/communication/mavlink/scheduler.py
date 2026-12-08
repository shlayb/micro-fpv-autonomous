"""Deterministic simulation-time MAVLink publication scheduler (Addendum V2, Section 5 & 19).

Uses exact integer-multiple simulation timestamps (`count / rate_hz`) — NEVER wall-clock time.
Default baseline: `ATTITUDE` at 20 Hz (exact 50.0 ms interval) as a simulator design choice.
"""

from __future__ import annotations

from dataclasses import dataclass

from air65sim.data.provenance import ProvenanceStatus


@dataclass(frozen=True)
class MAVLinkScheduleConfig:
    """Configurable per-message MAVLink publication rates [Hz] (`<= 0` disables a message)."""

    heartbeat_hz: float = 1.0
    attitude_hz: float = 20.0
    sys_status_hz: float = 2.0
    battery_status_hz: float = 1.0
    rc_channels_raw_hz: float = 20.0
    vfr_hud_hz: float = 0.0  # optional; disabled by default so altitude/airspeed aren't misinterpreted
    status: ProvenanceStatus = ProvenanceStatus.DESIGN_CHOICE
    notes: str = (
        "ATTITUDE 20 Hz is a simulator design choice (Addendum v0.3 Section 5.2), "
        "not a claim that default Betaflight firmware outputs ATTITUDE at 20 Hz."
    )

    def rate_map(self) -> dict[str, float]:
        return {
            "HEARTBEAT": float(self.heartbeat_hz),
            "ATTITUDE": float(self.attitude_hz),
            "SYS_STATUS": float(self.sys_status_hz),
            "BATTERY_STATUS": float(self.battery_status_hz),
            "RC_CHANNELS_RAW": float(self.rc_channels_raw_hz),
            "VFR_HUD": float(self.vfr_hud_hz),
        }


class MAVLinkScheduler:
    """Exact drift-free simulation-clock scheduler for outbound MAVLink message types."""

    def __init__(self, config: MAVLinkScheduleConfig | None = None) -> None:
        self.config = config or MAVLinkScheduleConfig()
        self._rates: dict[str, float] = {
            k: v for k, v in self.config.rate_map().items() if v > 0.0
        }
        self._counts: dict[str, int] = {k: 0 for k in self._rates}

    def reset(self) -> None:
        for k in self._counts:
            self._counts[k] = 0

    def next_due_s(self, msg_type: str) -> float:
        rate = self._rates.get(msg_type, 0.0)
        if rate <= 0.0:
            return float("inf")
        return self._counts[msg_type] / rate

    def due_messages(self, sim_time_s: float, *, eps_s: float = 1e-9) -> list[str]:
        """Return all MAVLink message types due at `sim_time_s` and advance their counters.

        Emits at most one instance per message type per call (advancing counter past
        `sim_time_s` if caller jumped multiple periods so queues never burst-flood).
        """
        t = float(sim_time_s)
        due: list[str] = []
        for msg_type, rate in self._rates.items():
            c = self._counts[msg_type]
            if c / rate <= t + eps_s:
                due.append(msg_type)
                # Advance past t cleanly (exact integer step)
                next_c = int((t + eps_s) * rate) + 1
                self._counts[msg_type] = max(c + 1, next_c)
        return due
