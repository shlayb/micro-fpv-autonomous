"""Read-only telemetry & communication link event recorder (Addendum §9.2, §15)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from air65sim.communication.mavlink.receiver import ParsedAttitudeTelemetry
from air65sim.communication.rc.receiver import RCReceiverOutput


@dataclass(frozen=True)
class TelemetryLogEntry:
    """Single timestamped laptop-side telemetry & link health log row."""

    sim_time_s: float
    att_valid: bool
    att_age_ms: float
    att_roll_rad: float
    att_pitch_rad: float
    att_yaw_rad: float
    att_rollspeed_rad_s: float
    att_pitchspeed_rad_s: float
    att_yawspeed_rad_s: float
    rc_armed: bool
    rc_failsafe: bool
    rc_age_ms: float
    rc_rssi_u8: int


class TelemetryLogRecorder:
    """In-memory bounded-friendly CSV logger for parsed MAVLink & RC link events."""

    def __init__(self) -> None:
        self._entries: list[TelemetryLogEntry] = []

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> tuple[TelemetryLogEntry, ...]:
        return tuple(self._entries)

    def record(
        self,
        *,
        sim_time_s: float,
        attitude: ParsedAttitudeTelemetry,
        rc_output: RCReceiverOutput,
    ) -> None:
        self._entries.append(
            TelemetryLogEntry(
                sim_time_s=float(sim_time_s),
                att_valid=attitude.valid,
                att_age_ms=attitude.age_ms if attitude.valid else -1.0,
                att_roll_rad=attitude.roll_rad,
                att_pitch_rad=attitude.pitch_rad,
                att_yaw_rad=attitude.yaw_rad,
                att_rollspeed_rad_s=attitude.rollspeed_rad_s,
                att_pitchspeed_rad_s=attitude.pitchspeed_rad_s,
                att_yawspeed_rad_s=attitude.yawspeed_rad_s,
                rc_armed=rc_output.armed,
                rc_failsafe=rc_output.failsafe_active,
                rc_age_ms=rc_output.last_packet_age_ms,
                rc_rssi_u8=rc_output.rssi_u8,
            )
        )

    def save_csv(self, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "sim_time_s",
            "att_valid",
            "att_age_ms",
            "att_roll_rad",
            "att_pitch_rad",
            "att_yaw_rad",
            "att_rollspeed_rad_s",
            "att_pitchspeed_rad_s",
            "att_yawspeed_rad_s",
            "rc_armed",
            "rc_failsafe",
            "rc_age_ms",
            "rc_rssi_u8",
        ]
        with out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for e in self._entries:
                writer.writerow(e.__dict__)
        return out
