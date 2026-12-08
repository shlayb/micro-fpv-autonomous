"""GCS Telemetry Panel reading strictly parsed MAVLink messages (Addendum V7, §14)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from air65sim.communication.mavlink.receiver import MAVLinkReceiver


@dataclass(frozen=True)
class TelemetryPanelSnapshot:
    """Read-only FC telemetry snapshot derived strictly from parsed MAVLink bytes."""

    source_label: str  # Always "FC MAVLINK TELEMETRY (ESTIMATED)"
    roll_deg: float
    pitch_deg: float
    yaw_deg: float
    rollspeed_deg_s: float
    pitchspeed_deg_s: float
    yawspeed_deg_s: float
    attitude_age_ms: float
    attitude_valid: bool
    armed: bool
    heartbeat_valid: bool
    battery_voltage_v: float
    battery_current_a: float
    battery_remaining_pct: float
    battery_valid: bool
    rc_channels_us: tuple[int, int, int, int]
    rc_valid: bool


class TelemetryPanel:
    """Read-only MAVLink telemetry view (never accesses physics ground truth)."""

    SOURCE_LABEL = "FC MAVLINK TELEMETRY (ESTIMATED)"

    def __init__(self) -> None:
        self._latest = TelemetryPanelSnapshot(
            source_label=self.SOURCE_LABEL,
            roll_deg=0.0,
            pitch_deg=0.0,
            yaw_deg=0.0,
            rollspeed_deg_s=0.0,
            pitchspeed_deg_s=0.0,
            yawspeed_deg_s=0.0,
            attitude_age_ms=float("inf"),
            attitude_valid=False,
            armed=False,
            heartbeat_valid=False,
            battery_voltage_v=0.0,
            battery_current_a=0.0,
            battery_remaining_pct=-1.0,
            battery_valid=False,
            rc_channels_us=(1500, 1500, 1000, 1500),
            rc_valid=False,
        )

    @property
    def latest(self) -> TelemetryPanelSnapshot:
        return self._latest

    def update(self, mavlink_rx: MAVLinkReceiver, sim_time_s: float) -> TelemetryPanelSnapshot:
        att = mavlink_rx.get_attitude(sim_time_s)
        hb = mavlink_rx.get_heartbeat_fields(sim_time_s)
        batt = mavlink_rx.get_battery_fields(sim_time_s)
        rc = mavlink_rx.get_rc_channels_fields(sim_time_s)
        self._latest = TelemetryPanelSnapshot(
            source_label=self.SOURCE_LABEL,
            roll_deg=math.degrees(att.roll_rad),
            pitch_deg=math.degrees(att.pitch_rad),
            yaw_deg=math.degrees(att.yaw_rad),
            rollspeed_deg_s=math.degrees(att.rollspeed_rad_s),
            pitchspeed_deg_s=math.degrees(att.pitchspeed_rad_s),
            yawspeed_deg_s=math.degrees(att.yawspeed_rad_s),
            attitude_age_ms=att.age_ms,
            attitude_valid=att.valid,
            armed=bool(hb["armed"]),
            heartbeat_valid=bool(hb["valid"]),
            battery_voltage_v=float(batt["voltage_v"]),
            battery_current_a=float(batt["current_a"]),
            battery_remaining_pct=float(batt["remaining_pct"]),
            battery_valid=bool(batt["valid"]),
            rc_channels_us=tuple(int(x) for x in rc["channels_us"]),  # type: ignore[arg-type]
            rc_valid=bool(rc["valid"]),
        )
        return self._latest
