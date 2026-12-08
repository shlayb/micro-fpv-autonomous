"""FC-side MAVLink telemetry publisher (Addendum V1-V2).

Consumes ONLY `FCTelemetrySnapshot` (estimated FC attitude/rates, arming state,
battery monitor, RC input channels), encodes scheduled messages to MAVLink 2 wire
bytes via `MAVLinkCodec`, and transmits them over `VirtualMAVLinkLink`.
"""

from __future__ import annotations

from dataclasses import dataclass

from air65sim.communication.mavlink.codec import MAVLinkCodec
from air65sim.communication.mavlink.message_mapping import (
    FCTelemetrySnapshot,
    build_attitude_message,
    build_battery_status_message,
    build_heartbeat_message,
    build_rc_channels_raw_message,
    build_sys_status_message,
    build_vfr_hud_message,
)
from air65sim.communication.mavlink.scheduler import MAVLinkScheduleConfig, MAVLinkScheduler
from air65sim.communication.mavlink.virtual_link import VirtualMAVLinkLink


@dataclass(frozen=True)
class PublishedFrameRecord:
    """Diagnostic record of a single MAVLink frame published at simulation time."""

    msg_type: str
    sim_time_s: float
    size_bytes: int
    accepted_by_link: bool


class MAVLinkPublisher:
    """Vehicle-side read-only telemetry publisher feeding `VirtualMAVLinkLink`."""

    def __init__(
        self,
        link: VirtualMAVLinkLink,
        *,
        codec: MAVLinkCodec | None = None,
        schedule_config: MAVLinkScheduleConfig | None = None,
    ) -> None:
        self.link = link
        self.codec = codec or MAVLinkCodec()
        self.scheduler = MAVLinkScheduler(schedule_config)
        self._published_counts: dict[str, int] = {}

    def reset(self) -> None:
        self.codec.reset()
        self.scheduler.reset()
        self._published_counts.clear()

    @property
    def published_counts(self) -> dict[str, int]:
        return dict(self._published_counts)

    def publish_due(self, fc_snapshot: FCTelemetrySnapshot) -> list[PublishedFrameRecord]:
        """Encode and transmit all MAVLink messages scheduled at `fc_snapshot.sim_time_s`."""
        due_types = self.scheduler.due_messages(fc_snapshot.sim_time_s)
        if not due_types:
            return []

        records: list[PublishedFrameRecord] = []
        enc = self.codec.encoder
        for msg_type in due_types:
            msg = self._build_message(enc, msg_type, fc_snapshot)
            if msg is None:
                continue
            raw_bytes = self.codec.pack_message(msg)
            accepted = self.link.transmit(raw_bytes, sim_time_s=fc_snapshot.sim_time_s)
            self._published_counts[msg_type] = self._published_counts.get(msg_type, 0) + 1
            records.append(
                PublishedFrameRecord(
                    msg_type=msg_type,
                    sim_time_s=fc_snapshot.sim_time_s,
                    size_bytes=len(raw_bytes),
                    accepted_by_link=accepted,
                )
            )
        return records

    @staticmethod
    def _build_message(enc: object, msg_type: str, fc: FCTelemetrySnapshot) -> object | None:
        if msg_type == "HEARTBEAT":
            return build_heartbeat_message(enc, fc)  # type: ignore[arg-type]
        if msg_type == "ATTITUDE":
            return build_attitude_message(enc, fc)  # type: ignore[arg-type]
        if msg_type == "SYS_STATUS":
            return build_sys_status_message(enc, fc)  # type: ignore[arg-type]
        if msg_type == "BATTERY_STATUS":
            if fc.battery_voltage_v is None and fc.battery_current_a is None and fc.battery_soc is None:
                return None
            return build_battery_status_message(enc, fc)  # type: ignore[arg-type]
        if msg_type == "RC_CHANNELS_RAW":
            return build_rc_channels_raw_message(enc, fc)  # type: ignore[arg-type]
        if msg_type == "VFR_HUD":
            return build_vfr_hud_message(enc, fc)  # type: ignore[arg-type]
        return None
