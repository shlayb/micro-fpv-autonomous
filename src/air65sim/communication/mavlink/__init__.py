"""MAVLink 2 telemetry subsystem (Addendum v0.3, Milestones V1-V3)."""

from air65sim.communication.mavlink.codec import DecodedMAVLinkMessage, MAVLinkCodec
from air65sim.communication.mavlink.message_mapping import (
    FCTelemetrySnapshot,
    build_attitude_message,
    build_battery_status_message,
    build_heartbeat_message,
    build_rc_channels_raw_message,
    build_sys_status_message,
    build_vfr_hud_message,
)
from air65sim.communication.mavlink.publisher import MAVLinkPublisher, PublishedFrameRecord
from air65sim.communication.mavlink.receiver import (
    MAVLinkReceiver,
    MAVLinkReceiverStats,
    ParsedAttitudeTelemetry,
    ReceivedTelemetryEntry,
)
from air65sim.communication.mavlink.scheduler import MAVLinkScheduleConfig, MAVLinkScheduler
from air65sim.communication.mavlink.virtual_link import (
    UDPMirrorConfig,
    VirtualMAVLinkLink,
    VirtualMAVLinkLinkConfig,
)

__all__ = [
    "DecodedMAVLinkMessage",
    "FCTelemetrySnapshot",
    "MAVLinkCodec",
    "MAVLinkPublisher",
    "MAVLinkReceiver",
    "MAVLinkReceiverStats",
    "MAVLinkScheduleConfig",
    "MAVLinkScheduler",
    "ParsedAttitudeTelemetry",
    "PublishedFrameRecord",
    "ReceivedTelemetryEntry",
    "UDPMirrorConfig",
    "VirtualMAVLinkLink",
    "VirtualMAVLinkLinkConfig",
    "build_attitude_message",
    "build_battery_status_message",
    "build_heartbeat_message",
    "build_rc_channels_raw_message",
    "build_sys_status_message",
    "build_vfr_hud_message",
]
