"""Vehicle-side Virtual RC Receiver feeding the Python FC RC input boundary (Addendum V5, §9)."""

from __future__ import annotations

from dataclasses import dataclass, field

from air65sim.communication.rc.channel_mapping import (
    RCChannelMappingConfig,
    rc_pulses_to_fc_command,
)
from air65sim.communication.rc.failsafe import FailsafeStatus, RCFailsafeConfig, RCFailsafeMonitor
from air65sim.communication.rc.virtual_link import VirtualRCLink
from air65sim.controller.rc_input import NormalizedRCCommand, RCPulseWidths


@dataclass(frozen=True)
class VirtualRCReceiverConfig:
    """Configuration for the vehicle-side virtual RC/ELRS receiver."""

    channel_mapping: RCChannelMappingConfig = field(default_factory=RCChannelMappingConfig)
    failsafe: RCFailsafeConfig = field(default_factory=RCFailsafeConfig)


@dataclass(frozen=True)
class RCReceiverOutput:
    """Immutable RC command boundary delivered from Virtual RC Receiver to Python FC."""

    rc_command: NormalizedRCCommand
    armed: bool
    failsafe_active: bool
    failsafe_status: FailsafeStatus
    last_packet_age_ms: float
    rssi_u8: int
    packets_received: int


class VirtualRCReceiver:
    """Receives `VirtualRCFrame` packets from `VirtualRCLink` and enforces timeout failsafe."""

    def __init__(
        self,
        link: VirtualRCLink,
        config: VirtualRCReceiverConfig | None = None,
    ) -> None:
        self.link = link
        self.config = config or VirtualRCReceiverConfig()
        self._failsafe = RCFailsafeMonitor(self.config.failsafe)
        self._last_pulses = RCPulseWidths(
            roll_us=self.config.channel_mapping.center_us,
            pitch_us=self.config.channel_mapping.center_us,
            yaw_us=self.config.channel_mapping.center_us,
            throttle_us=self.config.channel_mapping.min_us,
        )
        self._last_armed: bool = False
        self._packets_received: int = 0

    def reset(self) -> None:
        self._failsafe.reset()
        self._last_pulses = RCPulseWidths(
            roll_us=self.config.channel_mapping.center_us,
            pitch_us=self.config.channel_mapping.center_us,
            yaw_us=self.config.channel_mapping.center_us,
            throttle_us=self.config.channel_mapping.min_us,
        )
        self._last_armed = False
        self._packets_received = 0

    def poll(self, sim_time_s: float) -> RCReceiverOutput:
        """Process all due RC packets up to `sim_time_s` and return FC-ready RC state."""
        ready = self.link.receive_due(sim_time_s)
        for pkt in ready:
            frame = pkt.payload
            self._last_pulses = frame.pulses_us
            self._last_armed = frame.armed_switch
            self._packets_received += 1
            self._failsafe.notify_packet_received(
                sim_time_s if pkt.receive_time_s is None else pkt.receive_time_s
            )

        fs_status = self._failsafe.evaluate(sim_time_s)
        if fs_status.active:
            return RCReceiverOutput(
                rc_command=RCFailsafeMonitor.safe_drop_command(),
                armed=False,
                failsafe_active=True,
                failsafe_status=fs_status,
                last_packet_age_ms=fs_status.time_since_last_packet_ms,
                rssi_u8=0,
                packets_received=self._packets_received,
            )

        rc_cmd = rc_pulses_to_fc_command(self._last_pulses, self.config.channel_mapping)
        link_stats = self.link.statistics()
        # Synthetic RSSI indicator 0..254 derived from packet delivery ratio
        rssi = max(0, min(254, int(round((1.0 - link_stats.packet_loss_ratio) * 254.0))))
        return RCReceiverOutput(
            rc_command=rc_cmd,
            armed=self._last_armed and (self._packets_received > 0),
            failsafe_active=False,
            failsafe_status=fs_status,
            last_packet_age_ms=fs_status.time_since_last_packet_ms,
            rssi_u8=rssi,
            packets_received=self._packets_received,
        )
