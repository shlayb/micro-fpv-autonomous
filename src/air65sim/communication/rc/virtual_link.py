"""Virtual RC / ELRS-like control transport link (Addendum V5, §9).

Models link behavior (rate, latency, jitter, packet loss, bounded queue) at the
channel/control level — explicitly NOT a bit-exact ExpressLRS RF protocol emulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from air65sim.communication.common import (
    LinkImpairmentConfig,
    LinkStatistics,
    TimestampedPacket,
    VirtualTransportChannel,
)
from air65sim.controller.rc_input import RCPulseWidths
from air65sim.data.provenance import ProvenanceStatus


@dataclass(frozen=True)
class VirtualRCFrame:
    """Immutable RC channel packet transmitted from laptop Virtual RC TX to FC Virtual RC RX."""

    pulses_us: RCPulseWidths
    armed_switch: bool
    tx_seq: int
    sim_time_s: float
    resolution_bits: int = 11


@dataclass(frozen=True)
class VirtualRCLinkConfig:
    """Configuration for the in-process Virtual RC/ELRS-like control link."""

    protocol_model: str = "elrs_like_channel_link"
    is_bit_exact_elrs: bool = False
    impairment: LinkImpairmentConfig = field(
        default_factory=lambda: LinkImpairmentConfig(max_queue_size=64, seed=303)
    )
    status: ProvenanceStatus = ProvenanceStatus.DESIGN_CHOICE
    notes: str = (
        "Channel-level Virtual RC/ELRS-like link model (latency, jitter, loss, quantization, "
        "failsafe). Explicitly NOT a bit-exact ExpressLRS/CRSF RF protocol implementation."
    )


class VirtualRCLink:
    """Deterministic in-process transport carrying `VirtualRCFrame` packets laptop -> drone."""

    def __init__(self, config: VirtualRCLinkConfig | None = None) -> None:
        self.config = config or VirtualRCLinkConfig()
        self._channel: VirtualTransportChannel[VirtualRCFrame] = VirtualTransportChannel(
            self.config.impairment
        )

    @property
    def connected(self) -> bool:
        return self._channel.connected

    def disconnect(self) -> None:
        self._channel.disconnect()

    def reconnect(self) -> None:
        self._channel.reconnect()

    def apply_impairment(self, impairment: LinkImpairmentConfig) -> None:
        """Switch the live channel to `impairment` (assigning `config` alone does not reach it).

        Packets already in flight keep their delivery time; a new seed applies from `reset()`.
        """
        self.config = replace(self.config, impairment=impairment)
        self._channel.config = impairment

    def reset(self, *, seed: int | None = None) -> None:
        self._channel.reset(seed=seed)

    def transmit(self, frame: VirtualRCFrame, *, sim_time_s: float) -> bool:
        # Approximate CRSF RC_CHANNELS_PACKED frame payload size (~26 bytes)
        return self._channel.send(frame, sim_time_s=sim_time_s, size_bytes=26)

    def receive_due(self, sim_time_s: float) -> list[TimestampedPacket[VirtualRCFrame]]:
        return self._channel.receive_due(sim_time_s)

    def statistics(self) -> LinkStatistics:
        return self._channel.statistics()
