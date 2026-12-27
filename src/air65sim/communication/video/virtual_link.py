"""Virtual FPV Video Link modeling latency, jitter, frame drops, and visual degradation (Addendum V6)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from air65sim.communication.common import (
    LinkImpairmentConfig,
    LinkStatistics,
    TimestampedPacket,
    VirtualTransportChannel,
)
from air65sim.communication.video.image_effects import (
    AnalogFPVEffectProcessor,
    AnalogFPVEffectsConfig,
)
from air65sim.data.provenance import ProvenanceStatus
from air65sim.sensors.camera import ColorOrder


@dataclass(frozen=True)
class VirtualVideoPacket:
    """Immutable FPV frame payload transiting `VirtualVideoLink`."""

    image: NDArray[np.uint8]
    capture_time_s: float
    frame_index: int
    width: int
    height: int
    color_order: ColorOrder


@dataclass(frozen=True)
class VirtualVideoLinkConfig:
    """Configuration for the in-process Virtual FPV Video transport link."""

    impairment: LinkImpairmentConfig = field(
        default_factory=lambda: LinkImpairmentConfig(
            max_queue_size=4, drop_old_on_full=True, seed=202
        )
    )
    analog_effects: AnalogFPVEffectsConfig = field(default_factory=AnalogFPVEffectsConfig)
    status: ProvenanceStatus = ProvenanceStatus.DESIGN_CHOICE


class VirtualVideoLink:
    """Deterministic simulation-time FPV video transport between VTX and laptop VRX."""

    def __init__(self, config: VirtualVideoLinkConfig | None = None) -> None:
        self.config = config or VirtualVideoLinkConfig()
        self._channel: VirtualTransportChannel[VirtualVideoPacket] = VirtualTransportChannel(
            self.config.impairment
        )
        self._effects = AnalogFPVEffectProcessor(self.config.analog_effects)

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

    def apply_analog_effects(self, analog_effects: AnalogFPVEffectsConfig) -> None:
        """Switch the live effect processor to `analog_effects`; a new seed applies from `reset()`."""
        self.config = replace(self.config, analog_effects=analog_effects)
        self._effects.config = analog_effects

    def reset(self, *, seed: int | None = None) -> None:
        self._channel.reset(seed=seed)
        self._effects.reset(seed=None if seed is None else seed + 1)

    def transmit(self, packet: VirtualVideoPacket, *, sim_time_s: float) -> bool:
        degraded = self._effects.apply(packet.image)
        degraded.setflags(write=False)
        out_pkt = VirtualVideoPacket(
            image=degraded,
            capture_time_s=packet.capture_time_s,
            frame_index=packet.frame_index,
            width=packet.width,
            height=packet.height,
            color_order=packet.color_order,
        )
        return self._channel.send(out_pkt, sim_time_s=sim_time_s, size_bytes=int(degraded.nbytes))

    def receive_due(self, sim_time_s: float) -> list[TimestampedPacket[VirtualVideoPacket]]:
        return self._channel.receive_due(sim_time_s)

    def statistics(self) -> LinkStatistics:
        return self._channel.statistics()
