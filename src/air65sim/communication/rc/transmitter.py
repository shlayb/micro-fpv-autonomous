"""Laptop-side Virtual RC Transmitter with independent ZOH packet rate (Addendum V5, §8 & §9.1)."""

from __future__ import annotations

from dataclasses import dataclass, field

from numpy.typing import ArrayLike

from air65sim.communication.rc.channel_mapping import (
    RCChannelMappingConfig,
    action_box_to_quantized_rc_us,
    quantize_rc_pulses,
)
from air65sim.communication.rc.virtual_link import VirtualRCFrame, VirtualRCLink
from air65sim.controller.rc_input import RCPulseWidths
from air65sim.data.provenance import ProvenanceStatus


@dataclass(frozen=True)
class VirtualRCTransmitterConfig:
    """Transmitter packet rate and channel quantization config (independent from RL action rate)."""

    update_rate_hz: float = 100.0
    channel_mapping: RCChannelMappingConfig = field(default_factory=RCChannelMappingConfig)
    status: ProvenanceStatus = ProvenanceStatus.DESIGN_CHOICE

    def __post_init__(self) -> None:
        if self.update_rate_hz <= 0.0:
            raise ValueError(f"update_rate_hz must be positive, got {self.update_rate_hz!r}.")


class VirtualRCTransmitter:
    """Zero-order-hold RC transmitter emitting quantized packets at `update_rate_hz` onto `VirtualRCLink`."""

    def __init__(
        self,
        link: VirtualRCLink,
        config: VirtualRCTransmitterConfig | None = None,
    ) -> None:
        self.link = link
        self.config = config or VirtualRCTransmitterConfig()
        self._held_pulses = RCPulseWidths(
            roll_us=self.config.channel_mapping.center_us,
            pitch_us=self.config.channel_mapping.center_us,
            yaw_us=self.config.channel_mapping.center_us,
            throttle_us=self.config.channel_mapping.min_us,
        )
        self._held_armed: bool = False
        self._tick_count: int = 0
        self._tx_seq: int = 0

    @property
    def held_pulses_us(self) -> RCPulseWidths:
        return self._held_pulses

    @property
    def held_armed(self) -> bool:
        return self._held_armed

    @property
    def packets_transmitted(self) -> int:
        return self._tx_seq

    def reset(self) -> None:
        self._held_pulses = RCPulseWidths(
            roll_us=self.config.channel_mapping.center_us,
            pitch_us=self.config.channel_mapping.center_us,
            yaw_us=self.config.channel_mapping.center_us,
            throttle_us=self.config.channel_mapping.min_us,
        )
        self._held_armed = False
        self._tick_count = 0
        self._tx_seq = 0

    def set_action_box(self, action: ArrayLike, *, armed: bool = True) -> RCPulseWidths:
        """Update held RC channels from a uniform `Box[-1, 1]` action (zero-order hold)."""
        self._held_pulses = action_box_to_quantized_rc_us(action, self.config.channel_mapping)
        self._held_armed = bool(armed)
        return self._held_pulses

    def set_pulse_widths(self, pulses: RCPulseWidths, *, armed: bool = True) -> RCPulseWidths:
        """Update held RC channels directly from raw `[1000, 2000]` us pulse widths."""
        self._held_pulses = quantize_rc_pulses(pulses, self.config.channel_mapping)
        self._held_armed = bool(armed)
        return self._held_pulses

    def step(self, sim_time_s: float, *, eps_s: float = 1e-9) -> list[VirtualRCFrame]:
        """Transmit any scheduled RC link packets due up to `sim_time_s` (simulation clock)."""
        t = float(sim_time_s)
        rate = self.config.update_rate_hz
        sent: list[VirtualRCFrame] = []
        while self._tick_count / rate <= t + eps_s:
            t_pkt = self._tick_count / rate
            frame = VirtualRCFrame(
                pulses_us=self._held_pulses,
                armed_switch=self._held_armed,
                tx_seq=self._tx_seq,
                sim_time_s=t_pkt,
                resolution_bits=self.config.channel_mapping.channel_resolution_bits,
            )
            self.link.transmit(frame, sim_time_s=t_pkt)
            sent.append(frame)
            self._tx_seq += 1
            self._tick_count += 1
        return sent
