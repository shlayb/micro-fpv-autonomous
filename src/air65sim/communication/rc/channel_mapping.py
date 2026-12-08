"""RC channel mapping and N-bit quantization for Virtual RC/ELRS Link (Addendum V5, §8 & §23)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from air65sim.controller.rc_input import (
    NormalizedRCCommand,
    RCInputConfig,
    RCPulseWidths,
    action_box_to_rc_us,
    rc_us_to_command,
)
from air65sim.data.provenance import ProvenanceStatus


@dataclass(frozen=True)
class RCChannelMappingConfig:
    """Explicit RC pulse-width bounds and quantization resolution (default 11-bit CRSF/ELRS-like)."""

    min_us: float = 1000.0
    center_us: float = 1500.0
    max_us: float = 2000.0
    channel_resolution_bits: int = 11  # 0 disables quantization; 11 -> 2048 steps (~0.488 us)
    deadband_us: float = 0.0
    invert_pitch: bool = False
    status: ProvenanceStatus = ProvenanceStatus.DESIGN_CHOICE

    def __post_init__(self) -> None:
        if not (self.min_us < self.center_us < self.max_us):
            raise ValueError("Expected min_us < center_us < max_us.")
        if self.channel_resolution_bits < 0 or self.channel_resolution_bits > 16:
            raise ValueError(
                f"channel_resolution_bits must be in [0, 16], got {self.channel_resolution_bits!r}."
            )

    def to_rc_input_config(self) -> RCInputConfig:
        return RCInputConfig(
            min_us=self.min_us,
            center_us=self.center_us,
            max_us=self.max_us,
            deadband_us=self.deadband_us,
            invert_pitch=self.invert_pitch,
        )


def quantize_pulse_us(us: float, cfg: RCChannelMappingConfig) -> float:
    """Quantize a single RC pulse width onto `[min_us, max_us]` with N-bit resolution."""
    clamped = max(cfg.min_us, min(cfg.max_us, float(us)))
    if cfg.channel_resolution_bits <= 0:
        return clamped
    levels = (1 << cfg.channel_resolution_bits) - 1
    frac = (clamped - cfg.min_us) / (cfg.max_us - cfg.min_us)
    q_idx = int(round(frac * levels))
    return cfg.min_us + (q_idx / levels) * (cfg.max_us - cfg.min_us)


def quantize_rc_pulses(pulses: RCPulseWidths, cfg: RCChannelMappingConfig) -> RCPulseWidths:
    """Apply uniform N-bit quantization across all 4 RC channels."""
    return RCPulseWidths(
        roll_us=quantize_pulse_us(pulses.roll_us, cfg),
        pitch_us=quantize_pulse_us(pulses.pitch_us, cfg),
        yaw_us=quantize_pulse_us(pulses.yaw_us, cfg),
        throttle_us=quantize_pulse_us(pulses.throttle_us, cfg),
    )


def action_box_to_quantized_rc_us(
    action: ArrayLike,
    cfg: RCChannelMappingConfig | None = None,
) -> RCPulseWidths:
    """Map uniform `Box[-1, 1]` action -> `[1000, 2000] us` -> N-bit quantized RC channels."""
    active_cfg = cfg or RCChannelMappingConfig()
    arr = np.asarray(action, dtype=np.float64)
    raw = action_box_to_rc_us(arr, config=active_cfg.to_rc_input_config())
    return quantize_rc_pulses(raw, active_cfg)


def rc_pulses_to_fc_command(
    pulses: RCPulseWidths,
    cfg: RCChannelMappingConfig | None = None,
) -> NormalizedRCCommand:
    """Convert received RC pulse widths into FC-boundary `NormalizedRCCommand` (throttle in [0, 1])."""
    active_cfg = cfg or RCChannelMappingConfig()
    return rc_us_to_command(pulses, config=active_cfg.to_rc_input_config())
