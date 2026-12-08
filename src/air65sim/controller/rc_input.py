"""RC-standard 1000-2000 us input mapping and normalization (Phase 3).

Implements PROMPT_AND_PRD.md (v0.2-draft), Section 20.2 validated decision:
- Uniform RL action space `Box[-1, 1]` on all 4 channels `(roll, pitch, yaw, throttle)`
  maps to standard RC pulse widths: `us = 1500 + a * 500` in `[1000, 2000]` us.
- `rc_us_to_command(...)` converts pulse widths to controller internal commands:
  - `roll, pitch, yaw`: `1500 us` center -> signed `[-1.0, +1.0]` (optional deadband).
  - `throttle`: `1000 us` = zero throttle (`0.0`), `2000 us` = full throttle (`1.0`),
    producing a strictly non-negative `[0.0, 1.0]` throttle command.

Channel sign convention (aligned with Body FLU):
- `roll > 0`  (us > 1500): roll right (`+p`, right wing down)
- `pitch > 0` (us > 1500): pitch nose down (`+q` in FLU; configurable inversion if desired)
- `yaw > 0`   (us > 1500): yaw CCW / nose left (`+r` in FLU)
- `throttle`  (1000..2000 us): collective thrust command in `[0.0, 1.0]`
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class RCInputConfig:
    """RC pulse-width bounds and optional center deadband."""

    min_us: float = 1000.0
    center_us: float = 1500.0
    max_us: float = 2000.0
    deadband_us: float = 0.0
    invert_pitch: bool = False

    def __post_init__(self) -> None:
        if not (self.min_us < self.center_us < self.max_us):
            raise ValueError(
                f"Expected min_us < center_us < max_us, got "
                f"({self.min_us}, {self.center_us}, {self.max_us})."
            )
        if self.deadband_us < 0.0 or self.deadband_us >= (self.max_us - self.center_us):
            raise ValueError(f"Invalid deadband_us={self.deadband_us!r}.")


@dataclass(frozen=True)
class RCPulseWidths:
    """Raw 4-channel RC pulse widths in microseconds `[1000, 2000]`."""

    roll_us: float
    pitch_us: float
    yaw_us: float
    throttle_us: float


@dataclass(frozen=True)
class NormalizedRCCommand:
    """Normalized pilot/agent commands consumed by rate mapping and motor mixer."""

    roll: float  # [-1, 1]
    pitch: float  # [-1, 1]
    yaw: float  # [-1, 1]
    throttle: float  # [0, 1]
    raw_us: RCPulseWidths


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def action_box_to_rc_us(
    action: ArrayLike,
    *,
    config: RCInputConfig | None = None,
) -> RCPulseWidths:
    """Map uniform 4-channel `Box[-1, 1]` action to standard RC pulse widths `[1000, 2000]` us."""
    cfg = config or RCInputConfig()
    if len(action) != 4:  # type: ignore[arg-type]
        raise ValueError(f"Action must have length 4 [roll, pitch, yaw, throttle], got {len(action)}.")  # type: ignore[arg-type]
    a0, a1, a2, a3 = float(action[0]), float(action[1]), float(action[2]), float(action[3])
    if not (
        np.isfinite(a0) and np.isfinite(a1) and np.isfinite(a2) and np.isfinite(a3)
    ):
        raise ValueError(f"Action must be finite, got {action!r}.")

    half_span = 0.5 * (cfg.max_us - cfg.min_us)
    c = cfg.center_us
    return RCPulseWidths(
        roll_us=c + _clamp(a0, -1.0, 1.0) * half_span,
        pitch_us=c + _clamp(a1, -1.0, 1.0) * half_span,
        yaw_us=c + _clamp(a2, -1.0, 1.0) * half_span,
        throttle_us=c + _clamp(a3, -1.0, 1.0) * half_span,
    )


def _normalize_centered_axis(us: float, cfg: RCInputConfig) -> float:
    clamped = _clamp(us, cfg.min_us, cfg.max_us)
    delta = clamped - cfg.center_us
    if abs(delta) <= cfg.deadband_us:
        return 0.0
    half_span = (cfg.max_us - cfg.center_us) if delta > 0.0 else (cfg.center_us - cfg.min_us)
    effective_span = half_span - cfg.deadband_us
    signed = (abs(delta) - cfg.deadband_us) / effective_span
    val = 1.0 if signed > 1.0 else signed
    return val if delta > 0.0 else -val


def rc_us_to_command(
    pulses: RCPulseWidths,
    *,
    config: RCInputConfig | None = None,
) -> NormalizedRCCommand:
    """Convert standard 1000-2000 us RC pulse widths into normalized controller commands."""
    cfg = config or RCInputConfig()

    roll = _normalize_centered_axis(pulses.roll_us, cfg)
    pitch = _normalize_centered_axis(pulses.pitch_us, cfg)
    if cfg.invert_pitch:
        pitch = -pitch
    yaw = _normalize_centered_axis(pulses.yaw_us, cfg)

    thr_clamped = _clamp(pulses.throttle_us, cfg.min_us, cfg.max_us)
    throttle = _clamp((thr_clamped - cfg.min_us) / (cfg.max_us - cfg.min_us), 0.0, 1.0)

    return NormalizedRCCommand(
        roll=roll,
        pitch=pitch,
        yaw=yaw,
        throttle=throttle,
        raw_us=RCPulseWidths(
            roll_us=_clamp(pulses.roll_us, cfg.min_us, cfg.max_us),
            pitch_us=_clamp(pulses.pitch_us, cfg.min_us, cfg.max_us),
            yaw_us=_clamp(pulses.yaw_us, cfg.min_us, cfg.max_us),
            throttle_us=thr_clamped,
        ),
    )


def action_box_to_rc_command(
    action: ArrayLike,
    *,
    config: RCInputConfig | None = None,
) -> NormalizedRCCommand:
    """Single-boundary helper: `Box[-1, 1]` -> `1000-2000 us` -> `NormalizedRCCommand`."""
    pulses = action_box_to_rc_us(action, config=config)
    return rc_us_to_command(pulses, config=config)
