"""Quad-X motor mixer with Betaflight-inspired airmode desaturation (Phase 3).

Derives exact per-motor mixing signs directly from `QuadXMotorLayout` so that
positive controller axis commands `[u_roll, u_pitch, u_yaw]` ALWAYS produce
positive body-frame FLU torques `[+tau_x, +tau_y, +tau_z]`:
- `+u_roll`  -> higher Left (`M3, M4`), lower Right (`M1, M2`) -> `+tau_x` (roll right `+p`)
- `+u_pitch` -> higher Rear (`M1, M3`), lower Front (`M2, M4`) -> `+tau_y` (pitch nose down `+q`)
- `+u_yaw`   -> higher CW rotors, lower CCW rotors -> `+tau_z` (yaw CCW / nose left `+r`)
  - `props_in`:  `M1=+1, M2=-1, M3=-1, M4=+1`
  - `props_out`: `M1=-1, M2=+1, M3=+1, M4=-1`

Output commands are normalized in `[0.0, 1.0]` (`[idle_command, 1.0]` while armed)
and pass into the isolated interim adapter (`air65sim.physics.esc`) before bench lookup.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.physics.propeller import QuadXMotorLayout


@dataclass(frozen=True)
class MixerConfig:
    """Output bounds and airmode desaturation configuration."""

    idle_command: float = 0.0
    max_command: float = 1.0
    airmode: bool = True

    def __post_init__(self) -> None:
        if not (0.0 <= self.idle_command < self.max_command <= 1.0):
            raise ValueError(
                f"Expected 0 <= idle_command < max_command <= 1, got "
                f"idle={self.idle_command!r}, max={self.max_command!r}."
            )


@dataclass(frozen=True)
class MixerOutput:
    """Four normalized motor commands `[m1, m2, m3, m4]` plus saturation diagnostics."""

    motor_commands: NDArray[np.float64]
    raw_unclamped: NDArray[np.float64]
    is_saturated: bool
    was_rescaled: bool
    throttle_shift: float


class QuadXMotorMixer:
    """Quad-X motor mixer synchronized with `QuadXMotorLayout`."""

    def __init__(
        self,
        layout: QuadXMotorLayout,
        *,
        config: MixerConfig | None = None,
    ) -> None:
        self.layout = layout
        self.config = config or MixerConfig()

        # Derive exact mix matrix [4 x 3] for [u_roll, u_pitch, u_yaw] directly from geometry
        mix = np.zeros((4, 3), dtype=np.float64)
        for i, slot in enumerate(layout.slots):
            x, y, _ = slot.position_body_m
            mix[i, 0] = float(np.sign(y))  # +y (Left) -> +tau_x
            mix[i, 1] = float(-np.sign(x))  # -x (Rear) -> +tau_y
            mix[i, 2] = slot.reaction_yaw_sign  # CW rotor -> +tau_z
        self._mix_matrix = mix
        self._mix_matrix.setflags(write=False)
        self._mix_rows: tuple[tuple[float, ...], ...] = tuple(tuple(r) for r in mix.tolist())

    @property
    def mix_matrix(self) -> NDArray[np.float64]:
        """Read-only `(4, 3)` axis mixing matrix mapping `[u_roll, u_pitch, u_yaw]` -> 4 motors."""
        return self._mix_matrix

    def mix(
        self,
        throttle: float,
        axis_command: ArrayLike,
        *,
        armed: bool = True,
    ) -> MixerOutput:
        """Mix throttle `[0, 1]` and `[u_roll, u_pitch, u_yaw]` into 4 bounded motor commands."""
        if len(axis_command) != 3:  # type: ignore[arg-type]
            raise ValueError(f"axis_command must have length 3, got {len(axis_command)}.")  # type: ignore[arg-type]
        u0, u1, u2 = (float(v) for v in axis_command)  # type: ignore[union-attr]
        if not math.isfinite(u0 + u1 + u2 + throttle):
            raise ValueError("throttle and axis_command must be finite.")

        if not armed:
            return MixerOutput(
                motor_commands=np.zeros(4, dtype=np.float64),
                raw_unclamped=np.zeros(4, dtype=np.float64),
                is_saturated=False,
                was_rescaled=False,
                throttle_shift=0.0,
            )

        min_out = self.config.idle_command
        max_out = self.config.max_command
        span_limit = max_out - min_out

        thr = min(max(float(throttle), min_out), max_out)
        differential = [a * u0 + b * u1 + c * u2 for a, b, c in self._mix_rows]
        raw = [thr + d for d in differential]
        raw_min = min(raw)
        raw_max = max(raw)

        is_saturated = raw_max > max_out or raw_min < min_out
        was_rescaled = False
        throttle_shift = 0.0
        adjusted = raw

        if self.config.airmode and is_saturated:
            raw_span = raw_max - raw_min
            if raw_span > span_limit:
                # Differential torque request exceeds entire actuator span: scale proportionally
                scale = span_limit / raw_span
                adjusted = [thr + d * scale for d in differential]
                was_rescaled = True
                raw_min = min(adjusted)
                raw_max = max(adjusted)

            if raw_max > max_out:
                throttle_shift = max_out - raw_max
            elif raw_min < min_out:
                throttle_shift = min_out - raw_min
            if throttle_shift != 0.0:
                adjusted = [v + throttle_shift for v in adjusted]

        return MixerOutput(
            motor_commands=np.array(
                [min(max(v, min_out), max_out) for v in adjusted], dtype=np.float64
            ),
            raw_unclamped=np.array(raw, dtype=np.float64),
            is_saturated=is_saturated,
            was_rescaled=was_rescaled,
            throttle_shift=throttle_shift,
        )
