"""Betaflight-inspired angular rate setpoint mapping (Phase 3).

Maps normalized stick commands `(roll, pitch, yaw) in [-1, 1]` to body-frame FLU
angular rate setpoints `[p_set, q_set, r_set]` in SI **rad/s**.

FIDELITY NOTICE:
Inspired by public Betaflight Actual Rates and Betaflight Rates documentation.
NOT original Betaflight firmware code and NOT bit-exact emulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from air65sim.controller.rc_input import NormalizedRCCommand
from air65sim.data.units import deg_to_rad

RateCurveType = Literal["actual", "betaflight_legacy"]


@dataclass(frozen=True)
class ActualAxisRates:
    """Betaflight-inspired Actual Rates parameters for a single axis (units: deg/s)."""

    center_sensitivity_deg_s: float = 70.0
    max_rate_deg_s: float = 670.0
    expo: float = 0.0  # in [0, 1]

    def __post_init__(self) -> None:
        if self.center_sensitivity_deg_s < 0.0:
            raise ValueError("center_sensitivity_deg_s must be non-negative.")
        if self.max_rate_deg_s < self.center_sensitivity_deg_s:
            raise ValueError("max_rate_deg_s must be >= center_sensitivity_deg_s.")
        if not (0.0 <= self.expo <= 1.0):
            raise ValueError(f"expo must be in [0, 1], got {self.expo!r}.")

    def evaluate_deg_s(self, stick: float) -> float:
        """Compute setpoint rate [deg/s] for normalized stick command in `[-1, 1]`."""
        x = -1.0 if stick < -1.0 else (1.0 if stick > 1.0 else float(stick))
        ax = abs(x)
        # Betaflight-inspired Actual Rates formula:
        # rate(x) = center * x + (max_rate - center) * sign(x) * |x| * (|x|^5 * expo + |x| * (1 - expo))
        # At |x|=1: rate = max_rate; as x->0: d(rate)/dx = center_sensitivity exactly.
        expof = ax * (ax**5 * self.expo + ax * (1.0 - self.expo))
        rate = self.center_sensitivity_deg_s * x + (
            self.max_rate_deg_s - self.center_sensitivity_deg_s
        ) * math.copysign(expof, x)
        return rate

    def evaluate_rad_s(self, stick: float) -> float:
        """Compute setpoint rate in SI [rad/s]."""
        return deg_to_rad(self.evaluate_deg_s(stick))


@dataclass(frozen=True)
class BetaflightLegacyAxisRates:
    """Betaflight-inspired legacy RC-rate / Super-rate / Expo curve (public docs form).

    Allows comparing against published CLI values (e.g. Champion super_rate = 58/58/50)
    without claiming bit-exact firmware equivalence.
    """

    rc_rate: float = 1.0  # typical ~0.8 - 1.5
    super_rate: float = 0.58  # CLI 58 -> 0.58, must be < 1.0
    rc_expo: float = 0.0  # in [0, 1]

    def __post_init__(self) -> None:
        if self.rc_rate <= 0.0:
            raise ValueError("rc_rate must be positive.")
        if not (0.0 <= self.super_rate < 0.99):
            raise ValueError(f"super_rate must be in [0, 0.99), got {self.super_rate!r}.")
        if not (0.0 <= self.rc_expo <= 1.0):
            raise ValueError(f"rc_expo must be in [0, 1], got {self.rc_expo!r}.")

    def evaluate_deg_s(self, stick: float) -> float:
        x = -1.0 if stick < -1.0 else (1.0 if stick > 1.0 else float(stick))
        ax = abs(x)
        expo_cmd = x * (ax**3 * self.rc_expo + (1.0 - self.rc_expo))
        base_deg_s = 200.0 * self.rc_rate * expo_cmd
        super_factor = 1.0 / max(0.01, 1.0 - ax * self.super_rate)
        return base_deg_s * super_factor

    def evaluate_rad_s(self, stick: float) -> float:
        return deg_to_rad(self.evaluate_deg_s(stick))


@dataclass(frozen=True)
class RateProfile:
    """Three-axis angular rate profile outputting SI rad/s setpoints in Body FLU."""

    roll: ActualAxisRates | BetaflightLegacyAxisRates = ActualAxisRates(70.0, 670.0, 0.0)
    pitch: ActualAxisRates | BetaflightLegacyAxisRates = ActualAxisRates(70.0, 670.0, 0.0)
    yaw: ActualAxisRates | BetaflightLegacyAxisRates = ActualAxisRates(70.0, 500.0, 0.0)

    def map_command_rad_s(self, cmd: NormalizedRCCommand) -> NDArray[np.float64]:
        """Map normalized RC stick commands to body-frame FLU setpoint `[p, q, r]` [rad/s]."""
        return np.array(
            [
                self.roll.evaluate_rad_s(cmd.roll),
                self.pitch.evaluate_rad_s(cmd.pitch),
                self.yaw.evaluate_rad_s(cmd.yaw),
            ],
            dtype=np.float64,
        )
