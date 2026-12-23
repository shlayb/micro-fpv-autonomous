"""Baseline 1S LiHV Thevenin battery model (Phase 4, PRD Section 9 & FR-008).

Uses vendor-specified nominal capacity (`320 mAh` -> `1152 C`), max voltage (`4.35 V`),
and storage voltage (`3.85 V`) for the BETAFPV LAVA II 1S 320 mAh 95C LiHV pack,
paired with an explicitly `estimated` first-order Thevenin equivalent circuit:
    V_term = OCV(SOC) - I * R0 - V_pol
    dV_pol / dt = -V_pol / (R1 * C1) + I / C1
    dSOC / dt   = -I / Q_coulombs

SOURCE-DATA DISCIPLINE (PRD Section 9 & 39):
- `ocv_curve`, `r0_ohm`, `r1_ohm`, `c1_f`, and cutoff thresholds carry
  `ProvenanceStatus.ESTIMATED` and MUST be replaced once controlled discharge and
  pulse-load measurements are recorded on physical LAVA II 320 mAh cells.
- The 95C rating (`95 * 0.320 Ah = 30.4 A`) is NOT treated as a validated safe
  continuous current limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from air65sim.core.state import BatteryState
from air65sim.data.provenance import ProvenanceStatus
from air65sim.data.units import mah_to_coulombs
from air65sim.utils.config import VehicleConfig

# Provisional 1S LiHV OCV-vs-SOC lookup knots (SOC ascending [0..1], OCV [V]).
# Anchored on vendor max_voltage (4.35 V at 100%) and storage_voltage (3.85 V near 50%).
DEFAULT_LIHV_1S_SOC_KNOTS: tuple[float, ...] = (0.0, 0.05, 0.15, 0.30, 0.50, 0.75, 0.90, 1.0)
DEFAULT_LIHV_1S_OCV_V: tuple[float, ...] = (3.30, 3.55, 3.70, 3.78, 3.85, 3.98, 4.15, 4.35)


@dataclass(frozen=True)
class TheveninBatteryConfig:
    """Configuration for the baseline 1S LiHV Thevenin battery model."""

    # Vendor-specified pack ratings (LAVA II 1S 320 mAh)
    capacity_mah: float = 320.0
    max_voltage_v: float = 4.35
    storage_voltage_v: float = 3.85
    cell_count: int = 1
    capacity_status: ProvenanceStatus = ProvenanceStatus.VENDOR_SPEC

    # Provisional Thevenin circuit parameters (MUST carry status=ESTIMATED until measured)
    r0_ohm: float = 0.045  # Ohmic series resistance (cell + BT2.0 + leads), estimated
    r1_ohm: float = 0.025  # Polarization branch resistance, estimated
    c1_f: float = 40.0  # Polarization capacitance (tau = R1*C1 = 1.0 s), estimated
    soc_knots: tuple[float, ...] = DEFAULT_LIHV_1S_SOC_KNOTS
    ocv_knots_v: tuple[float, ...] = DEFAULT_LIHV_1S_OCV_V
    low_voltage_warning_v: float = 3.40
    min_terminal_voltage_v: float = 2.80
    ambient_temperature_c: float = 25.0
    electrical_model_status: ProvenanceStatus = ProvenanceStatus.ESTIMATED
    notes: str = (
        "Provisional 1S LiHV Thevenin circuit (R0, R1, C1, OCV curve) with status='estimated'; "
        "replace with controlled discharge and pulse-load test data (PRD Section 9 & 39)."
    )

    def __post_init__(self) -> None:
        if self.capacity_mah <= 0.0:
            raise ValueError("capacity_mah must be positive.")
        if self.cell_count < 1:
            raise ValueError("cell_count must be >= 1.")
        if self.r0_ohm < 0.0 or self.r1_ohm < 0.0 or self.c1_f <= 0.0:
            raise ValueError("Invalid Thevenin R0/R1/C1 parameters.")
        if len(self.soc_knots) != len(self.ocv_knots_v) or len(self.soc_knots) < 2:
            raise ValueError("soc_knots and ocv_knots_v must have equal length >= 2.")
        if any(a >= b for a, b in zip(self.soc_knots[:-1], self.soc_knots[1:])):
            raise ValueError("soc_knots must be strictly increasing.")

    @classmethod
    def from_vehicle_config(cls, vehicle_cfg: VehicleConfig) -> TheveninBatteryConfig:
        """Build provisional Thevenin config inheriting vendor pack specs from `VehicleConfig`."""
        b = vehicle_cfg.battery
        assert b.capacity_mah.value is not None
        assert b.max_voltage_v.value is not None
        assert b.storage_voltage_v.value is not None
        assert b.cell_count.value is not None
        return cls(
            capacity_mah=float(b.capacity_mah.value),
            max_voltage_v=float(b.max_voltage_v.value),
            storage_voltage_v=float(b.storage_voltage_v.value),
            cell_count=int(b.cell_count.value),
            capacity_status=b.capacity_mah.status,
            electrical_model_status=ProvenanceStatus.ESTIMATED,
        )


class TheveninBatteryModel:
    """First-order Thevenin 1S battery simulator with exact RC exponential integration."""

    def __init__(self, config: TheveninBatteryConfig | None = None) -> None:
        self.config = config or TheveninBatteryConfig()
        self._capacity_coulombs: float = mah_to_coulombs(self.config.capacity_mah)
        self._soc_knots = np.array(self.config.soc_knots, dtype=np.float64)
        self._ocv_knots = np.array(self.config.ocv_knots_v, dtype=np.float64)

        self._soc: float = 1.0
        self._v_pol: float = 0.0
        self._last_current_a: float = 0.0
        self._unloaded_v: float | None = None  # cache, invalidated whenever SOC or V_pol change
        self._temperature_c: float = self.config.ambient_temperature_c

    def ocv_at_soc(self, soc: float) -> float:
        """Return open-circuit voltage [V] at clamped `soc in [0, 1]`."""
        s = float(np.clip(soc, 0.0, 1.0))
        return float(np.interp(s, self._soc_knots, self._ocv_knots))

    @property
    def state(self) -> BatteryState:
        """Current read-only `BatteryState` snapshot."""
        v_term = self.ocv_at_soc(self._soc) - self._last_current_a * self.config.r0_ohm - self._v_pol
        v_term = max(self.config.min_terminal_voltage_v, v_term)
        return BatteryState(
            soc=self._soc,
            terminal_voltage_v=v_term,
            current_a=self._last_current_a,
            temperature_c=self._temperature_c,
        )

    @property
    def is_low_voltage(self) -> bool:
        """True when terminal voltage drops below provisional low-voltage warning threshold."""
        return self.state.terminal_voltage_v <= self.config.low_voltage_warning_v

    @property
    def is_depleted(self) -> bool:
        """True when SOC reaches 0% or terminal voltage hits minimum cutoff."""
        return (
            self._soc <= 0.0
            or self.state.terminal_voltage_v <= self.config.min_terminal_voltage_v
        )

    def reset(
        self,
        *,
        initial_soc: float = 1.0,
        ambient_temperature_c: float | None = None,
    ) -> BatteryState:
        """Reset battery SOC, polarization voltage, and thermal proxy."""
        if not (0.0 <= initial_soc <= 1.0):
            raise ValueError(f"initial_soc must be in [0, 1], got {initial_soc!r}.")
        self._soc = float(initial_soc)
        self._v_pol = 0.0
        self._last_current_a = 0.0
        self._unloaded_v = None
        self._temperature_c = (
            self.config.ambient_temperature_c
            if ambient_temperature_c is None
            else float(ambient_temperature_c)
        )
        return self.state

    def step(self, current_draw_a: float, dt_s: float) -> BatteryState:
        """Advance battery state by `dt_s` under non-negative discharge `current_draw_a` [A]."""
        if dt_s <= 0.0:
            raise ValueError(f"dt_s must be positive, got {dt_s!r}.")
        curr = float(current_draw_a)
        if curr < 0.0 or not math.isfinite(curr):
            raise ValueError(f"current_draw_a must be finite and non-negative, got {current_draw_a!r}.")

        self._unloaded_v = None
        # Coulomb counting
        new_soc = self._soc - (curr * dt_s) / self._capacity_coulombs
        self._soc = 0.0 if new_soc < 0.0 else (1.0 if new_soc > 1.0 else new_soc)

        # Exact analytical integration of polarization RC branch over constant current step
        r1 = self.config.r1_ohm
        if r1 > 0.0:
            decay = math.exp(-dt_s / (r1 * self.config.c1_f))
            self._v_pol = self._v_pol * decay + (curr * r1) * (1.0 - decay)
        else:
            self._v_pol = 0.0

        self._last_current_a = curr
        return self.state

    @property
    def unloaded_voltage_v(self) -> float:
        """Terminal voltage at zero current: OCV minus the present polarization voltage [V]."""
        if self._unloaded_v is None:
            self._unloaded_v = self._ocv(self._soc) - self._v_pol
        return self._unloaded_v

    def _ocv(self, soc: float) -> float:
        """Piecewise-linear OCV lookup (scalar equivalent of `ocv_at_soc`)."""
        knots = self.config.soc_knots
        volts = self.config.ocv_knots_v
        if soc <= knots[0]:
            return volts[0]
        for i in range(len(knots) - 1, 0, -1):
            lo = knots[i - 1]
            if soc >= lo:
                frac = min(1.0, (soc - lo) / (knots[i] - lo))
                return volts[i - 1] + frac * (volts[i] - volts[i - 1])
        return volts[0]

    def step_fast(self, current_draw_a: float, dt_s: float) -> tuple[float, float, float]:
        """Allocation-free battery step returning `(soc, terminal_voltage_v, current_a)`."""
        curr = float(current_draw_a)
        new_soc = self._soc - (curr * dt_s) / self._capacity_coulombs
        self._soc = 0.0 if new_soc < 0.0 else (1.0 if new_soc > 1.0 else new_soc)
        r1 = self.config.r1_ohm
        if r1 > 0.0:
            decay = math.exp(-dt_s / (r1 * self.config.c1_f))
            self._v_pol = self._v_pol * decay + (curr * r1) * (1.0 - decay)
        else:
            self._v_pol = 0.0
        self._last_current_a = curr

        self._unloaded_v = self._ocv(self._soc) - self._v_pol
        v_term = self._unloaded_v - curr * self.config.r0_ohm
        if v_term < self.config.min_terminal_voltage_v:
            v_term = self.config.min_terminal_voltage_v
        return (self._soc, v_term, curr)
