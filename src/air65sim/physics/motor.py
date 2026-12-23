"""Level-1 static motor propulsion lookup model and bench cross-checks (Phase 1).

Implements PROMPT_AND_PRD.md (v0.2-draft), Section 7, Section 17.4, and Section 28:
- Primary propulsion representation is deterministic piecewise-linear lookup over
  the verbatim 27-point vendor bench table (`reference_data/motor_bench_0702_2026.csv`).
- Preserves raw vendor units (`gf`, `RPM`, `V`, `A`, `W`, `gf/W`) and converts to SI
  (`N`, `rad/s`) cleanly at the model boundary via `air65sim.data.units`.
- Never silently extrapolates outside the measured `[20%, 100%]` bench throttle domain.
- Never silently applies Freestyle `GF1207_3B` bench curves as stock `GF1219S_3B` data.
- Isolates `motor_command [0, 1] -> bench_throttle_pct [0, 100]` behind
  `air65sim.physics.esc.motor_command_to_bench_throttle_pct`.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from air65sim.data.dataset import MotorBenchRow, load_motor_bench_csv
from air65sim.data.provenance import ProvenanceStatus
from air65sim.data.units import gf_to_newtons, rpm_to_rad_s
from air65sim.physics.esc import (
    INTERIM_LINEAR_ADAPTER_SCALE,
    AdaptedBenchThrottle,
    motor_command_to_bench_throttle_pct,
)
from air65sim.utils.config import VehicleConfig

logger = logging.getLogger("air65sim.physics.motor")

#: Propeller torque coefficient `Q = kQ * omega^2` [N*m/(rad/s)^2], status `estimated`.
#: The bench table has no torque column, but it bounds kQ: shaft power `kQ * omega^3` cannot
#: exceed electrical input power, so kQ < 9.3e-11 for every 0702 variant. A brushless-DC
#: energy balance over the 30-100 % rows (`V*I = Ke*omega*Im + R*Im^2`) narrows it to
#: 2.7e-11 (no-load current removed) .. 4.3e-11 (all motor torque attributed to the prop).
#: This is the midpoint, +-25 %. See docs/PHYSICS_AUDIT.md.
ESTIMATED_KQ_N_M_PER_RAD_S2: float = 3.5e-11

MotorVariant = Literal["champion", "racing", "freestyle"]


class OutOfDomainError(ValueError):
    """Raised when querying outside the measured bench throttle or RPM domain."""


class PropellerMismatchError(ValueError):
    """Raised when a vehicle's stock propeller does not match its bench test propeller."""


@dataclass(frozen=True)
class MotorBenchEvaluation:
    """Single-motor static propulsion evaluation at a given bench throttle percentage."""

    motor_variant: MotorVariant
    kv: int
    bench_propeller: str
    bench_throttle_pct: float
    # Raw vendor-domain quantities
    voltage_v: float
    current_a: float
    thrust_gf: float
    efficiency_gf_per_w: float
    input_power_w: float
    rpm: float
    # SI boundary conversions
    thrust_n: float
    omega_rad_s: float
    # Provenance & integrity metadata
    is_exact_datapoint: bool
    is_extrapolated: bool
    propeller_mismatch: bool
    status: ProvenanceStatus
    source_url: str
    notes: str | None = None


@dataclass(frozen=True)
class MotorCommandEvaluation:
    """Evaluation starting from normalized `motor_command in [0, 1]` via the interim adapter."""

    adapter: AdaptedBenchThrottle
    bench: MotorBenchEvaluation


@dataclass(frozen=True)
class StaticKTModel:
    """Derived Level-2 static quadratic fit `T = kT * omega^2` (secondary to Level-1 table).

    Fitted via ordinary least squares through the origin on the 30-100% bench points
    (excluding 20% due to the Champion low-throttle RPM anomaly, matching PRD Section 7.6).
    Never overwrites raw bench datapoints.
    """

    motor_variant: MotorVariant
    bench_propeller: str
    kt_n_per_rad_s2: float
    fit_throttle_range_pct: tuple[int, int]
    rmse_n: float
    max_abs_error_n: float
    max_abs_error_gf: float
    propeller_mismatch: bool
    status: ProvenanceStatus = ProvenanceStatus.DERIVED
    notes: str = (
        "Static OLS fit through origin over 30-100% bench points (PRD Section 7.6). "
        "Derived approximation only; not a manufacturer constant."
    )

    def predict_thrust_n(self, omega_rad_s: float) -> float:
        """Predict static thrust [N] from rotor angular velocity [rad/s]."""
        if omega_rad_s < 0.0:
            raise ValueError(f"omega_rad_s must be non-negative, got {omega_rad_s!r}.")
        return self.kt_n_per_rad_s2 * (float(omega_rad_s) ** 2)


@dataclass(frozen=True)
class QuadStaticCrossCheck:
    """Component-arithmetic 4-motor static cross-check (NOT an installed quad measurement)."""

    vehicle_id: str
    motor_variant: MotorVariant
    bench_propeller: str
    bench_throttle_pct: float
    single_motor_thrust_gf: float
    single_motor_thrust_n: float
    four_motor_static_thrust_gf: float
    four_motor_static_thrust_n: float
    four_motor_naive_current_a: float
    four_motor_naive_power_w: float
    assumed_auw_g: float
    static_twr: float
    vendor_advertised_twr: float | None
    is_installed_measurement: Literal[False]
    status: ProvenanceStatus
    notes: str


class StaticMotorLookup:
    """Level-1 data-driven static lookup/interpolator for BETAFPV 0702 (2026) motors.

    Uses deterministic piecewise-linear interpolation between measured vendor bench
    knots `[20%, 30%, ..., 100%]`. Piecewise-linear interpolation guarantees:
    1. Exact recovery of stored values at every source datapoint.
    2. Strict monotonicity/boundedness between adjacent datapoints (no spline overshoot).
    3. Explicit rejection of silent extrapolation outside `[20%, 100%]`.
    """

    def __init__(
        self,
        rows: list[MotorBenchRow],
        *,
        motor_variant: MotorVariant,
        propeller_mismatch: bool = False,
        mismatch_warning: str | None = None,
    ) -> None:
        variant_rows = sorted(
            (r for r in rows if r.motor_variant == motor_variant),
            key=lambda r: r.bench_throttle_pct,
        )
        if not variant_rows:
            raise ValueError(f"No bench rows found for motor_variant={motor_variant!r}.")

        self._rows: tuple[MotorBenchRow, ...] = tuple(variant_rows)
        self.motor_variant: MotorVariant = motor_variant
        self.kv: int = variant_rows[0].kv
        self.bench_propeller: str = variant_rows[0].bench_propeller
        self.source_url: str = variant_rows[0].source_url
        self.propeller_mismatch: bool = propeller_mismatch
        self.mismatch_warning: str | None = mismatch_warning

        self._throttle_pct = np.array(
            [float(r.bench_throttle_pct) for r in variant_rows], dtype=np.float64
        )
        self._voltage_v = np.array([r.voltage_v for r in variant_rows], dtype=np.float64)
        self._current_a = np.array([r.current_a for r in variant_rows], dtype=np.float64)
        self._thrust_gf = np.array([r.thrust_gf for r in variant_rows], dtype=np.float64)
        self._efficiency = np.array(
            [r.efficiency_gf_per_w for r in variant_rows], dtype=np.float64
        )
        self._power_w = np.array([r.input_power_w for r in variant_rows], dtype=np.float64)
        self._rpm = np.array([float(r.rpm) for r in variant_rows], dtype=np.float64)

        self.min_measured_throttle_pct: float = float(self._throttle_pct[0])
        self.max_measured_throttle_pct: float = float(self._throttle_pct[-1])

        # Precomputed SI tuples for allocation-free hot-path evaluation (exact same piecewise-linear table)
        self._thr_tuple: tuple[float, ...] = tuple(float(r.bench_throttle_pct) for r in variant_rows)
        self._thrust_n_tuple: tuple[float, ...] = tuple(r.thrust_n for r in variant_rows)
        self._omega_tuple: tuple[float, ...] = tuple(r.omega_rad_s for r in variant_rows)
        self._current_tuple: tuple[float, ...] = tuple(r.current_a for r in variant_rows)
        self._voltage_tuple: tuple[float, ...] = tuple(r.voltage_v for r in variant_rows)
        self._n_knots: int = len(variant_rows)

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        *,
        motor_variant: MotorVariant,
        propeller_mismatch: bool = False,
        mismatch_warning: str | None = None,
    ) -> StaticMotorLookup:
        """Load a Level-1 lookup table directly from the raw vendor CSV."""
        rows = load_motor_bench_csv(csv_path)
        return cls(
            rows,
            motor_variant=motor_variant,
            propeller_mismatch=propeller_mismatch,
            mismatch_warning=mismatch_warning,
        )

    @classmethod
    def from_vehicle_config(
        cls,
        vehicle_cfg: VehicleConfig,
        *,
        project_root: str | Path,
        allow_propeller_mismatch: bool = False,
    ) -> StaticMotorLookup:
        """Build a Level-1 motor lookup from a validated VehicleConfig.

        Blocks Freestyle (GF1207 bench vs GF1219S stock) by default unless the
        caller explicitly passes `allow_propeller_mismatch=True`.
        """
        ds = vehicle_cfg.propulsion.thrust_dataset
        if not ds.propeller_matches_stock:
            if not allow_propeller_mismatch:
                raise PropellerMismatchError(
                    f"Blocked loading bench dataset for '{vehicle_cfg.vehicle.id}': "
                    f"stock propeller is '{vehicle_cfg.propulsion.propeller.stock_code}' "
                    f"but bench dataset uses '{ds.bench_propeller}'. "
                    f"{ds.propeller_mismatch_warning} "
                    "Pass allow_propeller_mismatch=True only for explicit bench-only inspection."
                )
            logger.warning(
                "Loading mismatched bench dataset for %s (stock=%s, bench=%s): %s",
                vehicle_cfg.vehicle.id,
                vehicle_cfg.propulsion.propeller.stock_code,
                ds.bench_propeller,
                ds.propeller_mismatch_warning,
            )

        csv_path = Path(project_root) / ds.path
        return cls.from_csv(
            csv_path,
            motor_variant=ds.motor_variant,
            propeller_mismatch=not ds.propeller_matches_stock,
            mismatch_warning=ds.propeller_mismatch_warning,
        )

    @property
    def raw_rows(self) -> tuple[MotorBenchRow, ...]:
        """Immutable raw vendor bench rows (never mutated by fits)."""
        return self._rows

    def evaluate_at_bench_throttle(
        self,
        bench_throttle_pct: float,
        *,
        allow_low_throttle_extrapolation: bool = False,
    ) -> MotorBenchEvaluation:
        """Evaluate static motor performance in the vendor `bench_throttle_pct` domain.

        Args:
            bench_throttle_pct: Bench throttle percentage. Measured domain is `[20.0, 100.0]`.
            allow_low_throttle_extrapolation: If False (default), values below 20% raise
                `OutOfDomainError` (no silent extrapolation). If True, linearly anchors
                `(0% -> 0 thrust, 0 current, 0 power, 0 RPM, V_20%)` to the 20% datapoint
                and marks the output `is_extrapolated=True`, `status=ProvenanceStatus.ESTIMATED`.

        Raises:
            OutOfDomainError: If `bench_throttle_pct` is outside the permitted domain or non-finite.
        """
        thr = float(bench_throttle_pct)
        if not np.isfinite(thr):
            raise OutOfDomainError(f"bench_throttle_pct must be finite, got {bench_throttle_pct!r}.")

        if thr > self.max_measured_throttle_pct:
            raise OutOfDomainError(
                f"bench_throttle_pct={thr:.3f}% exceeds maximum measured bench throttle "
                f"({self.max_measured_throttle_pct:.1f}%). Extrapolation above 100% is forbidden."
            )

        if thr < 0.0:
            raise OutOfDomainError(
                f"bench_throttle_pct={thr:.3f}% is negative; valid throttle is non-negative."
            )

        if thr < self.min_measured_throttle_pct:
            if not allow_low_throttle_extrapolation:
                raise OutOfDomainError(
                    f"bench_throttle_pct={thr:.3f}% is below the minimum measured bench "
                    f"datapoint ({self.min_measured_throttle_pct:.1f}%). Silent extrapolation "
                    "is forbidden (PRD Section 7.5 & 28). Pass allow_low_throttle_extrapolation=True "
                    "to opt into an explicitly 'estimated' linear 0%-to-20% ramp."
                )

            frac = thr / self.min_measured_throttle_pct
            first = self._rows[0]
            voltage_v = first.voltage_v
            current_a = frac * first.current_a
            thrust_gf = frac * first.thrust_gf
            power_w = frac * first.input_power_w
            rpm = frac * float(first.rpm)
            eff = 0.0 if power_w <= 0.0 else (thrust_gf / power_w)

            return MotorBenchEvaluation(
                motor_variant=self.motor_variant,
                kv=self.kv,
                bench_propeller=self.bench_propeller,
                bench_throttle_pct=thr,
                voltage_v=voltage_v,
                current_a=current_a,
                thrust_gf=thrust_gf,
                efficiency_gf_per_w=eff,
                input_power_w=power_w,
                rpm=rpm,
                thrust_n=gf_to_newtons(thrust_gf),
                omega_rad_s=rpm_to_rad_s(rpm),
                is_exact_datapoint=False,
                is_extrapolated=True,
                propeller_mismatch=self.propeller_mismatch,
                status=ProvenanceStatus.ESTIMATED,
                source_url=self.source_url,
                notes=(
                    "Extrapolated below 20% measured bench range via linear 0%-to-20% ramp; "
                    "status='estimated' pending low-throttle bench measurements."
                ),
            )

        # Check exact knot match to return verbatim stored vendor numbers without float drift
        for row in self._rows:
            if abs(thr - float(row.bench_throttle_pct)) <= 1e-12:
                return MotorBenchEvaluation(
                    motor_variant=self.motor_variant,
                    kv=self.kv,
                    bench_propeller=self.bench_propeller,
                    bench_throttle_pct=float(row.bench_throttle_pct),
                    voltage_v=row.voltage_v,
                    current_a=row.current_a,
                    thrust_gf=row.thrust_gf,
                    efficiency_gf_per_w=row.efficiency_gf_per_w,
                    input_power_w=row.input_power_w,
                    rpm=float(row.rpm),
                    thrust_n=row.thrust_n,
                    omega_rad_s=row.omega_rad_s,
                    is_exact_datapoint=True,
                    is_extrapolated=False,
                    propeller_mismatch=self.propeller_mismatch,
                    status=ProvenanceStatus.VENDOR_TEST_SAMPLE,
                    source_url=row.source_url,
                    notes=self.mismatch_warning if self.propeller_mismatch else None,
                )

        # Deterministic, bounded piecewise-linear interpolation within [20%, 100%]
        voltage_v = float(np.interp(thr, self._throttle_pct, self._voltage_v))
        current_a = float(np.interp(thr, self._throttle_pct, self._current_a))
        thrust_gf = float(np.interp(thr, self._throttle_pct, self._thrust_gf))
        efficiency = float(np.interp(thr, self._throttle_pct, self._efficiency))
        power_w = float(np.interp(thr, self._throttle_pct, self._power_w))
        rpm = float(np.interp(thr, self._throttle_pct, self._rpm))

        return MotorBenchEvaluation(
            motor_variant=self.motor_variant,
            kv=self.kv,
            bench_propeller=self.bench_propeller,
            bench_throttle_pct=thr,
            voltage_v=voltage_v,
            current_a=current_a,
            thrust_gf=thrust_gf,
            efficiency_gf_per_w=efficiency,
            input_power_w=power_w,
            rpm=rpm,
            thrust_n=gf_to_newtons(thrust_gf),
            omega_rad_s=rpm_to_rad_s(rpm),
            is_exact_datapoint=False,
            is_extrapolated=False,
            propeller_mismatch=self.propeller_mismatch,
            status=ProvenanceStatus.DERIVED,
            source_url=self.source_url,
            notes=(
                self.mismatch_warning
                if self.propeller_mismatch
                else "Piecewise-linear interpolation between adjacent vendor bench datapoints."
            ),
        )

    def evaluate_at_motor_command(
        self,
        motor_command: float,
        *,
        allow_low_throttle_extrapolation: bool = False,
    ) -> MotorCommandEvaluation:
        """Evaluate propulsion from normalized `motor_command in [0, 1]` via the isolated adapter."""
        adapted = motor_command_to_bench_throttle_pct(motor_command)
        bench_eval = self.evaluate_at_bench_throttle(
            adapted.bench_throttle_pct,
            allow_low_throttle_extrapolation=allow_low_throttle_extrapolation,
        )
        return MotorCommandEvaluation(adapter=adapted, bench=bench_eval)

    def evaluate_fast_si(
        self,
        motor_command: float,
        *,
        allow_low_throttle_extrapolation: bool = False,
    ) -> tuple[float, float, float]:
        """Allocation-free SI fast path returning `(thrust_n, omega_rad_s, current_a)`.

        Mathematically identical to `evaluate_at_motor_command(...).bench`:
        - Uses the isolated `motor_command_to_bench_throttle_pct` adapter scale.
        - Returns exact raw vendor knots at `[20%, 30%, ..., 100%]` (including the raw
          Champion 20% 5,602 RPM vendor anomaly — never silently mutates raw data).
        - Raises `OutOfDomainError` outside `[20%, 100%]` unless `allow_low_throttle_extrapolation=True`.
        """
        cmd = float(motor_command)
        if not (0.0 <= cmd <= 1.0):
            raise ValueError(f"motor_command must be within [0.0, 1.0], got {motor_command!r}.")
        thr = cmd * INTERIM_LINEAR_ADAPTER_SCALE

        t_min = self._thr_tuple[0]
        if thr < t_min:
            if not allow_low_throttle_extrapolation:
                raise OutOfDomainError(
                    f"bench_throttle_pct={thr:.3f}% is below minimum measured {t_min:.1f}%."
                )
            frac = thr / t_min
            return (
                frac * self._thrust_n_tuple[0],
                frac * self._omega_tuple[0],
                frac * self._current_tuple[0],
            )

        if thr >= self._thr_tuple[-1]:
            return (self._thrust_n_tuple[-1], self._omega_tuple[-1], self._current_tuple[-1])

        # Uniform 10% step grid fast index with safety scan
        idx = int((thr - t_min) * 0.1)
        if idx >= self._n_knots - 1:
            idx = self._n_knots - 2
        while idx > 0 and thr < self._thr_tuple[idx]:
            idx -= 1
        while idx < self._n_knots - 2 and thr > self._thr_tuple[idx + 1]:
            idx += 1

        t0 = self._thr_tuple[idx]
        t1 = self._thr_tuple[idx + 1]
        alpha = (thr - t0) / (t1 - t0)
        return (
            self._thrust_n_tuple[idx] + alpha * (self._thrust_n_tuple[idx + 1] - self._thrust_n_tuple[idx]),
            self._omega_tuple[idx] + alpha * (self._omega_tuple[idx + 1] - self._omega_tuple[idx]),
            self._current_tuple[idx] + alpha * (self._current_tuple[idx + 1] - self._current_tuple[idx]),
        )

    def evaluate_fast_si_with_voltage(
        self,
        motor_command: float,
        *,
        allow_low_throttle_extrapolation: bool = True,
    ) -> tuple[float, float, float, float]:
        """Allocation-free SI lookup returning `(thrust_n, omega_rad_s, current_a, bench_voltage_v)`."""
        cmd = float(motor_command)
        if not (0.0 <= cmd <= 1.0):
            raise ValueError(f"motor_command must be within [0.0, 1.0], got {motor_command!r}.")
        thr = cmd * INTERIM_LINEAR_ADAPTER_SCALE

        t_min = self._thr_tuple[0]
        if thr < t_min:
            if not allow_low_throttle_extrapolation:
                raise OutOfDomainError(
                    f"bench_throttle_pct={thr:.3f}% is below minimum measured {t_min:.1f}%."
                )
            frac = thr / t_min
            return (
                frac * self._thrust_n_tuple[0],
                frac * self._omega_tuple[0],
                frac * self._current_tuple[0],
                self._voltage_tuple[0],
            )

        if thr >= self._thr_tuple[-1]:
            return (
                self._thrust_n_tuple[-1],
                self._omega_tuple[-1],
                self._current_tuple[-1],
                self._voltage_tuple[-1],
            )

        idx = int((thr - t_min) * 0.1)
        if idx >= self._n_knots - 1:
            idx = self._n_knots - 2
        while idx > 0 and thr < self._thr_tuple[idx]:
            idx -= 1
        while idx < self._n_knots - 2 and thr > self._thr_tuple[idx + 1]:
            idx += 1

        t0 = self._thr_tuple[idx]
        t1 = self._thr_tuple[idx + 1]
        alpha = (thr - t0) / (t1 - t0)
        return (
            self._thrust_n_tuple[idx] + alpha * (self._thrust_n_tuple[idx + 1] - self._thrust_n_tuple[idx]),
            self._omega_tuple[idx] + alpha * (self._omega_tuple[idx + 1] - self._omega_tuple[idx]),
            self._current_tuple[idx] + alpha * (self._current_tuple[idx + 1] - self._current_tuple[idx]),
            self._voltage_tuple[idx] + alpha * (self._voltage_tuple[idx + 1] - self._voltage_tuple[idx]),
        )

    def estimate_hover_motor_command(
        self,
        total_mass_kg: float,
        *,
        gravity_m_s2: float = 9.80665,
    ) -> float:
        """Estimate per-motor normalized hover command `[0, 1]` from static bench thrust curve.

        Uses inverse piecewise-linear lookup on `T_hover = m * g / 4` (clamped cleanly to `[0, 1]`).
        """
        target_t = 0.25 * float(total_mass_kg) * float(gravity_m_s2)
        if target_t <= 0.0:
            return 0.0
        if target_t <= self._thrust_n_tuple[0]:
            frac = target_t / self._thrust_n_tuple[0]
            return (frac * self._thr_tuple[0]) / INTERIM_LINEAR_ADAPTER_SCALE
        if target_t >= self._thrust_n_tuple[-1]:
            return 1.0
        for i in range(self._n_knots - 1):
            t0, t1 = self._thrust_n_tuple[i], self._thrust_n_tuple[i + 1]
            if t0 <= target_t <= t1:
                alpha = (target_t - t0) / (t1 - t0)
                thr_pct = self._thr_tuple[i] + alpha * (self._thr_tuple[i + 1] - self._thr_tuple[i])
                return thr_pct / INTERIM_LINEAR_ADAPTER_SCALE
        return 1.0

    def fit_static_kt(self, *, min_throttle_pct: int = 30) -> StaticKTModel:
        """Fit `T = kT * omega^2` via OLS through origin on `bench_throttle_pct >= min_throttle_pct`.

        Default `min_throttle_pct=30` matches PRD Section 7.6 (excluding the 20% point
        where Champion reports an anomalous 5,602 RPM). Raw rows are never modified.
        """
        selected = [r for r in self._rows if r.bench_throttle_pct >= min_throttle_pct]
        if len(selected) < 2:
            raise ValueError(
                f"Need at least 2 datapoints with bench_throttle_pct >= {min_throttle_pct}."
            )

        omega_sq = np.array([r.omega_rad_s**2 for r in selected], dtype=np.float64)
        thrust_n = np.array([r.thrust_n for r in selected], dtype=np.float64)

        kt = float(np.dot(omega_sq, thrust_n) / np.dot(omega_sq, omega_sq))
        pred_n = kt * omega_sq
        residuals_n = pred_n - thrust_n
        rmse_n = float(np.sqrt(np.mean(residuals_n**2)))
        max_err_n = float(np.max(np.abs(residuals_n)))
        max_err_gf = max_err_n / gf_to_newtons(1.0)

        return StaticKTModel(
            motor_variant=self.motor_variant,
            bench_propeller=self.bench_propeller,
            kt_n_per_rad_s2=kt,
            fit_throttle_range_pct=(
                selected[0].bench_throttle_pct,
                selected[-1].bench_throttle_pct,
            ),
            rmse_n=rmse_n,
            max_abs_error_n=max_err_n,
            max_abs_error_gf=max_err_gf,
            propeller_mismatch=self.propeller_mismatch,
        )

    def compute_static_quad_cross_check(
        self,
        *,
        vehicle_id: str,
        assumed_auw_g: float,
        bench_throttle_pct: float = 100.0,
        vendor_advertised_twr: float | None = None,
    ) -> QuadStaticCrossCheck:
        """Compute 4× single-motor static bench arithmetic cross-check (PRD Section 7.7 & 28).

        Explicitly labelled `is_installed_measurement=False` and `status=derived+assumed`:
        multiplying single-motor bench thrust/current by 4 is NOT a validated installed-quad
        measurement (ignores 1S battery voltage sag under 4× load, duct/frame airflow,
        and rotor-to-rotor interference).
        """
        if assumed_auw_g <= 0.0:
            raise ValueError(f"assumed_auw_g must be positive, got {assumed_auw_g!r}.")
        if self.propeller_mismatch:
            raise PropellerMismatchError(
                f"Refusing static quad TWR cross-check for '{vehicle_id}': "
                "bench propeller does not match stock propeller."
            )

        single = self.evaluate_at_bench_throttle(bench_throttle_pct)
        four_thrust_gf = 4.0 * single.thrust_gf
        four_thrust_n = 4.0 * single.thrust_n
        four_current_a = 4.0 * single.current_a
        four_power_w = 4.0 * single.input_power_w
        static_twr = four_thrust_gf / float(assumed_auw_g)

        return QuadStaticCrossCheck(
            vehicle_id=vehicle_id,
            motor_variant=self.motor_variant,
            bench_propeller=self.bench_propeller,
            bench_throttle_pct=single.bench_throttle_pct,
            single_motor_thrust_gf=single.thrust_gf,
            single_motor_thrust_n=single.thrust_n,
            four_motor_static_thrust_gf=four_thrust_gf,
            four_motor_static_thrust_n=four_thrust_n,
            four_motor_naive_current_a=four_current_a,
            four_motor_naive_power_w=four_power_w,
            assumed_auw_g=float(assumed_auw_g),
            static_twr=static_twr,
            vendor_advertised_twr=vendor_advertised_twr,
            is_installed_measurement=False,
            status=ProvenanceStatus.DERIVED_ASSUMED,
            notes=(
                "Component-level 4x single-motor static bench arithmetic ONLY; NOT a validated "
                "installed-drone thrust or current measurement. Ignores 1S battery sag under "
                "4-motor load, duct/frame interaction, and ESC limits (PRD Section 7.5, 7.7, 28)."
            ),
        )


@dataclass(frozen=True)
class DynamicMotorConfig:
    """Level-3 dynamic 0702 motor/ESC response & voltage-scaling config (PRD Section 17.4).

    Every dynamic parameter is explicitly marked `status = estimated` until measured
    on a physical Air65 II thrust-stand / Blackbox RPM step-response test (Phase 8).
    """

    tau_up_s: float = 0.018  # 18 ms spin-up time constant (estimated 0702 + 31mm prop)
    tau_down_s: float = 0.032  # 32 ms aerodynamic coast-down time constant (estimated)
    voltage_compensation: bool = True
    min_voltage_scale: float = 0.40
    max_voltage_scale: float = 1.15
    default_kq_n_m_per_rad_s2: float = ESTIMATED_KQ_N_M_PER_RAD_S2
    # Bell + propeller spin inertia. Consistent with tau_up near hover through
    # J = tau * (Ke^2 / R + 2 * kQ * omega); sets yaw reaction and gyroscopic torque.
    rotor_inertia_kg_m2: float = 8.0e-9
    status: ProvenanceStatus = ProvenanceStatus.ESTIMATED
    notes: str = (
        "Provisional Level-3 motor spin-up/spin-down lag, rotor inertia, 1S battery voltage "
        "sag scaling, and reaction torque coefficient with status='estimated'; calibrate from "
        "real 0702 DShot step-response RPM logs in Phase 8."
    )

    def __post_init__(self) -> None:
        if self.tau_up_s <= 0.0 or self.tau_down_s <= 0.0:
            raise ValueError(
                f"Motor time constants must be positive, got tau_up_s={self.tau_up_s}, tau_down_s={self.tau_down_s}."
            )
        if not (0.0 < self.min_voltage_scale <= self.max_voltage_scale):
            raise ValueError("Invalid voltage scaling bounds.")
        if self.default_kq_n_m_per_rad_s2 < 0.0:
            raise ValueError("default_kq_n_m_per_rad_s2 must be non-negative.")
        if self.rotor_inertia_kg_m2 < 0.0:
            raise ValueError("rotor_inertia_kg_m2 must be non-negative.")


class DynamicMotorBank:
    """Level-3 4-motor dynamic propulsion bank with rotor lag and 1S voltage-sag scaling.

    - Exact exponential integration of asymmetric first-order rotor inertia (`tau_up`, `tau_down`).
    - Steady-state speed scales linearly with `V_batt / V_bench_ref`.
    - Aerodynamic thrust is a strictly causal, monotonic function `T(omega)` of instantaneous
      rotor speed ONLY: piecewise-linear in `omega^2` through the vendor bench knots and
      quadratic outside them. In steady state at `V_batt == V_bench` it reproduces the static
      bench thrust to machine precision over the whole measured 20%-100% domain.
    - Bench rows whose RPM contradicts their own thrust are repaired for speed only. Champion
      reports 5,602 RPM at 20 % throttle, implying 6.7x the kT of all 26 other rows, while its
      thrust follows the curve. Using that RPM verbatim lost up to 85 % of thrust between 20 %
      and 30 % throttle, right below hover (29.5 %). The raw CSV is never modified.
    - Supply current is the bench steady-state current plus the DC-motor transient term
      `duty * Ke * (omega_ss - omega) / R`, so spin-up draws inrush current. Regenerative
      braking is not credited to the battery.
    """

    #: Rows whose `T / omega^2` differs from the fitted kT by more than this factor are repaired.
    RPM_OUTLIER_FACTOR: float = 2.0

    def __init__(
        self,
        lookup: StaticMotorLookup,
        config: DynamicMotorConfig | None = None,
    ) -> None:
        self.lookup = lookup
        self.config = config or DynamicMotorConfig()

        # Causal T(omega) table from every bench row whose RPM is consistent with its thrust
        kt_ref = lookup.fit_static_kt(min_throttle_pct=30).kt_n_per_rad_s2
        outlier = self.RPM_OUTLIER_FACTOR
        curve_rows = sorted(
            (
                r
                for r in lookup.raw_rows
                if 1.0 / outlier < r.thrust_n / (kt_ref * r.omega_rad_s**2) < outlier
            ),
            key=lambda r: r.omega_rad_s,
        )
        self._curve_w2: tuple[float, ...] = tuple(r.omega_rad_s * r.omega_rad_s for r in curve_rows)
        self._curve_t: tuple[float, ...] = tuple(r.thrust_n for r in curve_rows)
        self._curve_n: int = len(curve_rows)
        self._kt_low: float = self._curve_t[0] / self._curve_w2[0]
        self._kt_high: float = self._curve_t[-1] / self._curve_w2[-1]

        # Brushless-DC identification. R is lumped (winding + ESC + leads) and follows from
        # the 100 % row, where duty = 1: V = Ke * omega + R * I.
        ke = 60.0 / (2.0 * math.pi * lookup.kv)
        top = lookup.raw_rows[-1]
        self.lumped_resistance_ohm: float = (top.voltage_v - ke * top.omega_rad_s) / top.current_a
        res = self.lumped_resistance_ohm

        # Per-knot (omega^2, current, voltage, transient conductance duty * Ke / R). Speed is
        # interpolated in omega^2 so steady thrust equals the static lookup between knots too.
        knots: list[tuple[float, float, float, float]] = [(0.0, 0.0, lookup.raw_rows[0].voltage_v, 0.0)]
        for row in lookup.raw_rows:
            omega = row.omega_rad_s
            if row not in curve_rows:
                omega = math.sqrt(row.thrust_n / self._kt_low)
            emf = ke * omega
            power = row.voltage_v * row.current_a
            motor_current = (math.sqrt(emf * emf + 4.0 * res * power) - emf) / (2.0 * res)
            duty = (emf + res * motor_current) / row.voltage_v
            knots.append((omega * omega, row.current_a, row.voltage_v, duty * ke / res))
        self._knot_cmd: tuple[float, ...] = (
            0.0,
            *(r.bench_throttle_pct / INTERIM_LINEAR_ADAPTER_SCALE for r in lookup.raw_rows),
        )
        self._knots = tuple(knots)

        self._omegas: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._cached_commands: tuple[float, ...] | None = None
        self._cached_points: tuple[tuple[float, float, float, float], ...] = ()
        self._alpha_cache: dict[float, tuple[float, float]] = {}
        #: Mean rotor accelerations over the last step [rad/s^2].
        self.omega_dots_rad_s2: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        #: d(total supply current)/d(battery voltage) at the last step [A/V].
        self.current_slope_a_per_v: float = 0.0

    def thrust_from_omega(self, omega_rad_s: float) -> float:
        """Evaluate strictly causal, monotonic aerodynamic thrust [N] from rotor speed [rad/s]."""
        if omega_rad_s <= 0.0:
            return 0.0
        w2 = omega_rad_s * omega_rad_s
        w2_tbl = self._curve_w2
        t_tbl = self._curve_t
        if w2 <= w2_tbl[0]:
            return self._kt_low * w2
        n = self._curve_n
        if w2 >= w2_tbl[n - 1]:
            return self._kt_high * w2
        for i in range(n - 1):
            w2_hi = w2_tbl[i + 1]
            if w2 <= w2_hi:
                w2_lo = w2_tbl[i]
                frac = (w2 - w2_lo) / (w2_hi - w2_lo)
                return t_tbl[i] + frac * (t_tbl[i + 1] - t_tbl[i])
        return self._kt_high * w2

    def _operating_point(
        self, command: float, allow_low: bool
    ) -> tuple[float, float, float, float]:
        """Interpolate `(omega, current, voltage, transient conductance)` at a motor command."""
        cmds = self._knot_cmd
        if not (0.0 <= command <= 1.0):
            raise ValueError(f"motor_command must be within [0.0, 1.0], got {command!r}.")
        if command < cmds[1] and not allow_low:
            raise OutOfDomainError(f"motor_command={command:.4f} is below the measured bench domain.")
        i = 1
        while i < len(cmds) - 1 and command > cmds[i]:
            i += 1
        frac = min(1.0, (command - cmds[i - 1]) / (cmds[i] - cmds[i - 1]))
        lo, hi = self._knots[i - 1], self._knots[i]
        # Below the first measured row, speed (not omega^2) ramps linearly from standstill.
        omega = frac * math.sqrt(hi[0]) if i == 1 else math.sqrt(lo[0] + frac * (hi[0] - lo[0]))
        return (
            omega,
            lo[1] + frac * (hi[1] - lo[1]),
            lo[2] + frac * (hi[2] - lo[2]),
            lo[3] + frac * (hi[3] - lo[3]),
        )

    @property
    def omegas_rad_s(self) -> tuple[float, float, float, float]:
        return (self._omegas[0], self._omegas[1], self._omegas[2], self._omegas[3])

    def reset(
        self,
        initial_omega_rad_s: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    ) -> None:
        self._omegas = [max(0.0, float(w)) for w in initial_omega_rad_s]
        self.omega_dots_rad_s2 = (0.0, 0.0, 0.0, 0.0)
        self.current_slope_a_per_v = 0.0

    def step(
        self,
        motor_commands: tuple[float, float, float, float],
        *,
        battery_voltage_v: float,
        dt_s: float,
        allow_low_throttle_extrapolation: bool = True,
    ) -> tuple[
        tuple[float, float, float, float],
        tuple[float, float, float, float],
        float,
    ]:
        """Advance all 4 rotor speeds by `dt_s` and return `(thrusts_n, omegas_rad_s, total_current_a)`."""
        if dt_s < 0.0:
            raise ValueError(f"dt_s must be non-negative, got {dt_s!r}.")

        cfg = self.config
        if motor_commands != self._cached_commands:
            self._cached_points = tuple(
                self._operating_point(c, allow_low_throttle_extrapolation) for c in motor_commands
            )
            self._cached_commands = tuple(motor_commands)
        alphas = self._alpha_cache.get(dt_s)
        if alphas is None:
            alphas = (-math.expm1(-dt_s / cfg.tau_up_s), -math.expm1(-dt_s / cfg.tau_down_s))
            if len(self._alpha_cache) < 64:
                self._alpha_cache[dt_s] = alphas
        alpha_up, alpha_dn = alphas
        v_batt = max(0.0, battery_voltage_v)
        v_min, v_max = cfg.min_voltage_scale, cfg.max_voltage_scale
        compensate = cfg.voltage_compensation

        omegas = self._omegas
        thrusts = []
        w_new_all = []
        dots = []
        total_i = 0.0
        slope = 0.0
        for (w_ss, i_ss, v_ref, g_transient), w_prev in zip(self._cached_points, omegas):
            v_ratio = 1.0
            sensitivity = 0.0
            if compensate:
                v_ratio = v_batt / v_ref
                sensitivity = 1.0 / v_ref
                if v_ratio < v_min:
                    v_ratio, sensitivity = v_min, 0.0
                elif v_ratio > v_max:
                    v_ratio, sensitivity = v_max, 0.0

            w_target = w_ss * v_ratio
            delta = (alpha_up if w_target >= w_prev else alpha_dn) * (w_target - w_prev)
            w_new = w_prev + delta
            w_new_all.append(w_new)
            dots.append(delta / dt_s if dt_s > 0.0 else 0.0)
            thrusts.append(self.thrust_from_omega(w_new))
            # At fixed duty, omega ~ V and shaft power ~ omega^3, hence steady current ~ V^2.
            current = i_ss * v_ratio * v_ratio + g_transient * (w_target - w_new)
            if current > 0.0:
                total_i += current
                slope += sensitivity * (2.0 * i_ss * v_ratio + g_transient * w_ss)

        self._omegas = w_new_all
        self.omega_dots_rad_s2 = tuple(dots)  # type: ignore[assignment]
        self.current_slope_a_per_v = slope
        return tuple(thrusts), tuple(w_new_all), total_i  # type: ignore[return-value]
