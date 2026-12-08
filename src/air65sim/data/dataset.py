"""Raw motor bench CSV loader and Phase 0 integrity validator.

This module ONLY loads, validates, and audits the raw 27-point vendor bench table
(`reference_data/motor_bench_0702_2026.csv`). Static interpolation and propulsion
runtime lookup belong to Phase 1 (`src/air65sim/physics/motor.py`) and are
intentionally NOT implemented here.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from air65sim.data.units import gf_to_newtons, rpm_to_rad_s

CANONICAL_CSV_COLUMNS: tuple[str, ...] = (
    "motor_variant",
    "kv",
    "bench_propeller",
    "bench_throttle_pct",
    "voltage_v",
    "current_a",
    "thrust_gf",
    "efficiency_gf_per_w",
    "input_power_w",
    "rpm",
    "source_url",
    "source_status",
)

CANONICAL_LOAD_CHART_URL: str = (
    "https://cdn.shopify.com/s/files/1/1778/6615/files/"
    "0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827"
)

EXPECTED_VARIANTS: dict[str, int] = {
    "champion": 36000,
    "racing": 30000,
    "freestyle": 25000,
}

EXPECTED_THROTTLE_GRID: tuple[int, ...] = (20, 30, 40, 50, 60, 70, 80, 90, 100)


class MotorBenchRow(BaseModel):
    """Single validated row of the raw BETAFPV 0702 (2026) bench CSV."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    motor_variant: Literal["champion", "racing", "freestyle"]
    kv: int = Field(..., gt=0)
    bench_propeller: str = Field(..., min_length=1)
    bench_throttle_pct: int = Field(..., ge=0, le=100)
    voltage_v: float = Field(..., gt=0.0)
    current_a: float = Field(..., gt=0.0)
    thrust_gf: float = Field(..., gt=0.0)
    efficiency_gf_per_w: float = Field(..., gt=0.0)
    input_power_w: float = Field(..., gt=0.0)
    rpm: int = Field(..., gt=0)
    source_url: str = Field(..., min_length=1)
    source_status: Literal["vendor_test_sample"]

    @property
    def thrust_n(self) -> float:
        """Thrust converted to SI Newtons at boundary (raw gf preserved in thrust_gf)."""
        return gf_to_newtons(self.thrust_gf)

    @property
    def omega_rad_s(self) -> float:
        """Angular velocity converted to SI rad/s at boundary (raw RPM preserved in rpm)."""
        return rpm_to_rad_s(self.rpm)


@dataclass(frozen=True)
class RowAuditNote:
    """Non-fatal data quality / transcription observation on a raw bench row."""

    motor_variant: str
    bench_throttle_pct: int
    code: str
    message: str


@dataclass(frozen=True)
class DatasetValidationReport:
    """Summary returned by Phase 0 raw CSV integrity validation."""

    csv_path: Path
    total_rows: int
    rows_per_variant: dict[str, int]
    columns_match_canonical: bool
    all_urls_match_canonical: bool
    all_bench_propellers: tuple[str, ...]
    max_power_residual_w: float
    max_power_residual_pct: float
    max_efficiency_residual_gf_per_w: float
    errors: list[str] = field(default_factory=list)
    audit_notes: list[RowAuditNote] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """True when zero schema or structural integrity errors were detected."""
        return len(self.errors) == 0


def load_motor_bench_csv(csv_path: str | Path) -> list[MotorBenchRow]:
    """Load and schema-validate every row from reference_data/motor_bench_0702_2026.csv."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Motor bench CSV not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Motor bench CSV is empty: {path}")
        if tuple(reader.fieldnames) != CANONICAL_CSV_COLUMNS:
            raise ValueError(
                "Motor bench CSV header mismatch.\n"
                f"Expected: {CANONICAL_CSV_COLUMNS}\n"
                f"Actual:   {tuple(reader.fieldnames)}"
            )

        rows: list[MotorBenchRow] = []
        for line_num, raw_row in enumerate(reader, start=2):
            if None in raw_row or any(v is None for v in raw_row.values()):
                raise ValueError(
                    f"Malformed CSV row at line {line_num}: column count does not match header."
                )
            rows.append(MotorBenchRow.model_validate(raw_row))

    return rows


def validate_motor_bench_dataset(csv_path: str | Path) -> DatasetValidationReport:
    """Perform full Phase 0 integrity and audit checks on the 27-point bench CSV."""
    path = Path(csv_path)
    errors: list[str] = []
    audit_notes: list[RowAuditNote] = []

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = tuple(reader.fieldnames or ())
    columns_match = header == CANONICAL_CSV_COLUMNS
    if not columns_match:
        errors.append(
            f"Header mismatch: expected {CANONICAL_CSV_COLUMNS}, got {header}"
        )

    rows = load_motor_bench_csv(path)
    total_rows = len(rows)
    if total_rows != 27:
        errors.append(f"Expected 27 datapoints (9 per variant), got {total_rows}.")

    by_variant: dict[str, list[MotorBenchRow]] = {v: [] for v in EXPECTED_VARIANTS}
    for row in rows:
        by_variant[row.motor_variant].append(row)

    rows_per_variant = {v: len(v_rows) for v, v_rows in by_variant.items()}
    all_urls_match = all(r.source_url == CANONICAL_LOAD_CHART_URL for r in rows)
    if not all_urls_match:
        errors.append("One or more rows do not match the canonical BETAFPV load chart URL.")

    all_props = tuple(sorted({r.bench_propeller for r in rows}))
    if all_props != ("GF1207_3B",):
        errors.append(
            f"Expected all bench rows to use bench_propeller='GF1207_3B', got {all_props}."
        )

    max_power_res_w = 0.0
    max_power_res_pct = 0.0
    max_eff_res = 0.0

    for variant, expected_kv in EXPECTED_VARIANTS.items():
        v_rows = by_variant[variant]
        if len(v_rows) != 9:
            errors.append(f"Variant '{variant}' has {len(v_rows)} rows; expected 9.")
            continue

        throttles = tuple(r.bench_throttle_pct for r in v_rows)
        if throttles != EXPECTED_THROTTLE_GRID:
            errors.append(
                f"Variant '{variant}' throttle grid {throttles} != {EXPECTED_THROTTLE_GRID}."
            )

        for idx, row in enumerate(v_rows):
            if row.kv != expected_kv:
                errors.append(
                    f"Variant '{variant}' row {row.bench_throttle_pct}% has kv={row.kv}, expected {expected_kv}."
                )

            # Monotonicity checks within each variant (raw vendor data is strictly increasing in I, T, P, RPM; non-increasing in V)
            if idx > 0:
                prev = v_rows[idx - 1]
                if row.voltage_v > prev.voltage_v:
                    errors.append(
                        f"{variant} voltage increased from {prev.voltage_v} V to {row.voltage_v} V "
                        f"at {row.bench_throttle_pct}%."
                    )
                if row.current_a <= prev.current_a:
                    errors.append(
                        f"{variant} current not strictly increasing at {row.bench_throttle_pct}%."
                    )
                if row.thrust_gf <= prev.thrust_gf:
                    errors.append(
                        f"{variant} thrust not strictly increasing at {row.bench_throttle_pct}%."
                    )
                if row.input_power_w <= prev.input_power_w:
                    errors.append(
                        f"{variant} input power not strictly increasing at {row.bench_throttle_pct}%."
                    )
                if row.rpm <= prev.rpm:
                    errors.append(
                        f"{variant} RPM not strictly increasing at {row.bench_throttle_pct}%."
                    )

            # Audit V*I vs input_power_w and thrust/power vs efficiency (informational, NOT overwriting raw data)
            vi_power = row.voltage_v * row.current_a
            power_res = abs(vi_power - row.input_power_w)
            power_res_pct = 100.0 * power_res / row.input_power_w
            max_power_res_w = max(max_power_res_w, power_res)
            max_power_res_pct = max(max_power_res_pct, power_res_pct)
            if power_res_pct > 1.0:
                audit_notes.append(
                    RowAuditNote(
                        motor_variant=variant,
                        bench_throttle_pct=row.bench_throttle_pct,
                        code="POWER_VI_ROUNDING_DIFF",
                        message=(
                            f"V*I={vi_power:.4f} W differs from reported input_power_w="
                            f"{row.input_power_w:.2f} W by {power_res_pct:.2f}% "
                            "(expected from rounded vendor chart averages; raw value preserved)."
                        ),
                    )
                )

            calc_eff = row.thrust_gf / row.input_power_w
            eff_res = abs(calc_eff - row.efficiency_gf_per_w)
            max_eff_res = max(max_eff_res, eff_res)
            if eff_res > 0.02:
                audit_notes.append(
                    RowAuditNote(
                        motor_variant=variant,
                        bench_throttle_pct=row.bench_throttle_pct,
                        code="EFFICIENCY_RATIO_DIFF",
                        message=(
                            f"thrust_gf/input_power_w={calc_eff:.4f} gf/W differs from reported "
                            f"efficiency_gf_per_w={row.efficiency_gf_per_w:.2f} gf/W by {eff_res:.4f}."
                        ),
                    )
                )

    # Cross-variant anomaly audit: Champion 20% RPM (5,602) vs Racing 20% (14,757) & Freestyle 20% (12,534)
    if by_variant["champion"] and by_variant["racing"]:
        champ_20 = by_variant["champion"][0]
        racing_20 = by_variant["racing"][0]
        if champ_20.rpm < racing_20.rpm and champ_20.thrust_gf > racing_20.thrust_gf:
            audit_notes.append(
                RowAuditNote(
                    motor_variant="champion",
                    bench_throttle_pct=champ_20.bench_throttle_pct,
                    code="LOW_THROTTLE_RPM_ANOMALY",
                    message=(
                        f"Champion 20% reports {champ_20.rpm} RPM with {champ_20.thrust_gf} gf, "
                        f"lower RPM than Racing 20% ({racing_20.rpm} RPM, {racing_20.thrust_gf} gf) "
                        "despite higher KV and higher thrust. Preserved verbatim from vendor chart; "
                        "explains why PRD Section 7.6 fits kT over 30-100% only."
                    ),
                )
            )

    # Racing 100% power discrepancy vs PRD Section 7.1 spec table (23.23 W bench vs 23.30 W spec)
    if by_variant["racing"]:
        racing_100 = by_variant["racing"][-1]
        if abs(racing_100.input_power_w - 23.30) > 1e-6:
            audit_notes.append(
                RowAuditNote(
                    motor_variant="racing",
                    bench_throttle_pct=100,
                    code="SPEC_VS_BENCH_POWER_DIFF",
                    message=(
                        f"Racing 100% bench input_power_w={racing_100.input_power_w:.2f} W "
                        "(V*I=23.28 W) differs slightly from Section 7.1 product spec max power (23.30 W). "
                        "Raw bench value preserved."
                    ),
                )
            )

    # Freestyle stock propeller mismatch reminder
    audit_notes.append(
        RowAuditNote(
            motor_variant="freestyle",
            bench_throttle_pct=100,
            code="FREESTYLE_BENCH_PROP_MISMATCH",
            message=(
                "Freestyle bench rows use GF1207_3B, whereas Air65 II Freestyle ships with "
                "GF1219S 3-blade. Never treat these rows as the stock Freestyle system curve."
            ),
        )
    )

    return DatasetValidationReport(
        csv_path=path,
        total_rows=total_rows,
        rows_per_variant=rows_per_variant,
        columns_match_canonical=columns_match,
        all_urls_match_canonical=all_urls_match,
        all_bench_propellers=all_props,
        max_power_residual_w=max_power_res_w,
        max_power_residual_pct=max_power_res_pct,
        max_efficiency_residual_gf_per_w=max_eff_res,
        errors=errors,
        audit_notes=audit_notes,
    )
