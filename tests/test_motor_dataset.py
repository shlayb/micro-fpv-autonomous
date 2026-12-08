"""Phase 0 tests verifying exact transcription and integrity of motor_bench_0702_2026.csv."""

from __future__ import annotations

from pathlib import Path

import pytest

from air65sim.data.dataset import (
    CANONICAL_CSV_COLUMNS,
    CANONICAL_LOAD_CHART_URL,
    load_motor_bench_csv,
    validate_motor_bench_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "reference_data" / "motor_bench_0702_2026.csv"

# Canonical Section 7.2 / 7.3 / 7.4 tables transcribed from PROMPT_AND_PRD.md (v0.2-draft)
PRD_SECTION_7_TABLES: list[tuple[str, int, int, float, float, float, float, float, int]] = [
    # (variant, kv, throttle_pct, V, I, thrust_gf, eff_gf_per_w, power_w, rpm)
    ("champion", 36000, 20, 3.92, 0.74, 2.0, 0.69, 2.90, 5602),
    ("champion", 36000, 30, 3.92, 1.15, 6.4, 1.42, 4.51, 25866),
    ("champion", 36000, 40, 3.91, 1.93, 11.0, 1.46, 7.54, 33792),
    ("champion", 36000, 50, 3.90, 2.75, 15.7, 1.46, 10.72, 40248),
    ("champion", 36000, 60, 3.89, 3.48, 20.6, 1.52, 13.53, 45775),
    ("champion", 36000, 70, 3.88, 4.24, 25.5, 1.55, 16.43, 51074),
    ("champion", 36000, 80, 3.87, 5.13, 30.5, 1.54, 19.83, 55825),
    ("champion", 36000, 90, 3.85, 6.03, 34.8, 1.50, 23.21, 59947),
    ("champion", 36000, 100, 3.84, 7.17, 39.3, 1.43, 27.53, 63597),
    ("racing", 30000, 20, 3.93, 0.42, 1.8, 1.09, 1.65, 14757),
    ("racing", 30000, 30, 3.92, 1.01, 5.1, 1.28, 3.97, 23541),
    ("racing", 30000, 40, 3.91, 1.71, 9.3, 1.39, 6.69, 31298),
    ("racing", 30000, 50, 3.90, 2.39, 13.5, 1.45, 9.32, 37570),
    ("racing", 30000, 60, 3.89, 3.01, 17.9, 1.53, 11.70, 43046),
    ("racing", 30000, 70, 3.89, 3.62, 22.0, 1.56, 14.07, 47557),
    ("racing", 30000, 80, 3.88, 4.35, 26.8, 1.59, 16.85, 52514),
    ("racing", 30000, 90, 3.88, 5.07, 31.3, 1.60, 19.60, 56887),
    ("racing", 30000, 100, 3.86, 6.03, 35.7, 1.54, 23.23, 60394),
    ("freestyle", 25000, 20, 3.93, 0.21, 1.1, 1.36, 0.81, 12534),
    ("freestyle", 25000, 30, 3.93, 0.57, 3.5, 1.57, 2.23, 20705),
    ("freestyle", 25000, 40, 3.92, 0.97, 6.5, 1.70, 3.82, 27855),
    ("freestyle", 25000, 50, 3.92, 1.43, 10.4, 1.86, 5.58, 33787),
    ("freestyle", 25000, 60, 3.91, 1.84, 14.3, 1.98, 7.21, 38905),
    ("freestyle", 25000, 70, 3.91, 2.24, 17.7, 2.02, 8.76, 43233),
    ("freestyle", 25000, 80, 3.90, 2.68, 21.4, 2.05, 10.45, 47380),
    ("freestyle", 25000, 90, 3.89, 3.19, 25.2, 2.03, 12.40, 51113),
    ("freestyle", 25000, 100, 3.88, 3.86, 28.8, 1.92, 15.01, 54755),
]


def test_csv_row_count_and_validation_report() -> None:
    report = validate_motor_bench_dataset(CSV_PATH)
    assert report.is_valid, f"Dataset validation failed: {report.errors}"
    assert report.total_rows == 27
    assert report.rows_per_variant == {"champion": 9, "racing": 9, "freestyle": 9}
    assert report.columns_match_canonical
    assert report.all_urls_match_canonical
    assert report.all_bench_propellers == ("GF1207_3B",)

    codes = {note.code for note in report.audit_notes}
    assert "LOW_THROTTLE_RPM_ANOMALY" in codes
    assert "SPEC_VS_BENCH_POWER_DIFF" in codes
    assert "FREESTYLE_BENCH_PROP_MISMATCH" in codes


def test_csv_matches_prd_section_7_tables_verbatim() -> None:
    rows = load_motor_bench_csv(CSV_PATH)
    assert len(rows) == len(PRD_SECTION_7_TABLES) == 27

    for row, expected in zip(rows, PRD_SECTION_7_TABLES, strict=True):
        (
            variant,
            kv,
            throttle,
            voltage_v,
            current_a,
            thrust_gf,
            eff,
            power_w,
            rpm,
        ) = expected
        assert row.motor_variant == variant
        assert row.kv == kv
        assert row.bench_propeller == "GF1207_3B"
        assert row.bench_throttle_pct == throttle
        assert row.voltage_v == pytest.approx(voltage_v, abs=1e-9)
        assert row.current_a == pytest.approx(current_a, abs=1e-9)
        assert row.thrust_gf == pytest.approx(thrust_gf, abs=1e-9)
        assert row.efficiency_gf_per_w == pytest.approx(eff, abs=1e-9)
        assert row.input_power_w == pytest.approx(power_w, abs=1e-9)
        assert row.rpm == rpm
        assert row.source_url == CANONICAL_LOAD_CHART_URL
        assert row.source_status == "vendor_test_sample"


def test_champion_twr_arithmetic_cross_check() -> None:
    rows = load_motor_bench_csv(CSV_PATH)
    champ_100 = next(
        r for r in rows if r.motor_variant == "champion" and r.bench_throttle_pct == 100
    )
    total_static_thrust_gf = 4.0 * champ_100.thrust_gf
    auw_g = 16.6 + 8.2
    twr = total_static_thrust_gf / auw_g
    assert total_static_thrust_gf == pytest.approx(157.2, abs=1e-9)
    assert auw_g == pytest.approx(24.8, abs=1e-9)
    assert twr == pytest.approx(6.3387096774, rel=1e-6)


def test_csv_header_has_exactly_12_canonical_columns() -> None:
    first_line = CSV_PATH.read_text(encoding="utf-8").splitlines()[0]
    assert tuple(first_line.split(",")) == CANONICAL_CSV_COLUMNS
    assert len(CANONICAL_CSV_COLUMNS) == 12
