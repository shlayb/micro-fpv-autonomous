"""Phase 0 tests for exact SI unit conversions and PRD Section 7.6 kT cross-check."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from air65sim.data.dataset import load_motor_bench_csv
from air65sim.data.units import (
    STANDARD_GRAVITY_M_S2,
    coulombs_to_mah,
    deg_to_rad,
    g_to_kg,
    gf_to_newtons,
    kg_to_g,
    m_to_mm,
    mah_to_coulombs,
    mm_to_m,
    newtons_to_gf,
    rad_s_to_rpm,
    rad_to_deg,
    rpm_to_rad_s,
    s_to_us,
    us_to_s,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "reference_data" / "motor_bench_0702_2026.csv"


def test_gf_newton_conversions() -> None:
    assert gf_to_newtons(1.0) == pytest.approx(0.00980665, rel=1e-12)
    assert gf_to_newtons(1000.0) == pytest.approx(STANDARD_GRAVITY_M_S2, rel=1e-12)
    # Champion 100% static thrust: 39.3 gf -> 0.385401345 N
    assert gf_to_newtons(39.3) == pytest.approx(0.385401345, rel=1e-12)
    assert newtons_to_gf(gf_to_newtons(39.3)) == pytest.approx(39.3, rel=1e-12)


def test_rpm_rad_s_conversions() -> None:
    assert rpm_to_rad_s(60.0) == pytest.approx(2.0 * math.pi, rel=1e-12)
    assert rpm_to_rad_s(0.0) == 0.0
    # Champion 100% RPM: 63,597 RPM
    expected_omega = 63597.0 * 2.0 * math.pi / 60.0
    assert rpm_to_rad_s(63597.0) == pytest.approx(expected_omega, rel=1e-12)
    assert rad_s_to_rpm(rpm_to_rad_s(63597.0)) == pytest.approx(63597.0, rel=1e-12)


def test_mass_length_angle_charge_time_conversions() -> None:
    assert g_to_kg(24.8) == pytest.approx(0.0248, rel=1e-12)
    assert kg_to_g(g_to_kg(24.8)) == pytest.approx(24.8, rel=1e-12)

    assert mm_to_m(65.0) == pytest.approx(0.065, rel=1e-12)
    assert m_to_mm(mm_to_m(65.0)) == pytest.approx(65.0, rel=1e-12)

    assert deg_to_rad(-135.0) == pytest.approx(-3.0 * math.pi / 4.0, rel=1e-12)
    assert rad_to_deg(deg_to_rad(-135.0)) == pytest.approx(-135.0, rel=1e-12)

    # LAVA II 320 mAh = 0.32 Ah * 3600 s/h = 1152 C
    assert mah_to_coulombs(320.0) == pytest.approx(1152.0, rel=1e-12)
    assert coulombs_to_mah(1152.0) == pytest.approx(320.0, rel=1e-12)

    # 10,000 Hz physics step = 100 us = 1e-4 s
    assert us_to_s(100.0) == pytest.approx(1e-4, rel=1e-12)
    assert s_to_us(1e-4) == pytest.approx(100.0, rel=1e-12)


@pytest.mark.parametrize(
    ("variant", "expected_kt"),
    [
        ("champion", 8.7043e-9),
        ("racing", 8.6825e-9),
        ("freestyle", 8.5098e-9),
    ],
)
def test_prd_section_7_6_kt_ols_cross_check(variant: str, expected_kt: float) -> None:
    """Verify unit conversions + CSV transcription reproduce PRD Section 7.6 OLS kT fits."""
    rows = [
        r
        for r in load_motor_bench_csv(CSV_PATH)
        if r.motor_variant == variant and r.bench_throttle_pct >= 30
    ]
    assert len(rows) == 8

    omega_sq = np.array([r.omega_rad_s**2 for r in rows], dtype=np.float64)
    thrust_n = np.array([r.thrust_n for r in rows], dtype=np.float64)

    # Ordinary least squares through origin: kT = sum(omega^2 * T) / sum(omega^4)
    kt_fit = float(np.dot(omega_sq, thrust_n) / np.dot(omega_sq, omega_sq))
    assert kt_fit == pytest.approx(expected_kt, rel=1e-4)
