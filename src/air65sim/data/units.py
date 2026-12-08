"""Exact SI unit conversion utilities (Phase 0).

All core physics equations operate strictly in SI units (kg, m, s, N, N*m, rad, rad/s).
Raw vendor datasets preserve their published units (g, gf, mm, RPM, mAh, deg, us)
and are converted ONLY at model boundaries through these functions.
"""

from __future__ import annotations

import math

# Standard gravity per ISO 80000-3 / NIST / PRD Section 7.6
STANDARD_GRAVITY_M_S2: float = 9.80665

_GF_TO_N: float = STANDARD_GRAVITY_M_S2 * 1e-3  # 0.00980665 N/gf
_RPM_TO_RAD_S: float = (2.0 * math.pi) / 60.0


def gf_to_newtons(thrust_gf: float) -> float:
    """Convert gram-force (gf) to Newtons (N): T_N = thrust_gf * 0.00980665."""
    return float(thrust_gf) * _GF_TO_N


def newtons_to_gf(force_n: float) -> float:
    """Convert Newtons (N) to gram-force (gf)."""
    return float(force_n) / _GF_TO_N


def rpm_to_rad_s(rpm: float) -> float:
    """Convert revolutions per minute (RPM) to radians per second (rad/s)."""
    return float(rpm) * _RPM_TO_RAD_S


def rad_s_to_rpm(omega_rad_s: float) -> float:
    """Convert radians per second (rad/s) to revolutions per minute (RPM)."""
    return float(omega_rad_s) / _RPM_TO_RAD_S


def g_to_kg(mass_g: float) -> float:
    """Convert grams (g) to kilograms (kg)."""
    return float(mass_g) * 1e-3


def kg_to_g(mass_kg: float) -> float:
    """Convert kilograms (kg) to grams (g)."""
    return float(mass_kg) * 1e3


def mm_to_m(length_mm: float) -> float:
    """Convert millimeters (mm) to meters (m)."""
    return float(length_mm) * 1e-3


def m_to_mm(length_m: float) -> float:
    """Convert meters (m) to millimeters (mm)."""
    return float(length_m) * 1e3


def deg_to_rad(angle_deg: float) -> float:
    """Convert degrees to radians."""
    return math.radians(float(angle_deg))


def rad_to_deg(angle_rad: float) -> float:
    """Convert radians to degrees."""
    return math.degrees(float(angle_rad))


def mah_to_coulombs(capacity_mah: float) -> float:
    """Convert battery capacity in milliamp-hours (mAh) to Coulombs (A*s)."""
    return float(capacity_mah) * 3.6


def coulombs_to_mah(charge_c: float) -> float:
    """Convert electric charge in Coulombs (A*s) to milliamp-hours (mAh)."""
    return float(charge_c) / 3.6


def us_to_s(time_us: float) -> float:
    """Convert microseconds (us) to seconds (s)."""
    return float(time_us) * 1e-6


def s_to_us(time_s: float) -> float:
    """Convert seconds (s) to microseconds (us)."""
    return float(time_s) * 1e6
