"""Phase 4 tests for the baseline 1S LiHV Thevenin battery model (PRD Section 9 & FR-008)."""

from __future__ import annotations

from pathlib import Path

import pytest

from air65sim.data.provenance import ProvenanceStatus
from air65sim.physics.battery import TheveninBatteryConfig, TheveninBatteryModel
from air65sim.utils.config import load_vehicle_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_battery_config_inherits_vendor_specs_and_marks_thevenin_estimated() -> None:
    veh_cfg = load_vehicle_config(PROJECT_ROOT / "configs" / "vehicles" / "air65_champion.yaml")
    bcfg = TheveninBatteryConfig.from_vehicle_config(veh_cfg)

    assert bcfg.capacity_mah == pytest.approx(320.0)
    assert bcfg.max_voltage_v == pytest.approx(4.35)
    assert bcfg.storage_voltage_v == pytest.approx(3.85)
    assert bcfg.cell_count == 1
    assert bcfg.capacity_status == ProvenanceStatus.VENDOR_SPEC
    assert bcfg.electrical_model_status == ProvenanceStatus.ESTIMATED


def test_coulomb_counting_voltage_sag_polarization_and_recovery() -> None:
    cfg = TheveninBatteryConfig(
        capacity_mah=320.0,  # 1152 C
        r0_ohm=0.05,
        r1_ohm=0.03,
        c1_f=20.0,  # tau = 0.6 s
    )
    batt = TheveninBatteryModel(cfg)
    s0 = batt.reset(initial_soc=1.0)
    assert s0.soc == pytest.approx(1.0)
    assert s0.terminal_voltage_v == pytest.approx(4.35)

    # Apply 3.2 A for 36.0 s = 115.2 C = exact 10% of 1152 C -> SOC == 0.90
    for _ in range(360):
        s_load = batt.step(3.2, dt_s=0.1)
    assert s_load.soc == pytest.approx(0.90, rel=1e-9)
    # At steady state under 3.2 A: V_term = OCV(0.90) - 3.2 * (R0 + R1) = 4.15 - 3.2 * 0.08 = 3.894 V
    assert s_load.terminal_voltage_v == pytest.approx(4.15 - 3.2 * 0.08, abs=1e-4)

    # Remove load (I = 0): ohmic drop disappears immediately, polarization recovers toward OCV(0.90)
    s_imm = batt.step(0.0, dt_s=1e-4)
    assert s_imm.terminal_voltage_v > s_load.terminal_voltage_v
    assert s_imm.terminal_voltage_v < 4.15

    for _ in range(100):
        s_rest = batt.step(0.0, dt_s=0.1)
    assert s_rest.terminal_voltage_v == pytest.approx(4.15, abs=1e-4)


def test_low_voltage_warning_and_depletion() -> None:
    batt = TheveninBatteryModel()
    batt.reset(initial_soc=0.02)
    assert not batt.is_depleted

    # Heavy draw depletes remaining 2% SOC (~23 C)
    for _ in range(50):
        batt.step(10.0, dt_s=0.1)
    assert batt.is_low_voltage is True
    assert batt.is_depleted is True
    assert batt.state.soc == 0.0
