"""Phase 0 tests for YAML configuration schemas, Freestyle mismatch, timing, and CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from air65sim.app import main as app_main
from air65sim.data.provenance import ProvenanceStatus
from air65sim.utils.config import (
    VehicleConfig,
    load_app_config,
    load_controller_config,
    load_rl_config,
    load_simulation_config,
    load_source_registry,
    load_vehicle_config,
)
from air65sim.utils.reproducibility import seed_everything, write_config_snapshot

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_app_and_simulation_configs_validate() -> None:
    app_cfg = load_app_config(PROJECT_ROOT / "configs" / "app.yaml")
    assert app_cfg.prd_version == "0.2-draft"

    sim_cfg = load_simulation_config(PROJECT_ROOT / "configs" / "simulation.yaml")
    assert sim_cfg.headless is True
    assert sim_cfg.timing.physics_hz.value == 10000.0
    assert sim_cfg.timing.physics_hz.status == ProvenanceStatus.REVISED
    assert sim_cfg.timing.convergence_test_hz == [2000.0, 5000.0, 10000.0, 20000.0]
    assert 50.0 <= sim_cfg.timing.rl_action_hz <= 100.0
    assert sim_cfg.coordinates.world_frame == "ENU"
    assert sim_cfg.coordinates.body_frame == "FLU"
    assert sim_cfg.coordinates.quaternion_order == "wxyz"
    assert sim_cfg.coordinates.internal_units == "SI"


def test_all_three_vehicle_profiles_validate_and_preserve_unknowns() -> None:
    champ = load_vehicle_config(PROJECT_ROOT / "configs" / "vehicles" / "air65_champion.yaml")
    racing = load_vehicle_config(PROJECT_ROOT / "configs" / "vehicles" / "air65_racing.yaml")
    freestyle = load_vehicle_config(PROJECT_ROOT / "configs" / "vehicles" / "air65_freestyle.yaml")

    assert champ.vehicle.is_primary_baseline is True
    assert racing.vehicle.is_primary_baseline is False
    assert freestyle.vehicle.is_primary_baseline is False

    # Controller loop rate is per-vehicle configurable and status derived+assumed
    for cfg in (champ, racing, freestyle):
        assert cfg.flight_controller.controller_loop_hz.value == 4000.0
        assert cfg.flight_controller.controller_loop_hz.status == ProvenanceStatus.DERIVED_ASSUMED
        assert cfg.propulsion.thrust_dataset.command_to_bench_adapter.status == ProvenanceStatus.ESTIMATED
        assert cfg.propulsion.thrust_dataset.command_to_bench_adapter.mapping_type == "linear_interim"

        # Unknown physical parameters MUST remain unknown (None)
        assert cfg.mass.motor_single_g.status == ProvenanceStatus.UNKNOWN
        assert cfg.mass.motor_single_g.value is None
        assert cfg.inertia_and_cg.cg_body_m.status == ProvenanceStatus.UNKNOWN
        assert cfg.inertia_and_cg.inertia_diag_kg_m2.status == ProvenanceStatus.UNKNOWN
        assert cfg.propulsion.propeller.torque_coeff_kq.status == ProvenanceStatus.UNKNOWN
        assert cfg.propulsion.motor.rise_time_s.status == ProvenanceStatus.UNKNOWN
        assert cfg.battery.ocv_vs_soc_curve.status == ProvenanceStatus.UNKNOWN
        assert cfg.battery.internal_resistance_ohm.status == ProvenanceStatus.UNKNOWN
        assert cfg.frame.vendor_thrust_claim_applied is False

    # Champion & Racing match GF1207_3B; Freestyle explicitly flags GF1207 vs GF1219S mismatch
    assert champ.propulsion.thrust_dataset.propeller_matches_stock is True
    assert racing.propulsion.thrust_dataset.propeller_matches_stock is True
    assert freestyle.propulsion.propeller.stock_code == "GF1219S_3B"
    assert freestyle.propulsion.thrust_dataset.bench_propeller == "GF1207_3B"
    assert freestyle.propulsion.thrust_dataset.propeller_matches_stock is False
    assert freestyle.propulsion.thrust_dataset.propeller_mismatch_warning is not None
    assert "GF1219S" in freestyle.propulsion.thrust_dataset.propeller_mismatch_warning
    assert "GF1207" in freestyle.propulsion.thrust_dataset.propeller_mismatch_warning
    assert freestyle.propulsion.twr_cross_check.computed_static_bench_twr.is_unknown()


def test_freestyle_schema_rejects_hiding_propeller_mismatch() -> None:
    raw = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "vehicles" / "air65_freestyle.yaml").read_text(encoding="utf-8")
    )
    raw["propulsion"]["thrust_dataset"]["propeller_matches_stock"] = True
    with pytest.raises(ValidationError, match="Inconsistent propeller_matches_stock"):
        VehicleConfig.model_validate(raw)


def test_controller_loop_hz_is_per_vehicle_configurable() -> None:
    raw = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "vehicles" / "air65_champion.yaml").read_text(encoding="utf-8")
    )
    raw["flight_controller"]["active_gyro_variant"]["value"] = "BMI270"
    raw["flight_controller"]["gyro_odr_hz"]["value"] = 3200.0
    raw["flight_controller"]["controller_loop_hz"]["value"] = 1600.0
    cfg = VehicleConfig.model_validate(raw)
    assert cfg.flight_controller.active_gyro_variant.value == "BMI270"
    assert cfg.flight_controller.controller_loop_hz.value == 1600.0


def test_controller_and_rl_configs_validate() -> None:
    for variant in ("air65_champion", "air65_racing", "air65_freestyle"):
        ctrl = load_controller_config(PROJECT_ROOT / "configs" / "controller" / f"{variant}.yaml")
        assert ctrl.implementation_label == "betaflight-inspired"
        assert ctrl.is_bit_exact_betaflight is False
        assert ctrl.rc_input.convention == "rc_standard_1000_2000_us"
        assert ctrl.rc_input.min_us == 1000.0
        assert ctrl.rc_input.center_us == 1500.0
        assert ctrl.rc_input.max_us == 2000.0
        if variant == "air65_champion":
            # Phase 3 provisional SI-scaled Python tuning is explicitly estimated & separate from CLI 33/57/21
            assert ctrl.python_tuning.roll_kp.status == ProvenanceStatus.ESTIMATED
            assert ctrl.python_tuning.roll_kp.value is not None
            assert ctrl.python_tuning.roll_kp.value < 1.0  # SI-scaled, never raw CLI 33
        else:
            assert ctrl.python_tuning.roll_kp.is_unknown()

    for rl_file in ("ppo_rate_control.yaml", "ppo_gate_navigation.yaml"):
        rl = load_rl_config(PROJECT_ROOT / "configs" / "rl" / rl_file)
        assert rl.algorithm == "PPO"
        assert rl.headless_required is True
        assert rl.action_space.space_type == "Box"
        assert rl.action_space.low == -1.0
        assert rl.action_space.high == 1.0
        assert rl.action_space.shape == (4,)
        assert rl.action_space.rc_mapping_convention == "rc_standard_1000_2000_us"


def test_reference_data_yaml_files_parse() -> None:
    sources = load_source_registry(PROJECT_ROOT / "reference_data" / "sources.yaml")
    assert len(sources["hardware_sources"]) >= 11
    for ref_file in (
        "battery_reference.yaml",
        "airframe_reference.yaml",
        "camera_reference_c03.yaml",
        "controller_reference_champion.yaml",
    ):
        parsed = yaml.safe_load((PROJECT_ROOT / "reference_data" / ref_file).read_text(encoding="utf-8"))
        assert isinstance(parsed, dict)


def test_reproducibility_and_phase0_cli_smoke(tmp_path: Path) -> None:
    rng1 = seed_everything(123)
    draw1 = rng1.random(5)
    rng2 = seed_everything(123)
    draw2 = rng2.random(5)
    assert (draw1 == draw2).all()

    sim_cfg = load_simulation_config(PROJECT_ROOT / "configs" / "simulation.yaml")
    snap_path = write_config_snapshot(
        tmp_path / "snapshot.json",
        seed=123,
        configs={"simulation": sim_cfg},
    )
    assert snap_path.is_file()

    for vehicle in ("air65_champion", "air65_racing", "air65_freestyle"):
        rc = app_main(["--vehicle", vehicle, "--project-root", str(PROJECT_ROOT)])
        assert rc == 0
