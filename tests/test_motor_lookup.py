"""Phase 1 unit tests for Level-1 static motor lookup, interim adapter, and scripts.

Verifies every Phase 1 / Section 28 acceptance criterion:
- Exact stored values returned at all 27 official bench datapoints.
- Deterministic, strictly bounded interpolation between adjacent datapoints.
- No silent extrapolation outside [20%, 100%] bench throttle; opt-in <20% ramp is
  explicitly tagged `is_extrapolated=True` and `status=estimated`.
- Isolated `estimated` linear `motor_command [0,1] -> bench_throttle_pct [0,100]` adapter.
- Freestyle GF1207-bench vs GF1219S-stock propeller mismatch guard.
- Champion static TWR cross-check (~6.34:1 under 24.8 g) with `is_installed_measurement=False`.
- Derived 30-100% static `kT` fit matches PRD Section 7.6 without mutating raw data.
- `validate_motor_table.py` and `plot_motor_curves.py` run cleanly end-to-end.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from air65sim.data.dataset import load_motor_bench_csv
from air65sim.data.provenance import ProvenanceStatus
from air65sim.physics.esc import motor_command_to_bench_throttle_pct
from air65sim.physics.motor import (
    MotorVariant,
    OutOfDomainError,
    PropellerMismatchError,
    StaticMotorLookup,
)
from air65sim.utils.config import load_vehicle_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "reference_data" / "motor_bench_0702_2026.csv"


@pytest.mark.parametrize("variant", ["champion", "racing", "freestyle"])
def test_exact_stored_values_at_all_source_datapoints(variant: MotorVariant) -> None:
    raw_rows = [r for r in load_motor_bench_csv(CSV_PATH) if r.motor_variant == variant]
    lookup = StaticMotorLookup.from_csv(
        CSV_PATH,
        motor_variant=variant,
        propeller_mismatch=(variant == "freestyle"),
    )
    assert len(raw_rows) == 9

    for row in raw_rows:
        ev = lookup.evaluate_at_bench_throttle(float(row.bench_throttle_pct))
        assert ev.is_exact_datapoint is True
        assert ev.is_extrapolated is False
        assert ev.status == ProvenanceStatus.VENDOR_TEST_SAMPLE
        assert ev.motor_variant == variant
        assert ev.kv == row.kv
        assert ev.bench_propeller == "GF1207_3B"
        assert ev.voltage_v == row.voltage_v
        assert ev.current_a == row.current_a
        assert ev.thrust_gf == row.thrust_gf
        assert ev.efficiency_gf_per_w == row.efficiency_gf_per_w
        assert ev.input_power_w == row.input_power_w
        assert ev.rpm == float(row.rpm)
        assert ev.thrust_n == pytest.approx(row.thrust_n, rel=1e-12)
        assert ev.omega_rad_s == pytest.approx(row.omega_rad_s, rel=1e-12)
        assert ev.propeller_mismatch is (variant == "freestyle")


@pytest.mark.parametrize("variant", ["champion", "racing", "freestyle"])
def test_interpolation_is_deterministic_and_bounded(variant: MotorVariant) -> None:
    lookup = StaticMotorLookup.from_csv(CSV_PATH, motor_variant=variant)

    for prev_row, next_row in zip(lookup.raw_rows[:-1], lookup.raw_rows[1:]):
        for alpha in (0.25, 0.5, 0.75):
            thr = prev_row.bench_throttle_pct + alpha * (
                next_row.bench_throttle_pct - prev_row.bench_throttle_pct
            )
            ev1 = lookup.evaluate_at_bench_throttle(thr)
            ev2 = lookup.evaluate_at_bench_throttle(thr)
            assert ev1 == ev2  # deterministic
            assert ev1.is_exact_datapoint is False
            assert ev1.is_extrapolated is False
            assert ev1.status == ProvenanceStatus.DERIVED

            # Strictly bounded between adjacent vendor datapoints
            assert next_row.voltage_v <= ev1.voltage_v <= prev_row.voltage_v
            assert prev_row.current_a <= ev1.current_a <= next_row.current_a
            assert prev_row.thrust_gf <= ev1.thrust_gf <= next_row.thrust_gf
            assert prev_row.input_power_w <= ev1.input_power_w <= next_row.input_power_w
            assert prev_row.rpm <= ev1.rpm <= next_row.rpm

            # Midpoint check matches linear interpolation exactly
            if alpha == 0.5:
                assert ev1.thrust_gf == pytest.approx(
                    0.5 * (prev_row.thrust_gf + next_row.thrust_gf), rel=1e-12
                )
                assert ev1.rpm == pytest.approx(
                    0.5 * (prev_row.rpm + next_row.rpm), rel=1e-12
                )


def test_no_silent_extrapolation_and_explicit_low_throttle_opt_in() -> None:
    lookup = StaticMotorLookup.from_csv(CSV_PATH, motor_variant="champion")

    # Below 20% and above 100% MUST fail by default
    for bad_thr in (-1.0, 0.0, 10.0, 19.999, 100.001, 120.0, float("nan"), float("inf")):
        with pytest.raises(OutOfDomainError):
            lookup.evaluate_at_bench_throttle(bad_thr)

    # Even with low-throttle opt-in, negative and >100% remain forbidden
    for always_bad in (-0.1, 100.1):
        with pytest.raises(OutOfDomainError):
            lookup.evaluate_at_bench_throttle(always_bad, allow_low_throttle_extrapolation=True)

    # Explicit opt-in for 0%..20% is tagged is_extrapolated=True and status=ESTIMATED
    ev_zero = lookup.evaluate_at_bench_throttle(0.0, allow_low_throttle_extrapolation=True)
    assert ev_zero.is_extrapolated is True
    assert ev_zero.status == ProvenanceStatus.ESTIMATED
    assert ev_zero.thrust_gf == 0.0
    assert ev_zero.thrust_n == 0.0
    assert ev_zero.current_a == 0.0
    assert ev_zero.rpm == 0.0

    ev_ten = lookup.evaluate_at_bench_throttle(10.0, allow_low_throttle_extrapolation=True)
    assert ev_ten.is_extrapolated is True
    assert ev_ten.status == ProvenanceStatus.ESTIMATED
    assert ev_ten.thrust_gf == pytest.approx(1.0, rel=1e-12)  # half of 2.0 gf at 20%
    assert ev_ten.rpm == pytest.approx(2801.0, rel=1e-12)  # half of 5602 RPM at 20%


def test_isolated_linear_motor_command_adapter() -> None:
    adapted = motor_command_to_bench_throttle_pct(0.5)
    assert adapted.motor_command == 0.5
    assert adapted.bench_throttle_pct == 50.0
    assert adapted.status == ProvenanceStatus.ESTIMATED
    assert adapted.adapter_name == "linear_interim_phase1"

    for invalid_cmd in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValueError, match="motor_command"):
            motor_command_to_bench_throttle_pct(invalid_cmd)

    lookup = StaticMotorLookup.from_csv(CSV_PATH, motor_variant="champion")
    cmd_eval = lookup.evaluate_at_motor_command(0.5)
    assert cmd_eval.adapter.status == ProvenanceStatus.ESTIMATED
    assert cmd_eval.bench.bench_throttle_pct == 50.0
    assert cmd_eval.bench.thrust_gf == 15.7
    assert cmd_eval.bench.rpm == 40248.0

    # Command < 0.20 respects no-silent-extrapolation rule
    with pytest.raises(OutOfDomainError):
        lookup.evaluate_at_motor_command(0.1)

    low_eval = lookup.evaluate_at_motor_command(0.1, allow_low_throttle_extrapolation=True)
    assert low_eval.bench.is_extrapolated is True
    assert low_eval.bench.status == ProvenanceStatus.ESTIMATED


def test_freestyle_vehicle_config_blocks_mismatched_propeller_by_default() -> None:
    freestyle_cfg = load_vehicle_config(
        PROJECT_ROOT / "configs" / "vehicles" / "air65_freestyle.yaml"
    )
    with pytest.raises(PropellerMismatchError, match="GF1219S_3B"):
        StaticMotorLookup.from_vehicle_config(freestyle_cfg, project_root=PROJECT_ROOT)

    # Explicit opt-in stamps propeller_mismatch=True and blocks stock TWR cross-check
    lookup = StaticMotorLookup.from_vehicle_config(
        freestyle_cfg,
        project_root=PROJECT_ROOT,
        allow_propeller_mismatch=True,
    )
    assert lookup.propeller_mismatch is True
    ev = lookup.evaluate_at_bench_throttle(100.0)
    assert ev.propeller_mismatch is True
    assert ev.thrust_gf == 28.8

    with pytest.raises(PropellerMismatchError):
        lookup.compute_static_quad_cross_check(
            vehicle_id="air65_freestyle",
            assumed_auw_g=26.0,
        )


def test_champion_static_twr_cross_check_and_non_installed_current_flag() -> None:
    champ_cfg = load_vehicle_config(
        PROJECT_ROOT / "configs" / "vehicles" / "air65_champion.yaml"
    )
    lookup = StaticMotorLookup.from_vehicle_config(champ_cfg, project_root=PROJECT_ROOT)
    assert champ_cfg.mass.auw_g.value is not None

    check = lookup.compute_static_quad_cross_check(
        vehicle_id=champ_cfg.vehicle.id,
        assumed_auw_g=champ_cfg.mass.auw_g.value,
        bench_throttle_pct=100.0,
        vendor_advertised_twr=champ_cfg.propulsion.twr_cross_check.vendor_advertised_twr.value,
    )
    assert check.four_motor_static_thrust_gf == pytest.approx(157.2, rel=1e-12)
    assert check.assumed_auw_g == pytest.approx(24.8, rel=1e-12)
    assert check.static_twr == pytest.approx(6.3387096774, rel=1e-6)
    assert check.vendor_advertised_twr == pytest.approx(6.3, rel=1e-12)
    assert check.four_motor_naive_current_a == pytest.approx(4.0 * 7.17, rel=1e-12)
    assert check.is_installed_measurement is False
    assert check.status == ProvenanceStatus.DERIVED_ASSUMED


@pytest.mark.parametrize(
    ("variant", "expected_kt"),
    [
        ("champion", 8.7043e-9),
        ("racing", 8.6825e-9),
        ("freestyle", 8.5098e-9),
    ],
)
def test_derived_static_kt_fit_matches_prd_and_preserves_raw_rows(
    variant: MotorVariant,
    expected_kt: float,
) -> None:
    lookup = StaticMotorLookup.from_csv(CSV_PATH, motor_variant=variant)
    raw_before = lookup.raw_rows
    kt_model = lookup.fit_static_kt(min_throttle_pct=30)

    assert kt_model.status == ProvenanceStatus.DERIVED
    assert kt_model.fit_throttle_range_pct == (30, 100)
    assert kt_model.kt_n_per_rad_s2 == pytest.approx(expected_kt, rel=1e-4)
    assert kt_model.predict_thrust_n(0.0) == 0.0
    assert lookup.raw_rows == raw_before  # raw data untouched


def _load_script_module(script_path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phase1_scripts_execute_cleanly(tmp_path: Path) -> None:
    val_mod = _load_script_module(
        PROJECT_ROOT / "scripts" / "validate_motor_table.py",
        "validate_motor_table",
    )
    assert val_mod.main(["--project-root", str(PROJECT_ROOT)]) == 0

    plot_mod = _load_script_module(
        PROJECT_ROOT / "scripts" / "plot_motor_curves.py",
        "plot_motor_curves",
    )
    out_dir = tmp_path / "motor_curves"
    assert plot_mod.main(["--project-root", str(PROJECT_ROOT), "--output-dir", str(out_dir)]) == 0
    expected_pngs = {
        "motor_0702_comparison.png",
        "motor_0702_champion_detail.png",
        "motor_0702_racing_detail.png",
        "motor_0702_freestyle_detail.png",
    }
    produced = {p.name for p in out_dir.glob("*.png")}
    assert produced == expected_pngs
    for png in out_dir.glob("*.png"):
        assert png.stat().st_size > 10_000


def test_fast_si_path_matches_full_lookup_exactly() -> None:
    lookup = StaticMotorLookup.from_csv(CSV_PATH, motor_variant="champion")
    for cmd in (0.0, 0.1, 0.2, 0.25, 0.3, 0.55, 0.87, 1.0):
        full = lookup.evaluate_at_motor_command(cmd, allow_low_throttle_extrapolation=True).bench
        t_n, om, curr = lookup.evaluate_fast_si(cmd, allow_low_throttle_extrapolation=True)
        assert t_n == pytest.approx(full.thrust_n, rel=1e-12, abs=1e-15)
        assert om == pytest.approx(full.omega_rad_s, rel=1e-12, abs=1e-15)
        assert curr == pytest.approx(full.current_a, rel=1e-12, abs=1e-15)

    hover_cmd = lookup.estimate_hover_motor_command(0.0248)
    assert 0.28 <= hover_cmd <= 0.31
