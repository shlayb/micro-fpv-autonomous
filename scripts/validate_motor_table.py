"""Phase 1 motor bench table validation script (PRD Section 23 & Section 34 M1).

Verifies:
1. Raw 27-point CSV integrity (columns, row counts, URLs, monotonicity, residuals).
2. Exact knot lookup recovery for every stored datapoint across all 3 variants.
3. Deterministic bounded midpoint interpolation and rejection of silent extrapolation.
4. Derived 30-100% OLS static kT cross-check against PRD Section 7.6.
5. Champion static TWR arithmetic cross-check (~6.34:1 vs vendor 6.3:1) and
   explicit non-installed disclaimer on naive 4-motor current sums.
6. Freestyle stock-vs-bench propeller mismatch guard.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from air65sim.data.dataset import validate_motor_bench_dataset
from air65sim.physics.motor import (
    OutOfDomainError,
    PropellerMismatchError,
    StaticMotorLookup,
)
from air65sim.utils.config import load_vehicle_config
from air65sim.utils.logging import configure_logging

PRD_KT_REFERENCE: dict[str, float] = {
    "champion": 8.7043e-9,
    "racing": 8.6825e-9,
    "freestyle": 8.5098e-9,
}


def resolve_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def run_validation(project_root: Path) -> int:
    logger = configure_logging("INFO")
    csv_path = project_root / "reference_data" / "motor_bench_0702_2026.csv"

    report = validate_motor_bench_dataset(csv_path)
    logger.info(
        "CSV validation: valid=%s | total_rows=%d | per_variant=%s | max_VI_diff=%.2f%%",
        report.is_valid,
        report.total_rows,
        report.rows_per_variant,
        report.max_power_residual_pct,
    )
    if not report.is_valid:
        for err in report.errors:
            logger.error("CSV ERROR: %s", err)
        return 1

    for note in report.audit_notes:
        logger.warning("[%s] %s@%d%%: %s", note.code, note.motor_variant, note.bench_throttle_pct, note.message)

    # Validate Level-1 lookup, bounded interpolation, silent-extrapolation rejection, and kT fit
    for variant in ("champion", "racing", "freestyle"):
        lookup = StaticMotorLookup.from_csv(
            csv_path,
            motor_variant=variant,  # type: ignore[arg-type]
            propeller_mismatch=(variant == "freestyle"),
        )
        # Exact knot check
        for row in lookup.raw_rows:
            ev = lookup.evaluate_at_bench_throttle(float(row.bench_throttle_pct))
            assert ev.is_exact_datapoint
            assert ev.thrust_gf == row.thrust_gf
            assert ev.rpm == float(row.rpm)
            assert ev.current_a == row.current_a
            assert ev.voltage_v == row.voltage_v

        # Midpoint boundedness check
        for prev_row, next_row in zip(lookup.raw_rows[:-1], lookup.raw_rows[1:]):
            mid_thr = 0.5 * (prev_row.bench_throttle_pct + next_row.bench_throttle_pct)
            ev = lookup.evaluate_at_bench_throttle(mid_thr)
            assert not ev.is_exact_datapoint and not ev.is_extrapolated
            assert prev_row.thrust_gf <= ev.thrust_gf <= next_row.thrust_gf
            assert prev_row.rpm <= ev.rpm <= next_row.rpm

        # Reject silent extrapolation below 20% and above 100%
        for bad_thr in (10.0, 105.0):
            try:
                lookup.evaluate_at_bench_throttle(bad_thr)
            except OutOfDomainError:
                pass
            else:
                raise AssertionError(f"Expected OutOfDomainError for {variant} at {bad_thr}%.")

        kt_model = lookup.fit_static_kt(min_throttle_pct=30)
        ref_kt = PRD_KT_REFERENCE[variant]
        rel_diff_pct = 100.0 * abs(kt_model.kt_n_per_rad_s2 - ref_kt) / ref_kt
        logger.info(
            "Variant %-9s | kT(30-100%%)=%.4e N/(rad/s)^2 (PRD ref=%.4e, diff=%.4f%%) | "
            "fit RMSE=%.5f N | max_err=%.2f gf | prop_mismatch=%s",
            variant,
            kt_model.kt_n_per_rad_s2,
            ref_kt,
            rel_diff_pct,
            kt_model.rmse_n,
            kt_model.max_abs_error_gf,
            kt_model.propeller_mismatch,
        )

    # Champion static TWR cross-check (PRD Section 7.7 & 28)
    champ_cfg = load_vehicle_config(project_root / "configs" / "vehicles" / "air65_champion.yaml")
    champ_lookup = StaticMotorLookup.from_vehicle_config(champ_cfg, project_root=project_root)
    assert champ_cfg.mass.auw_g.value is not None
    twr_check = champ_lookup.compute_static_quad_cross_check(
        vehicle_id=champ_cfg.vehicle.id,
        assumed_auw_g=champ_cfg.mass.auw_g.value,
        bench_throttle_pct=100.0,
        vendor_advertised_twr=champ_cfg.propulsion.twr_cross_check.vendor_advertised_twr.value,
    )
    logger.info(
        "Champion 100%% static cross-check (is_installed_measurement=%s, status=%s): "
        "4x thrust=%.1f gf (%.3f N) | AUW=%.1f g | TWR=%.4f:1 (vendor claim=%.1f:1) | "
        "naive 4x current=%.2f A (NOT validated installed current!)",
        twr_check.is_installed_measurement,
        twr_check.status.value,
        twr_check.four_motor_static_thrust_gf,
        twr_check.four_motor_static_thrust_n,
        twr_check.assumed_auw_g,
        twr_check.static_twr,
        twr_check.vendor_advertised_twr,
        twr_check.four_motor_naive_current_a,
    )

    # Verify Freestyle mismatch guard blocks default loading
    freestyle_cfg = load_vehicle_config(project_root / "configs" / "vehicles" / "air65_freestyle.yaml")
    try:
        StaticMotorLookup.from_vehicle_config(freestyle_cfg, project_root=project_root)
    except PropellerMismatchError:
        logger.info("Freestyle GF1207-bench vs GF1219S-stock guard: PASSED (blocked by default).")
    else:
        logger.error("Freestyle guard FAILED to block mismatched propeller loading!")
        return 1

    logger.info("All Phase 1 motor table validations PASSED.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate BETAFPV 0702 motor bench table (Phase 1).")
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args(argv)
    return run_validation(args.project_root or resolve_project_root())


if __name__ == "__main__":
    raise SystemExit(main())
