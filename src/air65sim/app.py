"""Application entry point for Phase 0 configuration and dataset verification.

Simulation runtime loops, propulsion lookup, 6-DOF physics, flight controller,
visualization, and RL training are intentionally deferred to Phases 1-8 per
PROMPT_AND_PRD.md (v0.2-draft).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from air65sim.data.dataset import validate_motor_bench_dataset
from air65sim.utils.config import (
    load_app_config,
    load_controller_config,
    load_simulation_config,
    load_vehicle_config,
)
from air65sim.utils.logging import configure_logging


def resolve_project_root() -> Path:
    """Resolve the repository root containing configs/ and reference_data/."""
    return Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Phase 0 diagnostics."""
    parser = argparse.ArgumentParser(
        prog="air65sim",
        description="AIR65 II Python FPV Engineering Simulator (Phase 0: Data & Config Verification)",
    )
    parser.add_argument(
        "--vehicle",
        choices=("air65_champion", "air65_racing", "air65_freestyle"),
        default="air65_champion",
        help="Vehicle profile to load and audit (default: air65_champion).",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Optional explicit path to the air65-rl-simulator project root.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run Phase 0 config validation, provenance audit, and raw CSV integrity check."""
    args = build_parser().parse_args(argv)
    root = args.project_root or resolve_project_root()

    app_cfg = load_app_config(root / "configs" / "app.yaml")
    logger = configure_logging(app_cfg.log_level)

    sim_cfg = load_simulation_config(root / app_cfg.default_simulation_config)
    veh_cfg = load_vehicle_config(root / "configs" / "vehicles" / f"{args.vehicle}.yaml")
    ctrl_cfg = load_controller_config(root / "configs" / "controller" / f"{args.vehicle}.yaml")
    csv_report = validate_motor_bench_dataset(root / veh_cfg.propulsion.thrust_dataset.path)

    logger.info(
        "Loaded %s (%s) | fidelity_mode=%s | physics_hz=%.1f (%s) | controller_hz=%.1f (%s)",
        veh_cfg.vehicle.name,
        veh_cfg.vehicle.id,
        sim_cfg.fidelity_mode.value,
        sim_cfg.timing.physics_hz.value,
        sim_cfg.timing.physics_hz.status.value,
        veh_cfg.flight_controller.controller_loop_hz.value,
        veh_cfg.flight_controller.controller_loop_hz.status.value,
    )
    logger.info(
        "Controller: %s (bit_exact_betaflight=%s)",
        ctrl_cfg.implementation_label,
        ctrl_cfg.is_bit_exact_betaflight,
    )
    logger.info("Provenance breakdown: %s", veh_cfg.provenance_summary())

    if not veh_cfg.propulsion.thrust_dataset.propeller_matches_stock:
        logger.warning(
            "PROPELLER MISMATCH: %s",
            veh_cfg.propulsion.thrust_dataset.propeller_mismatch_warning,
        )

    logger.info(
        "Motor bench CSV valid=%s | rows=%d (%s) | max_VI_diff=%.2f%% | audit_notes=%d",
        csv_report.is_valid,
        csv_report.total_rows,
        csv_report.rows_per_variant,
        csv_report.max_power_residual_pct,
        len(csv_report.audit_notes),
    )

    return 0 if csv_report.is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
