"""Phase 1 motor bench curve plotting script (PRD Section 23 & Section 34 M1).

Generates headless PNG engineering plots in `assets/generated/motor_curves/`:
1. `motor_0702_comparison.png`: 2x3 grid comparing Champion, Racing, and Freestyle
   across Thrust (gf & N), RPM, Current (A), Input Power (W), Loaded Voltage (V),
   and Efficiency (gf/W) vs `bench_throttle_pct`, with explicit provenance annotations,
   Champion 20% RPM anomaly callout, and Freestyle GF1207 != GF1219S warning.
2. `motor_0702_<variant>_detail.png` (3 plots): per-variant raw datapoints, Level-1
   piecewise-linear lookup curve, and derived 30-100% static `T = kT * omega^2` fit
   comparison + residual panel.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from air65sim.data.units import gf_to_newtons
from air65sim.physics.motor import MotorVariant, StaticMotorLookup
from air65sim.utils.logging import configure_logging

VARIANT_STYLES: dict[MotorVariant, dict[str, str]] = {
    "champion": {
        "label": "Champion 36,000 KV (GF1207_3B — matches stock)",
        "color": "#1f77b4",
        "marker": "o",
    },
    "racing": {
        "label": "Racing 30,000 KV (GF1207_3B — matches stock)",
        "color": "#ff7f0e",
        "marker": "s",
    },
    "freestyle": {
        "label": "Freestyle 25,000 KV (GF1207_3B BENCH ONLY != stock GF1219S)",
        "color": "#d62728",
        "marker": "^",
    },
}


def resolve_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def generate_motor_plots(
    *,
    csv_path: Path,
    output_dir: Path,
) -> list[Path]:
    """Generate comparison and per-variant motor bench plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[Path] = []

    lookups: dict[MotorVariant, StaticMotorLookup] = {
        "champion": StaticMotorLookup.from_csv(csv_path, motor_variant="champion"),
        "racing": StaticMotorLookup.from_csv(csv_path, motor_variant="racing"),
        "freestyle": StaticMotorLookup.from_csv(
            csv_path,
            motor_variant="freestyle",
            propeller_mismatch=True,
            mismatch_warning="Bench prop GF1207_3B != stock GF1219S_3B",
        ),
    }

    dense_thr = np.linspace(20.0, 100.0, 161)

    # 1. Combined 2x3 comparison figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    fig.suptitle(
        "BETAFPV 0702 (2026) Official Static Bench Data — Level-1 Lookup [vendor_test_sample]\n"
        "All bench tests used GF1207 3-blade | WARNING: Freestyle stock prop is GF1219S (mismatched!)",
        fontsize=12,
        fontweight="bold",
    )

    panels = [
        (axes[0, 0], "thrust_gf", "Static Thrust [gf]", "Static Thrust vs Bench Throttle"),
        (axes[0, 1], "rpm", "Motor Speed [RPM]", "RPM vs Bench Throttle"),
        (axes[0, 2], "current_a", "Current [A]", "Current vs Bench Throttle"),
        (axes[1, 0], "input_power_w", "Input Power [W]", "Input Power vs Bench Throttle"),
        (axes[1, 1], "voltage_v", "Loaded Bench Voltage [V]", "Voltage Sag vs Bench Throttle"),
        (axes[1, 2], "efficiency_gf_per_w", "Efficiency [gf/W]", "Efficiency vs Bench Throttle"),
    ]

    for variant, lookup in lookups.items():
        style = VARIANT_STYLES[variant]
        raw_t = [r.bench_throttle_pct for r in lookup.raw_rows]
        evals = [lookup.evaluate_at_bench_throttle(float(t)) for t in dense_thr]
        linestyle = "--" if variant == "freestyle" else "-"

        for ax, attr, ylabel, title in panels:
            raw_y = [getattr(r, attr) for r in lookup.raw_rows]
            interp_y = [getattr(e, attr) for e in evals]
            ax.plot(
                dense_thr,
                interp_y,
                color=style["color"],
                linestyle=linestyle,
                linewidth=1.8,
                label=style["label"],
            )
            ax.scatter(raw_t, raw_y, color=style["color"], marker=style["marker"], s=36, zorder=4)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Bench Throttle [%] (vendor test-stand domain)")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)

    # Secondary SI Newton axis on Thrust panel
    ax_thrust = axes[0, 0]
    ax_n = ax_thrust.twinx()
    y0, y1 = ax_thrust.get_ylim()
    ax_n.set_ylim(gf_to_newtons(y0), gf_to_newtons(y1))
    ax_n.set_ylabel("Static Thrust [N] (SI)")

    # Annotate Champion 20% RPM anomaly on RPM panel
    axes[0, 1].annotate(
        "Champion 20%: 5,602 RPM\n(raw vendor chart anomaly;\nexcluded from 30-100% kT fit)",
        xy=(20, 5602),
        xytext=(34, 10000),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "#1f77b4"},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#eef6ff", "edgecolor": "#1f77b4"},
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=1, fontsize=9, frameon=True)
    comp_path = output_dir / "motor_0702_comparison.png"
    fig.savefig(comp_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(comp_path)

    # 2. Per-variant detail plots: Level-1 lookup vs derived T = kT * omega^2 (30-100%)
    for variant, lookup in lookups.items():
        style = VARIANT_STYLES[variant]
        kt_model = lookup.fit_static_kt(min_throttle_pct=30)

        raw_omega = np.array([r.omega_rad_s for r in lookup.raw_rows], dtype=np.float64)
        raw_thrust_n = np.array([r.thrust_n for r in lookup.raw_rows], dtype=np.float64)
        raw_thr = np.array([r.bench_throttle_pct for r in lookup.raw_rows], dtype=np.float64)
        pred_n = np.array([kt_model.predict_thrust_n(w) for w in raw_omega], dtype=np.float64)
        residuals_n = pred_n - raw_thrust_n

        omega_grid = np.linspace(0.0, float(raw_omega.max()), 200)
        kt_curve_n = kt_model.kt_n_per_rad_s2 * (omega_grid**2)

        fig_v, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        mismatch_banner = (
            " | WARNING: GF1207 BENCH != STOCK GF1219S!" if lookup.propeller_mismatch else ""
        )
        fig_v.suptitle(
            f"0702 {variant.title()} ({lookup.kv:,} KV) — Raw Bench vs Derived Static kT Fit{mismatch_banner}",
            fontsize=11,
            fontweight="bold",
            color="#a00000" if lookup.propeller_mismatch else "black",
        )

        # Left: Thrust [N] vs omega [rad/s]
        ax1.plot(
            omega_grid,
            kt_curve_n,
            color="#333333",
            linestyle="--",
            linewidth=1.5,
            label=f"Derived OLS 30-100%: kT = {kt_model.kt_n_per_rad_s2:.4e} N/(rad/s)^2",
        )
        ax1.plot(
            raw_omega,
            raw_thrust_n,
            color=style["color"],
            linewidth=2.0,
            label="Level-1 piecewise-linear bench table",
        )
        ax1.scatter(raw_omega, raw_thrust_n, color=style["color"], marker=style["marker"], s=45, zorder=5)
        ax1.set_title("Static Thrust [N] vs Angular Velocity [rad/s]")
        ax1.set_xlabel("Rotor Angular Velocity omega [rad/s] (SI)")
        ax1.set_ylabel("Static Thrust [N] (SI)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8)

        # Right: Fit residual (kT * omega^2 - raw_T) vs bench_throttle_pct
        bar_colors = ["#888888" if t < 30 else style["color"] for t in raw_thr]
        ax2.bar(raw_thr, residuals_n * 1e3, width=6.0, color=bar_colors, alpha=0.85)
        ax2.axhline(0.0, color="black", linewidth=1.0)
        ax2.set_title(
            f"Derived kT Residual (30-100% RMSE={kt_model.rmse_n * 1e3:.2f} mN, "
            f"max={kt_model.max_abs_error_gf:.2f} gf)"
        )
        ax2.set_xlabel("Bench Throttle [%] (grey bar = 20% excluded from fit)")
        ax2.set_ylabel("Predicted - Measured Thrust [mN]")
        ax2.grid(True, alpha=0.3, axis="y")

        detail_path = output_dir / f"motor_0702_{variant}_detail.png"
        fig_v.savefig(detail_path, dpi=150, bbox_inches="tight")
        plt.close(fig_v)
        generated_files.append(detail_path)

    return generated_files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate BETAFPV 0702 motor bench plots (Phase 1).")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    logger = configure_logging("INFO")
    root = args.project_root or resolve_project_root()
    csv_path = root / "reference_data" / "motor_bench_0702_2026.csv"
    out_dir = args.output_dir or (root / "assets" / "generated" / "motor_curves")

    files = generate_motor_plots(csv_path=csv_path, output_dir=out_dir)
    for f in files:
        logger.info("Saved plot: %s", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
