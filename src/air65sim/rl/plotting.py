"""Training curve plotting utilities for PPO rollouts, reward components, and TensorBoard logs.

Produces high-resolution aerospace-themed 2x2 diagnostic dashboards saved as PNGs
directly inside `experiments/plots/` (no interactive GUI backend required).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def write_metrics_csv(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Write per-rollout/eval scalar training metrics to a sorted-column CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out.write_text("timesteps\n", encoding="utf-8")
        return out

    keys: list[str] = ["timesteps"]
    extra_keys = sorted({k for row in rows for k in row.keys() if k != "timesteps"})
    keys.extend(extra_keys)

    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})
    return out


def load_tensorboard_scalars(run_dir: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Extract all scalar `(steps, values)` series from a TensorBoard run directory."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(run_dir))
    acc.Reload()
    series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for tag in acc.Tags().get("scalars", []):
        events = acc.Scalars(tag)
        if events:
            steps = np.array([e.step for e in events], dtype=np.float64)
            vals = np.array([e.value for e in events], dtype=np.float64)
            series[tag] = (steps, vals)
    return series


def _rows_to_series(rows: list[dict[str, Any]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    buckets: dict[str, list[tuple[float, float]]] = {}
    for row in rows:
        if "timesteps" not in row:
            continue
        t = float(row["timesteps"])
        for k, v in row.items():
            if k == "timesteps" or v is None or v == "":
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv):
                buckets.setdefault(k, []).append((t, fv))
    return {
        tag: (
            np.array([p[0] for p in pts], dtype=np.float64),
            np.array([p[1] for p in pts], dtype=np.float64),
        )
        for tag, pts in buckets.items()
        if pts
    }


def load_metrics_csv(csv_path: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load scalar series from a saved `*_metrics.csv` file."""
    rows: list[dict[str, Any]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    return _rows_to_series(rows)


def plot_training_series(
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    output_path: str | Path,
    title: str = "Air65 II PPO Training Curves",
) -> Path:
    """Render a 2x2 dark-slate training dashboard PNG from scalar `(steps, values)` series."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    bg_fig = "#0b111d"
    bg_ax = "#111a2b"
    grid_col = "#24324a"
    txt_col = "#e8eef7"
    muted_col = "#94a3b8"

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0), dpi=160, facecolor=bg_fig)
    fig.suptitle(title, color=txt_col, fontsize=14, fontweight="bold", y=0.97)

    for ax in axes.flat:
        ax.set_facecolor(bg_ax)
        ax.tick_params(colors=muted_col, labelsize=9)
        ax.grid(True, color=grid_col, linestyle="--", linewidth=0.7, alpha=0.8)
        for spine in ax.spines.values():
            spine.set_color("#2e405e")

    def _plot_if(ax: Any, tag: str, label: str, color: str, **kwargs: Any) -> bool:
        if tag in series:
            xs, ys = series[tag]
            if xs.size > 0:
                ax.plot(xs, ys, label=label, color=color, **kwargs)
                return True
        return False

    # Panel 1: Episode Reward (Rollout + Eval)
    ax1 = axes[0, 0]
    ax1.set_title("Episode Reward (Rollout & Deterministic Eval)", color=txt_col, fontsize=11, fontweight="bold")
    has1 = False
    has1 |= _plot_if(ax1, "rollout/ep_rew_mean", "Rollout Mean Reward", "#38bdf8", linewidth=2.0)
    has1 |= _plot_if(
        ax1,
        "eval/mean_reward",
        "Eval Mean Reward",
        "#22c55e",
        linewidth=2.2,
        marker="o",
        markersize=5,
    )
    ax1.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax1.set_xlabel("Timesteps", color=muted_col, fontsize=9)
    ax1.set_ylabel("Reward", color=muted_col, fontsize=9)
    if has1:
        ax1.legend(facecolor=bg_fig, edgecolor=grid_col, labelcolor=txt_col, fontsize=8.5, loc="best")
    else:
        ax1.text(0.5, 0.5, "No reward series logged yet", ha="center", va="center", color=muted_col, transform=ax1.transAxes)

    # Panel 2: Episode Survival Length & Success / Crash Rate
    ax2 = axes[0, 1]
    ax2.set_title("Survival Length & Success / Crash Rate", color=txt_col, fontsize=11, fontweight="bold")
    has2 = False
    has2 |= _plot_if(ax2, "rollout/ep_len_mean", "Rollout Ep Len [steps]", "#38bdf8", linewidth=2.0)
    has2 |= _plot_if(
        ax2,
        "eval/mean_ep_length",
        "Eval Ep Len [steps]",
        "#a855f7",
        linewidth=2.0,
        marker="s",
        markersize=4.5,
    )
    ax2.set_xlabel("Timesteps", color=muted_col, fontsize=9)
    ax2.set_ylabel("Episode Length [steps] (250 = 5.0 s)", color=muted_col, fontsize=9)

    ax2_r = ax2.twinx()
    ax2_r.tick_params(colors=muted_col, labelsize=9)
    ax2_r.set_ylim(-5.0, 105.0)
    ax2_r.set_ylabel("Rate [%]", color=muted_col, fontsize=9)
    for spine in ax2_r.spines.values():
        spine.set_color("#2e405e")

    lines_r = []
    for tag, lbl, col, ls in (
        ("flight/success_rate", "Train Success %", "#22c55e", "-"),
        ("eval/success_rate", "Eval Success %", "#4ade80", "--"),
        ("flight/crash_rate", "Train Crash %", "#ef4444", ":"),
    ):
        if tag in series:
            xs, ys = series[tag]
            if xs.size > 0:
                lines_r.extend(ax2_r.plot(xs, ys * 100.0, label=lbl, color=col, linestyle=ls, linewidth=1.6))
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    if h1 or h2:
        ax2.legend(h1 + h2, l1 + l2, facecolor=bg_fig, edgecolor=grid_col, labelcolor=txt_col, fontsize=8.0, loc="best")
    elif not has2:
        ax2.text(0.5, 0.5, "No episode length series logged", ha="center", va="center", color=muted_col, transform=ax2.transAxes)

    # Panel 3: Decomposed Reward Components
    ax3 = axes[1, 0]
    ax3.set_title("Decomposed Reward Components (per step)", color=txt_col, fontsize=11, fontweight="bold")
    comp_styles = (
        ("reward_components/pos_tracking", "pos_tracking", "#38bdf8"),
        ("reward_components/upright_attitude", "upright_attitude", "#22c55e"),
        ("reward_components/alive_bonus", "alive_bonus", "#a3e635"),
        ("reward_components/vel_damping", "vel_damping", "#f59e0b"),
        ("reward_components/rate_penalty", "rate_penalty", "#fb923c"),
        ("reward_components/action_smoothness", "action_smoothness", "#c084fc"),
        ("reward_components/crash_penalty", "crash_penalty", "#ef4444"),
    )
    has3 = False
    for tag, lbl, col in comp_styles:
        has3 |= _plot_if(ax3, tag, lbl, col, linewidth=1.6)
    ax3.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax3.set_xlabel("Timesteps", color=muted_col, fontsize=9)
    ax3.set_ylabel("Mean Step Component", color=muted_col, fontsize=9)
    if has3:
        ax3.legend(facecolor=bg_fig, edgecolor=grid_col, labelcolor=txt_col, fontsize=8.0, ncol=2, loc="best")

    # Panel 4: Position Tracking Error, Action Jerk & Critic Explained Variance
    ax4 = axes[1, 1]
    ax4.set_title("Flight Precision, Smoothness & Value Fit", color=txt_col, fontsize=11, fontweight="bold")
    has4 = False
    has4 |= _plot_if(ax4, "flight/mean_pos_error_m", "Train Pos Error [m]", "#38bdf8", linewidth=1.9)
    has4 |= _plot_if(
        ax4,
        "eval/mean_pos_error_m",
        "Eval Pos Error [m]",
        "#22c55e",
        linewidth=2.0,
        marker="o",
        markersize=4.5,
    )
    has4 |= _plot_if(ax4, "flight/mean_action_jerk", "Action Jerk", "#f59e0b", linewidth=1.6)
    ax4.set_xlabel("Timesteps", color=muted_col, fontsize=9)
    ax4.set_ylabel("Error [m] / Action Jerk", color=muted_col, fontsize=9)

    ax4_r = ax4.twinx()
    ax4_r.tick_params(colors=muted_col, labelsize=9)
    ax4_r.set_ylim(-0.2, 1.05)
    ax4_r.set_ylabel("Explained Variance", color=muted_col, fontsize=9)
    for spine in ax4_r.spines.values():
        spine.set_color("#2e405e")
    if "train/explained_variance" in series:
        xs, ys = series["train/explained_variance"]
        if xs.size > 0:
            ax4_r.plot(xs, ys, label="Explained Variance", color="#c084fc", linestyle="--", linewidth=1.6)

    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    if h1 or h2:
        ax4.legend(h1 + h2, l1 + l2, facecolor=bg_fig, edgecolor=grid_col, labelcolor=txt_col, fontsize=8.0, loc="lower left")
    elif not has4:
        ax4.text(0.5, 0.5, "No flight diagnostics logged", ha="center", va="center", color=muted_col, transform=ax4.transAxes)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out, facecolor=bg_fig)
    plt.close(fig)
    return out


def plot_training_history(
    rows: list[dict[str, Any]],
    *,
    output_path: str | Path,
    title: str = "Air65 II PPO Training Curves",
) -> Path:
    """Render training dashboard PNG directly from callback metric history rows."""
    return plot_training_series(_rows_to_series(rows), output_path=output_path, title=title)


def plot_tensorboard_run(
    run_dir: str | Path,
    *,
    output_path: str | Path,
    title: str | None = None,
) -> Path:
    """Render training dashboard PNG from an existing TensorBoard run directory."""
    rdir = Path(run_dir)
    series = load_tensorboard_scalars(rdir)
    return plot_training_series(
        series,
        output_path=output_path,
        title=title or f"Air65 II PPO Training — {rdir.name}",
    )
