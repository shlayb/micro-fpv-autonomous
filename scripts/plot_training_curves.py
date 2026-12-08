"""Generate high-resolution training curve PNG plots from TensorBoard logs or metrics CSV.

Usage:
  python scripts/plot_training_curves.py
  python scripts/plot_training_curves.py --run experiments/tensorboard/PPO_4
  python scripts/plot_training_curves.py --csv experiments/logs/<run_id>_metrics.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from air65sim.rl.plotting import load_metrics_csv, plot_tensorboard_run, plot_training_series


def _find_latest_tb_run(tb_root: Path) -> Path:
    candidates = [p for p in tb_root.iterdir() if p.is_dir() and list(p.glob("events.out.tfevents.*"))]
    if not candidates:
        raise FileNotFoundError(f"No TensorBoard event runs found under {tb_root}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot Air65 II RL PPO training curves to PNG.")
    parser.add_argument("--run", type=Path, default=None, help="TensorBoard run folder (default: latest).")
    parser.add_argument("--csv", type=Path, default=None, help="Saved *_metrics.csv log file.")
    parser.add_argument("--output", type=Path, default=None, help="Output PNG path.")
    args = parser.parse_args(argv)

    plots_dir = _PROJECT_ROOT / "experiments" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    if args.csv is not None:
        out_path = args.output or (plots_dir / f"{args.csv.stem.replace('_metrics', '')}_training_curves.png")
        series = load_metrics_csv(args.csv)
        saved = plot_training_series(series, output_path=out_path, title=f"Air65 II PPO — {args.csv.stem}")
    else:
        run_dir = args.run if args.run is not None else _find_latest_tb_run(_PROJECT_ROOT / "experiments" / "tensorboard")
        out_path = args.output or (plots_dir / f"{run_dir.name}_training_curves.png")
        saved = plot_tensorboard_run(run_dir, output_path=out_path)

    print(f"Saved training curves plot -> {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
