"""Deterministic policy evaluation and aggregate metrics reporting (Phase 6).

Implements PRD Section 20.5 & Section 31:
- Evaluates a trained PPO checkpoint (with automatic sibling `*_vecnormalize.pkl`
  discovery when present) across fixed deterministic seeds with `deterministic=True`.
- Reports aggregate `mean_reward`, `std_reward`, `mean_episode_length`,
  `mean_completion_time_s`, `success_rate`, `crash_rate`, `mean_pos_error_m`,
  `mean_action_jerk`, and per-reason termination counts.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO

from air65sim.rl.env import Air65EnvConfig, Air65GymEnv
from air65sim.utils.logging import configure_logging


@dataclass(frozen=True)
class EvaluationMetrics:
    """Aggregate deterministic evaluation metrics across fixed episode seeds."""

    episodes: int
    seeds: tuple[int, ...]
    mean_reward: float
    std_reward: float
    mean_episode_length: float
    mean_completion_time_s: float
    success_rate: float
    crash_rate: float
    mean_pos_error_m: float
    mean_action_jerk: float
    termination_counts: dict[str, int]

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True), encoding="utf-8")
        return out_path


def _load_obs_normalizer(
    model_or_path: PPO | str | Path,
    vecnormalize_path: str | Path | None,
) -> tuple[Any | None, float, float]:
    """Load `(obs_rms, clip_obs, epsilon)` from a saved SB3 `VecNormalize` file if available."""
    candidate: Path | None = None
    if vecnormalize_path is not None:
        candidate = Path(vecnormalize_path)
        if not candidate.is_file():
            raise FileNotFoundError(f"VecNormalize stats file not found: {candidate}")
    elif not isinstance(model_or_path, PPO):
        ckpt = Path(model_or_path)
        auto = ckpt.with_name(f"{ckpt.stem}_vecnormalize.pkl")
        if auto.is_file():
            candidate = auto

    if candidate is None:
        return (None, 10.0, 1e-8)

    with candidate.open("rb") as fh:
        vn = pickle.load(fh)
    obs_rms = getattr(vn, "obs_rms", None) if getattr(vn, "norm_obs", True) else None
    clip_obs = float(getattr(vn, "clip_obs", 10.0))
    eps = float(getattr(vn, "epsilon", 1e-8))
    return (obs_rms, clip_obs, eps)


def evaluate_policy_deterministic(
    model_or_path: PPO | str | Path,
    *,
    project_root: str | Path,
    env_config: Air65EnvConfig | None = None,
    vecnormalize_path: str | Path | None = None,
    n_episodes: int = 5,
    base_seed: int = 1000,
    render_mode: str | None = None,
) -> EvaluationMetrics:
    """Evaluate a PPO policy deterministically on fixed seeds `[base_seed .. base_seed+n-1]`."""
    model = (
        model_or_path
        if isinstance(model_or_path, PPO)
        else PPO.load(str(model_or_path), device="cpu")
    )
    obs_rms, clip_obs, eps = _load_obs_normalizer(model_or_path, vecnormalize_path)

    env = Air65GymEnv(
        project_root=Path(project_root),
        config=env_config or Air65EnvConfig(),
        render_mode=render_mode,
    )

    seeds = tuple(int(base_seed + i) for i in range(n_episodes))
    ep_rewards: list[float] = []
    ep_lengths: list[int] = []
    ep_times: list[float] = []
    ep_pos_errs: list[float] = []
    ep_jerks: list[float] = []
    successes = 0
    crashes = 0
    term_counter: Counter[str] = Counter()

    try:
        for ep_seed in seeds:
            obs, _info = env.reset(seed=ep_seed)
            done = False
            ep_rew = 0.0
            ep_len = 0
            pos_errs: list[float] = []
            jerks: list[float] = []
            last_info: dict[str, Any] = {}

            while not done:
                policy_obs = (
                    np.clip((obs - obs_rms.mean) / np.sqrt(obs_rms.var + eps), -clip_obs, clip_obs).astype(
                        np.float32
                    )
                    if obs_rms is not None
                    else obs
                )
                action, _ = model.predict(policy_obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                if render_mode is not None:
                    env.render()
                ep_rew += float(reward)
                ep_len += 1
                pos_errs.append(float(info["position_error_m"]))
                jerks.append(float(info["action_jerk"]))
                last_info = info
                done = bool(terminated or truncated)

            ep_rewards.append(ep_rew)
            ep_lengths.append(ep_len)
            ep_times.append(float(last_info.get("sim_time_s", 0.0)))
            ep_pos_errs.append(float(np.mean(pos_errs)) if pos_errs else 0.0)
            ep_jerks.append(float(np.mean(jerks)) if jerks else 0.0)

            reason = last_info.get("termination_reason")
            if reason is not None:
                crashes += 1
                term_counter[str(reason)] += 1
            else:
                term_counter["truncated_horizon"] += 1

            if last_info.get("is_success"):
                successes += 1
    finally:
        env.close()

    return EvaluationMetrics(
        episodes=n_episodes,
        seeds=seeds,
        mean_reward=float(np.mean(ep_rewards)),
        std_reward=float(np.std(ep_rewards)),
        mean_episode_length=float(np.mean(ep_lengths)),
        mean_completion_time_s=float(np.mean(ep_times)),
        success_rate=float(successes / max(1, n_episodes)),
        crash_rate=float(crashes / max(1, n_episodes)),
        mean_pos_error_m=float(np.mean(ep_pos_errs)),
        mean_action_jerk=float(np.mean(ep_jerks)),
        termination_counts=dict(sorted(term_counter.items())),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministically evaluate a saved Air65 PPO policy.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vecnormalize", type=Path, default=None)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
    )
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    logger = configure_logging("INFO")
    metrics = evaluate_policy_deterministic(
        args.checkpoint,
        project_root=args.project_root,
        vecnormalize_path=args.vecnormalize,
        n_episodes=args.episodes,
        base_seed=args.seed,
    )
    logger.info(
        "Evaluation (%d episodes) | mean_reward=%.2f +- %.2f | mean_len=%.1f | "
        "success=%.1f%% | crash=%.1f%% | mean_pos_err=%.3f m | mean_jerk=%.3f",
        metrics.episodes,
        metrics.mean_reward,
        metrics.std_reward,
        metrics.mean_episode_length,
        100.0 * metrics.success_rate,
        100.0 * metrics.crash_rate,
        metrics.mean_pos_error_m,
        metrics.mean_action_jerk,
    )
    if args.output_json is not None:
        metrics.save_json(args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
