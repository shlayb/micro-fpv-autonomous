"""Headless Stable-Baselines3 PPO baseline training runner (Phase 6).

Enforces PRD Section 13, Section 20.5, and Section 31:
- Always runs headless (`render_mode=None`, zero Panda3D dependency).
- Validates the environment with SB3 `check_env` BEFORE starting PPO training.
- Uses `VecNormalize` (observation + reward normalization), linear LR decay,
  calm hover-centered throttle bias initialization, and automatic best-model
  checkpointing (`*_best.zip` + `*_best_vecnormalize.pkl`).
- Saves a reproducible JSON configuration & package-version snapshot per run.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from air65sim.rl.callbacks import BestPolicyEvalCallback, RewardComponentsCallback
from air65sim.rl.env import Air65EnvConfig, Air65GymEnv
from air65sim.rl.plotting import plot_training_history, write_metrics_csv
from air65sim.utils.config import (
    load_controller_config,
    load_rl_config,
    load_simulation_config,
    load_vehicle_config,
)
from air65sim.utils.logging import configure_logging
from air65sim.utils.reproducibility import seed_everything, write_config_snapshot


_TZ_UTC7 = timezone(timedelta(hours=7))


def format_utc7_timestamp(now: datetime | None = None) -> str:
    """Format a filesystem-safe UTC+7 (WIB) timestamp `YYYYMMDD_HHMMSS_UTC7`."""
    dt = datetime.now(_TZ_UTC7) if now is None else now.astimezone(_TZ_UTC7)
    return dt.strftime("%Y%m%d_%H%M%S_UTC7")


@dataclass(frozen=True)
class PPOTrainResult:
    """Artifacts and metadata produced by a PPO training run."""

    experiment_name: str
    run_id: str
    checkpoint_path: Path
    vecnormalize_path: Path | None
    best_checkpoint_path: Path | None
    best_vecnormalize_path: Path | None
    snapshot_path: Path
    metrics_csv_path: Path
    plot_path: Path
    total_timesteps: int
    seed: int


@dataclass(frozen=True)
class _HeadlessEnvFactory:
    """Picklable env factory for Windows-safe `SubprocVecEnv` and `DummyVecEnv`."""

    project_root: Path
    env_config: Air65EnvConfig
    seed: int

    def __call__(self) -> Monitor:
        env = Air65GymEnv(
            project_root=self.project_root,
            config=self.env_config,
            render_mode=None,
        )
        env.reset(seed=self.seed)
        return Monitor(env)


def make_headless_env(
    *,
    project_root: Path,
    env_config: Air65EnvConfig,
    seed: int,
) -> _HeadlessEnvFactory:
    """Factory returning a monitored headless `Air65GymEnv` instance (Windows spawn-safe)."""
    return _HeadlessEnvFactory(
        project_root=project_root,
        env_config=env_config,
        seed=seed,
    )


def _linear_lr_schedule(lr_start: float, lr_end: float) -> Callable[[float], float]:
    """SB3 linear learning-rate schedule (`progress_remaining`: 1.0 -> 0.0)."""
    start = float(lr_start)
    end = float(lr_end)

    def _schedule(progress_remaining: float) -> float:
        return end + float(progress_remaining) * (start - end)

    return _schedule


def _resolve_activation(name: str) -> type[nn.Module]:
    lookup = {
        "tanh": nn.Tanh,
        "relu": nn.ReLU,
        "elu": nn.ELU,
        "silu": nn.SiLU,
    }
    key = name.strip().lower()
    if key not in lookup:
        raise ValueError(f"Unsupported activation={name!r}; expected one of {sorted(lookup)}.")
    return lookup[key]


def train_ppo(
    *,
    project_root: str | Path,
    rl_config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    total_timesteps: int = 2048,
    n_envs: int = 1,
    seed: int | None = None,
    env_config: Air65EnvConfig | None = None,
    ppo_overrides: dict[str, Any] | None = None,
    enable_tensorboard: bool = True,
    use_subproc: bool | None = None,
    eval_freq: int | None = None,
    high_fidelity: bool = False,
    resume_checkpoint: str | Path | None = None,
    verbose: int = 0,
) -> PPOTrainResult:
    """Run headless SB3 PPO training with VecNormalize, hover-bias init, and best-model eval."""
    root = Path(project_root)
    logger = configure_logging("INFO")

    cfg_path = (
        root / "configs" / "rl" / "ppo_rate_control.yaml"
        if rl_config_path is None
        else Path(rl_config_path)
    )
    rl_cfg = load_rl_config(cfg_path)
    sim_cfg = load_simulation_config(root / "configs" / "simulation.yaml")
    veh_cfg = load_vehicle_config(root / rl_cfg.vehicle_config)
    ctrl_cfg = load_controller_config(root / rl_cfg.controller_config)

    active_seed = rl_cfg.seed if seed is None else int(seed)
    seed_everything(active_seed)

    active_env_cfg = env_config or Air65EnvConfig(
        vehicle_name=veh_cfg.vehicle.id,
        rl_action_hz=rl_cfg.rl_action_hz,
        high_fidelity=high_fidelity,
    )

    # Mandatory pre-training SB3 check_env gate (PRD Section 13 & 31)
    probe_env = Air65GymEnv(project_root=root, config=active_env_cfg, render_mode=None)
    try:
        check_env(probe_env, warn=True)
        hover_throttle_action = float(probe_env._hover_throttle_action)
    finally:
        probe_env.close()
    logger.info(
        "SB3 check_env PASSED for headless Air65GymEnv (%s, hover_thr_action=%.3f).",
        active_env_cfg.vehicle_name,
        hover_throttle_action,
    )

    exp_root = (root / "experiments") if output_dir is None else Path(output_dir)
    ckpt_dir = exp_root / "checkpoints"
    cfg_snap_dir = exp_root / "configs"
    logs_dir = exp_root / "logs"
    plots_dir = exp_root / "plots"
    tb_dir = exp_root / "tensorboard"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg_snap_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    if enable_tensorboard:
        tb_dir.mkdir(parents=True, exist_ok=True)

    ts_utc7 = format_utc7_timestamp()
    run_id = f"{rl_cfg.experiment_name}_seed{active_seed}_{ts_utc7}"

    snapshot_path = write_config_snapshot(
        cfg_snap_dir / f"{run_id}_snapshot.json",
        seed=active_seed,
        configs={
            "rl": rl_cfg,
            "simulation": sim_cfg,
            "vehicle": veh_cfg,
            "controller": ctrl_cfg,
        },
    )

    # Extract custom PPO helper keys cleanly from YAML before passing to SB3 PPO(...)
    ppo_kwargs: dict[str, Any] = dict(rl_cfg.ppo_hyperparameters)
    if ppo_overrides:
        ppo_kwargs.update(ppo_overrides)

    lr_end = ppo_kwargs.pop("lr_end", None)
    log_std_init = ppo_kwargs.pop("log_std_init", None)
    net_arch = ppo_kwargs.pop("net_arch", None)
    activation_name = ppo_kwargs.pop("activation", None)
    use_vec_normalize = bool(ppo_kwargs.pop("use_vec_normalize", True))
    init_throttle_bias = bool(ppo_kwargs.pop("init_throttle_bias_to_hover", True))

    if lr_end is not None and "learning_rate" in ppo_kwargs and isinstance(ppo_kwargs["learning_rate"], (int, float)):
        ppo_kwargs["learning_rate"] = _linear_lr_schedule(float(ppo_kwargs["learning_rate"]), float(lr_end))

    policy_kwargs: dict[str, Any] = dict(ppo_kwargs.pop("policy_kwargs", {}))
    if log_std_init is not None:
        policy_kwargs["log_std_init"] = float(log_std_init)
    if net_arch is not None:
        arch_list = [int(h) for h in net_arch]
        policy_kwargs["net_arch"] = {"pi": arch_list, "vf": arch_list}
    if activation_name is not None:
        policy_kwargs["activation_fn"] = _resolve_activation(str(activation_name))
    if policy_kwargs:
        ppo_kwargs["policy_kwargs"] = policy_kwargs

    # Keep rollout buffer per env balanced across parallel workers and evenly divisible by batch_size
    if n_envs > 1 and "n_steps" in ppo_kwargs and (ppo_overrides is None or "n_steps" not in ppo_overrides):
        import math as _math

        target_buf = max(256, int(ppo_kwargs["n_steps"]))
        bs = max(1, int(ppo_kwargs.get("batch_size", 64)))
        step_quantum = bs // _math.gcd(bs, n_envs)
        per_env = max(128, target_buf // n_envs)
        per_env = int(_math.ceil(per_env / step_quantum) * step_quantum)
        ppo_kwargs["n_steps"] = per_env

    env_fns = [
        make_headless_env(
            project_root=root,
            env_config=active_env_cfg,
            seed=active_seed + i,
        )
        for i in range(max(1, n_envs))
    ]
    spawn_subproc = (n_envs > 1) if use_subproc is None else bool(use_subproc and n_envs > 1)
    base_vec_env = SubprocVecEnv(env_fns) if spawn_subproc else DummyVecEnv(env_fns)
    gamma_val = float(ppo_kwargs.get("gamma", 0.99))

    resume_path = Path(resume_checkpoint) if resume_checkpoint is not None else None
    if resume_path is not None and not resume_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

    resume_vn_path = (
        resume_path.with_name(f"{resume_path.stem}_vecnormalize.pkl")
        if resume_path is not None
        else None
    )
    if use_vec_normalize:
        if resume_vn_path is not None and resume_vn_path.is_file():
            vec_env: Any = VecNormalize.load(str(resume_vn_path), base_vec_env)
            vec_env.training = True
            vec_env.norm_reward = True
        else:
            vec_env = VecNormalize(
                base_vec_env,
                norm_obs=True,
                norm_reward=True,
                clip_obs=10.0,
                clip_reward=10.0,
                gamma=gamma_val,
            )
    else:
        vec_env = base_vec_env

    checkpoint_stem = ckpt_dir / run_id
    best_stem = ckpt_dir / f"{run_id}_best"
    vecnorm_path: Path | None = None
    best_ckpt_path: Path | None = None
    best_vn_path: Path | None = None

    try:
        if resume_path is not None:
            resume_kwargs: dict[str, Any] = {}
            for key in ("n_steps", "batch_size", "n_epochs", "ent_coef", "clip_range", "learning_rate"):
                if key in ppo_kwargs:
                    resume_kwargs[key] = ppo_kwargs[key]
            model = PPO.load(
                str(resume_path),
                env=vec_env,
                device="cpu",
                tensorboard_log=str(tb_dir) if enable_tensorboard else None,
                seed=active_seed,  # otherwise SB3 reuses the checkpoint's seed
                **resume_kwargs,
            )
            model.verbose = int(verbose)
            logger.info("Resumed PPO weights from %s (vecnorm=%s)", resume_path, resume_vn_path)
        else:
            model = PPO(
                policy="MlpPolicy",
                env=vec_env,
                seed=active_seed,
                tensorboard_log=str(tb_dir) if enable_tensorboard else None,
                verbose=int(verbose),
                **ppo_kwargs,
            )

            # Calm initial output layer centered on hover throttle (prevents step-1 skyrocket & flip!)
            if init_throttle_bias and hasattr(model.policy, "action_net"):
                with torch.no_grad():
                    model.policy.action_net.weight.mul_(0.1)
                    if model.policy.action_net.bias is not None and model.policy.action_net.bias.numel() >= 4:
                        model.policy.action_net.bias.zero_()
                        model.policy.action_net.bias[3] = hover_throttle_action

        reward_cb = RewardComponentsCallback()
        callbacks: list[Any] = [reward_cb]
        active_eval_freq = (
            int(eval_freq)
            if eval_freq is not None
            else (16_384 if total_timesteps >= 16_384 else 0)
        )
        best_cb: BestPolicyEvalCallback | None = None
        if active_eval_freq > 0:
            best_cb = BestPolicyEvalCallback(
                project_root=root,
                env_config=active_env_cfg,
                best_checkpoint_stem=best_stem,
                eval_freq_timesteps=active_eval_freq,
                n_eval_episodes=5,
                base_seed=2000,
                verbose=int(verbose),
            )
            callbacks.append(best_cb)

        logger.info(
            "Starting headless PPO training: run_id=%s | timesteps=%d | n_envs=%d | "
            "vec_norm=%s | hover_bias=%s | seed=%d",
            run_id,
            total_timesteps,
            n_envs,
            use_vec_normalize,
            init_throttle_bias,
            active_seed,
        )
        model.learn(
            total_timesteps=int(total_timesteps),
            callback=CallbackList(callbacks),
            tb_log_name=run_id,
        )

        model.save(str(checkpoint_stem))
        checkpoint_path = checkpoint_stem.with_suffix(".zip")
        if isinstance(vec_env, VecNormalize):
            vecnorm_path = checkpoint_stem.with_name(f"{checkpoint_stem.name}_vecnormalize.pkl")
            vec_env.save(str(vecnorm_path))
        if best_cb is not None:
            best_ckpt_path = best_cb.best_checkpoint_path
            best_vn_path = best_cb.best_vecnormalize_path

        # Save per-run CSV metrics & auto-generate dark aerospace training curves PNG
        all_rows: list[dict[str, Any]] = list(reward_cb.history)
        if best_cb is not None:
            all_rows.extend(best_cb.history)
        all_rows.sort(key=lambda r: float(r.get("timesteps", 0.0)))
        metrics_csv_path = write_metrics_csv(all_rows, logs_dir / f"{run_id}_metrics.csv")
        plot_path = plot_training_history(
            all_rows,
            output_path=plots_dir / f"{run_id}_training_curves.png",
            title=f"Air65 II PPO Training — {run_id}",
        )
    finally:
        vec_env.close()

    logger.info(
        "Saved PPO run %s | ckpt=%s | best=%s | plot=%s | csv=%s",
        run_id,
        checkpoint_path,
        best_ckpt_path,
        plot_path,
        metrics_csv_path,
    )
    return PPOTrainResult(
        experiment_name=rl_cfg.experiment_name,
        run_id=run_id,
        checkpoint_path=checkpoint_path,
        vecnormalize_path=vecnorm_path,
        best_checkpoint_path=best_ckpt_path,
        best_vecnormalize_path=best_vn_path,
        snapshot_path=snapshot_path,
        metrics_csv_path=metrics_csv_path,
        plot_path=plot_path,
        total_timesteps=int(total_timesteps),
        seed=active_seed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train baseline SB3 PPO on Air65GymEnv (headless).")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--n-envs", type=int, default=6)
    parser.add_argument("--eval-freq", type=int, default=16_384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--high-fidelity",
        action="store_true",
        help="Train with Level-3 motor lag, 1S voltage sag scaling, whoop aerodynamics, and TPA.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional existing PPO .zip checkpoint to continue/fine-tune from.",
    )
    parser.add_argument("--no-subproc", action="store_true", help="Force DummyVecEnv instead of SubprocVecEnv.")
    parser.add_argument("--verbose", type=int, default=1)
    args = parser.parse_args(argv)

    train_ppo(
        project_root=args.project_root,
        rl_config_path=args.config,
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        seed=args.seed,
        use_subproc=not args.no_subproc,
        eval_freq=args.eval_freq,
        high_fidelity=args.high_fidelity,
        resume_checkpoint=args.resume,
        verbose=args.verbose,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
