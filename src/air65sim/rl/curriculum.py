"""3-Stage Observation Curriculum Manager & Stage-2 PPO Trainer (Phase 7).

Implements `PROMPT_AND_PRD.md` (v0.2-draft), Section 20.3 & Milestone M7:
- Stage 1 (`stage1_rate_hover`): `Air65GymEnv` — controller familiarization, rate/attitude hover.
- Stage 2 (`stage2_privileged_gates`): `Stage2GateRacingEnv` — headless relative-gate racing +
  soft landing scaffold (`is_sim_to_real_clean = False`; never claimed as camera-only autonomy).
- Stage 3 (`stage3_visual_fpv`): `VirtualEcosystemGymEnv` — strictly hardware-equivalent zero-GT
  240p FPV perception + MAVLink 20 Hz + Virtual RC 100 Hz (`is_sim_to_real_clean = True`).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from air65sim.rl.callbacks import RewardComponentsCallback
from air65sim.rl.domain_randomization import DomainRandomizationConfig
from air65sim.rl.env import Air65EnvConfig, Air65GymEnv
from air65sim.rl.plotting import plot_training_history, write_metrics_csv
from air65sim.rl.stage2_gate_env import Stage2GateEnvConfig, Stage2GateRacingEnv
from air65sim.rl.train import format_utc7_timestamp
from air65sim.rl.visual_env import VirtualEcosystemEnvConfig, VirtualEcosystemGymEnv
from air65sim.utils.config import (
    load_controller_config,
    load_rl_config,
    load_simulation_config,
    load_vehicle_config,
)
from air65sim.utils.logging import configure_logging
from air65sim.utils.reproducibility import seed_everything, write_config_snapshot

CurriculumStageId = Literal[
    "stage1_rate_hover",
    "stage2_privileged_gates",
    "stage3_visual_fpv",
]


@dataclass(frozen=True)
class CurriculumStageSpec:
    """Metadata and sim-to-real cleanliness boundary for each curriculum stage."""

    stage_id: CurriculumStageId
    order: int
    title: str
    default_rl_config: str
    is_sim_to_real_clean: bool
    uses_fpv_camera: bool
    description: str


CURRICULUM_STAGES: tuple[CurriculumStageSpec, ...] = (
    CurriculumStageSpec(
        stage_id="stage1_rate_hover",
        order=1,
        title="Stage 1 — Rate & Attitude Hover Stabilization",
        default_rl_config="configs/rl/ppo_rate_control.yaml",
        is_sim_to_real_clean=False,
        uses_fpv_camera=False,
        description="Onboard IMU + 6D estimated attitude + privileged hover target error.",
    ),
    CurriculumStageSpec(
        stage_id="stage2_privileged_gates",
        order=2,
        title="Stage 2 — Privileged Relative-Gate Racing & Soft Landing",
        default_rl_config="configs/rl/ppo_gate_navigation.yaml",
        is_sim_to_real_clean=False,
        uses_fpv_camera=False,
        description="Development scaffold: body-frame relative gate vectors & velocity (not camera autonomy).",
    ),
    CurriculumStageSpec(
        stage_id="stage3_visual_fpv",
        order=3,
        title="Stage 3 — Zero-Ground-Truth 240p Visual FPV + MAVLink 20 Hz",
        default_rl_config="configs/rl/ppo_gate_detector_240p.yaml",
        is_sim_to_real_clean=True,
        uses_fpv_camera=True,
        description="Sim-to-real clean boundary: 240p FPV camera + parsed MAVLink 20 Hz + Virtual RC 100 Hz.",
    ),
)


def make_curriculum_env(
    stage: CurriculumStageId,
    *,
    project_root: str | Path,
    domain_randomization: DomainRandomizationConfig | None = None,
    target_laps: int = 1,
) -> gym.Env[Any, Any]:
    """Instantiate any of the 3 curriculum stages with consistent configuration."""
    root = Path(project_root)
    dr = domain_randomization or DomainRandomizationConfig(enabled=False)

    if stage == "stage1_rate_hover":
        return Air65GymEnv(project_root=root, config=Air65EnvConfig(high_fidelity=True))
    if stage == "stage2_privileged_gates":
        return Stage2GateRacingEnv(
            project_root=root,
            config=Stage2GateEnvConfig(target_laps=target_laps, domain_randomization=dr),
        )
    if stage == "stage3_visual_fpv":
        return VirtualEcosystemGymEnv(
            project_root=root,
            config=VirtualEcosystemEnvConfig(
                observation_mode="gate_detector_240p",
                task="gate_race",
                target_laps=target_laps,
                domain_randomization=dr,
            ),
        )
    raise ValueError(f"Unknown curriculum stage: {stage!r}")


@dataclass(frozen=True)
class Stage2PPOTrainResult:
    """Artifacts saved by a Stage-2 privileged gate-navigation PPO run."""

    run_id: str
    checkpoint_path: Path
    vecnormalize_path: Path
    snapshot_path: Path
    metrics_csv_path: Path
    plot_path: Path
    total_timesteps: int
    seed: int


def train_stage2_gate_ppo(
    *,
    project_root: str | Path,
    rl_config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    total_timesteps: int = 100_000,
    n_envs: int = 4,
    seed: int | None = None,
    target_laps: int = 1,
    domain_randomization: DomainRandomizationConfig | None = None,
    ppo_overrides: dict[str, Any] | None = None,
    enable_tensorboard: bool = False,
    use_subproc: bool = False,
    verbose: int = 1,
) -> Stage2PPOTrainResult:
    """Train headless Stage-2 Privileged Gate-Racing PPO scaffold (PRD Section 20.3 Stage 2)."""
    root = Path(project_root)
    logger = configure_logging("INFO")
    cfg_path = (
        root / "configs" / "rl" / "ppo_gate_navigation.yaml"
        if rl_config_path is None
        else Path(rl_config_path)
    )
    rl_cfg = load_rl_config(cfg_path)
    sim_cfg = load_simulation_config(root / "configs" / "simulation.yaml")
    veh_cfg = load_vehicle_config(root / rl_cfg.vehicle_config)
    ctrl_cfg = load_controller_config(root / rl_cfg.controller_config)

    active_seed = rl_cfg.seed if seed is None else int(seed)
    seed_everything(active_seed)

    env_cfg = Stage2GateEnvConfig(
        vehicle_name=veh_cfg.vehicle.id,
        rl_action_hz=rl_cfg.rl_action_hz,
        target_laps=int(target_laps),
        domain_randomization=domain_randomization or DomainRandomizationConfig(enabled=False),
    )
    probe = Stage2GateRacingEnv(project_root=root, config=env_cfg)
    try:
        check_env(probe, warn=True)
        hover_thr = float(probe._hover_throttle_action)
    finally:
        probe.close()

    exp_root = (root / "experiments") if output_dir is None else Path(output_dir)
    ckpt_dir = exp_root / "checkpoints"
    cfg_dir = exp_root / "configs"
    logs_dir = exp_root / "logs"
    plots_dir = exp_root / "plots"
    tb_dir = exp_root / "tensorboard"
    for d in (ckpt_dir, cfg_dir, logs_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)
    if enable_tensorboard:
        tb_dir.mkdir(parents=True, exist_ok=True)

    run_id = f"{rl_cfg.experiment_name}_seed{active_seed}_{format_utc7_timestamp()}"
    snapshot_path = write_config_snapshot(
        cfg_dir / f"{run_id}_snapshot.json",
        seed=active_seed,
        configs={
            "rl": rl_cfg,
            "simulation": sim_cfg,
            "vehicle": veh_cfg,
            "controller": ctrl_cfg,
            "stage2_env": asdict(env_cfg),
            "is_sim_to_real_clean": False,
        },
    )

    ppo_kwargs: dict[str, Any] = dict(rl_cfg.ppo_hyperparameters)
    if ppo_overrides:
        ppo_kwargs.update(ppo_overrides)
    ppo_kwargs.pop("lr_end", None)
    log_std_init = float(ppo_kwargs.pop("log_std_init", -0.9))
    net_arch = [int(h) for h in ppo_kwargs.pop("net_arch", [128, 128])]
    ppo_kwargs.pop("activation", None)
    ppo_kwargs.pop("use_vec_normalize", None)
    init_bias = bool(ppo_kwargs.pop("init_throttle_bias_to_hover", True))
    ppo_kwargs["policy_kwargs"] = {
        "log_std_init": log_std_init,
        "net_arch": {"pi": net_arch, "vf": net_arch},
        "activation_fn": torch.nn.Tanh,
    }

    def _make_one(rank: int) -> Callable[[], gym.Env[Any, Any]]:
        def _init() -> gym.Env[Any, Any]:
            e = Stage2GateRacingEnv(project_root=root, config=env_cfg)
            m: gym.Env[Any, Any] = Monitor(e)
            m.reset(seed=active_seed + rank)
            return m

        return _init

    fns = [_make_one(i) for i in range(max(1, n_envs))]
    base_vec = SubprocVecEnv(fns) if (use_subproc and n_envs > 1) else DummyVecEnv(fns)
    vec_env = VecNormalize(base_vec, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)

    ckpt_stem = ckpt_dir / run_id
    try:
        model = PPO(
            "MlpPolicy",
            vec_env,
            seed=active_seed,
            device="cpu",
            tensorboard_log=str(tb_dir) if enable_tensorboard else None,
            verbose=int(verbose),
            **ppo_kwargs,
        )
        if init_bias and hasattr(model.policy, "action_net"):
            with torch.no_grad():
                model.policy.action_net.weight.mul_(0.1)
                if model.policy.action_net.bias is not None and model.policy.action_net.bias.numel() >= 4:
                    model.policy.action_net.bias.zero_()
                    model.policy.action_net.bias[3] = min(0.8, hover_thr + 0.08)

        reward_cb = RewardComponentsCallback()
        logger.info(
            "Training Stage-2 Privileged Gate Scaffold (%s): timesteps=%d | n_envs=%d | DR=%s",
            run_id,
            total_timesteps,
            n_envs,
            env_cfg.domain_randomization.enabled,
        )
        model.learn(total_timesteps=int(total_timesteps), callback=CallbackList([reward_cb]))

        model.save(str(ckpt_stem))
        checkpoint_path = ckpt_stem.with_suffix(".zip")
        vecnorm_path = ckpt_stem.with_name(f"{ckpt_stem.name}_vecnormalize.pkl")
        vec_env.save(str(vecnorm_path))
        metrics_csv_path = write_metrics_csv(reward_cb.history, logs_dir / f"{run_id}_metrics.csv")
        plot_path = plot_training_history(
            reward_cb.history,
            output_path=plots_dir / f"{run_id}_training_curves.png",
            title=f"Air65 II Stage-2 Privileged Gate PPO — {run_id}",
        )
    finally:
        vec_env.close()

    return Stage2PPOTrainResult(
        run_id=run_id,
        checkpoint_path=checkpoint_path,
        vecnormalize_path=vecnorm_path,
        snapshot_path=snapshot_path,
        metrics_csv_path=metrics_csv_path,
        plot_path=plot_path,
        total_timesteps=int(total_timesteps),
        seed=active_seed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 7 Stage-2 Privileged Gate-Racing Curriculum Trainer (development scaffold)."
    )
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--target-laps", type=int, default=1)
    parser.add_argument("--domain-rand", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    dr_path = args.project_root / "configs" / "domain_randomization.yaml"
    dr_cfg = (
        DomainRandomizationConfig.from_yaml(dr_path, enabled=True)
        if (args.domain_rand and dr_path.is_file())
        else DomainRandomizationConfig(enabled=bool(args.domain_rand))
    )
    train_stage2_gate_ppo(
        project_root=args.project_root,
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        seed=args.seed,
        target_laps=args.target_laps,
        domain_randomization=dr_cfg,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
