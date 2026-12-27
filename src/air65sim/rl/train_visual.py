"""Training entrypoint for Jalur 2 Virtual FPV Ecosystem RL (MAVLink 20 Hz + FPV Camera).

Trains a sim-to-real-clean PPO policy using `VirtualEcosystemGymEnv`:
- `telemetry_plus_video` (default): `MultiInputPolicy` with custom `VisualTelemetryExtractor`
  (CoordConv 4-layer spatial CNN on stacked RGB FPV frames + LayerNorm MLP on MAVLink 20 Hz
  telemetry). Zero ground-truth position, altitude, or velocity enters the policy.
- `telemetry_only`: `MlpPolicy` on MAVLink 20 Hz telemetry only.

All actions pass through `RLActionAdapter -> VirtualRCTransmitter (100 Hz, 11-bit) ->
VirtualRCLink -> VirtualRCReceiver -> 4 kHz Python FC -> 10 kHz 6-DOF Level-3 physics`.

Usage:
  python -m air65sim.rl.train_visual --timesteps 80000 --n-envs 4
  python -m air65sim.rl.train_visual --mode telemetry_only --timesteps 100000 --n-envs 6
  python -m air65sim.rl.train_visual --backend warp --n-envs 256 --timesteps 2000000   # GPU
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from torch import nn

from air65sim.rl.callbacks import RewardComponentsCallback
from air65sim.rl.domain_randomization import DomainRandomizationConfig
from air65sim.rl.plotting import plot_training_history, write_metrics_csv
from air65sim.rl.train import _linear_lr_schedule, format_utc7_timestamp
from air65sim.rl.visual_env import (
    EcosystemRLMode,
    EcosystemTaskMode,
    VirtualEcosystemEnvConfig,
    VirtualEcosystemGymEnv,
    gate_detector_obs_history,
)
from air65sim.utils.config import (
    apply_overrides,
    load_controller_config,
    load_rl_config,
    load_simulation_config,
    load_vehicle_config,
)
from air65sim.utils.logging import configure_logging
from air65sim.utils.reproducibility import seed_everything, write_config_snapshot

SimBackend = Literal["cpu", "warp"]


class VisualTelemetryExtractor(BaseFeaturesExtractor):
    """Compact CoordConv CNN + MAVLink Telemetry MLP feature extractor for `MultiInputPolicy`.

    Appends fixed normalized camera pixel coordinates `(u, v) in [-1, 1]^2` (pure sensor-frame
    pixel coordinates, zero ground truth) so the spatial CNN directly reads gate/floor location
    and scale for visual hover & altitude stabilization.
    """

    def __init__(
        self,
        observation_space: spaces.Dict,
        *,
        vision_dim: int = 128,
        telemetry_dim: int = 64,
    ) -> None:
        super().__init__(observation_space, features_dim=vision_dim + telemetry_dim)

        img_space = observation_space.spaces["image"]
        telem_space = observation_space.spaces["telemetry"]
        assert isinstance(img_space, spaces.Box)
        assert isinstance(telem_space, spaces.Box)
        c_in, h, w = int(img_space.shape[0]), int(img_space.shape[1]), int(img_space.shape[2])
        telem_in = int(telem_space.shape[0])

        # Fixed CoordConv (u, v) pixel coordinate channels in [-1, 1] (no ground truth)
        ys = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(1, 1, h, w)
        xs = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(1, 1, h, w)
        self.register_buffer("_coord_grid", torch.cat([xs, ys], dim=1), persistent=False)

        if min(h, w) >= 160:
            # 240p+ (e.g. 320x240) spatial pyramid: stride 4->2->2->2->2 keeps 4x5 spatial grid & low VRAM
            self.cnn = nn.Sequential(
                nn.Conv2d(c_in + 2, 16, kernel_size=8, stride=4, padding=2),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Flatten(),
            )
        else:
            # Compact low-res branch (backward-compatible with 64x48 checkpoints)
            self.cnn = nn.Sequential(
                nn.Conv2d(c_in + 2, 16, kernel_size=5, stride=2, padding=2),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Flatten(),
            )
        with torch.no_grad():
            dummy = torch.zeros(1, c_in + 2, h, w)
            flat_dim = int(self.cnn(dummy).shape[1])

        self.vision_head = nn.Sequential(
            nn.Linear(flat_dim, vision_dim),
            nn.LayerNorm(vision_dim),
            nn.Tanh(),
        )
        self.telemetry_net = nn.Sequential(
            nn.Linear(telem_in, telemetry_dim),
            nn.LayerNorm(telemetry_dim),
            nn.Tanh(),
        )

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        img = observations["image"]
        if img.dtype == torch.uint8:
            img = img.float() / 255.0
        else:
            img = img.float()
            # Guard in case caller passed unnormalized float [0, 255]
            if img.numel() > 0 and float(img.detach().max()) > 1.5:
                img = img / 255.0

        coords = self._coord_grid.expand(img.shape[0], -1, -1, -1).to(
            device=img.device, dtype=img.dtype
        )
        vis_feat = self.vision_head(self.cnn(torch.cat([img, coords], dim=1)))
        tel_feat = self.telemetry_net(observations["telemetry"].float())
        return torch.cat([vis_feat, tel_feat], dim=1)


class _VisualEnvFactory:
    """Picklable Windows spawn-safe factory for `SubprocVecEnv` visual ecosystem workers."""

    def __init__(
        self,
        project_root: Path,
        env_config: VirtualEcosystemEnvConfig,
        seed: int,
    ) -> None:
        self.project_root = Path(project_root)
        self.env_config = env_config
        self.seed = int(seed)

    def __call__(self) -> gym.Env[Any, Any]:
        env = VirtualEcosystemGymEnv(
            project_root=self.project_root,
            config=self.env_config,
            render_mode=None,
        )
        env.reset(seed=self.seed)
        return Monitor(env)


class LiveCheckpointCallback(BaseCallback):
    """Atomically writes `_live_latest.zip` after each rollout for zero-overhead `--watch` 3D viewing."""

    def __init__(self, live_stem: Path, *, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self._live_stem = Path(live_stem)
        self._tmp_zip = self._live_stem.with_name(f"{self._live_stem.name}_tmp.zip")
        self._dst_zip = self._live_stem.with_suffix(".zip")

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        try:
            self._live_stem.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self._tmp_zip))
            os.replace(self._tmp_zip, self._dst_zip)
            vec_env = self.model.get_env()
            if isinstance(vec_env, VecNormalize) and vec_env.norm_obs:
                tmp_vn = self._live_stem.with_name(f"{self._live_stem.name}_tmp_vecnormalize.pkl")
                dst_vn = self._live_stem.with_name(f"{self._live_stem.name}_vecnormalize.pkl")
                vec_env.save(str(tmp_vn))
                os.replace(tmp_vn, dst_vn)
        except OSError:
            pass


class BestVisualPolicyEvalCallback(BaseCallback):
    """Periodic deterministic evaluator saving the best Jalur-2 checkpoint."""

    def __init__(
        self,
        *,
        project_root: Path,
        env_config: VirtualEcosystemEnvConfig,
        best_checkpoint_stem: Path,
        eval_freq_timesteps: int = 8_192,
        n_eval_episodes: int = 4,
        base_seed: int = 2000,
        verbose: int = 1,
        backend: SimBackend = "cpu",
        sim_device: str = "auto",
    ) -> None:
        super().__init__(verbose=verbose)
        self._backend = backend
        self._sim_device = sim_device
        self._project_root = Path(project_root)
        self._env_config = env_config
        self._best_stem = Path(best_checkpoint_stem)
        self._eval_freq = max(1, int(eval_freq_timesteps))
        self._n_eval_episodes = max(1, int(n_eval_episodes))
        self._base_seed = int(base_seed)
        self._next_eval_step = self._eval_freq
        self.best_mean_reward: float = -float("inf")
        self.best_checkpoint_path: Path | None = None
        self.best_vecnormalize_path: Path | None = None
        self._eval_env: Any = None
        self.history: list[dict[str, float]] = []

    def _on_training_start(self) -> None:
        if self._backend == "warp":
            from air65sim.gpu.race_env import WarpGateRaceVecEnv

            self._eval_env = WarpGateRaceVecEnv(
                self._n_eval_episodes,
                self._env_config,
                project_root=self._project_root,
                device=self._sim_device,
            )
            return
        self._eval_env = VirtualEcosystemGymEnv(
            project_root=self._project_root,
            config=self._env_config,
            render_mode=None,
        )

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next_eval_step:
            return True
        while self._next_eval_step <= self.num_timesteps:
            self._next_eval_step += self._eval_freq
        self._run_eval()
        return True

    def _normalize_obs_if_needed(self, obs: Any) -> Any:
        vec_env = self.model.get_env()
        if isinstance(vec_env, VecNormalize) and vec_env.norm_obs and isinstance(obs, np.ndarray):
            mean = vec_env.obs_rms.mean
            var = vec_env.obs_rms.var
            eps = float(getattr(vec_env, "epsilon", 1e-8))
            clip_obs = float(vec_env.clip_obs)
            return np.clip((obs - mean) / np.sqrt(var + eps), -clip_obs, clip_obs).astype(np.float32)
        return obs

    def _fly_one_by_one(self) -> list[dict[str, Any]]:
        """Final `info` of every evaluation episode, plus its `episode` totals."""
        results = []
        for i in range(self._n_eval_episodes):
            obs, _info = self._eval_env.reset(seed=self._base_seed + i)
            done = False
            ep_rew = 0.0
            info: dict[str, Any] = {}
            while not done:
                norm_obs = self._normalize_obs_if_needed(obs)
                action, _ = self.model.predict(norm_obs, deterministic=True)
                obs, reward, terminated, truncated, info = self._eval_env.step(action)
                ep_rew += float(reward)
                done = bool(terminated or truncated)
            results.append({**info, "episode": {"r": ep_rew, "l": info["step_count"]}})
        return results

    def _fly_batch(self) -> list[dict[str, Any]]:
        """Like `_fly_one_by_one`, with one environment of the batch per episode."""
        env = self._eval_env
        env.seed(self._base_seed)
        obs = env.reset()
        results: list[dict[str, Any] | None] = [None] * env.num_envs
        while any(r is None for r in results):
            action, _ = self.model.predict(self._normalize_obs_if_needed(obs), deterministic=True)
            obs, _, dones, infos = env.step(action)
            for i in np.flatnonzero(dones):
                if results[i] is None:
                    results[i] = infos[i]
        return [r for r in results if r is not None]

    def _run_eval(self) -> None:
        assert self._eval_env is not None
        episodes = self._fly_batch() if self._backend == "warp" else self._fly_one_by_one()
        ep_rewards = [float(e["episode"]["r"]) for e in episodes]
        ep_lengths = [int(e["episode"]["l"]) for e in episodes]
        ep_pos_errs = [float(e["mean_episode_pos_error_m"]) for e in episodes]
        ep_gates = [float(e["gates_passed"]) for e in episodes]
        ep_laps = [float(e["laps_completed"]) for e in episodes]
        landings = sum(bool(e["landed_safely"]) for e in episodes)
        successes = sum(bool(e["is_success"]) for e in episodes)
        crashes = sum(e["termination_reason"] is not None for e in episodes)

        mean_rew = float(np.mean(ep_rewards))
        mean_len = float(np.mean(ep_lengths))
        mean_err = float(np.mean(ep_pos_errs))
        mean_gates = float(np.mean(ep_gates))
        mean_laps = float(np.mean(ep_laps))
        landed_rate = float(landings / self._n_eval_episodes)
        succ_rate = float(successes / self._n_eval_episodes)
        crash_rate = float(crashes / self._n_eval_episodes)

        self.logger.record("eval/mean_reward", mean_rew)
        self.logger.record("eval/mean_ep_length", mean_len)
        self.logger.record("eval/mean_pos_error_m", mean_err)
        self.logger.record("eval/gates_passed", mean_gates)
        self.logger.record("eval/laps_completed", mean_laps)
        self.logger.record("eval/landed_rate", landed_rate)
        self.logger.record("eval/success_rate", succ_rate)
        self.logger.record("eval/crash_rate", crash_rate)
        self.history.append(
            {
                "timesteps": float(self.num_timesteps),
                "eval/mean_reward": mean_rew,
                "eval/mean_ep_length": mean_len,
                "eval/mean_pos_error_m": mean_err,
                "eval/gates_passed": mean_gates,
                "eval/laps_completed": mean_laps,
                "eval/landed_rate": landed_rate,
                "eval/success_rate": succ_rate,
                "eval/crash_rate": crash_rate,
            }
        )

        if mean_rew > self.best_mean_reward:
            self.best_mean_reward = mean_rew
            self._best_stem.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self._best_stem))
            self.best_checkpoint_path = self._best_stem.with_suffix(".zip")

            vec_env = self.model.get_env()
            if isinstance(vec_env, VecNormalize) and vec_env.norm_obs:
                vn_path = self._best_stem.with_name(f"{self._best_stem.name}_vecnormalize.pkl")
                vec_env.save(str(vn_path))
                self.best_vecnormalize_path = vn_path

            if self.verbose > 0:
                print(
                    f"[VISUAL EVAL @ {self.num_timesteps:7d}] NEW BEST! mean_rew={mean_rew:+7.2f} | "
                    f"gates={mean_gates:.2f} | landed={landed_rate*100:5.1f}% | "
                    f"crash={crash_rate*100:5.1f}% | len={mean_len:5.1f} -> {self.best_checkpoint_path.name}"
                )
        elif self.verbose > 0:
            print(
                f"[VISUAL EVAL @ {self.num_timesteps:7d}] mean_rew={mean_rew:+7.2f} "
                f"(best={self.best_mean_reward:+7.2f}) | gates={mean_gates:.2f} | "
                f"landed={landed_rate*100:5.1f}% | crash={crash_rate*100:5.1f}% | len={mean_len:5.1f}"
            )

    def _on_training_end(self) -> None:
        if self._eval_env is not None:
            self._eval_env.close()
            self._eval_env = None


@dataclass(frozen=True)
class VisualPPOTrainResult:
    """Artifacts produced by a Jalur-2 Virtual Ecosystem PPO training run."""

    experiment_name: str
    run_id: str
    observation_mode: EcosystemRLMode
    checkpoint_path: Path
    vecnormalize_path: Path | None
    best_checkpoint_path: Path | None
    best_vecnormalize_path: Path | None
    snapshot_path: Path
    metrics_csv_path: Path
    plot_path: Path
    total_timesteps: int
    seed: int


class CriticWarmupCallback(BaseCallback):
    """Train only the critic for the first `warmup_steps`, leaving a resumed policy untouched.

    PPO follows the critic's advantages. Right after imitation the critic predicts worse than
    a constant, so early updates push a good policy in arbitrary directions.
    """

    def __init__(self, warmup_steps: int) -> None:
        super().__init__()
        self._warmup_steps = int(warmup_steps)
        self._start = 0

    def _set_actor_trainable(self, trainable: bool) -> None:
        policy = self.model.policy
        for module in (policy.mlp_extractor.policy_net, policy.action_net):
            module.requires_grad_(trainable)
        policy.log_std.requires_grad_(trainable)

    def _on_training_start(self) -> None:
        self._start = self.num_timesteps
        self._set_actor_trainable(False)

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:  # runs just before each PPO update
        self._set_actor_trainable(self.num_timesteps - self._start > self._warmup_steps)

    def _on_training_end(self) -> None:
        self._set_actor_trainable(True)


def pin_observation_statistics(vec_env: VecNormalize) -> None:
    """Fix the observation mean/variance while reward normalization keeps adapting.

    A policy only works with the statistics it was trained on: if they drift, its inputs
    change although its weights do not. A huge sample count makes new data negligible, and
    unlike a flag it is stored in the ordinary `_vecnormalize.pkl` for later resumes.
    """
    vec_env.obs_rms.count = 1.0e12


def train_visual_ppo(
    *,
    project_root: str | Path,
    rl_config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    observation_mode: EcosystemRLMode = "gate_detector_240p",
    task: EcosystemTaskMode = "gate_race",
    target_laps: int = 1,
    yolo_weights_path: str | Path | None = None,
    total_timesteps: int = 80_000,
    n_envs: int = 4,
    seed: int | None = None,
    env_config: VirtualEcosystemEnvConfig | None = None,
    high_fidelity: bool = True,
    takeoff_from_ground: bool = True,
    image_width: int = 320,
    image_height: int = 240,
    analog_effects: bool = False,
    latency_ms: float = 0.0,
    domain_randomization: DomainRandomizationConfig | None = None,
    ppo_overrides: dict[str, Any] | None = None,
    enable_tensorboard: bool = True,
    use_subproc: bool | None = None,
    eval_freq: int | None = None,
    resume_checkpoint: str | Path | None = None,
    reset_log_std: bool = False,
    random_leg_start_prob: float = 0.5,
    obs_history: int | None = None,
    learning_rate: float | None = None,
    freeze_obs_norm: bool = False,
    critic_warmup_steps: int = 0,
    log_std: float | None = None,
    device: str = "auto",
    verbose: int = 1,
    backend: SimBackend = "cpu",
    sim_device: str = "auto",
) -> VisualPPOTrainResult:
    """Train Jalur-2 PPO strictly through 240p Vision + MAVLink 20 Hz + Virtual RC 100 Hz.

    `backend="warp"` steps all environments in one process on `sim_device` (normally the GPU);
    `device` is where PyTorch keeps the policy.
    """
    root = Path(project_root)
    logger = configure_logging("INFO")

    default_cfg_map = {
        "gate_detector_240p": "ppo_gate_detector_240p.yaml",
        "telemetry_plus_video": "ppo_telemetry_video.yaml",
        "telemetry_only": "ppo_telemetry_attitude.yaml",
        "state_estimate": "racing_state.yaml",
    }
    default_cfg_name = default_cfg_map[observation_mode]
    cfg_path = (
        root / "configs" / "rl" / default_cfg_name
        if rl_config_path is None
        else Path(rl_config_path)
    )
    rl_cfg = load_rl_config(cfg_path)
    sim_cfg = load_simulation_config(root / "configs" / "simulation.yaml")
    veh_cfg = load_vehicle_config(root / rl_cfg.vehicle_config)
    ctrl_cfg = load_controller_config(root / rl_cfg.controller_config)

    active_seed = rl_cfg.seed if seed is None else int(seed)
    seed_everything(active_seed)

    resume_path = Path(resume_checkpoint) if resume_checkpoint is not None else None
    if resume_path is not None and not resume_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    if obs_history is None:  # follow the checkpoint, else a single vector
        obs_history = 1
        if resume_path is not None and observation_mode == "gate_detector_240p":
            saved_space = PPO.load(str(resume_path), device="cpu").observation_space
            obs_history = gate_detector_obs_history(saved_space) or 1

    active_env_cfg = env_config or VirtualEcosystemEnvConfig(
        vehicle_name=veh_cfg.vehicle.id,
        observation_mode=observation_mode,
        obs_history=int(obs_history),
        task=task,
        target_laps=int(target_laps),
        yolo_weights_path=str(yolo_weights_path) if yolo_weights_path is not None else None,
        high_fidelity_physics=high_fidelity,
        takeoff_from_ground=takeoff_from_ground,
        image_width=int(image_width),
        image_height=int(image_height),
        policy_rate_hz=rl_cfg.rl_action_hz,
        analog_effects_enabled=analog_effects,
        analog_noise_level=0.06 if analog_effects else 0.0,
        analog_brightness_variation=0.05 if analog_effects else 0.0,
        analog_interference_level=0.04 if analog_effects else 0.0,
        analog_scanline_strength=0.12 if analog_effects else 0.0,
        mavlink_latency_ms=latency_ms,
        video_latency_ms=latency_ms,
        rc_latency_ms=0.5 * latency_ms,
        random_leg_start_prob=float(random_leg_start_prob) if task == "gate_race" else 0.0,
        domain_randomization=domain_randomization or DomainRandomizationConfig(enabled=False),
    )
    if env_config is None:
        active_env_cfg = apply_overrides(
            active_env_cfg, rl_cfg.env_overrides, section="env_overrides"
        )
    # Only raw-pixel end-to-end mode uses MultiInputPolicy + Dict image space
    is_raw_pixel_cnn = active_env_cfg.observation_mode == "telemetry_plus_video"

    if backend == "warp":
        from air65sim.gpu.race_env import check_supported

        check_supported(active_env_cfg)
    else:
        # Pre-training SB3 check_env gate
        probe_env = VirtualEcosystemGymEnv(
            project_root=root, config=active_env_cfg, render_mode=None
        )
        try:
            check_env(probe_env, warn=True)
            hover_throttle_action = float(probe_env._hover_throttle_action)
        finally:
            probe_env.close()
        logger.info(
            "SB3 check_env PASSED for VirtualEcosystemGymEnv (mode=%s, high_fidelity=%s, hover_thr=%.3f).",
            active_env_cfg.observation_mode,
            active_env_cfg.high_fidelity_physics,
            hover_throttle_action,
        )

    exp_root = (root / "experiments") if output_dir is None else Path(output_dir)
    ckpt_dir = exp_root / "checkpoints"
    cfg_snap_dir = exp_root / "configs"
    logs_dir = exp_root / "logs"
    plots_dir = exp_root / "plots"
    tb_dir = exp_root / "tensorboard"
    for d in (ckpt_dir, cfg_snap_dir, logs_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)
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
            "ecosystem_env": asdict(active_env_cfg),
            "simulator": {"backend": backend, "sim_device": sim_device, "n_envs": int(n_envs)},
        },
    )

    ppo_kwargs: dict[str, Any] = dict(rl_cfg.ppo_hyperparameters)
    if ppo_overrides:
        ppo_kwargs.update(ppo_overrides)

    if learning_rate is not None:
        ppo_kwargs["learning_rate"] = float(learning_rate)

    lr_end = ppo_kwargs.pop("lr_end", None)
    log_std_init = ppo_kwargs.pop("log_std_init", -1.2)
    net_arch = ppo_kwargs.pop("net_arch", [128, 128])
    ppo_kwargs.pop("activation", None)
    ppo_kwargs.pop("use_vec_normalize", None)
    init_throttle_bias = bool(ppo_kwargs.pop("init_throttle_bias_to_hover", True))

    if (
        lr_end is not None
        and "learning_rate" in ppo_kwargs
        and isinstance(ppo_kwargs["learning_rate"], (int, float))
    ):
        ppo_kwargs["learning_rate"] = _linear_lr_schedule(
            float(ppo_kwargs["learning_rate"]), float(lr_end)
        )

    arch_list = [int(h) for h in net_arch]
    policy_kwargs: dict[str, Any] = dict(ppo_kwargs.pop("policy_kwargs", {}))
    policy_kwargs["log_std_init"] = float(log_std_init)
    policy_kwargs["net_arch"] = {"pi": arch_list, "vf": arch_list}
    policy_kwargs["activation_fn"] = nn.Tanh
    if is_raw_pixel_cnn:
        policy_kwargs["features_extractor_class"] = VisualTelemetryExtractor
        policy_kwargs["features_extractor_kwargs"] = {
            "vision_dim": 128,
            "telemetry_dim": 64,
        }
        policy_kwargs["normalize_images"] = True
    ppo_kwargs["policy_kwargs"] = policy_kwargs

    if (
        n_envs > 1
        and "n_steps" in ppo_kwargs
        and (ppo_overrides is None or "n_steps" not in ppo_overrides)
    ):
        target_buf = max(256, int(ppo_kwargs["n_steps"]))
        bs = max(1, int(ppo_kwargs.get("batch_size", 64)))
        step_quantum = bs // math.gcd(bs, n_envs)
        per_env = max(64, target_buf // n_envs)
        per_env = int(math.ceil(per_env / step_quantum) * step_quantum)
        ppo_kwargs["n_steps"] = per_env

    base_vec_env: Any
    if backend == "warp":
        from air65sim.gpu.race_env import WarpGateRaceVecEnv

        base_vec_env = WarpGateRaceVecEnv(
            n_envs, active_env_cfg, project_root=root, device=sim_device, seed=active_seed
        )
        hover_throttle_action = base_vec_env._hover_throttle_action
        logger.info("Simulating %d environments on %s.", n_envs, base_vec_env.sim_device)
    else:
        env_fns = [
            _VisualEnvFactory(root, active_env_cfg, active_seed + i)
            for i in range(max(1, n_envs))
        ]
        spawn_subproc = (n_envs > 1) if use_subproc is None else bool(use_subproc and n_envs > 1)
        base_vec_env = SubprocVecEnv(env_fns) if spawn_subproc else DummyVecEnv(env_fns)
    gamma_val = float(ppo_kwargs.get("gamma", 0.99))

    resume_vn_path = (
        resume_path.with_name(f"{resume_path.stem}_vecnormalize.pkl")
        if resume_path is not None
        else None
    )

    # For raw-pixel Dict obs, normalize rewards only; for 34-D detector / 16-D telemetry, normalize obs & rewards
    if (not is_raw_pixel_cnn) and resume_vn_path is not None and resume_vn_path.is_file():
        vec_env: Any = VecNormalize.load(str(resume_vn_path), base_vec_env)
        vec_env.training = True
        vec_env.norm_reward = True
        if freeze_obs_norm:
            pin_observation_statistics(vec_env)
    else:
        vec_env = VecNormalize(
            base_vec_env,
            norm_obs=not is_raw_pixel_cnn,
            norm_reward=True,
            clip_obs=10.0,
            clip_reward=10.0,
            gamma=gamma_val,
        )

    checkpoint_stem = ckpt_dir / run_id
    best_stem = ckpt_dir / f"{run_id}_best"
    vecnorm_path: Path | None = None
    best_ckpt_path: Path | None = None
    best_vn_path: Path | None = None

    # For raw-pixel CNN use GPU automatically; for tiny 34-D / 16-D MLP default auto -> cpu (faster & warning-free)
    resolved_device = (
        ("auto" if is_raw_pixel_cnn else "cpu")
        if device == "auto"
        else device
    )

    try:
        if resume_path is not None:
            resume_kwargs: dict[str, Any] = {}
            for key in (
                "n_steps", "batch_size", "n_epochs", "ent_coef", "clip_range", "learning_rate", "target_kl"
            ):
                if key in ppo_kwargs:
                    resume_kwargs[key] = ppo_kwargs[key]
            model = PPO.load(
                str(resume_path),
                env=vec_env,
                device=resolved_device,
                tensorboard_log=str(tb_dir) if enable_tensorboard else None,
                seed=active_seed,  # otherwise SB3 reuses the checkpoint's seed
                **resume_kwargs,
            )
            model.verbose = int(verbose)
            if reset_log_std and hasattr(model.policy, "log_std"):
                with torch.no_grad():
                    model.policy.log_std.fill_(float(log_std_init))
            if log_std is not None:
                with torch.no_grad():
                    model.policy.log_std.fill_(float(log_std))
            logger.info("Resumed Jalur-2 PPO weights from %s (reset_log_std=%s)", resume_path, reset_log_std)
        else:
            policy_type = "MultiInputPolicy" if is_raw_pixel_cnn else "MlpPolicy"
            model = PPO(
                policy=policy_type,
                env=vec_env,
                seed=active_seed,
                device=resolved_device,
                tensorboard_log=str(tb_dir) if enable_tensorboard else None,
                verbose=int(verbose),
                **ppo_kwargs,
            )
            if init_throttle_bias and hasattr(model.policy, "action_net"):
                # Slight positive throttle offset on ground takeoff so episode 1 lifts cleanly off z=0
                init_thr_bias = (
                    min(0.8, hover_throttle_action + 0.08)
                    if active_env_cfg.takeoff_from_ground
                    else hover_throttle_action
                )
                with torch.no_grad():
                    model.policy.action_net.weight.mul_(0.1)
                    if (
                        model.policy.action_net.bias is not None
                        and model.policy.action_net.bias.numel() >= 4
                    ):
                        model.policy.action_net.bias.zero_()
                        model.policy.action_net.bias[3] = init_thr_bias

        reward_cb = RewardComponentsCallback()
        callbacks: list[Any] = [reward_cb, LiveCheckpointCallback(ckpt_dir / "_live_latest")]
        if critic_warmup_steps > 0:
            callbacks.append(CriticWarmupCallback(critic_warmup_steps))
        if eval_freq is not None:
            active_eval_freq = int(eval_freq)
        elif total_timesteps < 8_192:
            active_eval_freq = 0
        else:  # a large batch collects 8192 steps in a second or two
            active_eval_freq = min(65_536, int(total_timesteps)) if backend == "warp" else 8_192
        best_cb: BestVisualPolicyEvalCallback | None = None
        if active_eval_freq > 0:
            best_cb = BestVisualPolicyEvalCallback(
                project_root=root,
                # Evaluation always flies the whole course from the ground
                # and, for state_estimate, with the real camera and Kalman filter
                env_config=replace(
                    active_env_cfg, random_leg_start_prob=0.0, state_source="filter"
                ),
                best_checkpoint_stem=best_stem,
                eval_freq_timesteps=active_eval_freq,
                # with 4, a lucky flight often picked the "best" policy
                n_eval_episodes=64 if backend == "warp" else 10,
                base_seed=2000,
                verbose=int(verbose),
                backend=backend,
                sim_device=sim_device,
            )
            callbacks.append(best_cb)

        logger.info(
            "Starting Jalur-2 PPO training: run_id=%s | mode=%s | task=%s | timesteps=%d | n_envs=%d | "
            "high_fidelity=%s | analog=%s | latency=%.1fms | device=%s",
            run_id,
            active_env_cfg.observation_mode,
            active_env_cfg.task,
            total_timesteps,
            n_envs,
            active_env_cfg.high_fidelity_physics,
            active_env_cfg.analog_effects_enabled,
            latency_ms,
            model.device,
        )
        model.learn(
            total_timesteps=int(total_timesteps),
            callback=CallbackList(callbacks),
            tb_log_name=run_id,
        )

        model.save(str(checkpoint_stem))
        checkpoint_path = checkpoint_stem.with_suffix(".zip")
        if isinstance(vec_env, VecNormalize) and vec_env.norm_obs:
            vecnorm_path = checkpoint_stem.with_name(f"{checkpoint_stem.name}_vecnormalize.pkl")
            vec_env.save(str(vecnorm_path))
        if best_cb is not None:
            best_ckpt_path = best_cb.best_checkpoint_path
            best_vn_path = best_cb.best_vecnormalize_path

        all_rows: list[dict[str, Any]] = list(reward_cb.history)
        if best_cb is not None:
            all_rows.extend(best_cb.history)
        all_rows.sort(key=lambda r: float(r.get("timesteps", 0.0)))
        metrics_csv_path = write_metrics_csv(all_rows, logs_dir / f"{run_id}_metrics.csv")
        plot_path = plot_training_history(
            all_rows,
            output_path=plots_dir / f"{run_id}_training_curves.png",
            title=f"Air65 II Visual+MAVLink PPO — {run_id}",
        )
    finally:
        vec_env.close()

    logger.info(
        "Saved Jalur-2 PPO run %s | ckpt=%s | best=%s | plot=%s | csv=%s",
        run_id,
        checkpoint_path,
        best_ckpt_path,
        plot_path,
        metrics_csv_path,
    )
    return VisualPPOTrainResult(
        experiment_name=rl_cfg.experiment_name,
        run_id=run_id,
        observation_mode=active_env_cfg.observation_mode,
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
    parser = argparse.ArgumentParser(
        description="Train Jalur-2 PPO strictly through MAVLink 20 Hz + FPV Camera + Virtual RC 100 Hz."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
    )
    parser.add_argument(
        "--mode",
        choices=("gate_detector_240p", "state_estimate", "telemetry_plus_video", "telemetry_only"),
        default="gate_detector_240p",
        help="Observation mode: gate_detector_240p (Opsi B, default), state_estimate (Kalman filter), "
        "telemetry_plus_video (Opsi A CNN), or telemetry_only.",
    )
    parser.add_argument(
        "--task",
        choices=("gate_race", "hover"),
        default="gate_race",
        help="RL flight task: gate_race (4-gate loop + soft landing, default) or hover.",
    )
    parser.add_argument(
        "--target-laps",
        type=int,
        default=1,
        help="Laps before soft landing on launch pad (default 1 = 4 gates then land with 0 crash; 0 = endless loop).",
    )
    parser.add_argument(
        "--yolo-weights",
        type=Path,
        default=None,
        help="Optional Ultralytics YOLO .pt weights for gate_detector_240p (default: fast OpenCV HSV gate detector).",
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--timesteps", type=int, default=80_000)
    parser.add_argument(
        "--backend",
        choices=("cpu", "warp"),
        default="cpu",
        help="Simulator: cpu = one process per environment (all modes); warp = all environments in "
        "one batch on the GPU (gate_race with gate_detector_240p only).",
    )
    parser.add_argument(
        "--sim-device",
        type=str,
        default="auto",
        help="Device of --backend warp: auto (GPU if present), cuda, cuda:N or cpu.",
    )
    parser.add_argument(
        "--n-envs", type=int, default=None, help="Default: 4, or 256 with --backend warp."
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=None,
        help="Timesteps between evaluations; 0 = off (default: 8192, or 65536 with --backend warp).",
    )
    parser.add_argument("--width", type=int, default=320, help="FPV camera width in pixels (default 320 for 240p).")
    parser.add_argument("--height", type=int, default=240, help="FPV camera height in pixels (default 240 for 240p).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-high-fidelity",
        action="store_true",
        help="Use Level-1 static motor physics instead of Level-3 dynamic motor+aero.",
    )
    parser.add_argument(
        "--air-spawn",
        action="store_true",
        help="Spawn mid-air around target altitude instead of taking off from z=0 ground.",
    )
    parser.add_argument(
        "--analog-effects",
        action="store_true",
        help="Enable analog FPV noise, scanlines, brightness drift, and RF interference.",
    )
    parser.add_argument(
        "--latency-ms",
        type=float,
        default=0.0,
        help="Simulated transport latency [ms] applied to virtual MAVLink/video links.",
    )
    parser.add_argument(
        "--domain-rand",
        action="store_true",
        help="Enable provenance-audited Phase-7 domain randomization (configs/domain_randomization.yaml).",
    )
    parser.add_argument(
        "--domain-rand-config",
        type=Path,
        default=None,
        help="Optional custom YAML path for Phase-7 domain randomization.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional existing Jalur-2 PPO .zip checkpoint to continue/fine-tune from.",
    )
    parser.add_argument(
        "--reset-std",
        action="store_true",
        help="When resuming from a hover checkpoint into gate_race, reset policy action log_std for exploration.",
    )
    parser.add_argument(
        "--log-std",
        type=float,
        default=None,
        help="When resuming, set the exploration noise to this log std (-2.5 = stick noise 0.08). "
        "Useful once a long run has reduced it too far to keep learning.",
    )
    parser.add_argument(
        "--random-leg-prob",
        type=float,
        default=0.5,
        help="Fraction of gate_race training episodes that start in flight at a random later leg "
        "(default 0.5; 0 = always take off from the ground). Evaluation is unaffected.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Initial learning rate, decayed linearly (default: from the RL config). "
        "Use about 1e-4 when resuming from a good policy.",
    )
    parser.add_argument(
        "--freeze-obs-norm",
        action="store_true",
        help="When resuming the same task, keep the checkpoint's observation normalization fixed. "
        "Checkpoints from air65sim.rl.pretrain are already fixed.",
    )
    parser.add_argument(
        "--critic-warmup",
        type=int,
        default=0,
        help="Timesteps that train only the critic before the policy may change (default 0). "
        "Use 25000 right after air65sim.rl.pretrain; not needed for a PPO-trained checkpoint.",
    )
    parser.add_argument(
        "--obs-history",
        type=int,
        default=None,
        help="Gate-detector input: number of recent 34-D vectors the policy sees "
        "(default: same as the --resume checkpoint, else 1).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PyTorch device of the policy (auto: CPU for the small MLP, which is faster there).",
    )
    parser.add_argument(
        "--no-subproc",
        action="store_true",
        help="Force DummyVecEnv instead of SubprocVecEnv.",
    )
    parser.add_argument("--verbose", type=int, default=1)
    args = parser.parse_args(argv)

    dr_yaml = (
        args.domain_rand_config
        if args.domain_rand_config is not None
        else (args.project_root / "configs" / "domain_randomization.yaml")
    )
    dr_cfg = (
        DomainRandomizationConfig.from_yaml(dr_yaml, enabled=True)
        if (args.domain_rand and dr_yaml.is_file())
        else DomainRandomizationConfig(enabled=bool(args.domain_rand))
    )

    train_visual_ppo(
        project_root=args.project_root,
        rl_config_path=args.config,
        observation_mode=args.mode,
        task=args.task,
        target_laps=args.target_laps,
        yolo_weights_path=args.yolo_weights,
        total_timesteps=args.timesteps,
        n_envs=args.n_envs or (256 if args.backend == "warp" else 4),
        seed=args.seed,
        high_fidelity=not args.no_high_fidelity,
        takeoff_from_ground=not args.air_spawn,
        image_width=args.width,
        image_height=args.height,
        analog_effects=args.analog_effects,
        latency_ms=args.latency_ms,
        domain_randomization=dr_cfg,
        use_subproc=not args.no_subproc,
        eval_freq=args.eval_freq,
        resume_checkpoint=args.resume,
        reset_log_std=args.reset_std,
        random_leg_start_prob=args.random_leg_prob,
        obs_history=args.obs_history,
        learning_rate=args.learning_rate,
        freeze_obs_norm=args.freeze_obs_norm,
        critic_warmup_steps=args.critic_warmup,
        log_std=args.log_std,
        device=args.device,
        verbose=args.verbose,
        backend=args.backend,
        sim_device=args.sim_device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
