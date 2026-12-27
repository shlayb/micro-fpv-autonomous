"""Warm-start the gate-race policy by imitating a scripted autopilot (DAgger).

PPO from scratch tends to settle for hovering, or for one gate and a crash: a full lap needs
dozens of correct corrections in a row before the first large reward. This module skips that
exploration problem:

1. `GateRaceTeacher` flies the course using simulator ground truth.
2. A PPO policy network is trained to reproduce the teacher's sticks from its OWN
   observations (gate detector + telemetry). Ground truth never enters the observation.
3. The student then flies while the teacher labels the states it reaches, so it also learns
   to recover from its own mistakes (Ross et al., 2011).
4. The value network and reward normalization are fitted to the student's returns, so PPO
   fine-tuning does not start by unlearning the policy.

The result is an ordinary checkpoint for `train_visual --resume`:

    python -m air65sim.rl.pretrain
    python -m air65sim.rl.train_visual --task gate_race --timesteps 100000 \\
        --learning-rate 5e-5 --critic-warmup 25000 --log-std -3.0 \\
        --resume experiments/checkpoints/<checkpoint>.zip
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import gymnasium as gym
import numpy as np
import torch
from numpy.typing import NDArray
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnvWrapper,
    VecNormalize,
)
from torch import nn

from air65sim.core.simulator import SimulationCore
from air65sim.physics.obstacles import GateProgressTracker
from air65sim.physics.quaternion import quat_to_euler_xyz, quat_to_rotation_matrix
from air65sim.rl.train import format_utc7_timestamp
from air65sim.rl.train_visual import SimBackend, pin_observation_statistics
from air65sim.rl.visual_env import VirtualEcosystemEnvConfig, VirtualEcosystemGymEnv
from air65sim.utils.config import apply_overrides, load_rl_config, load_vehicle_config
from air65sim.utils.logging import configure_logging
from air65sim.utils.reproducibility import seed_everything, write_config_snapshot


@dataclass(frozen=True)
class TeacherConfig:
    """Gains of the scripted gate-race autopilot."""

    cruise_speed_m_s: float = 1.2
    centering_gain: float = 2.5
    max_speed_m_s: float = 1.3
    velocity_gain: float = 3.5
    max_tilt_rad: float = 0.45
    attitude_gain: float = 7.0
    yaw_gain: float = 4.0
    max_yaw_rate_rad_s: float = 4.0
    landing_descent_m_s: float = 0.45

    def build_autopilot(self, sim: SimulationCore, hover_throttle_action: float) -> Autopilot:
        return GateRaceAutopilot(sim, hover_throttle_action, self)


class Autopilot(Protocol):
    """Maps ground truth to the sticks the student has to imitate."""

    def sticks(
        self,
        position: NDArray[np.float64],
        velocity: NDArray[np.float64],
        quaternion_wb: NDArray[np.float64],
        tracker: GateProgressTracker,
    ) -> NDArray[np.float32]: ...


class AutopilotConfig(Protocol):
    """A dataclass of gains that knows which autopilot it belongs to."""

    def build_autopilot(self, sim: SimulationCore, hover_throttle_action: float) -> Autopilot: ...


class GateRaceAutopilot:
    """Cascaded velocity -> tilt -> rate autopilot reading simulator ground truth."""

    def __init__(
        self,
        sim: SimulationCore,
        hover_throttle_action: float,
        config: TeacherConfig | None = None,
    ) -> None:
        self.config = config or TeacherConfig()
        self._rates = sim.config.controller.rates
        self._gravity = sim.config.gravity_m_s2
        self._hover = 0.5 * (hover_throttle_action + 1.0)

    def _rate_to_stick(self, rate_rad_s: float, axis: str) -> float:
        """Invert the zero-expo Actual Rates curve of the flight controller."""
        curve = getattr(self._rates, axis)
        center = curve.center_sensitivity_deg_s
        span = curve.max_rate_deg_s - center
        rate = abs(math.degrees(rate_rad_s))
        stick = (math.sqrt(center * center + 4.0 * span * rate) - center) / (2.0 * span)
        return math.copysign(min(stick, 1.0), rate_rad_s)

    def _desired_velocity(
        self, position: NDArray[np.float64], tracker: GateProgressTracker
    ) -> NDArray[np.float64]:
        cfg = self.config
        target = tracker.active_target_w()
        index = tracker.active_gate_index
        to_target = target - position
        if index is None:
            # Landing leg: glide down on the way to the pad. The student cannot see the pad, so
            # a teacher that waits until it is overhead only teaches the student to hover.
            velocity = 1.2 * to_target
            horizontal = math.hypot(velocity[0], velocity[1])
            velocity *= min(1.0, cfg.cruise_speed_m_s / max(horizontal, 1e-6))
            velocity[2] = -cfg.landing_descent_m_s
        else:
            normal = np.array([*tracker.gates[index].resolved_pass_dir_xy, 0.0])
            along = float(to_target @ normal)
            lateral = to_target - along * normal
            if along < 0.0:
                forward = -0.5 * cfg.cruise_speed_m_s  # behind the gate plane: back up
            elif np.linalg.norm(lateral) < 0.2 or along > 0.5:
                forward = cfg.cruise_speed_m_s
            else:
                forward = 0.1  # line up before entering the frame
            velocity = forward * normal + cfg.centering_gain * lateral
        return np.clip(velocity, -cfg.max_speed_m_s, cfg.max_speed_m_s)

    def sticks(
        self,
        position: NDArray[np.float64],
        velocity: NDArray[np.float64],
        quaternion_wb: NDArray[np.float64],
        tracker: GateProgressTracker,
    ) -> NDArray[np.float32]:
        """`[roll, pitch, yaw, throttle]` sticks for a drone state and its course progress."""
        cfg = self.config
        g = self._gravity
        accel = cfg.velocity_gain * (self._desired_velocity(position, tracker) - velocity)
        roll, pitch, yaw = quat_to_euler_xyz(quaternion_wb)
        forward = math.cos(yaw) * accel[0] + math.sin(yaw) * accel[1]
        left = -math.sin(yaw) * accel[0] + math.cos(yaw) * accel[1]
        lim = cfg.max_tilt_rad
        pitch_sp = min(max(forward / g, -lim), lim)
        roll_sp = min(max(-left / g, -lim), lim)
        yaw_sp = tracker.active_desired_yaw_rad(position)
        yaw_rate = cfg.yaw_gain * math.remainder(yaw_sp - yaw, 2.0 * math.pi)
        yaw_rate = min(max(yaw_rate, -cfg.max_yaw_rate_rad_s), cfg.max_yaw_rate_rad_s)

        upright = max(0.6, float(quat_to_rotation_matrix(quaternion_wb)[2, 2]))
        throttle = self._hover * (1.0 + accel[2] / g) / upright
        return np.array(
            [
                self._rate_to_stick(cfg.attitude_gain * (roll_sp - roll), "roll"),
                self._rate_to_stick(cfg.attitude_gain * (pitch_sp - pitch), "pitch"),
                self._rate_to_stick(yaw_rate, "yaw"),
                min(max(2.0 * throttle - 1.0, -1.0), 1.0),
            ],
            dtype=np.float32,
        )


class GateRaceTeacher:
    """An autopilot flying one `VirtualEcosystemGymEnv`."""

    def __init__(self, env: VirtualEcosystemGymEnv, config: AutopilotConfig | None = None) -> None:
        self.env = env
        self._autopilot = (config or TeacherConfig()).build_autopilot(
            env.ecosystem.sim, env._hover_throttle_action
        )

    def action(self) -> NDArray[np.float32]:
        """Teacher sticks for the current simulator state."""
        state = self.env.ecosystem.sim.state
        return self._autopilot.sticks(
            state.position_w, state.velocity_w, state.quaternion_wb, self.env._gate_tracker
        )


class TeacherLabelWrapper(gym.Wrapper):
    """Adds `info["teacher_action"]`, the teacher's sticks for the observation just returned."""

    def __init__(self, env: VirtualEcosystemGymEnv, teacher: AutopilotConfig | None = None) -> None:
        super().__init__(env)
        self._teacher = GateRaceTeacher(env, teacher)

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        info["teacher_action"] = self._teacher.action()
        return obs, info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["teacher_action"] = self._teacher.action()
        return obs, float(reward), terminated, truncated, info


class TeacherLabelVecEnv(VecEnvWrapper):
    """`TeacherLabelWrapper` for the batched `WarpGateRaceVecEnv`.

    A finished environment has already been reset, so its label goes into `reset_infos`.
    """

    def __init__(self, venv: Any, teacher: AutopilotConfig | None = None) -> None:
        super().__init__(venv)
        self.reset_infos = venv.reset_infos
        self._autopilot = (teacher or TeacherConfig()).build_autopilot(
            venv.reference, venv._hover_throttle_action
        )

    def _label(self, env: int) -> NDArray[np.float32]:
        v: Any = self.venv
        return self._autopilot.sticks(
            v.position_w[env], v.velocity_w[env], v.quaternion_wb[env], v.tracker(env)
        )

    def reset(self) -> Any:
        obs = self.venv.reset()
        for env, info in enumerate(self.reset_infos):
            info["teacher_action"] = self._label(env)
        return obs

    def step_wait(self) -> Any:
        obs, rewards, dones, infos = self.venv.step_wait()
        for env, done in enumerate(dones):
            (self.reset_infos if done else infos)[env]["teacher_action"] = self._label(env)
        return obs, rewards, dones, infos


class _LabelEnvFactory:
    """Picklable environment factory for `SubprocVecEnv`."""

    def __init__(
        self, root: Path, config: VirtualEcosystemEnvConfig, teacher: AutopilotConfig
    ) -> None:
        self._root = root
        self._config = config
        self._teacher = teacher

    def __call__(self) -> gym.Env[Any, Any]:
        return TeacherLabelWrapper(
            VirtualEcosystemGymEnv(project_root=self._root, config=self._config), self._teacher
        )


def _fit_policy(
    model: PPO,
    obs: NDArray[np.float32],
    actions: NDArray[np.float32],
    *,
    epochs: int,
    optimizer: torch.optim.Optimizer,
    rng: np.random.Generator,
    lr_end: float | None = None,
) -> float:
    """Minimize the squared stick error of the policy mean; return the last epoch's loss.

    `lr_end` decays the learning rate geometrically to that value over the epochs.
    """
    policy = model.policy
    x = torch.as_tensor(obs, device=model.device)
    y = torch.as_tensor(actions, device=model.device)
    batch = 256
    loss_value = 0.0
    decay = 1.0 if lr_end is None else (lr_end / optimizer.param_groups[0]["lr"]) ** (1.0 / epochs)
    for _ in range(epochs):
        for group in optimizer.param_groups:
            group["lr"] *= decay
        order = torch.as_tensor(rng.permutation(len(x)))
        total = 0.0
        for start in range(0, len(x), batch):
            idx = order[start : start + batch]
            mean = policy.get_distribution(x[idx]).distribution.mean
            loss = nn.functional.mse_loss(mean, y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        loss_value = total / len(x)
    return loss_value


def _fit_value(
    model: PPO,
    obs: NDArray[np.float32],
    returns: NDArray[np.float32],
    *,
    epochs: int,
    rng: np.random.Generator,
) -> float:
    """Regress the critic (separate from the actor) on normalized discounted returns."""
    policy = model.policy
    params = [*policy.mlp_extractor.value_net.parameters(), *policy.value_net.parameters()]
    optimizer = torch.optim.Adam(params, lr=1e-3)
    x = torch.as_tensor(obs, device=model.device)
    y = torch.as_tensor(returns, device=model.device)
    total = 0.0
    for _ in range(epochs):
        order = torch.as_tensor(rng.permutation(len(x)))
        total = 0.0
        for start in range(0, len(x), 256):
            idx = order[start : start + 256]
            loss = nn.functional.mse_loss(policy.predict_values(x[idx]).flatten(), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        total /= len(x)
    return total


def pretrain_gate_race(
    *,
    project_root: str | Path,
    rl_config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    env_config: VirtualEcosystemEnvConfig | None = None,
    n_envs: int = 8,
    rounds: int = 20,
    steps_per_round: int = 8_000,
    epochs_per_round: int = 10,
    obs_history: int = 10,  # half a second: enough to infer speed from motion and sticks
    net_arch: Sequence[int] = (256, 256),
    log_std: float = -2.3,  # stick noise 0.1; at 0.2 the student rarely clears a gate
    seed: int = 42,
    use_subproc: bool = True,
    backend: SimBackend = "cpu",
    sim_device: str = "auto",
    teacher: AutopilotConfig | None = None,
) -> Path:
    """Run DAgger and save a PPO checkpoint plus its `_vecnormalize.pkl`; return its path."""
    root = Path(project_root)
    logger = configure_logging("INFO")
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    rl_cfg = load_rl_config(
        root / "configs" / "rl" / "ppo_gate_detector_240p.yaml"
        if rl_config_path is None
        else rl_config_path
    )
    hyper = dict(rl_cfg.ppo_hyperparameters)
    config = env_config or apply_overrides(
        VirtualEcosystemEnvConfig(
            vehicle_name=load_vehicle_config(root / rl_cfg.vehicle_config).vehicle.id,
            policy_rate_hz=rl_cfg.rl_action_hz,
            random_leg_start_prob=0.3,
            obs_history=obs_history,
        ),
        rl_cfg.env_overrides,
        section="env_overrides",
    )
    teacher = apply_overrides(teacher or TeacherConfig(), rl_cfg.teacher_overrides, section="teacher_overrides")
    if config.task != "gate_race" or config.observation_mode == "telemetry_plus_video":
        raise ValueError("Pretraining supports gate_race with a flat observation vector only.")

    if steps_per_round // n_envs < config.max_episode_steps // 2:
        logger.warning(
            "%d steps per round are only %d per environment, much less than an episode (%d). "
            "Use fewer environments or raise --steps-per-round.",
            steps_per_round, steps_per_round // n_envs, config.max_episode_steps,
        )  # fmt: skip
    base: Any
    if backend == "warp":
        from air65sim.gpu.race_env import WarpGateRaceVecEnv

        base = TeacherLabelVecEnv(
            WarpGateRaceVecEnv(n_envs, config, project_root=root, device=sim_device, seed=seed),
            teacher,
        )
    else:
        fns = [_LabelEnvFactory(root, config, teacher) for _ in range(n_envs)]
        base = SubprocVecEnv(fns) if use_subproc and n_envs > 1 else DummyVecEnv(fns)
    gamma = float(hyper.get("gamma", 0.99))
    try:
        venv = VecNormalize(base, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=gamma)
        venv.seed(seed)
        arch = [int(h) for h in net_arch]
        model = PPO(
            "MlpPolicy",
            venv,
            gamma=gamma,
            seed=seed,
            device="cpu",
            policy_kwargs={
                "net_arch": {"pi": arch, "vf": arch},
                "activation_fn": nn.Tanh,
                "log_std_init": float(log_std),
            },
        )
        optimizer = torch.optim.Adam(
            [
                *model.policy.mlp_extractor.policy_net.parameters(),
                *model.policy.action_net.parameters(),
            ],
            lr=1e-3,
        )

        raw_obs = base.reset()
        labels = np.stack([info["teacher_action"] for info in base.reset_infos])
        all_obs: list[NDArray[np.float32]] = []
        all_labels: list[NDArray[np.float32]] = []
        ticks = max(1, steps_per_round // n_envs)
        rewards = np.zeros((ticks, n_envs), dtype=np.float64)
        dones = np.zeros((ticks, n_envs), dtype=bool)

        for round_idx in range(rounds):
            # Round 0 is pure teacher flight; afterwards the student flies more and more.
            teacher_share = 1.0 if round_idx == 0 else max(0.0, 0.5 - 0.15 * (round_idx - 1))
            last_round = round_idx == rounds - 1
            # The teacher holds the sticks for a whole episode, so a round sees both the
            # clean racing line and the states the student drifts into.
            teacher_flies = rng.random(n_envs) < teacher_share
            episodes = landed = 0
            gates: list[int] = []
            start = len(all_obs)
            for tick in range(ticks):
                all_obs.append(raw_obs.astype(np.float32))
                all_labels.append(labels.astype(np.float32))
                if round_idx == 0:
                    venv.obs_rms.update(raw_obs)
                    student = labels
                else:
                    student, _ = model.predict(venv.normalize_obs(raw_obs), deterministic=not last_round)
                action = np.where(teacher_flies[:, None], labels, student)
                if round_idx > 0 and not last_round:
                    action = action + rng.normal(0.0, 0.05, action.shape)
                raw_obs, rewards[tick], dones[tick], infos = base.step(
                    np.clip(action, -1.0, 1.0).astype(np.float32)
                )
                labels = np.stack(
                    [
                        (base.reset_infos[i] if done else infos[i])["teacher_action"]
                        for i, done in enumerate(dones[tick])
                    ]
                )
                for i in np.flatnonzero(dones[tick]):
                    if not teacher_flies[i] or round_idx == 0:
                        episodes += 1
                        gates.append(int(infos[i]["gates_passed"]))
                        landed += bool(infos[i]["landed_safely"])
                    teacher_flies[i] = rng.random() < teacher_share

            obs_all = venv.normalize_obs(np.concatenate(all_obs)).astype(np.float32)
            loss = float("nan")
            if not last_round:
                final_fit = round_idx == rounds - 2
                loss = _fit_policy(
                    model,
                    obs_all,
                    np.concatenate(all_labels),
                    epochs=2 * epochs_per_round if final_fit else epochs_per_round,
                    lr_end=1e-4 if final_fit else None,
                    optimizer=optimizer,
                    rng=rng,
                )
            logger.info(
                "Pretrain %d/%d | %s flew %d episodes | gates=%.2f | landed=%.0f%% | stick loss=%.4f",
                round_idx + 1,
                rounds,
                "teacher" if round_idx == 0 else "student",
                episodes,
                float(np.mean(gates)) if gates else 0.0,
                100.0 * landed / max(1, episodes),
                loss,
            )

        # Critic: returns of the final student, in the reward units PPO will use.
        returns = np.zeros_like(rewards)
        running = np.zeros(n_envs)
        for tick in reversed(range(ticks)):
            running = rewards[tick] + gamma * running * ~dones[tick]
            returns[tick] = running
        forward = np.zeros(n_envs)
        for tick in range(ticks):
            forward = forward * gamma + rewards[tick]
            venv.ret_rms.update(forward)
            forward[dones[tick]] = 0.0
        scaled = returns / math.sqrt(float(venv.ret_rms.var) + venv.epsilon)
        student_obs = venv.normalize_obs(np.concatenate(all_obs[start:])).astype(np.float32)
        value_loss = _fit_value(
            model, student_obs, scaled.reshape(-1).astype(np.float32), epochs=30, rng=rng
        )
        logger.info("Pretrain critic loss=%.4f (normalized reward units)", value_loss)

        out = (root / "experiments") if output_dir is None else Path(output_dir)
        name = "gate_race" if rl_config_path is None else rl_cfg.experiment_name
        run_id = f"{name}_pretrained_seed{seed}_{format_utc7_timestamp()}"
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)
        (out / "configs").mkdir(parents=True, exist_ok=True)
        checkpoint = out / "checkpoints" / f"{run_id}.zip"
        pin_observation_statistics(venv)  # PPO must keep the inputs the policy was fitted on
        model.save(str(checkpoint))
        venv.save(str(checkpoint.with_name(f"{run_id}_vecnormalize.pkl")))
        write_config_snapshot(
            out / "configs" / f"{run_id}_snapshot.json",
            seed=seed,
            configs={
                "rl": rl_cfg,
                "ecosystem_env": asdict(config),
                "simulator": {"backend": backend, "sim_device": sim_device, "n_envs": int(n_envs)},
            },
        )
    finally:
        base.close()
    logger.info("Saved pretrained gate-race policy: %s", checkpoint)
    return checkpoint


def main(
    argv: Sequence[str] | None = None,
    *,
    teacher: AutopilotConfig | None = None,
    default_config: Path | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="Imitate a scripted autopilot before PPO training.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument(
        "--n-envs", type=int, default=None, help="Default: 8, or 32 with --backend warp."
    )
    parser.add_argument(
        "--backend",
        choices=("cpu", "warp"),
        default="cpu",
        help="Simulator: cpu = one process per environment, warp = one batch on the GPU.",
    )
    parser.add_argument(
        "--sim-device",
        type=str,
        default="auto",
        help="Device of --backend warp: auto (GPU if present), cuda, cuda:N or cpu.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config,
        help="RL config with the vehicle, rewards and autopilot gains "
        f"(default: configs/rl/{(default_config or Path('ppo_gate_detector_240p.yaml')).name}).",
    )
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--steps-per-round", type=int, default=8_000)
    parser.add_argument("--epochs-per-round", type=int, default=10)
    parser.add_argument(
        "--obs-history", type=int, default=10, help="Recent observations the policy sees."
    )
    parser.add_argument(
        "--net-arch", type=int, nargs="+", default=[256, 256], help="Hidden layer sizes."
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    pretrain_gate_race(
        project_root=args.project_root,
        rl_config_path=args.config,
        n_envs=args.n_envs or (32 if args.backend == "warp" else 8),
        rounds=args.rounds,
        steps_per_round=args.steps_per_round,
        epochs_per_round=args.epochs_per_round,
        obs_history=args.obs_history,
        net_arch=args.net_arch,
        output_dir=args.output_dir,
        seed=args.seed,
        backend=args.backend,
        sim_device=args.sim_device,
        teacher=teacher,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
