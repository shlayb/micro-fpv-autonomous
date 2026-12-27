"""Scripted gate-race teacher and imitation pretraining."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from air65sim.rl.pretrain import GateRaceTeacher, pretrain_gate_race
from air65sim.rl.train_visual import (
    CriticWarmupCallback,
    pin_observation_statistics,
    train_visual_ppo,
)
from air65sim.rl.visual_env import (
    GATE_DETECTOR_OBS_DIM,
    VirtualEcosystemEnvConfig,
    VirtualEcosystemGymEnv,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = VirtualEcosystemEnvConfig(observation_mode="telemetry_only", max_episode_steps=240)


def test_teacher_completes_the_course_and_lands() -> None:
    """Also proves the course stays flyable under the current physics and reward."""
    env = VirtualEcosystemGymEnv(project_root=PROJECT_ROOT, config=CONFIG)
    teacher = GateRaceTeacher(env)
    env.reset(seed=1)
    done, total = False, 0.0
    while not done:
        _, reward, terminated, truncated, info = env.step(teacher.action())
        total += reward
        done = terminated or truncated
    assert info["gates_passed"] == 4
    assert info["landed_safely"]
    assert total > 500.0


def test_pretraining_writes_a_resumable_checkpoint(tmp_path: Path) -> None:
    checkpoint = pretrain_gate_race(
        project_root=PROJECT_ROOT,
        output_dir=tmp_path,
        env_config=CONFIG,
        n_envs=2,
        rounds=2,
        steps_per_round=80,
        epochs_per_round=1,
        use_subproc=False,
    )
    assert PPO.load(str(checkpoint), device="cpu").observation_space == CONFIG_SPACE
    assert checkpoint.with_name(f"{checkpoint.stem}_vecnormalize.pkl").is_file()


CONFIG_SPACE = VirtualEcosystemGymEnv(project_root=PROJECT_ROOT, config=CONFIG).observation_space


def test_resuming_keeps_the_pretrained_observation_normalization(tmp_path: Path) -> None:
    """Drifting statistics change the policy's inputs and undo the pretraining."""
    env = VecNormalize(DummyVecEnv([lambda: gym.make("Pendulum-v1")]))
    env.reset()
    env.step(np.zeros((1, 1)))
    pin_observation_statistics(env)
    env.save(str(tmp_path / "vn.pkl"))

    resumed = VecNormalize.load(str(tmp_path / "vn.pkl"), env.venv)
    resumed.training = True
    mean, var = resumed.obs_rms.mean.copy(), resumed.obs_rms.var.copy()
    reward_count = resumed.ret_rms.count
    resumed.reset()
    for _ in range(300):
        resumed.step(np.ones((1, 1)))
    np.testing.assert_allclose(resumed.obs_rms.mean, mean, atol=1e-6)
    np.testing.assert_allclose(resumed.obs_rms.var, var, atol=1e-6)
    assert resumed.ret_rms.count > reward_count


def test_critic_warmup_changes_only_the_critic() -> None:
    model = PPO("MlpPolicy", "Pendulum-v1", n_steps=64, batch_size=32, seed=0, device="cpu")

    def snapshot() -> tuple[np.ndarray, np.ndarray]:
        policy = model.policy
        return (
            policy.action_net.weight.detach().numpy().copy(),
            policy.value_net.weight.detach().numpy().copy(),
        )

    actor, critic = snapshot()
    model.learn(128, callback=CriticWarmupCallback(128))
    warm_actor, warm_critic = snapshot()
    np.testing.assert_array_equal(warm_actor, actor)
    assert not np.array_equal(warm_critic, critic)

    model.learn(128, callback=CriticWarmupCallback(64))  # the second update is past the warm-up
    assert not np.array_equal(snapshot()[0], actor)


def test_resuming_uses_the_requested_seed(tmp_path: Path) -> None:
    """SB3 restores the checkpoint's seed, which made every resumed seed the same run."""
    common = {
        "project_root": PROJECT_ROOT,
        "output_dir": tmp_path,
        "observation_mode": "telemetry_only",
        "env_config": CONFIG,
        "total_timesteps": 8,
        "n_envs": 1,
        "ppo_overrides": {"n_steps": 8, "batch_size": 8, "n_epochs": 1},
        "enable_tensorboard": False,
        "use_subproc": False,
        "eval_freq": 0,
        "verbose": 0,
    }
    first = train_visual_ppo(**common, seed=42)
    resumed = train_visual_ppo(**common, seed=7, resume_checkpoint=first.checkpoint_path)
    assert PPO.load(str(resumed.checkpoint_path), device="cpu").seed == 7


def test_resuming_keeps_the_checkpoint_observation_history(tmp_path: Path) -> None:
    common = {
        "project_root": PROJECT_ROOT,
        "output_dir": tmp_path,
        "total_timesteps": 8,
        "n_envs": 1,
        "seed": 1,
        "ppo_overrides": {"n_steps": 8, "batch_size": 8, "n_epochs": 1},
        "enable_tensorboard": False,
        "use_subproc": False,
        "eval_freq": 0,
        "verbose": 0,
    }
    first = train_visual_ppo(**common, obs_history=4)
    resumed = train_visual_ppo(**common, resume_checkpoint=first.checkpoint_path)
    assert PPO.load(str(resumed.checkpoint_path), device="cpu").observation_space.shape == (
        4 * GATE_DETECTOR_OBS_DIM,
    )
