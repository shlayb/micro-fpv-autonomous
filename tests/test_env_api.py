"""Phase 6 tests for Gymnasium Air65GymEnv API, SB3 check_env, and PPO smoke training.

Verifies every acceptance criterion in PROMPT_AND_PRD.md (v0.2-draft), Section 31:
1. Gymnasium `reset()` and `step()` API conformance.
2. Passes Stable-Baselines3 `check_env(env, warn=True)`.
3. Same initial seed + same action sequence reproduces identical trajectory & observations.
4. Headless training mode runs completely without Panda3D.
5. Termination (ground_crash, inverted_flip, out_of_bounds) and truncation logic tested.
6. Reward component telemetry exposed independently and sums exactly to step reward.
7. PPO smoke test collects rollouts, saves checkpoint + config snapshot, reloads checkpoint,
   and runs deterministic evaluation reporting reproducible aggregate metrics.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from air65sim.core.state import RigidBodyState
from air65sim.physics.quaternion import quat_from_euler_xyz
from air65sim.rl import (
    Air65EnvConfig,
    Air65GymEnv,
    evaluate_policy_deterministic,
    train_ppo,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_gymnasium_api_and_sb3_check_env() -> None:
    cfg = Air65EnvConfig(max_episode_steps=20, randomize_init=True)
    env = Air65GymEnv(project_root=PROJECT_ROOT, config=cfg, render_mode=None)
    try:
        # Uniform Box[-1, 1] 4-channel action space
        assert env.action_space.shape == (4,)
        assert np.allclose(env.action_space.low, -1.0)
        assert np.allclose(env.action_space.high, 1.0)

        # Headless by default (no Panda3D initialized)
        assert env._renderer is None
        assert env.render() is None

        # Official Stable-Baselines3 environment checker (strict)
        check_env(env, warn=True)
    finally:
        env.close()


def test_deterministic_seeding_and_reward_component_telemetry() -> None:
    cfg = Air65EnvConfig(max_episode_steps=25, randomize_init=True)
    env_a = Air65GymEnv(project_root=PROJECT_ROOT, config=cfg, render_mode=None)
    env_b = Air65GymEnv(project_root=PROJECT_ROOT, config=cfg, render_mode=None)

    try:
        obs_a, info_a = env_a.reset(seed=2026)
        obs_b, info_b = env_b.reset(seed=2026)
        assert np.array_equal(obs_a, obs_b)
        assert np.array_equal(info_a["position_w"], info_b["position_w"])

        actions = [
            np.array([0.0, 0.0, 0.0, -0.40], dtype=np.float32),
            np.array([0.05, -0.05, 0.02, -0.38], dtype=np.float32),
            np.array([-0.05, 0.05, 0.0, -0.40], dtype=np.float32),
            np.array([0.0, 0.0, 0.0, -0.40], dtype=np.float32),
        ]

        for act in actions:
            oa, ra, ta, tra, ia = env_a.step(act)
            ob, rb, tb, trb, ib = env_b.step(act)

            assert np.array_equal(oa, ob)
            assert ra == rb
            assert ta == tb
            assert tra == trb
            assert env_a.observation_space.contains(oa)

            # Decomposed reward components sum strictly to scalar reward
            comps = ia["reward_components"]
            assert {
                "pos_tracking",
                "vel_damping",
                "upright_attitude",
                "rate_penalty",
                "action_smoothness",
                "alive_bonus",
                "crash_penalty",
            }.issubset(comps.keys())
            assert sum(comps.values()) == pytest.approx(ra, abs=1e-12)
    finally:
        env_a.close()
        env_b.close()


def test_termination_and_truncation_conditions() -> None:
    # 1. Ground crash termination
    env = Air65GymEnv(
        project_root=PROJECT_ROOT,
        config=Air65EnvConfig(max_episode_steps=50, randomize_init=False),
    )
    try:
        env.reset(
            seed=1,
            options={
                "initial_state": RigidBodyState.zeros(
                    position_w=(0.0, 0.0, 0.051),
                    velocity_w=(0.0, 0.0, -1.0),
                )
            },
        )
        # Zero throttle + downward velocity -> crosses crash_z_m=0.05 m on step 1
        _obs, rew, terminated, truncated, info = env.step(
            np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        )
        assert terminated is True
        assert truncated is False
        assert info["termination_reason"] == "ground_crash"
        assert info["reward_components"]["crash_penalty"] < 0.0

        # 2. Inverted flip termination
        env.reset(
            seed=2,
            options={
                "initial_state": RigidBodyState.zeros(
                    position_w=(0.0, 0.0, 1.5),
                    quaternion_wb=quat_from_euler_xyz(math.pi, 0.0, 0.0),
                )
            },
        )
        _obs, _rew, terminated, truncated, info = env.step(
            np.array([0.0, 0.0, 0.0, -0.4], dtype=np.float32)
        )
        assert terminated is True
        assert truncated is False
        assert info["termination_reason"] == "inverted_flip"

        # 3. Out-of-bounds termination
        env.reset(
            seed=3,
            options={"initial_state": RigidBodyState.zeros(position_w=(5.0, 0.0, 1.5))},
        )
        _obs, _rew, terminated, truncated, info = env.step(
            np.array([0.0, 0.0, 0.0, -0.4], dtype=np.float32)
        )
        assert terminated is True
        assert info["termination_reason"] == "out_of_bounds"
    finally:
        env.close()

    # 4. Horizon truncation without crash
    env_trunc = Air65GymEnv(
        project_root=PROJECT_ROOT,
        config=Air65EnvConfig(max_episode_steps=3, randomize_init=False),
    )
    try:
        env_trunc.reset(seed=4)
        for step_i in range(3):
            _obs, _rew, terminated, truncated, info = env_trunc.step(
                np.array([0.0, 0.0, 0.0, -0.40], dtype=np.float32)
            )
            assert terminated is False
            assert truncated is (step_i == 2)
        assert info["termination_reason"] is None
    finally:
        env_trunc.close()


def test_ppo_smoke_training_checkpoint_reload_and_deterministic_eval(tmp_path: Path) -> None:
    env_cfg = Air65EnvConfig(max_episode_steps=10, randomize_init=True)

    train_res = train_ppo(
        project_root=PROJECT_ROOT,
        output_dir=tmp_path / "exp",
        total_timesteps=32,
        n_envs=2,
        seed=42,
        env_config=env_cfg,
        ppo_overrides={
            "n_steps": 16,
            "batch_size": 8,
            "n_epochs": 2,
        },
        enable_tensorboard=False,
    )

    assert train_res.run_id.endswith("_UTC7")
    assert train_res.checkpoint_path.is_file()
    assert train_res.vecnormalize_path is not None and train_res.vecnormalize_path.is_file()
    assert train_res.snapshot_path.is_file()
    assert train_res.metrics_csv_path.is_file()
    assert train_res.plot_path.is_file()
    snap = json.loads(train_res.snapshot_path.read_text(encoding="utf-8"))
    assert snap["seed"] == 42
    assert "vehicle" in snap["configs"]

    # Reload saved checkpoint + VecNormalize stats and verify deterministic eval parity
    reloaded = PPO.load(str(train_res.checkpoint_path), device="cpu")
    m1 = evaluate_policy_deterministic(
        reloaded,
        project_root=PROJECT_ROOT,
        env_config=env_cfg,
        vecnormalize_path=train_res.vecnormalize_path,
        n_episodes=2,
        base_seed=500,
    )
    m2 = evaluate_policy_deterministic(
        train_res.checkpoint_path,
        project_root=PROJECT_ROOT,
        env_config=env_cfg,
        n_episodes=2,
        base_seed=500,
    )

    assert m1 == m2
    assert m1.episodes == 2
    assert m1.seeds == (500, 501)
    assert 0.0 <= m1.success_rate <= 1.0
    assert 0.0 <= m1.crash_rate <= 1.0
    eval_json = m1.save_json(tmp_path / "eval_metrics.json")
    assert eval_json.is_file()


def test_observation_rotation_is_continuous_across_yaw_pi_and_syncs_hz() -> None:
    """Audit Issues #6 & #9 regression: smooth 6D attitude across +-pi and synced rl_action_hz."""
    env = Air65GymEnv(
        project_root=PROJECT_ROOT,
        config=Air65EnvConfig(rl_action_hz=100.0, randomize_init=False),
    )
    try:
        assert env.sim.config.rl_action_hz == 100.0

        obs_pos, _ = env.reset(
            seed=0,
            options={
                "initial_state": RigidBodyState.zeros(
                    position_w=(0.0, 0.0, 1.0),
                    quaternion_wb=quat_from_euler_xyz(0.0, 0.0, math.pi - 0.01),
                )
            },
        )
        obs_neg, _ = env.reset(
            seed=0,
            options={
                "initial_state": RigidBodyState.zeros(
                    position_w=(0.0, 0.0, 1.0),
                    quaternion_wb=quat_from_euler_xyz(0.0, 0.0, -math.pi + 0.01),
                )
            },
        )
        # 6D attitude slice [6:12] changes smoothly (~0.028), never jumps by 2.0
        rot_diff = float(np.linalg.norm(obs_pos[6:12] - obs_neg[6:12]))
        assert rot_diff < 0.05
    finally:
        env.close()
