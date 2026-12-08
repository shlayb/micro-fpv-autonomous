"""Tests for Jalur-2 Virtual FPV Ecosystem RL environment & Visual+MAVLink PPO trainer.

Verifies:
1. Gymnasium API & Stable-Baselines3 `check_env(env, warn=True)` for both
   `telemetry_plus_video` and `telemetry_only` modes.
2. Strict zero-ground-truth boundary: `privileged_development` rejected, no position/
   altitude/velocity in observations, telemetry strictly sourced from MAVLinkReceiver.
3. Deterministic seeding reproduces identical stacked RGB frames, telemetry, and rewards.
4. `train_visual_ppo` with CoordConv `VisualTelemetryExtractor`, `MultiInputPolicy`,
   multi-worker `SubprocVecEnv`, UTC+7 artifacts, and `--resume` reload all succeed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from air65sim.rl.train_visual import train_visual_ppo
from air65sim.rl.visual_env import (
    TELEMETRY_FEATURE_NAMES,
    VirtualEcosystemEnvConfig,
    VirtualEcosystemGymEnv,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_visual_ecosystem_gym_env_api_and_sb3_check_env() -> None:
    for mode in ("telemetry_plus_video", "telemetry_only"):
        cfg = VirtualEcosystemEnvConfig(
            observation_mode=mode,
            max_episode_steps=10,
            high_fidelity_physics=True,
        )
        env = VirtualEcosystemGymEnv(project_root=PROJECT_ROOT, config=cfg)
        try:
            check_env(env, warn=True)
            obs, info = env.reset(seed=123)
            assert info["observation_mode"] == mode
            if mode == "telemetry_plus_video":
                assert set(obs.keys()) == {"image", "telemetry"}
                assert obs["image"].shape == (9, 240, 320)
                assert obs["image"].dtype == np.uint8
                assert obs["telemetry"].shape == (len(TELEMETRY_FEATURE_NAMES),)
                assert float(np.std(obs["image"])) > 5.0
            else:
                assert obs.shape == (len(TELEMETRY_FEATURE_NAMES),)
        finally:
            env.close()


def test_visual_ecosystem_env_blocks_privileged_and_exposes_no_ground_truth() -> None:
    with pytest.raises(ValueError, match="zero ground truth"):
        VirtualEcosystemEnvConfig(observation_mode="privileged_development")

    for name in TELEMETRY_FEATURE_NAMES:
        assert "pos" not in name
        assert "vel" not in name
        assert "alt" not in name

    env = VirtualEcosystemGymEnv(
        project_root=PROJECT_ROOT,
        config=VirtualEcosystemEnvConfig(observation_mode="telemetry_plus_video", max_episode_steps=5),
    )
    try:
        obs, _ = env.reset(seed=7)
        assert set(obs.keys()) == {"image", "telemetry"}
        assert env.ecosystem.observation_adapter.config.is_sim_to_real_clean is True
        obs2, rew, _term, _trunc, info = env.step(np.array([0.0, 0.0, 0.0, -0.41], dtype=np.float32))
        assert env.observation_space.contains(obs2)
        assert sum(info["reward_components"].values()) == pytest.approx(rew, abs=1e-9)
        assert "yaw_alignment" in info["reward_components"]
    finally:
        env.close()


def test_visual_ecosystem_env_deterministic_seeding() -> None:
    cfg = VirtualEcosystemEnvConfig(
        observation_mode="telemetry_plus_video",
        max_episode_steps=6,
        high_fidelity_physics=True,
    )
    env_a = VirtualEcosystemGymEnv(project_root=PROJECT_ROOT, config=cfg)
    env_b = VirtualEcosystemGymEnv(project_root=PROJECT_ROOT, config=cfg)
    try:
        obs_a, _ = env_a.reset(seed=99)
        obs_b, _ = env_b.reset(seed=99)
        assert np.array_equal(obs_a["image"], obs_b["image"])
        assert np.array_equal(obs_a["telemetry"], obs_b["telemetry"])

        act = np.array([0.05, -0.05, 0.02, -0.40], dtype=np.float32)
        for _ in range(3):
            oa, ra, ta, tra, _ = env_a.step(act)
            ob, rb, tb, trb, _ = env_b.step(act)
            assert np.array_equal(oa["image"], ob["image"])
            assert np.array_equal(oa["telemetry"], ob["telemetry"])
            assert ra == rb
            assert ta == tb
            assert tra == trb
    finally:
        env_a.close()
        env_b.close()


def test_visual_ppo_smoke_train_subproc_and_resume(tmp_path: Path) -> None:
    env_cfg = VirtualEcosystemEnvConfig(
        observation_mode="telemetry_plus_video",
        max_episode_steps=8,
        high_fidelity_physics=True,
    )
    res1 = train_visual_ppo(
        project_root=PROJECT_ROOT,
        output_dir=tmp_path / "exp",
        observation_mode="telemetry_plus_video",
        total_timesteps=16,
        n_envs=2,
        seed=42,
        env_config=env_cfg,
        ppo_overrides={"n_steps": 8, "batch_size": 8, "n_epochs": 1},
        enable_tensorboard=False,
        use_subproc=True,
        eval_freq=0,
        verbose=0,
    )
    assert res1.run_id.endswith("_UTC7")
    assert res1.checkpoint_path.is_file()
    assert res1.snapshot_path.is_file()
    assert res1.metrics_csv_path.is_file()
    assert res1.plot_path.is_file()

    # Reload checkpoint and verify inference works directly on Dict observation
    model = PPO.load(str(res1.checkpoint_path), device="cpu")
    probe = VirtualEcosystemGymEnv(project_root=PROJECT_ROOT, config=env_cfg)
    try:
        obs, _ = probe.reset(seed=5)
        action, _ = model.predict(obs, deterministic=True)
        assert action.shape == (4,)
        assert np.all(np.isfinite(action))
    finally:
        probe.close()

    # Verify --resume continues training cleanly
    res2 = train_visual_ppo(
        project_root=PROJECT_ROOT,
        output_dir=tmp_path / "exp2",
        observation_mode="telemetry_plus_video",
        total_timesteps=16,
        n_envs=1,
        seed=43,
        env_config=env_cfg,
        ppo_overrides={"n_steps": 8, "batch_size": 8, "n_epochs": 1},
        enable_tensorboard=False,
        use_subproc=False,
        eval_freq=0,
        resume_checkpoint=res1.checkpoint_path,
        verbose=0,
    )
    assert res2.checkpoint_path.is_file()


def test_ground_takeoff_liftoff_timeout_and_post_liftoff_crash() -> None:
    """Verify real ground takeoff (z=0, 0 RPM), takeoff-timeout anti-exploit, and post-liftoff crash."""
    cfg = VirtualEcosystemEnvConfig(
        observation_mode="telemetry_plus_video",
        takeoff_from_ground=True,
        takeoff_grace_s=1.10,
        liftoff_altitude_m=0.20,
        max_episode_steps=60,
        randomize_init=False,
    )
    env = VirtualEcosystemGymEnv(project_root=PROJECT_ROOT, config=cfg)
    try:
        # 1. Spawn on floor at z=0 with 0 RPM -> sitting at zero throttle triggers takeoff_timeout
        obs0, info0 = env.reset(seed=10)
        assert float(env.ecosystem.sim.state.position_w[2]) == pytest.approx(0.0, abs=1e-9)
        assert np.allclose(env.ecosystem.sim.state.motor_omega_rad_s, 0.0)
        assert float(np.std(obs0["image"])) > 5.0  # Gate & floor clearly visible from z=0

        term_reason = None
        for _ in range(28):
            _obs, rew, terminated, _trunc, info = env.step(
                np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
            )
            if terminated:
                term_reason = info["termination_reason"]
                assert info["reward_components"]["crash_penalty"] < 0.0
                break
        assert term_reason == "takeoff_timeout"

        # 2. Climb throttle ramps smoothly from 0% (never jumping straight to 34% on step 1)
        #    and lifts cleanly off z=0 past 0.20 m -> then cutting throttle causes ground_crash
        env.reset(seed=11)
        lifted = False
        for step_i in range(28):
            _obs, _rew, terminated, _trunc, info = env.step(
                np.array([0.0, 0.0, 0.0, -0.32], dtype=np.float32)
            )
            if step_i == 0:
                # Step 1 applied throttle is slewed up from 0% (~4%), NOT jumped straight to 34%!
                assert env._prev_action[3] <= -0.88
            assert not terminated
            if info["has_lifted_off"]:
                lifted = True
                break
        assert lifted is True
        assert float(env.ecosystem.sim.state.position_w[2]) >= 0.20

        # Cut throttle after liftoff -> slews down and falls back, triggering ground_crash
        crashed_reason = None
        for _ in range(40):
            _obs, _rew, terminated, _trunc, info = env.step(
                np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
            )
            if terminated:
                crashed_reason = info["termination_reason"]
                break
        assert crashed_reason == "ground_crash"
    finally:
        env.close()

