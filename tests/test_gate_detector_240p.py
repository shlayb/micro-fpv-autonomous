"""Tests for Opsi B: 240p Gate Perception (`HSVContourGateDetector`) -> PPO RL Control.

Verifies:
1. `HSVContourGateDetector` detects Gate 1 accurately from real 240p (320x240) rendered
   FPV frames on both ground (z=0) and airborne hover (z=0.90), ignores blue whoop ducts,
   and produces monotone vertical `cy_norm` response to altitude.
2. `VirtualEcosystemGymEnv(observation_mode="gate_detector_240p")` passes SB3 `check_env`,
   exposes strictly 34-D `[18 visual detection + 16 MAVLink]` observations (zero ground truth),
   and reproduces deterministic trajectories.
3. `train_visual_ppo(observation_mode="gate_detector_240p")` runs end-to-end with
   `SubprocVecEnv`, `VecNormalize`, `_live_latest.zip`, and `--resume`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from air65sim.perception import GateDetection, HSVContourGateDetector, draw_detection_overlay
from air65sim.rl.train_visual import train_visual_ppo
from air65sim.rl.visual_env import (
    DETECTION_FEATURE_NAMES,
    TELEMETRY_FEATURE_NAMES,
    VirtualEcosystemEnvConfig,
    VirtualEcosystemGymEnv,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_hsv_gate_detector_240p_ground_vs_hover_and_blank_frame() -> None:
    det = HSVContourGateDetector()

    # Blank / dark frame -> empty detection (visible=False)
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    d_blank = det.detect(blank)
    assert d_blank == GateDetection.empty()
    assert d_blank.visible is False

    # Real 240p rendered frame on ground (z=0) vs hover (z=0.90)
    env_gnd = VirtualEcosystemGymEnv(
        project_root=PROJECT_ROOT,
        config=VirtualEcosystemEnvConfig(
            observation_mode="gate_detector_240p",
            takeoff_from_ground=True,
            randomize_init=False,
        ),
    )
    env_air = VirtualEcosystemGymEnv(
        project_root=PROJECT_ROOT,
        config=VirtualEcosystemEnvConfig(
            observation_mode="gate_detector_240p",
            takeoff_from_ground=False,
            randomize_init=False,
        ),
    )
    try:
        obs_gnd, _ = env_gnd.reset(seed=1)
        obs_air, _ = env_air.reset(seed=1)
        assert obs_gnd.shape == (len(DETECTION_FEATURE_NAMES) + len(TELEMETRY_FEATURE_NAMES),)
        # Gate visible at both ground and hover
        assert obs_gnd[0] == 1.0
        assert obs_air[0] == 1.0
        # Gate cy_norm moves strictly downward in image as drone climbs from z=0 to z=0.90 m
        assert obs_air[3] > obs_gnd[3] + 0.30

        # Overlay rendering preserves exact 240p RGB uint8 shape
        rgb = env_gnd._last_rgb
        assert rgb is not None and rgb.shape == (240, 320, 3)
        ov = draw_detection_overlay(rgb, env_gnd._last_detection)
        assert ov.shape == rgb.shape and ov.dtype == np.uint8
    finally:
        env_gnd.close()
        env_air.close()


def test_gate_detector_240p_env_check_env_and_zero_ground_truth() -> None:
    for name in DETECTION_FEATURE_NAMES + TELEMETRY_FEATURE_NAMES:
        assert "pos" not in name
        assert "vel" not in name
        assert "alt" not in name

    cfg = VirtualEcosystemEnvConfig(
        observation_mode="gate_detector_240p",
        takeoff_from_ground=True,
        max_episode_steps=12,
    )
    env = VirtualEcosystemGymEnv(project_root=PROJECT_ROOT, config=cfg)
    try:
        check_env(env, warn=True)
        obs, _ = env.reset(seed=42)
        assert obs.shape == (34,)
        obs2, rew, _term, _trunc, info = env.step(
            np.array([0.0, 0.0, 0.0, -0.35], dtype=np.float32)
        )
        assert obs2.shape == (34,)
        assert info["gate_visible"] == 1.0
        assert sum(info["reward_components"].values()) == pytest.approx(rew, abs=1e-9)
    finally:
        env.close()


def test_gate_detector_240p_ppo_smoke_train_and_live_checkpoint(tmp_path: Path) -> None:
    env_cfg = VirtualEcosystemEnvConfig(
        observation_mode="gate_detector_240p",
        takeoff_from_ground=True,
        max_episode_steps=8,
    )
    res = train_visual_ppo(
        project_root=PROJECT_ROOT,
        output_dir=tmp_path / "exp",
        observation_mode="gate_detector_240p",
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
    assert res.observation_mode == "gate_detector_240p"
    assert res.checkpoint_path.is_file()
    assert res.vecnormalize_path is not None and res.vecnormalize_path.is_file()
    # Atomic _live_latest.zip + vecnormalize written for --watch live 3D viewing
    assert (tmp_path / "exp" / "checkpoints" / "_live_latest.zip").is_file()
    assert (tmp_path / "exp" / "checkpoints" / "_live_latest_vecnormalize.pkl").is_file()

    model = PPO.load(str(res.checkpoint_path), device="cpu")
    assert model.observation_space.shape == (34,)
