"""The batched gate-race environment must behave like `VirtualEcosystemGymEnv`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("stable_baselines3")

from air65sim.gpu.device import resolve_sim_device
from air65sim.gpu.race_env import WarpGateRaceVecEnv
from air65sim.physics.obstacles import GateCollisionChecker
from air65sim.rl.domain_randomization import DomainRandomizationConfig
from air65sim.rl.pretrain import GateRaceTeacher
from air65sim.rl.visual_env import VirtualEcosystemEnvConfig, VirtualEcosystemGymEnv
from air65sim.utils.config import apply_overrides, load_rl_config
from tests.test_warp_flight import make_core

ROOT = Path(__file__).resolve().parents[1]


def quiet_scalar_env(config: VirtualEcosystemEnvConfig) -> VirtualEcosystemGymEnv:
    env = VirtualEcosystemGymEnv(project_root=ROOT, config=config)
    sensors = env.ecosystem.sim.sensors
    sensors.gyro._channel._has_noise = sensors.accelerometer._channel._has_noise = False
    return env


def fly_side_by_side(config: VirtualEcosystemEnvConfig, seed: int, *, wobble: float, steps: int = 240):
    """One episode of the scripted teacher in both environments with identical sticks."""
    scalar = quiet_scalar_env(config)
    core = make_core(vehicle_name=config.vehicle_name)
    batch = WarpGateRaceVecEnv(1, config, project_root=ROOT, seed=seed, reference=core)
    teacher = GateRaceTeacher(scalar)
    rng = np.random.default_rng(seed)
    try:
        obs, _ = scalar.reset(seed=seed)
        batch_obs = batch.reset()[0]
        log = {"obs": [np.abs(obs - batch_obs)], "reward": [], "info": None}
        for _ in range(steps):
            action = np.clip(teacher.action() + rng.normal(0, wobble, 4), -1, 1).astype(np.float32)
            obs, reward, terminated, truncated, info = scalar.step(action)
            batch_obs, batch_reward, done, batch_info = batch.step(action[None])
            finished = terminated or truncated
            assert bool(done[0]) == finished, (info, batch_info[0])
            seen = batch_info[0]["terminal_observation"] if finished else batch_obs[0]
            log["obs"].append(np.abs(obs - seen))
            log["reward"].append(abs(reward - float(batch_reward[0])))
            for key in ("termination_reason", "landed_safely", "gates_passed", "is_success"):
                assert info[key] == batch_info[0][key], key
            for name, value in info["reward_components"].items():
                assert batch_info[0]["reward_components"][name] == pytest.approx(value, abs=1e-5), name
            if finished:
                log["info"] = info
                break
        return np.array(log["obs"]), np.array(log["reward"]), log["info"]
    finally:
        scalar.close()
        batch.close()


@pytest.mark.parametrize("seed", [0, 1])
def test_teacher_lap_is_identical(seed: int):
    obs_err, reward_err, info = fly_side_by_side(VirtualEcosystemEnvConfig(), seed, wobble=0.05)
    assert info is not None and info["gates_passed"] >= 1
    assert reward_err.max() < 1e-4
    assert obs_err[:, 18:].max() < 1e-4  # telemetry
    detections = obs_err[:, :18].max(axis=1)
    # Most frames give the very same contours. The rest have a gate edge right behind the drone's
    # shiny duct rim, whose specular glints the Warp camera does not draw.
    assert np.mean(detections < 1e-6) > 0.80
    assert np.mean(detections < 0.05) > 0.85


def test_random_leg_latency_and_history_are_identical():
    config = VirtualEcosystemEnvConfig(
        random_leg_start_prob=1.0,
        obs_history=3,
        mavlink_latency_ms=12.0,
        video_latency_ms=20.0,
        rc_latency_ms=6.0,
    )
    obs_err, reward_err, _ = fly_side_by_side(config, 4, wobble=0.1, steps=60)
    assert reward_err.max() < 1e-4
    telemetry = obs_err.reshape(len(obs_err), 3, 34)[:, :, 18:]
    assert telemetry.max() < 1e-4


@pytest.mark.parametrize("name", ["ppo_gate_racing.yaml", "racing_pretrain.yaml"])
def test_racing_drone_and_rewards_are_identical(name: str):
    cfg = load_rl_config(ROOT / "configs" / "rl" / name)
    config = apply_overrides(
        VirtualEcosystemEnvConfig(vehicle_name="air65_racing"), cfg.env_overrides, section="env"
    )
    obs_err, reward_err, info = fly_side_by_side(config, 2, wobble=0.05)
    assert info is not None and info["gates_passed"] >= 1
    assert reward_err.max() < 1e-4
    assert obs_err[:, 18:].max() < 1e-4
    assert np.mean(obs_err[:, :18].max(axis=1) < 0.05) > 0.80


def test_domain_randomization_is_identical():
    config = VirtualEcosystemEnvConfig(domain_randomization=DomainRandomizationConfig(enabled=True))
    obs_err, reward_err, _ = fly_side_by_side(config, 7, wobble=0.05, steps=80)
    assert reward_err.max() < 1e-4
    assert obs_err[:, 18:].max() < 1e-4
    # The video noise itself is random in both, but it rarely moves a gate corner.
    assert np.mean(obs_err[:, :18].max(axis=1) < 0.05) > 0.85


@pytest.mark.parametrize("configured", [False, True])
def test_randomized_analog_effects_are_identical(configured: bool):
    config = VirtualEcosystemEnvConfig(
        analog_effects_enabled=configured,
        analog_scanline_strength=0.12 if configured else 0.0,
        domain_randomization=DomainRandomizationConfig(enabled=True),
    )
    scalar = VirtualEcosystemGymEnv(project_root=ROOT, config=config)
    batch = WarpGateRaceVecEnv(1, config, project_root=ROOT, seed=7)
    try:
        scalar.reset(seed=7)
        batch.reset()
        effects = scalar.ecosystem.video_link._effects.config
        assert effects.scanline_strength == (0.12 if configured else 0.08)
        assert batch._noise_std[0] == pytest.approx(50.0 * effects.noise_level)
        assert batch._brightness[0] == pytest.approx(40.0 * effects.brightness_variation)
        assert batch._scanline_gain[0] == pytest.approx(1.0 - 0.35 * effects.scanline_strength)
    finally:
        scalar.close()
        batch.close()


def test_randomized_latency_delays_the_first_observation():
    config = VirtualEcosystemEnvConfig(domain_randomization=DomainRandomizationConfig(enabled=True))
    batch = WarpGateRaceVecEnv(4, config, project_root=ROOT, seed=3)
    obs = batch.reset()
    assert (obs[:, 0] == 0.0).all() and (obs[:, 18 + 10] == 0.0).all()  # nothing has arrived yet
    obs, _, _, _ = batch.step(np.zeros((4, 4), dtype=np.float32))
    assert (obs[:, 18 + 10] == 1.0).all()


def test_collision_rule_matches_scalar_checker():
    config = VirtualEcosystemEnvConfig()
    batch = WarpGateRaceVecEnv(400, config, project_root=ROOT)
    checker = GateCollisionChecker(config.gates)
    rng = np.random.default_rng(0)
    gate = np.array([g.opening_center_w for g in config.gates])[rng.integers(0, 4, 400)]
    start = gate + rng.normal(0, [0.4, 0.4, 0.5], (400, 3))
    end = start + rng.normal(0, 0.1, (400, 3))
    expected = [checker.check_segment(a, b).collided for a, b in zip(start, end)]
    assert 20 < sum(expected) < 380
    assert batch._gate_collisions(start, end).tolist() == expected


def test_auto_reset_reports_monitor_style_episodes():
    batch = WarpGateRaceVecEnv(3, VirtualEcosystemEnvConfig(), project_root=ROOT)
    batch.reset()
    action = np.tile(np.array([0, 0, 0, -1], dtype=np.float32), (3, 1))  # never takes off
    for _ in range(36):
        obs, _, dones, infos = batch.step(action)
    assert dones.all()
    assert infos[0]["termination_reason"] == "takeoff_timeout"
    assert infos[0]["episode"]["l"] == 36
    assert infos[0]["terminal_observation"].shape == obs[0].shape == (34,)
    assert (batch._steps == 0).all()


def test_unsupported_settings_are_rejected():
    for change in ({"task": "hover"}, {"observation_mode": "telemetry_only"}, {"policy_rate_hz": 50.0}):
        with pytest.raises(NotImplementedError):
            WarpGateRaceVecEnv(1, VirtualEcosystemEnvConfig(**change), project_root=ROOT)


def test_missing_gpu_is_reported():
    import warp as wp

    wp.init()
    if wp.is_cuda_available():
        assert resolve_sim_device("auto").startswith("cuda")
    else:
        assert resolve_sim_device("auto") == "cpu"
        with pytest.raises(RuntimeError, match="nvidia-smi"):
            resolve_sim_device("cuda")


def test_pretrain_and_ppo_run_on_the_warp_backend(tmp_path: Path):
    from air65sim.rl.pretrain import pretrain_gate_race
    from air65sim.rl.train_visual import train_visual_ppo

    checkpoint = pretrain_gate_race(
        project_root=ROOT, output_dir=tmp_path, n_envs=4, rounds=2, steps_per_round=80,
        epochs_per_round=1, obs_history=2, net_arch=(16,), backend="warp", sim_device="cpu",
    )  # fmt: skip
    result = train_visual_ppo(
        project_root=ROOT,
        output_dir=tmp_path,
        total_timesteps=256,
        n_envs=4,
        eval_freq=256,
        resume_checkpoint=checkpoint,
        ppo_overrides={"n_steps": 64, "batch_size": 64, "n_epochs": 1},
        enable_tensorboard=False,
        verbose=0,
        backend="warp",
        sim_device="cpu",
    )
    assert result.checkpoint_path.is_file()
    assert result.best_checkpoint_path is not None and result.best_checkpoint_path.is_file()
    assert result.vecnormalize_path is not None and result.vecnormalize_path.is_file()
