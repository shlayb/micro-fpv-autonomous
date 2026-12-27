"""Air65 II Racing: controller gains, and the fast gate-race config that uses the variant."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from air65sim.core.simulator import SimulationCore
from air65sim.core.state import RigidBodyState
from air65sim.utils.config import apply_overrides, load_rl_config

ROOT = Path(__file__).resolve().parents[1]
RACING = ROOT / "configs" / "rl" / "ppo_gate_racing.yaml"


def rate_step(vehicle: str, axis: int) -> np.ndarray:
    """Body rate over a 0.12 s stick step in hover, relative to the commanded rate."""
    core = SimulationCore.from_project_configs(
        ROOT, vehicle_name=vehicle, high_fidelity=True, record_flight_log=False
    )
    core.reset(initial_state=RigidBodyState.zeros(position_w=(0, 0, 2)))
    hover = core.motor_lookup.estimate_hover_motor_command(core.props.mass_kg)
    core.motor_bank.reset((core.motor_lookup.evaluate_fast_si(hover)[1],) * 4)
    sticks = np.array([0.0, 0.0, 0.0, 2.0 * hover - 1.0])
    core.step_action(sticks, duration_s=0.05)
    sticks[axis] = 0.4
    rates = [core.step_action(sticks, duration_s=0.01).state.omega_b[axis] for _ in range(12)]
    return np.array(rates) / core._last_ctrl_out.rate_setpoint_rad_s[axis]


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_racing_gains_give_the_champion_response(axis: int):
    champion, racing = rate_step("air65_champion", axis), rate_step("air65_racing", axis)
    assert np.max(np.abs(racing - champion)) < 0.04
    assert 0.9 < racing[-1] < 1.1
    assert racing.max() < 1.12


def test_overrides_change_only_known_fields():
    pytest.importorskip("stable_baselines3")
    from air65sim.rl.pretrain import TeacherConfig
    from air65sim.rl.visual_env import VirtualEcosystemEnvConfig

    cfg = load_rl_config(RACING)
    normal = VirtualEcosystemEnvConfig()
    racing = apply_overrides(normal, cfg.env_overrides, section="env_overrides")
    assert racing.race_time_penalty > normal.race_time_penalty
    assert racing.race_speed_soft_limit_m_s > normal.race_speed_soft_limit_m_s
    # Everything that changes how the drone flies must stay equal to the viewer's settings.
    for name in ("max_roll_pitch_slew_per_s", "max_yaw_slew_per_s", "max_throttle_slew_per_s"):
        assert getattr(racing, name) == getattr(normal, name)
    teacher = apply_overrides(TeacherConfig(), cfg.teacher_overrides, section="teacher_overrides")
    assert teacher.cruise_speed_m_s > TeacherConfig().cruise_speed_m_s
    with pytest.raises(ValueError, match="no field race_time"):
        apply_overrides(normal, {"race_time": 1.0}, section="env_overrides")


def test_racing_config_trains_the_racing_drone(tmp_path: Path):
    pytest.importorskip("warp")
    pytest.importorskip("stable_baselines3")
    from air65sim.gpu.race_env import WarpGateRaceVecEnv
    from air65sim.rl.pretrain import pretrain_gate_race
    from air65sim.rl.train_visual import train_visual_ppo
    from air65sim.rl.visual_env import VirtualEcosystemEnvConfig

    checkpoint = pretrain_gate_race(
        project_root=ROOT, rl_config_path=RACING, output_dir=tmp_path, n_envs=4, rounds=2,
        steps_per_round=80, epochs_per_round=1, obs_history=2, net_arch=(16,),
        backend="warp", sim_device="cpu",
    )  # fmt: skip
    assert checkpoint.name.startswith("ppo_gate_racing_pretrained")
    result = train_visual_ppo(
        project_root=ROOT, rl_config_path=RACING, output_dir=tmp_path, total_timesteps=256,
        n_envs=4, resume_checkpoint=checkpoint,
        ppo_overrides={"n_steps": 64, "batch_size": 64, "n_epochs": 1},
        enable_tensorboard=False, verbose=0, backend="warp", sim_device="cpu",
    )  # fmt: skip
    snapshot = result.snapshot_path.read_text(encoding="utf-8")
    assert '"vehicle_name": "air65_racing"' in snapshot
    assert '"race_time_penalty": 0.8' in snapshot

    # The time penalty reaches the reward of the batched environment
    slow = VirtualEcosystemEnvConfig(vehicle_name="air65_racing")
    for config in (slow, replace(slow, race_time_penalty=0.8)):
        env = WarpGateRaceVecEnv(1, config, project_root=ROOT, device="cpu")
        env.reset()
        info = env.step(np.zeros((1, 4), dtype=np.float32))[3][0]
        assert info["reward_components"]["time_penalty"] == -config.race_time_penalty
