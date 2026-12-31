"""Gate-race training aids: random-leg starts and the speed rule."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from air65sim.core import RigidBodyState
from air65sim.rl.visual_env import (
    GATE_DETECTOR_OBS_DIM,
    VirtualEcosystemEnvConfig,
    VirtualEcosystemGymEnv,
    gate_detector_obs_history,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COAST = np.array([0.0, 0.0, 0.0, -0.4], dtype=np.float32)


def _env(**kwargs) -> VirtualEcosystemGymEnv:
    config = VirtualEcosystemEnvConfig(observation_mode="telemetry_only", **kwargs)
    return VirtualEcosystemGymEnv(project_root=PROJECT_ROOT, config=config)


def test_default_env_always_takes_off_from_the_ground() -> None:
    env = _env()
    for seed in range(5):
        env.reset(seed=seed)
        assert env.ecosystem.sim.state.position_w[2] == 0.0
        assert env._gate_tracker.gates_passed == 0


def test_random_leg_start_covers_every_leg_without_crediting_skipped_gates() -> None:
    env = _env(random_leg_start_prob=1.0)
    legs = set()
    for seed in range(20):
        env.reset(seed=seed)
        legs.add(env._gate_tracker.gates_passed)
        _, reward, terminated, _, info = env.step(COAST)
        assert not terminated
        assert info["gates_passed"] == 0
        assert abs(reward) < 10.0  # no bonus for being placed mid-course
    assert legs == {1, 2, 3, 4}


@pytest.mark.parametrize(("speed", "penalized"), [(1.5, False), (4.0, True)])
def test_overspeed_is_penalized_only_above_the_soft_limit(speed, penalized) -> None:
    env = _env()
    start = RigidBodyState.zeros(position_w=(0.0, -1.0, 0.9), velocity_w=(0.0, speed, 0.0))
    env.reset(seed=0, options={"initial_state": start})
    _, _, _, _, info = env.step(COAST)
    assert (info["reward_components"]["overspeed_penalty"] < -1.0) is penalized


def test_random_leg_starts_can_focus_on_fast_landing_approaches() -> None:
    env = _env(
        random_leg_start_prob=1.0, random_leg_landing_share=1.0, random_leg_max_speed_m_s=3.0
    )
    speeds = []
    for seed in range(20):
        env.reset(seed=seed)
        assert env._gate_tracker.ready_to_land
        speeds.append(np.linalg.norm(env.ecosystem.sim.state.velocity_w))
    assert 1.5 < max(speeds) <= 3.0


@pytest.mark.parametrize(("limit", "penalized"), [(1.0, False), (0.6, True)])
def test_landing_descent_limit_is_configurable(limit, penalized) -> None:
    env = _env(landing_descent_soft_limit_m_s=limit)
    start = RigidBodyState.zeros(position_w=(0.0, 0.0, 1.0), velocity_w=(0.0, 0.0, -0.8))
    env.reset(seed=0, options={"initial_state": start})
    env._gate_tracker.gates_passed = len(env._gate_tracker.gates)  # on the landing leg
    hover = np.array([0.0, 0.0, 0.0, env._hover_throttle_action], dtype=np.float32)
    _, _, _, _, info = env.step(hover)
    assert (info["reward_components"]["descent_control"] < 0.0) is penalized


def test_observation_history_holds_the_latest_vectors_newest_first() -> None:
    def rollout(history: int) -> tuple[VirtualEcosystemGymEnv, list[np.ndarray]]:
        env = VirtualEcosystemGymEnv(
            project_root=PROJECT_ROOT, config=VirtualEcosystemEnvConfig(obs_history=history)
        )
        frames = [env.reset(seed=3)[0]]
        frames += [env.step(np.array([0.0, 0.1, 0.0, 0.3 * i], dtype=np.float32))[0] for i in range(4)]
        return env, frames

    first, single = rollout(1)
    first.close()
    env, stacked = rollout(3)
    dim = GATE_DETECTOR_OBS_DIM
    assert env.observation_space.shape == (3 * dim,)
    assert gate_detector_obs_history(env.observation_space) == 3
    np.testing.assert_array_equal(stacked[0], np.tile(single[0], 3))
    np.testing.assert_array_equal(stacked[4], np.concatenate([single[4], single[3], single[2]]))
    # A new episode must not see the previous flight.
    np.testing.assert_array_equal(env.reset(seed=3)[0], stacked[0])
    env.close()


def test_observation_history_is_rejected_for_other_inputs() -> None:
    with pytest.raises(ValueError, match="obs_history"):
        _env(obs_history=2)
