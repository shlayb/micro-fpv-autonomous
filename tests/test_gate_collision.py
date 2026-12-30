"""Unit & integration tests for solid 3D 4-gate closed-loop collision & endless lap tracking.

Verifies:
1. `DEFAULT_ARENA_GATES` matches `scene.build_engineering_arena` default 4-gate closed loop.
2. Flying cleanly through all 4 openings (0, 90, 180, 270 deg) passes safely without collision.
3. Exact 2D circle-vs-AABB duct collision on beams and cylindrical ground legs for all 4 gates.
4. Swept-segment anti-tunneling catches high-speed crossings through thin 5 cm gate beams.
5. `GateProgressTracker(loop=True)` tracks endless laps (`Gate 1 -> 2 -> 3 -> 4 -> Lap 2 Gate 1`),
   rejects out-of-order / wrong-direction crossings.
6. Both `VirtualEcosystemGymEnv` (yaw-invariant `gate_race`) and `Air65GymEnv` terminate on
   `gate_collision` and reward clean gate passage without a hover-farming trap.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np
import pytest

from air65sim.core.state import RigidBodyState
from air65sim.physics.obstacles import (
    DEFAULT_ARENA_GATES,
    GateCollisionChecker,
    GateObstacleSpec,
    GateProgressTracker,
)
from air65sim.physics.quaternion import quat_from_euler_xyz
from air65sim.rl.env import Air65EnvConfig, Air65GymEnv
from air65sim.rl.visual_env import VirtualEcosystemEnvConfig, VirtualEcosystemGymEnv
from air65sim.visualization.scene import build_engineering_arena

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_default_gates_match_scene_builder_defaults() -> None:
    sig = inspect.signature(build_engineering_arena)
    dists = sig.parameters["gate_distances_m"].default
    headings = sig.parameters["gate_headings_deg"].default
    x_offs = sig.parameters["gate_x_offsets_m"].default
    outer = sig.parameters["gate_outer_size_m"].default
    border = sig.parameters["gate_frame_thickness_m"].default
    bottom_z = sig.parameters["gate_bottom_height_m"].default

    assert len(DEFAULT_ARENA_GATES) == len(dists) == 4
    for i, g in enumerate(DEFAULT_ARENA_GATES):
        assert g.center_xy == (float(x_offs[i]), float(dists[i]))
        assert g.heading_deg == float(headings[i])
        assert g.outer_size_m == float(outer)
        assert g.frame_thickness_m == float(border)
        assert g.gate_bottom_height_m == float(bottom_z)


def test_clear_passage_through_all_four_loop_gates() -> None:
    checker = GateCollisionChecker(DEFAULT_ARENA_GATES)

    # Gate 1 at (0.0, 1.0), heading=0 deg, South -> North
    assert not checker.check_segment((0.0, 0.50, 0.60), (0.0, 1.50, 0.60)).collided
    assert not checker.check_segment((0.25, 0.70, 0.33), (0.25, 1.30, 0.33)).collided

    # Gate 2 at (1.0, 2.0), heading=90 deg, West -> East
    assert not checker.check_segment((0.50, 2.0, 0.60), (1.50, 2.0, 0.60)).collided
    assert not checker.check_segment((0.70, 1.75, 0.60), (1.30, 1.75, 0.60)).collided

    # Gate 3 at (2.0, 1.0), heading=180 deg, North -> South
    assert not checker.check_segment((2.0, 1.50, 0.60), (2.0, 0.50, 0.60)).collided
    assert not checker.check_segment((1.75, 1.30, 0.60), (1.75, 0.70, 0.60)).collided

    # Gate 4 at (1.0, 0.0), heading=270 deg, East -> West
    assert not checker.check_segment((1.50, 0.0, 0.60), (0.50, 0.0, 0.60)).collided
    assert not checker.check_segment((1.30, 0.25, 0.60), (0.70, 0.25, 0.60)).collided


@pytest.mark.parametrize(
    ("pos", "expected_gate", "expected_part"),
    [
        # Gate 1 (center=(0.0, 1.0), heading=0 deg)
        ((0.0, 1.0, 1.00), "flight_gate_1", "top_beam"),
        ((0.0, 1.0, 0.20), "flight_gate_1", "bottom_beam"),
        ((-0.40, 1.0, 0.60), "flight_gate_1", "left_beam"),
        ((0.40, 1.0, 0.60), "flight_gate_1", "right_beam"),
        ((-0.48, 1.0, 0.07), "flight_gate_1", "leg_w"),
        ((0.48, 1.0, 0.07), "flight_gate_1", "leg_e"),
        ((-0.48, 1.25, 0.04), "flight_gate_1", "foot_w"),
        ((0.48, 0.75, 0.04), "flight_gate_1", "foot_e"),
        ((0.0, 0.935, 1.00), "flight_gate_1", "top_beam"),
        # Gate 2 (center=(1.0, 2.0), heading=90 deg -> spans world Y in [1.5, 2.5])
        ((1.0, 2.0, 1.00), "flight_gate_2", "top_beam"),
        ((1.0, 2.0, 0.20), "flight_gate_2", "bottom_beam"),
        ((1.0, 1.60, 0.60), "flight_gate_2", "left_beam"),
        ((1.0, 2.40, 0.60), "flight_gate_2", "right_beam"),
        ((1.0, 1.52, 0.07), "flight_gate_2", "leg_w"),
        ((1.0, 2.48, 0.07), "flight_gate_2", "leg_e"),
        # Gate 3 (center=(2.0, 1.0), heading=180 deg -> spans world X in [1.5, 2.5])
        ((2.0, 1.0, 1.00), "flight_gate_3", "top_beam"),
        ((1.60, 1.0, 0.60), "flight_gate_3", "right_beam"),
        ((2.40, 1.0, 0.60), "flight_gate_3", "left_beam"),
        # Gate 4 (center=(1.0, 0.0), heading=270 deg -> spans world Y in [-0.5, 0.5])
        ((1.0, 0.0, 0.20), "flight_gate_4", "bottom_beam"),
        ((1.0, 0.40, 0.60), "flight_gate_4", "left_beam"),
        ((1.0, -0.40, 0.60), "flight_gate_4", "right_beam"),
    ],
)
def test_solid_contact_on_every_beam_and_leg(
    pos: tuple[float, float, float],
    expected_gate: str,
    expected_part: str,
) -> None:
    checker = GateCollisionChecker(DEFAULT_ARENA_GATES)
    hit = checker.check_point(pos)
    assert hit.collided is True
    assert hit.gate_name == expected_gate
    assert hit.part_name == expected_part
    assert hit.impact_position_w is not None


def test_exact_circular_duct_corner_geometry() -> None:
    """Circle of r=0.045 near outer beam corner (0.50, 0.975) uses true Euclidean distance."""
    checker = GateCollisionChecker(
        (GateObstacleSpec(name="g1", center_xy=(0.0, 1.0), heading_deg=0.0),),
        drone_radius_xy_m=0.045,
        drone_half_height_z_m=0.018,
    )
    assert not checker.check_point((0.536, 0.939, 0.60)).collided
    hit = checker.check_point((0.530, 0.945, 0.60))
    assert hit.collided is True
    assert hit.part_name == "right_beam"


def test_swept_segment_prevents_high_speed_tunneling() -> None:
    checker = GateCollisionChecker(DEFAULT_ARENA_GATES)
    hit = checker.check_segment((0.0, 0.70, 1.00), (0.0, 1.30, 1.00))
    assert hit.collided is True
    assert hit.gate_name == "flight_gate_1"
    assert hit.part_name == "top_beam"
    assert hit.impact_position_w is not None
    assert 0.92 <= hit.impact_position_w[1] <= 0.96


def test_visual_ecosystem_env_crashes_on_gate_collision() -> None:
    env = VirtualEcosystemGymEnv(
        project_root=PROJECT_ROOT,
        config=VirtualEcosystemEnvConfig(
            observation_mode="telemetry_only",
            takeoff_from_ground=False,
            randomize_init=False,
            enable_gate_collision=True,
        ),
    )
    try:
        env.reset(
            seed=7,
            options={
                "initial_state": RigidBodyState.zeros(
                    position_w=(0.0, 0.88, 0.20),
                    velocity_w=(0.0, 3.0, 0.0),
                    quaternion_wb=quat_from_euler_xyz(0.0, 0.0, math.pi / 2.0),
                )
            },
        )
        _obs, _rew, terminated, truncated, info = env.step(
            np.array([0.0, 0.0, 0.0, -0.35], dtype=np.float32)
        )
        assert terminated is True
        assert truncated is False
        assert info["termination_reason"] == "gate_collision"
        assert info["gate_collision_part"] == "flight_gate_1/bottom_beam"
        assert info["reward_components"]["crash_penalty"] == pytest.approx(
            -env.config.gate_race_crash_penalty
        )
    finally:
        env.close()


def test_gate_progress_tracker_endless_4_gate_loop() -> None:
    tracker = GateProgressTracker(DEFAULT_ARENA_GATES, loop=True, target_laps=0)
    assert tracker.gates_passed == 0
    assert tracker.laps_completed == 0
    assert np.allclose(tracker.active_target_w(), (0.0, 1.0, 0.60))

    # Wrong gate order / wrong direction / outside opening rejected
    assert not tracker.update((0.7, 2.0, 0.60), (1.3, 2.0, 0.60)).passed
    assert not tracker.update((0.0, 1.2, 0.60), (0.0, 0.8, 0.60)).passed
    assert not tracker.update((0.0, 0.8, 1.60), (0.0, 1.2, 1.60)).passed
    assert tracker.gates_passed == 0

    # Complete Lap 1 across all 4 gates, then wrap straight into Lap 2 Gate 1!
    segments = [
        ((0.0, 0.80, 0.60), (0.0, 1.20, 0.60), "flight_gate_1", 0),
        ((0.70, 2.0, 0.60), (1.30, 2.0, 0.60), "flight_gate_2", 1),
        ((2.0, 1.20, 0.60), (2.0, 0.80, 0.60), "flight_gate_3", 2),
        ((1.30, 0.0, 0.60), (0.70, 0.0, 0.60), "flight_gate_4", 3),
        ((0.0, 0.80, 0.60), (0.0, 1.20, 0.60), "flight_gate_1", 0),  # Lap 2!
    ]
    for step_i, (p0, p1, expected_name, expected_idx) in enumerate(segments, start=1):
        ev = tracker.update(p0, p1)
        assert ev.passed is True
        assert ev.gate_name == expected_name
        assert ev.gate_index == expected_idx
        assert ev.total_gates_passed == step_i
        assert ev.laps_completed == (step_i // 4)

    assert tracker.gates_passed == 5
    assert tracker.laps_completed == 1
    assert np.allclose(tracker.active_target_w(), (1.0, 2.0, 0.60))  # Next: Lap 2 Gate 2!


def test_gate_race_env_rewards_clean_passage_and_yaw_invariance() -> None:
    env = VirtualEcosystemGymEnv(
        project_root=PROJECT_ROOT,
        config=VirtualEcosystemEnvConfig(
            observation_mode="telemetry_only",
            task="gate_race",
            loop_gates=True,
            yaw_invariant_obs=True,
            takeoff_from_ground=False,
            randomize_init=False,
            enable_gate_collision=True,
        ),
    )
    try:
        # 1. Yaw-invariant telemetry produces identical observations at North (+90 deg) and South (-90 deg)
        obs_n, _ = env.reset(
            seed=1,
            options={
                "initial_state": RigidBodyState.zeros(
                    position_w=(0.0, 0.0, 0.60),
                    quaternion_wb=quat_from_euler_xyz(0.0, 0.0, math.pi / 2.0),
                )
            },
        )
        obs_s, _ = env.reset(
            seed=1,
            options={
                "initial_state": RigidBodyState.zeros(
                    position_w=(2.0, 2.0, 0.60),
                    quaternion_wb=quat_from_euler_xyz(0.0, 0.0, -math.pi / 2.0),
                )
            },
        )
        assert np.allclose(obs_n, obs_s, atol=1e-6)

        # 2. Hovering in place cannot farm positive reward
        env.reset(
            seed=1,
            options={
                "initial_state": RigidBodyState.zeros(
                    position_w=(0.0, 0.0, 0.60),
                    quaternion_wb=quat_from_euler_xyz(0.0, 0.0, math.pi / 2.0),
                )
            },
        )
        _obs, rew_hover, term, _trunc, info_h = env.step(
            np.array([0.0, 0.0, 0.0, env._hover_throttle_action], dtype=np.float32)
        )
        assert not term
        assert rew_hover < 0.5
        assert info_h["gates_passed"] == 0
        assert sum(info_h["reward_components"].values()) == pytest.approx(rew_hover, abs=1e-9)

        # 3. Flying cleanly through Gate 1 awards +100 bonus and advances to Gate 2
        env.reset(
            seed=2,
            options={
                "initial_state": RigidBodyState.zeros(
                    position_w=(0.0, 0.92, 0.60),
                    velocity_w=(0.0, 3.0, 0.0),
                    quaternion_wb=quat_from_euler_xyz(0.0, 0.0, math.pi / 2.0),
                )
            },
        )
        _obs, rew_pass, term, _trunc, info_p = env.step(
            np.array([0.0, 0.0, 0.0, env._hover_throttle_action], dtype=np.float32)
        )
        assert not term
        assert info_p["gates_passed"] == 1
        assert info_p["just_passed_gate"] == "flight_gate_1"
        assert info_p["reward_components"]["gate_pass_bonus"] > 80.0
        assert rew_pass > 80.0
        assert sum(info_p["reward_components"].values()) == pytest.approx(rew_pass, abs=1e-9)
    finally:
        env.close()


def test_soft_landing_after_4_gates_has_zero_crash_and_hard_landing_crashes() -> None:
    """Completing 4 gates unlocks LAND mode; gentle touchdown = 0 crash + bonus, slam = hard_landing."""
    env = VirtualEcosystemGymEnv(
        project_root=PROJECT_ROOT,
        config=VirtualEcosystemEnvConfig(
            observation_mode="telemetry_only",
            task="gate_race",
            loop_gates=True,
            target_laps=1,
            yaw_invariant_obs=True,
            takeoff_from_ground=False,
            randomize_init=False,
            enable_gate_collision=True,
        ),
    )
    try:
        # 1. Soft upright touchdown on launch pad after 1 completed lap -> 0 crash, +landing_bonus!
        env.reset(
            seed=20,
            options={
                "initial_state": RigidBodyState.zeros(
                    position_w=(0.05, -0.05, 0.085),
                    velocity_w=(0.15, -0.10, -0.45),
                )
            },
        )
        env._has_lifted_off = True
        env._gate_tracker.gates_passed = 4  # Completed all 4 gates -> LAND mode active!
        assert env._gate_tracker.ready_to_land is True
        obs_soft, rew_soft, term, trunc, info_soft = env.step(
            np.array([0.0, 0.0, 0.0, env._hover_throttle_action - 0.04], dtype=np.float32)
        )
        assert term is True
        assert trunc is False
        assert info_soft["termination_reason"] is None  # ZERO CRASH!
        assert info_soft["landed_safely"] is True
        assert info_soft["is_success"] is True
        assert info_soft["reward_components"]["crash_penalty"] == 0.0
        assert info_soft["reward_components"]["landing_bonus"] > 100.0
        assert sum(info_soft["reward_components"].values()) == pytest.approx(rew_soft, abs=1e-9)
        # Mission LAND flag encoded cleanly in yaw slots [4, 5] of 16-D telemetry (zero GT!)
        assert obs_soft[4] == pytest.approx(1.0)
        assert obs_soft[5] == pytest.approx(-1.0)

        # 2. Hard slam downward after 4 gates -> classified as hard_landing crash (-60)
        env.reset(
            seed=21,
            options={
                "initial_state": RigidBodyState.zeros(
                    position_w=(0.0, 0.0, 0.09),
                    velocity_w=(0.0, 0.0, -3.5),
                )
            },
        )
        env._has_lifted_off = True
        env._gate_tracker.gates_passed = 4
        _obs_h, _rew_h, term_h, _trunc_h, info_h = env.step(
            np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        )
        assert term_h is True
        assert info_h["landed_safely"] is False
        assert info_h["is_success"] is False
        assert info_h["termination_reason"] == "hard_landing"
        assert info_h["reward_components"]["crash_penalty"] == pytest.approx(
            -env.config.gate_race_crash_penalty
        )
    finally:
        env.close()


def test_smooth_roll_pitch_slew_limit_and_gentleness_penalties() -> None:
    """Verify roll/pitch slew limiting prevents single-step slams and rewards gentle sticks."""
    env = VirtualEcosystemGymEnv(
        project_root=PROJECT_ROOT,
        config=VirtualEcosystemEnvConfig(
            observation_mode="telemetry_only",
            task="gate_race",
            takeoff_from_ground=False,
            randomize_init=False,
        ),
    )
    try:
        hover_thr = env._hover_throttle_action
        # 1. Brutal roll/pitch slam (+1.0, +1.0) is slew-limited to <= 0.16 per 20 Hz step
        env.reset(seed=30)
        _obs_b, rew_brutal, _t1, _tr1, info_b = env.step(
            np.array([1.0, 1.0, 0.0, hover_thr], dtype=np.float32)
        )
        max_drp = env.config.max_roll_pitch_slew_per_s / env.config.policy_rate_hz
        assert env._prev_action[0] == pytest.approx(max_drp, abs=1e-6)
        assert env._prev_action[1] == pytest.approx(max_drp, abs=1e-6)
        assert info_b["reward_components"]["action_smoothness"] < -2.5
        assert info_b["reward_components"]["stick_effort"] < -1.0
        assert sum(info_b["reward_components"].values()) == pytest.approx(rew_brutal, abs=1e-9)

        # 2. Gentle roll/pitch input (+0.10, +0.10) incurs tiny penalties & strictly higher reward
        env.reset(seed=30)
        _obs_g, rew_gentle, _t2, _tr2, info_g = env.step(
            np.array([0.10, 0.10, 0.0, hover_thr], dtype=np.float32)
        )
        assert env._prev_action[0] == pytest.approx(0.10, abs=1e-6)
        assert env._prev_action[1] == pytest.approx(0.10, abs=1e-6)
        assert info_g["reward_components"]["action_smoothness"] > -0.10
        assert info_g["reward_components"]["stick_effort"] > -0.05
        assert rew_gentle > rew_brutal + 3.0
    finally:
        env.close()


def test_resolved_pass_dir_xy_fallback_matches_heading_convention() -> None:
    """Regression for Audit Finding #1: pass_dir_xy=None must yield (sin(h), cos(h))."""
    for g in DEFAULT_ARENA_GATES:
        spec_no_override = GateObstacleSpec(
            name=g.name,
            center_xy=g.center_xy,
            heading_deg=g.heading_deg,
            pass_dir_xy=None,
        )
        assert spec_no_override.resolved_pass_dir_xy == pytest.approx(
            g.resolved_pass_dir_xy, abs=1e-12
        )


def test_stage1_air65_env_crashes_on_gate_collision() -> None:
    env = Air65GymEnv(
        project_root=PROJECT_ROOT,
        config=Air65EnvConfig(randomize_init=False, enable_gate_collision=True),
    )
    try:
        env.reset(
            seed=11,
            options={
                "initial_state": RigidBodyState.zeros(
                    position_w=(0.0, 0.90, 1.00),
                    velocity_w=(0.0, 3.5, 0.0),
                )
            },
        )
        _obs, _rew, terminated, truncated, info = env.step(
            np.array([0.0, 0.0, 0.0, -0.40], dtype=np.float32)
        )
        assert terminated is True
        assert truncated is False
        assert info["termination_reason"] == "gate_collision"
        assert info["gate_collision_part"] == "flight_gate_1/top_beam"
        assert info["reward_components"]["crash_penalty"] < 0.0
    finally:
        env.close()
