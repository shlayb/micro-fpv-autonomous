"""The Kalman filter must locate the drone well enough to fly the course without ground truth."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

from air65sim.perception import state_estimator as se
from air65sim.perception.state_estimator import AirframeModel, GateStateEstimator
from air65sim.perception.state_observer import STATE_OBS_DIM, CourseMap, StateObserver
from air65sim.physics.obstacles import DEFAULT_ARENA_GATES
from air65sim.sensors.camera import FPVCameraConfig

ROOT = Path(__file__).resolve().parents[1]
CAMERA = FPVCameraConfig(width=320, height=240, hfov_deg=128.0, tilt_deg=30.0)
AIRFRAME = AirframeModel(mass_kg=0.026, throttle_knots=(0.0, 1.0), thrust_knots_n=(0.0, 1.0))
HOVER = 0.026 * 9.80665


def make_filter(n: int = 1) -> GateStateEstimator:
    return GateStateEstimator(n, DEFAULT_ARENA_GATES, CAMERA, AIRFRAME)


def start(kf: GateStateEstimator, position, euler=(0.0, 0.0, np.pi / 2), **kwargs) -> None:
    rows = np.arange(kf.n)
    kf.reset(
        rows,
        position_w=np.tile(position, (kf.n, 1)),
        euler=np.tile(euler, (kf.n, 1)),
        thrust_n=HOVER,
        **kwargs,
    )


def ideal_corners(position, euler=(0.0, 0.0, np.pi / 2), gate: int = 0) -> np.ndarray:
    """Normalized detector corners of a gate opening seen from a pose, without noise."""
    kf = make_filter()
    start(kf, position, euler)
    seen, _, in_front = kf._visible_corners(np.arange(1), kf.openings[[gate]], np.ones(1, bool))
    assert in_front.all()
    inset = kf.config.corner_inset_px * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    return (2.0 * (seen - 0.5 - inset) / [320, 240] - 1.0).reshape(1, 8)


def test_jacobian_matches_finite_differences():
    kf = make_filter()
    start(kf, (0.1, 0.2, 0.8), (0.15, -0.1, 1.4))
    rows, hole = np.arange(1), np.ones(1, bool)
    _, source, _ = kf._visible_corners(rows, kf.openings[[0]], hole)
    jac = kf._corner_jacobian(rows, source)[0]

    def pixels() -> np.ndarray:
        _, px, _ = kf._project(rows, source.reshape(1, 8, 3))
        return px[0, np.arange(8), np.arange(8) % 2]

    eps = 1e-6
    for axis in range(3):
        move = np.eye(3)[axis] * eps
        kf.position += move
        plus = pixels()
        kf.position -= 2 * move
        numeric = (plus - pixels()) / (2 * eps)
        kf.position += move
        np.testing.assert_allclose(jac[:, axis], numeric, atol=1e-4)
        before = kf._correction.copy()
        kf._correction = se._exp(move[None]) @ before
        plus = pixels()
        kf._correction = se._exp(-move[None]) @ before
        numeric = (plus - pixels()) / (2 * eps)
        kf._correction = before
        np.testing.assert_allclose(jac[:, 6 + axis], numeric, atol=1e-4)


def test_repeated_corners_pull_a_wrong_start_to_the_true_place():
    truth = np.array([0.05, 0.10, 0.85])
    kf = make_filter()
    start(kf, truth + [0.10, -0.12, 0.06], position_std=(0.15, 0.15, 0.10))
    for _ in range(15):
        assert kf.correct(np.ones(1, bool), ideal_corners(truth)).all()
        assert kf.matched_gate[0] == 0
    np.testing.assert_allclose(kf.position[0], truth, atol=0.02)


def test_corners_of_nothing_known_are_rejected():
    kf = make_filter()
    start(kf, (0.0, 0.0, 0.9))
    before = kf.position.copy()
    nonsense = np.array([[-0.9, -0.9, -0.7, -0.9, -0.7, -0.7, -0.9, -0.7]])
    assert not kf.correct(np.ones(1, bool), nonsense).any()
    np.testing.assert_array_equal(kf.position, before)


def test_prediction_follows_ballistic_and_hover_motion():
    kf = make_filter(2)
    start(kf, (0.0, 0.0, 2.0))
    kf._thrust_n[1] = 0.0
    euler = np.tile([0.0, 0.0, 0.0], (2, 1))
    for _ in range(4):
        kf.predict(np.array([HOVER, 0.0]), euler, 0.05)
    assert kf.position[0, 2] == pytest.approx(2.0, abs=1e-3)
    assert kf.position[1, 2] == pytest.approx(2.0 - 0.5 * 9.80665 * 0.2**2, abs=0.01)
    assert kf.covariance[0, 0, 0] > kf.config.init_position_m[0] ** 2  # blind flight adds doubt


def test_inactive_rows_do_not_move():
    kf = make_filter(2)
    start(kf, (0.0, 0.0, 1.0))
    frozen = kf.position[1].copy(), kf.covariance[1].copy()
    kf.predict(np.zeros(2), np.zeros((2, 3)), 0.05, active=np.array([True, False]))
    assert kf.position[0, 2] < 1.0
    np.testing.assert_array_equal(kf.position[1], frozen[0])
    np.testing.assert_array_equal(kf.covariance[1], frozen[1])


def test_quaternion_and_rotation_vector_round_trip():
    rng = np.random.default_rng(0)
    rot = se.rotation_from_euler(*rng.uniform(-1.4, 1.4, (3, 50)))
    np.testing.assert_allclose(se._exp(se._log(rot)), rot, atol=1e-9)
    w, x, y, z = se._quat_from_matrix(rot).T
    np.testing.assert_allclose(2.0 * (x * z - w * y), rot[:, 2, 0], atol=1e-9)
    np.testing.assert_allclose(2.0 * (x * y + w * z), rot[:, 1, 0], atol=1e-9)


def test_course_counts_gates_in_order_and_ends_on_the_pad():
    course = CourseMap(DEFAULT_ARENA_GATES, target_laps=1)
    passed = np.zeros(1, dtype=np.int64)
    for gate in DEFAULT_ARENA_GATES:
        center = np.array(gate.opening_center_w)
        step = 0.1 * np.array([*gate.resolved_pass_dir_xy, 0.0])
        assert course.advance(passed, (center + step)[None], (center - step)[None]) == passed
        passed = course.advance(passed, (center - step)[None], (center + step)[None])
    assert passed[0] == 4
    assert course.target_index(passed)[0] == len(DEFAULT_ARENA_GATES)


def test_policy_input_is_the_same_at_every_corner():
    """Flying the same line toward another gate must look identical to the policy."""
    course = CourseMap(DEFAULT_ARENA_GATES, target_laps=0)
    rows = []
    for k, gate in enumerate(DEFAULT_ARENA_GATES):
        c, s = gate.resolved_pass_dir_xy
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        position = np.array(gate.opening_center_w) + turn @ [-0.8, 0.1, -0.2]
        rows.append(
            course.encode(
                position[None], (turn @ [1.5, 0.2, 0.1])[None], turn[None] @ se._exp(np.array([[0.2, 0.1, 0.3]])),
                np.array([k]), np.zeros((1, 3)), np.zeros((1, 4)),
            )[0]
        )  # fmt: skip
    assert rows[0].shape == (STATE_OBS_DIM,)
    for row in rows[1:]:
        np.testing.assert_allclose(row, rows[0], atol=1e-6)


def test_delayed_data_is_forecast_to_the_present():
    course = CourseMap(DEFAULT_ARENA_GATES)
    observers = [StateObserver(1, course, CAMERA, AIRFRAME) for _ in range(2)]
    level = np.array([[0.0, 0.0, np.pi / 2, 0.0, 0.0, 0.0]])
    nothing = {"detection": np.zeros((1, 14)), "points": np.full((1, 40, 2), np.nan)}
    for delay, observer in enumerate(observers):
        steps = np.array([delay])
        observer.reset(
            np.arange(1), position_w=np.array([[0.0, 0.0, 0.9]]), telemetry=level,
            velocity_w=np.array([[0.0, 1.0, 0.0]]), thrust_n=HOVER, delay_steps=steps, **nothing,
        )  # fmt: skip
        for _ in range(6):
            observer.update(np.array([HOVER]), level, delay_steps=steps, **nothing)
    np.testing.assert_allclose(observers[1].position, observers[0].position, atol=0.02)
    assert observers[1].position[0, 1] > 0.25  # without the forecast it would lag 5 cm behind


# ------------------------------------------------------------------ in the simulators


def env_config(**kwargs):
    from air65sim.rl.visual_env import VirtualEcosystemEnvConfig
    from air65sim.utils.config import load_rl_config

    values = {**load_rl_config(ROOT / "configs/rl/racing_state.yaml").env_overrides, **kwargs}
    return VirtualEcosystemEnvConfig(vehicle_name="air65_racing", **values)


def fly_on_estimates(env, n: int):
    """Racing autopilot that sees only the estimated state; returns episode results and errors."""
    from air65sim.rl.racing_pretrain import RacingAutopilot

    env.reset()
    estimate = env.observer or env.simulated
    pilot = RacingAutopilot(env.reference)
    done = np.zeros(n, bool)
    landed, errors = np.zeros(n, bool), []
    for _ in range(240):
        quats = se._quat_from_matrix(estimate.rotation)
        sticks = []
        for i in range(n):
            tracker = env.tracker(i)
            tracker.gates_passed = int(estimate.gates_passed[i])
            sticks.append(
                pilot.sticks(estimate.position[i], estimate.velocity[i], quats[i], tracker)
            )
        _, _, dones, infos = env.step(np.stack(sticks))
        for i in np.flatnonzero(dones & ~done):
            landed[i] = infos[i]["landed_safely"]
        done |= dones
        errors.extend(np.linalg.norm(estimate.position - env.position_w, axis=1)[~done])
        if done.all():
            break
    return landed, np.array(errors)


def test_autopilot_flies_the_course_on_the_filter_alone():
    pytest.importorskip("warp")
    from air65sim.gpu.race_env import WarpGateRaceVecEnv

    env = WarpGateRaceVecEnv(8, env_config(state_source="filter"), project_root=ROOT, device="cpu")
    landed, errors = fly_on_estimates(env, 8)
    assert landed.sum() >= 7
    assert np.median(errors) < 0.04
    assert np.quantile(errors, 0.95) < 0.15


def test_simulated_estimate_is_as_uncertain_as_the_filter():
    pytest.importorskip("warp")
    from air65sim.gpu.race_env import WarpGateRaceVecEnv

    env = WarpGateRaceVecEnv(48, env_config(), project_root=ROOT)
    assert env.sim_device == "cpu"  # nothing to render
    landed, errors = fly_on_estimates(env, 48)
    assert landed.mean() > 0.85
    assert 0.02 < np.median(errors) < 0.05


def test_scalar_and_batched_environment_agree():
    pytest.importorskip("warp")
    pytest.importorskip("stable_baselines3")
    from tests.test_warp_race_env import fly_side_by_side

    obs_err, reward_err, info = fly_side_by_side(env_config(state_source="filter"), 1, wobble=0.0)
    assert info is not None and info["landed_safely"]
    assert reward_err.max() < 1e-4
    assert np.quantile(obs_err.max(axis=1), 0.9) < 0.15


def test_scalar_environment_refuses_what_it_cannot_do():
    pytest.importorskip("gymnasium")
    from air65sim.rl.visual_env import VirtualEcosystemGymEnv

    with pytest.raises(NotImplementedError, match="Warp"):
        VirtualEcosystemGymEnv(project_root=ROOT, config=env_config())
