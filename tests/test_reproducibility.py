"""Phase 4 tests for headless closed-loop simulation, multi-rate timing, replay, and determinism."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from air65sim.core import SimulationCore
from air65sim.core.state import RigidBodyState
from air65sim.data.flight_log import FlightLogRecorder
from air65sim.data.provenance import FidelityGateError, FidelityMode
from air65sim.sensors import AccelerometerConfig, AxisNoiseModelConfig, GyroConfig, IMUSuiteConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_champion_sim(*, seed: int = 77, noisy: bool = True) -> SimulationCore:
    imu_cfg = IMUSuiteConfig(
        gyro=GyroConfig(
            gyro_variant="ICM42688P",
            sample_rate_hz=8000.0,
            noise=AxisNoiseModelConfig(
                bias=(0.002, -0.001, 0.001) if noisy else (0.0, 0.0, 0.0),
                noise_std=(0.004, 0.004, 0.004) if noisy else (0.0, 0.0, 0.0),
            ),
        ),
        accelerometer=AccelerometerConfig(
            sample_rate_hz=1000.0,
            noise=AxisNoiseModelConfig(
                noise_std=(0.03, 0.03, 0.03) if noisy else (0.0, 0.0, 0.0),
            ),
        ),
    )
    return SimulationCore.from_project_configs(
        PROJECT_ROOT,
        vehicle_name="air65_champion",
        seed=seed,
        imu_config=imu_cfg,
        enable_ground_plane=True,
        record_flight_log=True,
    )


def test_deterministic_reproducibility_and_instance_isolation() -> None:
    sim_a = _make_champion_sim(seed=77, noisy=True)
    sim_b = _make_champion_sim(seed=77, noisy=True)
    sim_c = _make_champion_sim(seed=999, noisy=True)

    init = RigidBodyState.zeros(position_w=(0.0, 0.0, 2.0))
    sim_a.reset(initial_state=init, seed=77)
    sim_b.reset(initial_state=init, seed=77)
    sim_c.reset(initial_state=init, seed=999)

    actions = [
        np.array([0.0, 0.0, 0.0, -0.35]),
        np.array([0.25, 0.0, 0.0, -0.30]),
        np.array([0.25, -0.1, 0.0, -0.30]),
        np.array([0.0, 0.0, 0.1, -0.35]),
    ]

    for act in actions:
        res_a = sim_a.step_action(act)
        res_b = sim_b.step_action(act)
        res_c = sim_c.step_action(act)

        assert np.array_equal(res_a.state.position_w, res_b.state.position_w)
        assert np.array_equal(res_a.state.velocity_w, res_b.state.velocity_w)
        assert np.array_equal(res_a.state.quaternion_wb, res_b.state.quaternion_wb)
        assert np.array_equal(res_a.state.omega_b, res_b.state.omega_b)
        assert np.array_equal(res_a.sensor_observation.gyro_rad_s, res_b.sensor_observation.gyro_rad_s)
        assert res_a.state.battery.soc == res_b.state.battery.soc

        # Different seed produces different noisy sensor readings
        assert not np.array_equal(res_a.sensor_observation.gyro_rad_s, res_c.sensor_observation.gyro_rad_s)


def test_nested_loop_multirate_counts_and_closed_loop_tracking() -> None:
    sim = _make_champion_sim(seed=42, noisy=True)
    sim.reset(initial_state=RigidBodyState.zeros(position_w=(0.0, 0.0, 2.0)), seed=42)

    # Run 10 RL-rate steps at 50 Hz = 0.20 s total simulated time
    total_phys = 0
    total_ctrl = 0
    total_gyro = 0
    total_accel = 0
    action = np.array([0.4, 0.0, 0.0, -0.35], dtype=np.float64)
    target_p_rad_s = sim.controller.config.rates.roll.evaluate_rad_s(0.4)

    for _ in range(10):
        res = sim.step_action(action)
        total_phys += res.physics_steps_run
        total_ctrl += res.controller_steps_run
        total_gyro += res.gyro_samples_run
        total_accel += res.accel_samples_run

    # Exact multi-rate tick counts over 0.20 s:
    # 10,000 Hz physics -> 2,000 | 4,000 Hz ctrl -> 800 | 8,000 Hz gyro -> 1,600 | 1,000 Hz accel -> 200
    assert sim.state.time_s == pytest.approx(0.20, abs=1e-12)
    assert total_phys == 2_000
    assert total_ctrl == 800
    assert total_gyro == 1_600
    assert total_accel == 200
    assert len(sim.flight_log) == 10  # 50 Hz telemetry over 0.20 s

    # Closed-loop roll rate tracks setpoint cleanly even with virtual IMU noise & bias
    assert sim.state.omega_b[0] == pytest.approx(target_p_rad_s, rel=0.06)
    assert abs(sim.state.omega_b[1]) < 0.3
    assert abs(sim.state.omega_b[2]) < 0.3
    # Battery SOC decreased under motor load
    assert sim.state.battery.soc < 1.0
    assert sim.state.battery.current_a > 0.0


def test_flight_log_jsonl_save_load_and_replay_round_trip(tmp_path: Path) -> None:
    sim = _make_champion_sim(seed=5, noisy=True)
    sim.reset(initial_state=RigidBodyState.zeros(position_w=(0.0, 0.0, 1.5)), seed=5)
    for _ in range(5):
        sim.step_action([0.1, -0.1, 0.0, -0.3])

    log_file = sim.flight_log.save_jsonl(tmp_path / "flight.jsonl")
    loaded = FlightLogRecorder.load_jsonl(log_file)
    assert len(loaded) == len(sim.flight_log) == 5

    for orig, replayed in zip(sim.flight_log.frames, loaded, strict=True):
        assert orig == replayed
        rb = replayed.to_rigid_body_state()
        assert rb.time_s == pytest.approx(orig.time_s)
        assert np.allclose(rb.position_w, orig.position_w)
        assert np.allclose(rb.quaternion_wb, orig.quaternion_wb)


def test_simulator_enforces_high_fidelity_gate() -> None:
    with pytest.raises(FidelityGateError):
        SimulationCore.from_project_configs(
            PROJECT_ROOT,
            vehicle_name="air65_champion",
            fidelity_mode=FidelityMode.HIGH_FIDELITY_MEASURED,
        )


def test_ground_resting_accelerometer_reads_plus_1g() -> None:
    """Audit Bug #1 regression: stationary drone on ground must read [0, 0, +g], not free-fall 0g."""
    sim = _make_champion_sim(seed=10, noisy=False)
    sim.reset(initial_state=RigidBodyState.zeros(position_w=(0.0, 0.0, 0.0)), seed=10)
    for _ in range(10):
        res = sim.step_action([0.0, 0.0, 0.0, -1.0], duration_s=0.01, armed=True)
    assert np.allclose(res.sensor_observation.accel_m_s2, [0.0, 0.0, 9.80665], atol=1e-6)


def test_estimator_resists_bank_angle_washout_in_zero_drag_flight() -> None:
    """Audit Bug #2 regression: 20-deg banked flight for 0.5s must not wash out attitude estimate."""
    import math
    from air65sim.physics.quaternion import quat_angular_error_rad, quat_from_euler_xyz

    sim = _make_champion_sim(seed=42, noisy=False)
    sim.reset(
        initial_state=RigidBodyState.zeros(
            position_w=(0.0, 0.0, 5.0),
            quaternion_wb=quat_from_euler_xyz(0.35, 0.0, 0.0),  # ~20.05 deg roll
        ),
        seed=42,
    )
    for _ in range(25):  # 0.5 s at 50 Hz
        sim.step_action([0.0, 0.0, 0.0, -0.35])
    err_deg = math.degrees(
        quat_angular_error_rad(sim.sensor_observation.estimated_quaternion_wb, sim.state.quaternion_wb)
    )
    assert err_deg < 1.2


def test_exact_event_substepping_and_aligned_flight_log_timestamps() -> None:
    """Audit Issues #4 & #5 regression: exact 0.25 ms controller cadence, zero t=0 double-sample."""
    sim = _make_champion_sim(seed=42, noisy=False)
    sim.reset(initial_state=RigidBodyState.zeros(position_w=(0.0, 0.0, 1.5)), seed=42)

    # Confirm sensors did NOT get double-sampled at t=0
    assert sim.scheduler.trigger("gyro").fire_count == 1
    assert sim.scheduler.trigger("accel").fire_count == 1
    assert sim.scheduler.trigger("controller").fire_count == 0

    # Record exact timestamps at which controller fires over 20 physics ticks (2.0 ms)
    ctrl_times: list[float] = []
    orig_step = sim.controller.step_action_box

    def wrapped_ctrl(*args, **kwargs):
        ctrl_times.append(sim.scheduler.trigger("controller").next_due_s - (1.0 / sim.config.controller_hz))
        return orig_step(*args, **kwargs)

    sim.controller.step_action_box = wrapped_ctrl  # type: ignore[method-assign]
    for _ in range(20):
        sim.step_physics([0.0, 0.0, 0.0, -0.40])

    # Every consecutive controller interval is EXACTLY 0.250000 ms (zero +-20% jitter!)
    diffs = np.diff(ctrl_times)
    assert len(diffs) == 7
    assert np.allclose(diffs, 0.00025, atol=1e-12)

    # Run 5 RL steps at 50 Hz (0.10 s) and verify exact flight_log timestamps [0.02, 0.04, ..., 0.10]
    sim.reset(initial_state=RigidBodyState.zeros(position_w=(0.0, 0.0, 1.5)), seed=42)
    for _ in range(5):
        sim.step_action([0.0, 0.0, 0.0, -0.40])
    log_times = [f.time_s for f in sim.flight_log.frames]
    assert np.allclose(log_times, [0.02, 0.04, 0.06, 0.08, 0.10], atol=1e-12)
