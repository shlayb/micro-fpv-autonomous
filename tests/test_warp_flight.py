"""The Warp flight kernel must reproduce `SimulationCore`, the reference implementation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("gymnasium")

from air65sim.controller.rc_input import NormalizedRCCommand, RCPulseWidths
from air65sim.core.simulator import SimulationCore
from air65sim.core.state import RigidBodyState
from air65sim.gpu.flight import WarpFlightSim
from air65sim.physics.atmosphere import AtmosphereConfig
from air65sim.physics.quaternion import quat_from_euler_xyz
from air65sim.rl.domain_randomization import DomainRandomizationConfig, DomainRandomizer
from air65sim.sensors.accelerometer import AccelerometerConfig
from air65sim.sensors.gyro import GyroConfig
from air65sim.sensors.imu import IMUSuiteConfig
from air65sim.sensors.noise import AxisNoiseModelConfig

ROOT = Path(__file__).resolve().parents[1]
RAW = RCPulseWidths(1500.0, 1500.0, 1500.0, 1000.0)


def make_core(*, noisy: bool = False, **kwargs) -> SimulationCore:
    imu = None
    if not noisy:
        silent = AxisNoiseModelConfig()
        imu = IMUSuiteConfig(
            gyro=GyroConfig(noise=silent), accelerometer=AccelerometerConfig(noise=silent)
        )
    return SimulationCore.from_project_configs(
        ROOT, high_fidelity=True, imu_config=imu, record_flight_log=False, **kwargs
    )


def fly_both(cores, starts, sticks, rotor=0.0, armed=None):
    """Fly `sticks` `(steps, envs, 5, 4)` in both simulators; return the worst state errors."""
    batch = WarpFlightSim(cores[0], len(cores))
    for i, (core, start) in enumerate(zip(cores, starts)):
        core.reset(initial_state=start, initial_soc=0.9)
        core.motor_bank.reset((rotor,) * 4)
        batch.set_params(i, core)
        batch.reset(
            i,
            position_w=start.position_w,
            velocity_w=start.velocity_w,
            quaternion_wb=start.quaternion_wb,
            omega_b=start.omega_b,
            rotor_rad_s=rotor,
            soc=0.9,
        )
    worst: dict[str, float] = {}
    armed = np.ones(sticks.shape[:3], dtype=bool) if armed is None else armed
    for step, arm in zip(sticks, armed):
        batch.set_commands(step, arm)
        batch.step()
        for i, core in enumerate(cores):
            for tick in range(step.shape[1]):
                core.step_rc_command(
                    NormalizedRCCommand(*step[i, tick], raw_us=RAW),
                    duration_s=0.01,
                    armed=bool(arm[i, tick]),
                )
            row = batch.state[i]
            for name, ours, reference in (
                ("position", row["pos"], core._y[0:3]),
                ("velocity", row["vel"], core._y[3:6]),
                ("quaternion", row["quat"], core._y[6:10]),
                ("rates", row["omega"], core._y[10:13]),
                ("rotor speed", row["rotor"] / 1000.0, np.array(core._motor_omegas) / 1000.0),
                ("battery", row["v_term"], core._batt_tuple[1]),
                ("attitude estimate", row["est_quat"], core.sensors.estimator.quaternion_wb),
                ("accelerometer", row["accel"], core.sensors.accelerometer.last_reading),
            ):
                error = float(np.max(np.abs(np.asarray(ours) - np.asarray(reference))))
                worst[name] = max(worst.get(name, 0.0), error)
    return worst


def test_matches_reference_from_takeoff_to_aggressive_flight():
    rng = np.random.default_rng(3)
    starts = [
        RigidBodyState.zeros(position_w=(0, 0, 0), quaternion_wb=quat_from_euler_xyz(0, 0, 1.5)),
        RigidBodyState.zeros(
            position_w=(0, 0, 1),
            velocity_w=(1.0, -0.5, 0.2),
            quaternion_wb=quat_from_euler_xyz(0.4, -0.3, 2.0),
            omega_b=(1.0, -2.0, 0.5),
        ),
    ]
    sticks = rng.uniform(-1, 1, (8, 2, 5, 4)) * [0.5, 0.5, 0.8, 1.0]
    sticks[2::3, 1, :, :3] = np.sign(sticks[2::3, 1, :, :3])  # full deflection saturates motors
    sticks[..., 3] = np.clip(0.45 + 0.3 * sticks[..., 3], 0, 1)
    armed = np.ones((8, 2, 5), dtype=bool)
    armed[0, 0, :3] = False  # the first RC packets have not arrived yet
    worst = fly_both([make_core(), make_core()], starts, sticks, armed=armed)
    assert max(worst.values()) < 1e-9, worst


def test_matches_reference_through_tumbling_ground_impact():
    starts = [
        RigidBodyState.zeros(
            position_w=(0, 0, 0.12),
            velocity_w=(0.8, 0.4, -2.0),
            quaternion_wb=quat_from_euler_xyz(roll, -0.4, 0.3),
            omega_b=(3.0, -2.0, 1.0),
        )
        for roll in (0.6, 2.8)  # the second one lands on its canopy
    ]
    worst = fly_both([make_core(), make_core()], starts, np.zeros((8, 2, 5, 4)))
    # Repeated impacts amplify rounding differences, so this is looser than free flight.
    assert max(worst.values()) < 1e-6, worst


def test_matches_reference_with_wind_and_changed_airframe():
    air = AtmosphereConfig(temperature_c=32.0, relative_humidity=0.7, wind_w_m_s=(0.8, -0.4, 0.1))
    cores = [make_core(atmosphere=air), make_core(atmosphere=air)]
    randomizer = DomainRandomizer(
        DomainRandomizationConfig(enabled=True), nominal_props=cores[1].props
    )
    sample = randomizer.sample(np.random.default_rng(5))
    randomizer.apply_to_sim(cores[1], replace(sample, inertia_scale=1.1))
    start = RigidBodyState.zeros(position_w=(0, 0, 1))
    sticks = np.tile([0.1, -0.2, 0.3, 0.4], (5, 2, 5, 1))
    worst = fly_both(cores, [start, start], sticks, rotor=3000.0)
    assert max(worst.values()) < 1e-9, worst


def test_sensor_noise_has_the_configured_spread():
    batch = WarpFlightSim(make_core(noisy=True), 512)
    for i in range(512):
        batch.reset(i, position_w=(0, 0, 0), seed=i)
    batch.set_commands(np.zeros((512, 5, 4)), np.ones((512, 5), dtype=bool))
    batch.step()
    assert np.std(batch.state["gyro"]) == pytest.approx(0.004, rel=0.1)
    assert np.std(batch.state["accel"] - [0, 0, 9.80665]) == pytest.approx(0.03, rel=0.1)


def test_unsupported_simulator_is_rejected():
    core = SimulationCore.from_project_configs(ROOT, high_fidelity=False)
    with pytest.raises(NotImplementedError, match="low-fidelity"):
        WarpFlightSim(core, 1)
