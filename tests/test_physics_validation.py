"""Physics audit regression tests: analytic validation, energy bounds, contact, atmosphere."""

from __future__ import annotations

import importlib.util
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from air65sim.core import RigidBodyState, SimEventType, SimulationCore
from air65sim.physics import (
    DEFAULT_ARENA_GATES,
    ESTIMATED_KQ_N_M_PER_RAD_S2,
    AtmosphereConfig,
    DynamicMotorBank,
    StaticMotorLookup,
    WhoopAerodynamicsModel,
    WindModel,
    air_density_kg_m3,
    quat_from_euler_xyz,
    quat_to_rotation_matrix,
)
from air65sim.rl.domain_randomization import DomainRandomizationConfig, DomainRandomizer
from air65sim.sensors.accelerometer import AccelerometerConfig
from air65sim.sensors.gyro import GyroConfig
from air65sim.sensors.imu import IMUSuiteConfig
from air65sim.sensors.noise import AxisNoiseModelConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCH_CSV = PROJECT_ROOT / "reference_data" / "motor_bench_0702_2026.csv"

_spec = importlib.util.spec_from_file_location(
    "validate_physics", PROJECT_ROOT / "scripts" / "validate_physics.py"
)
assert _spec is not None and _spec.loader is not None
validate_physics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validate_physics)


def _sim(**kwargs) -> SimulationCore:
    return SimulationCore.from_project_configs(PROJECT_ROOT, record_flight_log=False, **kwargs)


@pytest.mark.parametrize("check", validate_physics.CHECKS, ids=lambda c: c.__name__)
def test_analytic_validation_within_one_percent(check) -> None:
    assert check() <= validate_physics.ERROR_BUDGET_PCT


def test_simulation_core_is_usable_without_explicit_reset() -> None:
    sim = _sim()
    assert sim.state.time_s == 0.0
    assert sim.step_action((0, 0, 0, -1)).state.time_s == pytest.approx(0.02)


@pytest.mark.parametrize("variant", ["champion", "racing", "freestyle"])
def test_prop_shaft_power_never_exceeds_electrical_input(variant) -> None:
    """The former kQ of 1.8e-10 needed 53 W of shaft power from a 27.5 W motor."""
    for row in StaticMotorLookup.from_csv(BENCH_CSV, motor_variant=variant).raw_rows:
        shaft_w = ESTIMATED_KQ_N_M_PER_RAD_S2 * row.omega_rad_s**3
        assert shaft_w < 0.6 * row.voltage_v * row.current_a


@pytest.mark.parametrize("variant", ["champion", "racing", "freestyle"])
@pytest.mark.parametrize("command", [0.20, 0.22, 0.25, 0.28, 0.295, 0.45, 0.83])
def test_dynamic_bank_matches_static_thrust_between_knots(variant, command) -> None:
    """Regression: the Champion 20 % RPM outlier cost 17-85 % of thrust just below hover."""
    lookup = StaticMotorLookup.from_csv(BENCH_CSV, motor_variant=variant)
    thrust, _, _, v_ref = lookup.evaluate_fast_si_with_voltage(command)
    bank = DynamicMotorBank(lookup)
    for _ in range(200):
        out, _, _ = bank.step((command,) * 4, battery_voltage_v=v_ref, dt_s=0.005)
    assert out[0] == pytest.approx(thrust, rel=1e-9)


def test_full_throttle_punch_draws_inrush_without_voltage_oscillation() -> None:
    quiet = AxisNoiseModelConfig()  # gyro noise would wiggle the motor commands themselves
    imu = IMUSuiteConfig(gyro=GyroConfig(noise=quiet), accelerometer=AccelerometerConfig(noise=quiet))
    sim = _sim(high_fidelity=True, enable_ground_plane=False, imu_config=imu)
    sim.reset(initial_soc=0.65)
    volts, amps, events = [], [], []
    for _ in range(3000):
        res = sim.step_physics((0.0, 0.0, 0.0, 1.0))
        volts.append(res.state.battery.terminal_voltage_v)
        amps.append(res.state.battery.current_a)
        events.extend(res.events)
    assert max(amps[:50]) > 1.2 * amps[-1]  # inrush while the rotors accelerate
    recovery = np.diff(volts[5:])
    assert recovery.min() > -1e-3  # monotonic recovery from sag, to within 1 mV
    assert not any(e.event_type is SimEventType.BATTERY_DEPLETED for e in events)


def test_ground_effect_never_pushes_a_tilted_or_inverted_drone_sideways_or_down() -> None:
    aero = WhoopAerodynamicsModel()

    def lift(roll: float) -> float:
        y = (0.0, 0.0, 0.02, 0.0, 0.0, 0.0, *quat_from_euler_xyz(roll, 0.0, 0.0), 0.0, 0.0, 0.0)
        return aero.compute_body_wrench_tuple(y, 0.24)[2]

    assert lift(0.0) > 0.0
    assert lift(math.radians(60.0)) == pytest.approx(0.5 * lift(0.0))
    assert lift(math.pi) == 0.0


def test_crash_conserves_or_loses_energy_and_never_penetrates_floor() -> None:
    sim = _sim()
    mass, inertia = sim.props.mass_kg, sim.props.inertia_kg_m2

    def energy(s: RigidBodyState) -> float:
        return (
            mass * 9.80665 * s.position_w[2]
            + 0.5 * mass * s.velocity_w @ s.velocity_w
            + 0.5 * s.omega_b @ inertia @ s.omega_b
        )

    rng = np.random.default_rng(3)
    for _ in range(4):
        quat = rng.normal(size=4)
        sim.reset(
            initial_state=RigidBodyState(
                position_w=(0.0, 0.0, 0.15),
                velocity_w=rng.normal(size=3) * 2.0,
                quaternion_wb=quat / np.linalg.norm(quat),
                omega_b=rng.normal(size=3) * 10.0,
            )
        )
        previous = energy(sim.state)
        for _ in range(50):
            state = sim.step_action((0, 0, 0, -1), duration_s=0.01, armed=False).state
            assert energy(state) <= previous + 1e-6
            previous = energy(state)
            up = quat_to_rotation_matrix(state.quaternion_wb)[2]
            assert min(state.position_w[2] + up @ p for p in sim.contact._points) > -1e-9


def test_tilted_touchdown_levels_out_and_reports_one_contact_event() -> None:
    """Regression: the drone used to freeze at its touchdown attitude with thousands of events."""
    sim = _sim()
    sim.reset(
        initial_state=RigidBodyState.zeros(
            position_w=(0.0, 0.0, 0.05), quaternion_wb=quat_from_euler_xyz(0.4, 0.0, 0.0)
        )
    )
    res = sim.step_action((0, 0, 0, -1), duration_s=1.0, armed=False)
    assert quat_to_rotation_matrix(res.state.quaternion_wb)[2, 2] == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(res.state.velocity_w, 0.0) and np.allclose(res.state.omega_b, 0.0)
    assert 1 <= sum(e.event_type is SimEventType.GROUND_CONTACT for e in res.events) <= 3


def test_moist_air_density_and_thrust_scaling() -> None:
    assert air_density_kg_m3(20.0, 101_325.0, 0.5) == pytest.approx(1.1992, rel=1e-3)
    hot = AtmosphereConfig(temperature_c=32.0, relative_humidity=0.7)
    thrusts = []
    for atmosphere in (AtmosphereConfig(), hot):
        sim = _sim(high_fidelity=True, atmosphere=atmosphere, enable_ground_plane=False)
        sim.reset()
        thrusts.append(sim.step_action((0, 0, 0, 0.0), duration_s=0.1).state.motor_thrust_n.sum())
    assert AtmosphereConfig().density_ratio == 1.0
    assert thrusts[1] / thrusts[0] == pytest.approx(hot.density_ratio, rel=2e-3)


def test_steady_wind_carries_a_falling_drone_and_gusts_are_seeded() -> None:
    wind = AtmosphereConfig(wind_w_m_s=(5.0, 0.0, 0.0))
    sim = _sim(high_fidelity=True, atmosphere=wind, enable_ground_plane=False)
    sim.reset()
    drift = sim.step_action((0, 0, 0, -1), duration_s=0.5, armed=False).state.velocity_w
    assert 0.0 < drift[0] < 5.0

    cfg = AtmosphereConfig(gust_std_m_s=1.5, gust_time_constant_s=0.05)
    coarse, fine = WindModel(cfg, seed=4), WindModel(cfg, seed=4)
    first = [coarse.step(0.01) for _ in range(20_000)]
    assert fine.step(0.01) == first[0]
    fine.reset(5)
    second = [fine.step(0.002) for _ in range(100_000)]
    # Turbulence intensity must not depend on the timestep
    assert np.std(first) == pytest.approx(1.5, rel=0.05)
    assert np.std(second) == pytest.approx(1.5, rel=0.05)


def test_randomized_gate_pass_direction_stays_normal_to_gate_plane() -> None:
    """Regression: heading jitter used to skew the pass plane by twice the jitter angle."""
    cfg = DomainRandomizationConfig(enabled=True)
    cfg = replace(cfg, gate_heading_jitter_deg=replace(cfg.gate_heading_jitter_deg, low=4.0, high=4.0))
    sample = DomainRandomizer(cfg, nominal_props=_sim().props).sample(np.random.default_rng(0))
    for nominal, gate in zip(DEFAULT_ARENA_GATES, sample.gates, strict=True):
        heading = math.radians(gate.heading_deg)
        in_plane = (math.cos(heading), math.sin(heading))  # beam axis after Panda3D setH
        assert np.dot(in_plane, gate.resolved_pass_dir_xy) == pytest.approx(0.0, abs=1e-12)
        assert np.dot(nominal.resolved_pass_dir_xy, gate.resolved_pass_dir_xy) > 0.99
