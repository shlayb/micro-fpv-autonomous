"""Validate the physics core against closed-form solutions and the vendor bench table.

Prints one row per check with the relative error in percent and exits non-zero if any
check exceeds the 1 % budget:

    python scripts/validate_physics.py

What this does and does not show: it verifies that the equations are solved correctly and
that measured inputs are reproduced. It says nothing about parameters that have never been
measured on a real Air65 II (drag, inertia, kQ, motor lag, battery resistance).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from air65sim.core import RigidBodyState, SimulationCore  # noqa: E402
from air65sim.physics import (  # noqa: E402
    DynamicMotorBank,
    PhysicsEngine,
    RigidBodyProperties,
    StaticMotorLookup,
    TheveninBatteryModel,
    WhoopAerodynamicsConfig,
    WhoopAerodynamicsModel,
    air_density_kg_m3,
    quat_to_rotation_matrix,
)
from air65sim.physics.ground_contact import GroundContactConfig  # noqa: E402

BENCH_CSV = PROJECT_ROOT / "reference_data" / "motor_bench_0702_2026.csv"
G = 9.80665
ERROR_BUDGET_PCT = 1.0


def _err_pct(value: float, reference: float) -> float:
    return 100.0 * abs(value - reference) / abs(reference)


def _sim(**kwargs) -> SimulationCore:
    return SimulationCore.from_project_configs(PROJECT_ROOT, record_flight_log=False, **kwargs)


def _rebuild(sim: SimulationCore, **changes) -> SimulationCore:
    return SimulationCore(
        props=sim.props,
        motor_layout=sim.motor_layout,
        motor_lookup=sim.motor_lookup,
        config=replace(sim.config, **changes),
    )


def _run(engine: PhysicsEngine, state: RigidBodyState, seconds: float, dt: float, **wrench):
    kwargs = {"force_b_n": (0.0, 0.0, 0.0), "torque_b_n_m": (0.0, 0.0, 0.0), **wrench}
    for _ in range(round(seconds / dt)):
        state = engine.step_with_wrench(state, dt_s=dt, **kwargs)
    return state


def check_free_fall() -> float:
    """Drag-free 1 s drop against z = -g t^2 / 2."""
    sim = _sim(enable_ground_plane=False)
    sim.reset()
    state = sim.step_action((0, 0, 0, -1), duration_s=1.0, armed=False).state
    return _err_pct(state.position_w[2], -0.5 * G)


def check_terminal_fall() -> float:
    """Motors-off drop with quadratic drag against v = -vt tanh(g t / vt)."""
    cfg = WhoopAerodynamicsConfig()
    sim = _sim(high_fidelity=True, enable_ground_plane=False)
    sim.reset()
    vt = math.sqrt(sim.props.mass_kg * G / cfg.quadratic_drag_b_n_per_m2_s2[2])
    state = sim.step_action((0, 0, 0, -1), duration_s=1.5, armed=False).state
    return _err_pct(state.velocity_w[2], -vt * math.tanh(G * 1.5 / vt))


def _tumbling() -> tuple[RigidBodyProperties, RigidBodyState]:
    props = RigidBodyProperties.create(
        mass_kg=0.0248,
        inertia_kg_m2=[[6.6e-6, 4e-7, -2e-7], [4e-7, 9.4e-6, 3e-7], [-2e-7, 3e-7, 1.5e-5]],
    )
    return props, RigidBodyState.zeros(omega_b=(12.0, -7.0, 20.0))


def check_angular_momentum() -> float:
    """World angular momentum of a torque-free asymmetric tumble over 2 s."""
    props, s0 = _tumbling()
    s1 = _run(PhysicsEngine(props, gravity_m_s2=0.0), s0, 2.0, 2.5e-4)
    h = [quat_to_rotation_matrix(s.quaternion_wb) @ props.inertia_kg_m2 @ s.omega_b for s in (s0, s1)]
    return 100.0 * float(np.linalg.norm(h[1] - h[0]) / np.linalg.norm(h[0]))


def check_rotational_energy() -> float:
    """Kinetic energy of the same tumble."""
    props, s0 = _tumbling()
    s1 = _run(PhysicsEngine(props, gravity_m_s2=0.0), s0, 2.0, 2.5e-4)
    e = [0.5 * s.omega_b @ props.inertia_kg_m2 @ s.omega_b for s in (s0, s1)]
    return _err_pct(e[1], e[0])


def check_rotor_gyroscopic_precession() -> float:
    """Nutation of a body with a spinning rotor: rate = h / J_t for zero body spin."""
    jt, h = 8.0e-6, 4.0e-5
    props = RigidBodyProperties.create(mass_kg=0.025, inertia_kg_m2=np.diag([jt, jt, 1.5e-5]))
    engine = PhysicsEngine(props, gravity_m_s2=0.0)
    y = (0.0,) * 6 + (1.0, 0.0, 0.0, 0.0) + (1.0, 0.0, 0.0)
    t, dt = 0.25, 1e-4
    for _ in range(round(t / dt)):
        y = engine.fast_step(y, (0.0,) * 6, dt, 0.0, h)
    # dp/dt = -(h/J) q, dq/dt = +(h/J) p
    expected = np.array([math.cos(h / jt * t), math.sin(h / jt * t)])
    return 100.0 * float(np.linalg.norm(np.array(y[10:12]) - expected))


def check_yaw_momentum_exchange() -> float:
    """Spinning rotors up without air drag: body yaw momentum equals minus rotor momentum."""
    sim = _rebuild(
        _sim(high_fidelity=True, enable_ground_plane=False), kq_param=None, enable_aerodynamics=False
    )
    sim.reset()
    state = sim.step_action((0, 0, 0.6, -0.2), duration_s=0.02).state
    body = float(sim.props.inertia_kg_m2[2, 2] * state.omega_b[2])
    signs = [s.reaction_yaw_sign for s in sim.motor_layout.slots]
    rotors = -sim.config.motor_dynamics.rotor_inertia_kg_m2 * float(signs @ state.motor_omega_rad_s)
    return _err_pct(body, -rotors)


def _bench_errors(index: int) -> float:
    worst = 0.0
    for variant in ("champion", "racing", "freestyle"):
        lookup = StaticMotorLookup.from_csv(BENCH_CSV, motor_variant=variant)
        for row in lookup.raw_rows:
            bank = DynamicMotorBank(lookup)
            cmd = (row.bench_throttle_pct / 100.0,) * 4
            for _ in range(200):
                out = bank.step(cmd, battery_voltage_v=row.voltage_v, dt_s=0.005)
            value, ref = (out[0][0], row.thrust_n) if index == 0 else (out[2] / 4, row.current_a)
            worst = max(worst, _err_pct(value, ref))
    return worst


def check_bench_thrust() -> float:
    """Worst thrust error over all 27 vendor bench rows, dynamic motor model at steady state."""
    return _bench_errors(0)


def check_bench_current() -> float:
    """Worst supply-current error over all 27 vendor bench rows."""
    return _bench_errors(1)


def check_battery_rc() -> float:
    """1C-scale load step against the analytic Thevenin response."""
    battery = TheveninBatteryModel()
    cfg, load, t = battery.config, 5.0, 0.7
    battery.reset(initial_soc=0.5)
    for _ in range(7000):
        soc, volts, _ = battery.step_fast(load, 1e-4)
    v_pol = load * cfg.r1_ohm * (1.0 - math.exp(-t / (cfg.r1_ohm * cfg.c1_f)))
    exact_soc = 0.5 - load * t / (cfg.capacity_mah * 3.6)
    return max(
        _err_pct(volts, battery.ocv_at_soc(exact_soc) - load * cfg.r0_ohm - v_pol),
        _err_pct(soc, exact_soc),
    )


def check_isa_density() -> float:
    """Dry-air density against tabulated ISA values at 0, 1500, and 3000 m."""
    table = ((15.0, 101_325.0, 1.2250), (5.25, 84_556.0, 1.0581), (-4.5, 70_109.0, 0.9091))
    return max(_err_pct(air_density_kg_m3(t, p), rho) for t, p, rho in table)


def check_ground_effect() -> float:
    """Ground effect at z = R against Cheeseman-Bennett, 1 / (1 - 1/16)."""
    model = WhoopAerodynamicsModel()
    return _err_pct(model.ground_effect_multiplier(model.config.prop_radius_m), 16.0 / 15.0)


def check_sliding_friction() -> float:
    """Stopping distance of a level slide against v^2 / (2 mu g)."""
    sim = _sim()
    sim.reset(initial_state=RigidBodyState.zeros(velocity_w=(1.5, 0.0, 0.0)))
    x = sim.step_action((0, 0, 0, -1), duration_s=0.8, armed=False).state.position_w[0]
    return _err_pct(x, 1.5**2 / (2.0 * sim.config.ground_contact.friction_coeff * G))


def check_bounce_height() -> float:
    """First rebound of a level 0.5 m drop against e^2 * h."""
    sim = _rebuild(_sim(), ground_contact=GroundContactConfig(restitution=0.5))
    sim.reset(initial_state=RigidBodyState.zeros(position_w=(0.0, 0.0, 0.5)))
    t_fall = math.sqrt(2.0 * 0.5 / G)
    apex = sim.step_action((0, 0, 0, -1), duration_s=1.5 * t_fall, armed=False).state
    return _err_pct(apex.position_w[2], 0.25 * 0.5)


def check_timestep_convergence() -> float:
    """Open-loop powered flight at the default step against a 10x finer one."""
    props = _sim().props
    s0 = RigidBodyState(
        position_w=(0.0, 0.0, 2.0),
        velocity_w=(6.0, 2.0, 0.0),
        quaternion_wb=(0.96, 0.2, 0.15, 0.1),
        omega_b=(4.0, -3.0, 2.0),
        motor_thrust_n=(0.08,) * 4,
    )
    wrench = {"force_b_n": (0.0, 0.0, 0.32), "torque_b_n_m": (4e-5, -3e-5, 2e-5)}
    ends = [
        _run(PhysicsEngine(props, env_forces=WhoopAerodynamicsModel()), s0, 0.5, dt, **wrench)
        for dt in (1e-4, 1e-5)
    ]
    travel = float(np.linalg.norm(ends[1].position_w - s0.position_w))
    return 100.0 * float(np.linalg.norm(ends[0].position_w - ends[1].position_w)) / travel


CHECKS: tuple[Callable[[], float], ...] = (
    check_free_fall,
    check_terminal_fall,
    check_angular_momentum,
    check_rotational_energy,
    check_rotor_gyroscopic_precession,
    check_yaw_momentum_exchange,
    check_bench_thrust,
    check_bench_current,
    check_battery_rc,
    check_isa_density,
    check_ground_effect,
    check_sliding_friction,
    check_bounce_height,
    check_timestep_convergence,
)


def main() -> int:
    failures = 0
    print(f"{'error %':>12}  check")
    for check in CHECKS:
        error = check()
        ok = error <= ERROR_BUDGET_PCT
        failures += not ok
        print(f"{error:12.2e}  {'ok  ' if ok else 'FAIL'} {check.__doc__}")
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} checks within {ERROR_BUDGET_PCT:g} %")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
