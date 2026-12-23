"""Tahap A unit & integration tests: Level-3 motor dynamics, whoop aerodynamics, FC failsafe & TPA."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from air65sim.controller import (
    ArmingState,
    BetaflightInspiredController,
    BetaflightInspiredControllerConfig,
    TPAConfig,
)
from air65sim.core import RigidBodyState, SimEventType, SimulationCore
from air65sim.data.provenance import ProvenanceStatus
from air65sim.physics import (
    DynamicMotorBank,
    DynamicMotorConfig,
    QuadXMotorLayout,
    StaticMotorLookup,
    WhoopAerodynamicsConfig,
    WhoopAerodynamicsModel,
    quat_from_euler_xyz,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCH_CSV = PROJECT_ROOT / "reference_data" / "motor_bench_0702_2026.csv"


def test_dynamic_motor_bank_spinup_spindown_and_bench_steady_state() -> None:
    lookup = StaticMotorLookup.from_csv(BENCH_CSV, motor_variant="champion")
    cfg = DynamicMotorConfig(tau_up_s=0.020, tau_down_s=0.040, voltage_compensation=True)
    assert cfg.status is ProvenanceStatus.ESTIMATED
    bank = DynamicMotorBank(lookup, cfg)

    t_bench, w_bench, i_bench, v_bench = lookup.evaluate_fast_si_with_voltage(0.60)

    # Exact exponential spin-up from rest at bench reference voltage
    bank.reset((0.0, 0.0, 0.0, 0.0))
    for _ in range(200):  # 20 ms = 1 * tau_up
        t_out, w_out, _ = bank.step((0.60, 0.60, 0.60, 0.60), battery_voltage_v=v_bench, dt_s=0.0001)
    expected_1tau = w_bench * (1.0 - math.exp(-1.0))
    assert w_out[0] == pytest.approx(expected_1tau, rel=1e-5)

    # Converge to steady state -> matches raw 27-point vendor table to machine precision
    for _ in range(5000):  # 0.5 s >> tau_up
        t_out, w_out, total_i = bank.step((0.60, 0.60, 0.60, 0.60), battery_voltage_v=v_bench, dt_s=0.0001)
    assert w_out[0] == pytest.approx(w_bench, rel=1e-9)
    assert t_out[0] == pytest.approx(t_bench, rel=1e-9)
    assert total_i == pytest.approx(4.0 * i_bench, rel=1e-9)

    # Asymmetric coast-down (tau_down > tau_up) slows down slower than spin-up
    for _ in range(200):  # 20 ms = 0.5 * tau_down
        t_dn, w_dn, _ = bank.step((0.0, 0.0, 0.0, 0.0), battery_voltage_v=v_bench, dt_s=0.0001)
    expected_dn = w_bench * math.exp(-0.020 / 0.040)
    assert w_dn[0] == pytest.approx(expected_dn, rel=1e-5)
    assert t_dn[0] > 0.0  # residual thrust while coasting down


def test_dynamic_motor_bank_voltage_sag_reduces_rpm_and_thrust() -> None:
    lookup = StaticMotorLookup.from_csv(BENCH_CSV, motor_variant="champion")
    bank_hi = DynamicMotorBank(lookup, DynamicMotorConfig(voltage_compensation=True))
    bank_lo = DynamicMotorBank(lookup, DynamicMotorConfig(voltage_compensation=True))

    for _ in range(3000):
        t_hi, w_hi, _ = bank_hi.step((0.50, 0.50, 0.50, 0.50), battery_voltage_v=4.20, dt_s=0.0001)
        t_lo, w_lo, _ = bank_lo.step((0.50, 0.50, 0.50, 0.50), battery_voltage_v=3.50, dt_s=0.0001)

    ratio = 3.50 / 4.20
    assert w_lo[0] / w_hi[0] == pytest.approx(ratio, rel=1e-4)
    # Causal T(omega) follows vendor 30%-100% bench knots (~1.2% kT variation between 40% and 60%)
    assert t_lo[0] / t_hi[0] == pytest.approx(ratio * ratio, rel=0.02)
    assert t_lo[0] < t_hi[0]


def test_whoop_aerodynamics_drag_damping_and_ground_effect() -> None:
    cfg = WhoopAerodynamicsConfig()
    assert cfg.status is ProvenanceStatus.ESTIMATED
    aero = WhoopAerodynamicsModel(cfg)

    # Forward flight along +X with zero rotation at high altitude (no ground effect)
    st_fwd = RigidBodyState(
        position_w=np.array([0.0, 0.0, 1.0]),
        velocity_w=np.array([4.0, 0.0, 0.0]),
        quaternion_wb=quat_from_euler_xyz(0.0, 0.0, 0.0),
        omega_b=np.array([10.0, -5.0, 2.0]),
        motor_thrust_n=np.array([0.06, 0.06, 0.06, 0.06]),
    )
    w_fwd = aero.compute_wrench(st_fwd)
    # Rotor drag follows rotor speed, i.e. sqrt(thrust); parasitic drag does not
    rotor_scale = math.sqrt(0.24 / cfg.reference_thrust_n)
    expected_fx = -(
        cfg.linear_drag_b_n_per_m_s[0] * rotor_scale * 4.0
        + cfg.quadratic_drag_b_n_per_m2_s2[0] * 16.0
    )
    assert w_fwd.force_w_n[0] == pytest.approx(expected_fx, rel=1e-12)
    assert w_fwd.force_w_n[1] == pytest.approx(0.0, abs=1e-12)
    assert w_fwd.force_w_n[2] == pytest.approx(0.0, abs=1e-12)
    # Rotational damping strictly opposes body angular velocity on every axis
    assert np.all(w_fwd.torque_b_n_m * st_fwd.omega_b < 0.0)

    # Near ground (z = 0.02 m) -> Cheeseman-Bennett ground effect increases upward force
    st_low = RigidBodyState(
        position_w=np.array([0.0, 0.0, 0.02]),
        velocity_w=np.zeros(3),
        quaternion_wb=quat_from_euler_xyz(0.0, 0.0, 0.0),
        omega_b=np.zeros(3),
        motor_thrust_n=np.array([0.06, 0.06, 0.06, 0.06]),
    )
    w_low = aero.compute_wrench(st_low)
    assert aero.ground_effect_multiplier(0.02) > 1.02
    assert aero.ground_effect_multiplier(0.20) == pytest.approx(1.0)
    assert w_low.force_w_n[2] > 0.005


def test_controller_arming_failsafe_state_machine_and_tpa() -> None:
    layout = QuadXMotorLayout.from_wheelbase_mm(65.0)
    cfg = BetaflightInspiredControllerConfig(
        tpa=TPAConfig(rate=0.40, breakpoint=0.50, mode="D")
    )
    ctrl = BetaflightInspiredController(layout, cfg)
    assert ctrl.arming_state is ArmingState.DISARMED

    # Below TPA breakpoint -> factor = 1.0
    assert cfg.tpa.attenuation_factor(0.40) == pytest.approx(1.0)
    # Full throttle -> factor = 1 - 0.40 = 0.60
    assert cfg.tpa.attenuation_factor(1.0) == pytest.approx(0.60)

    # Armed step produces active motor commands & TPA attenuation at high throttle
    ctrl.step_action_box([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], armed=True)
    out_armed = ctrl.step_action_box([0.0, 0.0, 0.0, 1.0], [5.0, 0.0, 0.0], armed=True)
    assert out_armed.arming_state is ArmingState.ARMED
    assert out_armed.tpa_factor == pytest.approx(0.60)
    assert float(np.mean(out_armed.motor_commands)) > 0.5

    # Failsafe active -> safe drop (zero motors, FAILSAFE state — never fake hover!)
    out_fs = ctrl.step_action_box([0.2, 0.2, 0.0, 0.5], [1.0, 0.0, 0.0], armed=True, failsafe_active=True)
    assert out_fs.arming_state is ArmingState.FAILSAFE
    assert np.allclose(out_fs.motor_commands, 0.0)


def test_high_fidelity_simulation_core_deterministic_and_failsafe_events() -> None:
    sim_a = SimulationCore.from_project_configs(
        PROJECT_ROOT, high_fidelity=True, seed=77, record_flight_log=False
    )
    sim_b = SimulationCore.from_project_configs(
        PROJECT_ROOT, high_fidelity=True, seed=77, record_flight_log=False
    )
    init = RigidBodyState.zeros(position_w=(0.0, 0.0, 1.0))
    sim_a.reset(initial_state=init, seed=77)
    sim_b.reset(initial_state=init, seed=77)

    # Step armed, then trigger RC failsafe -> verify deterministic trajectory & failsafe event
    r1_a = sim_a.step_action([0.05, -0.05, 0.0, -0.35], duration_s=0.05, armed=True, failsafe_active=False)
    r1_b = sim_b.step_action([0.05, -0.05, 0.0, -0.35], duration_s=0.05, armed=True, failsafe_active=False)
    assert np.array_equal(r1_a.state.position_w, r1_b.state.position_w)
    assert np.array_equal(r1_a.state.motor_omega_rad_s, r1_b.state.motor_omega_rad_s)
    assert float(np.mean(r1_a.state.motor_omega_rad_s)) > 500.0

    r2_a = sim_a.step_action([0.0, 0.0, 0.0, 0.2], duration_s=0.05, armed=True, failsafe_active=True)
    assert any(ev.event_type is SimEventType.RC_FAILSAFE_ENTERED for ev in r2_a.events)
    assert r2_a.controller_output is not None
    assert r2_a.controller_output.arming_state is ArmingState.FAILSAFE
    assert np.allclose(r2_a.controller_output.motor_commands, 0.0)
    # Motors smoothly spin down due to Level-3 coast-down inertia (still < r1 omega)
    assert float(np.mean(r2_a.state.motor_omega_rad_s)) < float(np.mean(r1_a.state.motor_omega_rad_s))


def test_level3_causal_thrust_monotonicity_and_closed_loop_hover_stability() -> None:
    """Regression: Level-3 motor thrust must depend strictly on rotor speed (never invert on cmd drop)."""
    lookup = StaticMotorLookup.from_csv(BENCH_CSV, motor_variant="champion")
    bank = DynamicMotorBank(lookup, DynamicMotorConfig(tau_up_s=0.018, tau_down_s=0.032))
    # Spin up to 30% hover steady state
    for _ in range(2000):
        t_hover, _, _ = bank.step((0.30, 0.30, 0.30, 0.30), battery_voltage_v=3.92, dt_s=0.0001)
    # Dropping command to 20% or 5% must NEVER cause thrust to jump above hover thrust
    t_drop20, _, _ = bank.step((0.20, 0.20, 0.20, 0.20), battery_voltage_v=3.92, dt_s=0.0001)
    t_drop05, _, _ = bank.step((0.05, 0.05, 0.05, 0.05), battery_voltage_v=3.92, dt_s=0.0001)
    assert t_drop20[0] <= t_hover[0]
    assert t_drop05[0] <= t_drop20[0]

    # Closed-loop Level-3 zero-rate hover must stay stable (no oscillation blowup)
    sim = SimulationCore.from_project_configs(
        PROJECT_ROOT, high_fidelity=True, seed=1000, record_flight_log=False
    )
    hover_cmd = sim.motor_lookup.estimate_hover_motor_command(
        sim.props.mass_kg, gravity_m_s2=sim.config.gravity_m_s2
    )
    act = np.array([0.0, 0.0, 0.0, float(np.clip(2.0 * hover_cmd - 1.0, -1.0, 1.0))])
    sim.reset(initial_state=RigidBodyState.zeros(position_w=(0.0, 0.0, 1.0)), seed=1000)
    max_omega_deg_s = 0.0
    for _ in range(25):  # 0.5 s closed-loop
        res = sim.step_action(act, duration_s=0.02, armed=True)
        max_omega_deg_s = max(max_omega_deg_s, float(np.max(np.abs(np.rad2deg(res.state.omega_b)))))
    assert max_omega_deg_s < 5.0


def test_physics_engine_step_with_wrench_fast_aero_parity() -> None:
    """Audit Finding #2: PhysicsEngine.step_with_wrench uses fast aero tuple path with exact float64 parity."""
    from air65sim.physics.dynamics_6dof import compute_state_derivative
    from air65sim.physics.integrator import PhysicsEngine, rk4_step
    from air65sim.physics.quaternion import quat_from_euler_xyz

    props = SimulationCore.from_project_configs(
        PROJECT_ROOT, high_fidelity=True, record_flight_log=False
    ).props
    aero = WhoopAerodynamicsModel()
    engine = PhysicsEngine(props, env_forces=aero, method="rk4")

    st0 = RigidBodyState(
        position_w=np.array([0.2, -0.3, 0.06], dtype=np.float64),  # inside ground effect!
        velocity_w=np.array([1.4, -0.8, 0.5], dtype=np.float64),
        quaternion_wb=quat_from_euler_xyz(0.18, -0.25, 0.72),
        omega_b=np.array([1.2, -0.9, 2.1], dtype=np.float64),
        motor_thrust_n=np.array([0.07, 0.07, 0.07, 0.07], dtype=np.float64),
        time_s=0.0,
    )
    f_b = np.array([0.0, 0.0, 0.28], dtype=np.float64)
    tau_b = np.array([1.2e-4, -8.0e-5, 5.0e-5], dtype=np.float64)

    # Fast scalar path via PhysicsEngine.step_with_wrench
    st_fast = engine.step_with_wrench(st0, force_b_n=f_b, torque_b_n_m=tau_b, dt_s=0.001)

    # Reference NumPy rk4_step path calling aero.compute_wrench()
    def rhs_ref(t: float, y: np.ndarray) -> np.ndarray:
        s = RigidBodyState.from_ode_vector(
            y, time_s=t, motor_omega_rad_s=st0.motor_omega_rad_s,
            motor_thrust_n=st0.motor_thrust_n, battery=st0.battery,
        )
        ew = aero.compute_wrench(s)
        return compute_state_derivative(
            y, props=props, force_b_n=f_b, torque_b_n_m=tau_b,
            gravity_m_s2=engine.gravity_m_s2,
            env_force_w_n=ew.force_w_n, env_torque_b_n_m=ew.torque_b_n_m,
        )

    st_ref = rk4_step(st0, rhs_ref, 0.001)
    assert np.allclose(st_fast.position_w, st_ref.position_w, atol=1e-14, rtol=1e-13)
    assert np.allclose(st_fast.velocity_w, st_ref.velocity_w, atol=1e-14, rtol=1e-13)
    assert np.allclose(st_fast.quaternion_wb, st_ref.quaternion_wb, atol=1e-14, rtol=1e-13)
    assert np.allclose(st_fast.omega_b, st_ref.omega_b, atol=1e-14, rtol=1e-13)
