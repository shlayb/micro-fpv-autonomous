"""Phase 2 tests for 6-DOF rigid-body dynamics, motor torque signs, and timestep convergence.

Covers every acceptance criterion in PROMPT_AND_PRD.md (v0.2-draft), Section 27:
1. Free-fall produces exact gravitational acceleration in ENU world frame.
2. Zero thrust + gravity has expected direction (-Z ENU) and magnitude (m * g).
3. Symmetric equal motor thrust produces zero net roll/pitch/yaw torque and exact hover equilibrium.
4. Motor position and spin direction tests verify roll/pitch/yaw torque signs for props_in & props_out.
5. Quaternion integration preserves unit norm within tight tolerance.
6. Torque-free asymmetric rigid body conserves energy & angular momentum and matches SciPy DOP853.
7. Timestep convergence tested at 2,000, 5,000, 10,000, and 20,000 Hz (verifying RK4 O(dt^4)).
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from air65sim.core.clock import SimulationClock
from air65sim.core.state import RigidBodyState
from air65sim.data.provenance import ProvenanceStatus, TrackedParameter
from air65sim.data.units import STANDARD_GRAVITY_M_S2
from air65sim.physics.dynamics_6dof import (
    angular_momentum_world,
    compute_state_derivative,
    evaluate_state_derivative,
    rotational_kinetic_energy_j,
)
from air65sim.physics.integrator import PhysicsEngine
from air65sim.physics.propeller import QuadXMotorLayout, aggregate_motor_wrench
from air65sim.physics.quaternion import (
    quat_angular_error_rad,
    quat_from_euler_xyz,
    quat_norm,
)
from air65sim.physics.rigid_body import RigidBodyProperties, estimate_air65_component_inertia
from air65sim.utils.config import load_vehicle_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def champion_props() -> RigidBodyProperties:
    cfg = load_vehicle_config(PROJECT_ROOT / "configs" / "vehicles" / "air65_champion.yaml")
    return estimate_air65_component_inertia(cfg)


def test_provisional_champion_inertia_estimator_provenance_and_validity(
    champion_props: RigidBodyProperties,
) -> None:
    assert champion_props.mass_kg == pytest.approx(0.0248, rel=1e-12)
    assert champion_props.mass_status == ProvenanceStatus.DERIVED
    assert champion_props.inertia_status == ProvenanceStatus.ESTIMATED
    assert champion_props.cg_status == ProvenanceStatus.ESTIMATED
    assert np.allclose(champion_props.inertia_kg_m2, champion_props.inertia_kg_m2.T)
    eigvals = np.linalg.eigvalsh(champion_props.inertia_kg_m2)
    assert np.all(eigvals > 0.0)
    # Physical sanity for 65 mm, ~25 g whoop: moments of inertia on order ~1e-6 to ~3e-5 kg*m^2
    assert 1e-6 < eigvals[0] <= eigvals[2] < 5e-5
    # Symmetric X/Y components -> CG lies on X=0, Y=0 axis; battery under frame pulls CG slightly -Z
    assert champion_props.cg_body_m[0] == pytest.approx(0.0, abs=1e-15)
    assert champion_props.cg_body_m[1] == pytest.approx(0.0, abs=1e-15)
    assert champion_props.cg_body_m[2] < 0.0


def test_zero_thrust_gravity_derivative_and_free_fall_trajectory(
    champion_props: RigidBodyProperties,
) -> None:
    state0 = RigidBodyState.zeros(
        position_w=(1.0, -2.0, 10.0),
        velocity_w=(0.5, -0.3, 1.2),
    )
    deriv = evaluate_state_derivative(
        state0,
        props=champion_props,
        force_b_n=(0.0, 0.0, 0.0),
        torque_b_n_m=(0.0, 0.0, 0.0),
    )
    # dv/dt == [0, 0, -g] in ENU; domega/dt == 0
    assert np.allclose(deriv[0:3], state0.velocity_w)
    assert np.allclose(deriv[3:6], [0.0, 0.0, -STANDARD_GRAVITY_M_S2], atol=1e-15)
    assert np.allclose(deriv[10:13], [0.0, 0.0, 0.0], atol=1e-15)

    # Integrate 0.5 s at 10,000 Hz
    clock = SimulationClock(physics_hz=10_000.0)
    engine = PhysicsEngine(champion_props)
    state = state0
    n_steps = 5_000
    for _ in range(n_steps):
        state = engine.step_with_wrench(
            state,
            force_b_n=(0.0, 0.0, 0.0),
            torque_b_n_m=(0.0, 0.0, 0.0),
            dt_s=clock.dt_s,
        )
        clock.advance()

    t = clock.time_s
    assert t == pytest.approx(0.5, abs=1e-15)
    expected_pos = state0.position_w + state0.velocity_w * t + 0.5 * np.array(
        [0.0, 0.0, -STANDARD_GRAVITY_M_S2]
    ) * (t**2)
    expected_vel = state0.velocity_w + np.array([0.0, 0.0, -STANDARD_GRAVITY_M_S2]) * t
    assert np.allclose(state.position_w, expected_pos, atol=1e-12)
    assert np.allclose(state.velocity_w, expected_vel, atol=1e-12)


def test_symmetric_hover_equilibrium_and_zero_net_torque(
    champion_props: RigidBodyProperties,
) -> None:
    layout = QuadXMotorLayout.from_wheelbase_mm(65.0, spin_layout="props_in")
    kq_est = TrackedParameter[float](
        value=1.2e-10,
        unit="N*m/(rad/s)^2",
        status=ProvenanceStatus.ESTIMATED,
        notes="Symmetric yaw balance unit test.",
    )
    hover_t = 0.25 * champion_props.mass_kg * STANDARD_GRAVITY_M_S2
    wrench = aggregate_motor_wrench(
        layout,
        motor_thrusts_n=np.full(4, hover_t),
        motor_omega_rad_s=np.full(4, 3000.0),
        kq_param=kq_est,
        cg_body_m=champion_props.cg_body_m,
    )
    assert np.allclose(wrench.force_b_n, [0.0, 0.0, champion_props.mass_kg * STANDARD_GRAVITY_M_S2])
    assert np.allclose(wrench.torque_b_n_m, [0.0, 0.0, 0.0], atol=1e-15)

    # Step 1.0 s (10,000 ticks at 10,000 Hz)
    engine = PhysicsEngine(champion_props, motor_layout=layout, kq_param=kq_est)
    state = RigidBodyState.zeros(position_w=(0.0, 0.0, 1.5))
    for _ in range(10_000):
        state = engine.step_with_motor_thrusts(
            state,
            motor_thrusts_n=np.full(4, hover_t),
            motor_omega_rad_s=np.full(4, 3000.0),
            dt_s=1e-4,
        )
    assert np.allclose(state.position_w, [0.0, 0.0, 1.5], atol=1e-12)
    assert np.allclose(state.velocity_w, [0.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(state.omega_b, [0.0, 0.0, 0.0], atol=1e-12)


@pytest.mark.parametrize("spin_layout", ["props_in", "props_out"])
def test_motor_position_and_spin_direction_torque_signs(
    spin_layout: str,
) -> None:
    layout = QuadXMotorLayout.from_wheelbase_mm(65.0, spin_layout=spin_layout)  # type: ignore[arg-type]

    # Diagonal distance between opposite motors (M1-M4 and M2-M3) equals exact 65 mm
    d14 = float(np.linalg.norm(layout.slots[0].position_body_m - layout.slots[3].position_body_m))
    d23 = float(np.linalg.norm(layout.slots[1].position_body_m - layout.slots[2].position_body_m))
    assert d14 == pytest.approx(0.065, rel=1e-12)
    assert d23 == pytest.approx(0.065, rel=1e-12)

    base = 0.08
    delta = 0.02

    # Roll: higher Left motors (M3, M4) -> +tau_x (lifts left side -> rolls right +p in FLU)
    w_roll_right = aggregate_motor_wrench(layout, [base, base, base + delta, base + delta])
    assert w_roll_right.torque_b_n_m[0] > 0.0
    assert w_roll_right.torque_b_n_m[1] == pytest.approx(0.0, abs=1e-15)

    # Pitch: higher Front motors (M2, M4) -> -tau_y (lifts nose -> pitches nose up -q in FLU)
    w_pitch_up = aggregate_motor_wrench(layout, [base, base + delta, base, base + delta])
    assert w_pitch_up.torque_b_n_m[0] == pytest.approx(0.0, abs=1e-15)
    assert w_pitch_up.torque_b_n_m[1] < 0.0

    # Pitch: higher Rear motors (M1, M3) -> +tau_y (lifts tail -> pitches nose down +q in FLU)
    w_pitch_down = aggregate_motor_wrench(layout, [base + delta, base, base + delta, base])
    assert w_pitch_down.torque_b_n_m[1] > 0.0

    # Default kQ is unknown -> zero yaw reaction torque (never invented!)
    w_no_kq = aggregate_motor_wrench(
        layout,
        [base, base, base, base],
        motor_omega_rad_s=[5000.0, 2000.0, 2000.0, 5000.0],
    )
    assert w_no_kq.kq_status == ProvenanceStatus.UNKNOWN
    assert w_no_kq.torque_b_n_m[2] == 0.0

    # Explicit estimated kQ: higher CW motors produce +tau_z (CCW airframe reaction)
    kq_est = TrackedParameter[float](
        value=1.0e-10,
        unit="N*m/(rad/s)^2",
        status=ProvenanceStatus.ESTIMATED,
        notes="Yaw sign convention unit test.",
    )
    omegas_m1_m4_fast = [5000.0, 2000.0, 2000.0, 5000.0]
    w_yaw = aggregate_motor_wrench(
        layout,
        [base, base, base, base],
        motor_omega_rad_s=omegas_m1_m4_fast,
        kq_param=kq_est,
    )
    if spin_layout == "props_in":
        # M1 & M4 spin CW -> airframe reacts CCW (+Z)
        assert w_yaw.torque_b_n_m[2] > 0.0
    else:
        # M1 & M4 spin CCW -> airframe reacts CW (-Z)
        assert w_yaw.torque_b_n_m[2] < 0.0


def test_torque_free_asymmetric_rigid_body_conservation_and_scipy_crosscheck() -> None:
    # Distinct principal moments so gyroscopic cross-coupling omega x (J omega) is strongly active
    props = RigidBodyProperties.create(
        mass_kg=0.025,
        inertia_kg_m2=np.diag([6.0e-6, 1.1e-5, 1.5e-5]),
        notes="Asymmetric inertia tensor for Euler polhode conservation test.",
    )
    init = RigidBodyState.zeros(
        quaternion_wb=quat_from_euler_xyz(0.25, -0.35, 0.4),
        omega_b=(15.0, 40.0, 22.0),
    )

    dt = 1e-4  # 10,000 Hz
    steps = 5_000  # 0.5 s
    duration_s = steps * dt
    engine = PhysicsEngine(props)

    e0 = rotational_kinetic_energy_j(props, init.omega_b)
    l0_w = angular_momentum_world(props, init.quaternion_wb, init.omega_b)

    cur = init
    max_q_err = 0.0
    for _ in range(steps):
        cur = engine.step_with_wrench(
            cur,
            force_b_n=(0.0, 0.0, 0.0),
            torque_b_n_m=(0.0, 0.0, 0.0),
            dt_s=dt,
        )
        max_q_err = max(max_q_err, abs(quat_norm(cur.quaternion_wb) - 1.0))

    e1 = rotational_kinetic_energy_j(props, cur.omega_b)
    l1_w = angular_momentum_world(props, cur.quaternion_wb, cur.omega_b)

    assert abs(e1 - e0) / e0 < 1e-11
    assert np.linalg.norm(l1_w - l0_w) / np.linalg.norm(l0_w) < 1e-11
    assert max_q_err < 1e-13

    # Cross-check against SciPy DOP853 reference ODE solver
    ref = solve_ivp(
        fun=lambda _t, y: compute_state_derivative(
            y, props=props, force_b_n=(0.0, 0.0, 0.0), torque_b_n_m=(0.0, 0.0, 0.0)
        ),
        t_span=(0.0, duration_s),
        y0=init.to_ode_vector(),
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    ref_state = RigidBodyState.from_ode_vector(ref.y[:, -1], time_s=duration_s)
    assert quat_angular_error_rad(cur.quaternion_wb, ref_state.quaternion_wb) < 1e-9
    assert np.linalg.norm(cur.omega_b - ref_state.omega_b) < 1e-8


def test_timestep_convergence_at_2k_5k_10k_20k_hz(
    champion_props: RigidBodyProperties,
) -> None:
    """PRD Section 22 & 27: verify RK4 convergence across 2,000 / 5,000 / 10,000 / 20,000 Hz."""
    layout = QuadXMotorLayout.from_wheelbase_mm(65.0, spin_layout="props_in")
    kq_est = TrackedParameter[float](
        value=1.0e-10,
        unit="N*m/(rad/s)^2",
        status=ProvenanceStatus.ESTIMATED,
        notes="Convergence sweep excitation torque coefficient.",
    )
    wrench = aggregate_motor_wrench(
        layout,
        motor_thrusts_n=[0.08, 0.115, 0.095, 0.07],
        motor_omega_rad_s=[3200.0, 3900.0, 3500.0, 3000.0],
        kq_param=kq_est,
        cg_body_m=champion_props.cg_body_m,
    )
    init = RigidBodyState.zeros(
        position_w=(0.0, 0.0, 2.0),
        velocity_w=(0.5, -0.25, 0.1),
        quaternion_wb=quat_from_euler_xyz(0.2, -0.15, 0.3),
        omega_b=(20.0, -30.0, 25.0),
    )
    duration_s = 0.2

    ref_sol = solve_ivp(
        fun=lambda _t, y: compute_state_derivative(
            y,
            props=champion_props,
            force_b_n=wrench.force_b_n,
            torque_b_n_m=wrench.torque_b_n_m,
        ),
        t_span=(0.0, duration_s),
        y0=init.to_ode_vector(),
        method="DOP853",
        rtol=1e-13,
        atol=1e-15,
    )
    ref_state = RigidBodyState.from_ode_vector(ref_sol.y[:, -1], time_s=duration_s)

    engine = PhysicsEngine(champion_props)
    freqs = (2_000.0, 5_000.0, 10_000.0, 20_000.0)
    pos_errs: dict[float, float] = {}
    att_errs: dict[float, float] = {}
    omega_errs: dict[float, float] = {}

    for hz in freqs:
        dt = 1.0 / hz
        steps = int(round(duration_s * hz))
        cur = init
        for _ in range(steps):
            cur = engine.step_with_wrench(
                cur,
                force_b_n=wrench.force_b_n,
                torque_b_n_m=wrench.torque_b_n_m,
                dt_s=dt,
            )
        pos_errs[hz] = float(np.linalg.norm(cur.position_w - ref_state.position_w))
        att_errs[hz] = quat_angular_error_rad(cur.quaternion_wb, ref_state.quaternion_wb)
        omega_errs[hz] = float(np.linalg.norm(cur.omega_b - ref_state.omega_b))

    # Strictly decreasing errors from 2 kHz -> 5 kHz -> 10 kHz -> 20 kHz
    assert omega_errs[20_000.0] < omega_errs[10_000.0] < omega_errs[5_000.0] < omega_errs[2_000.0]
    assert att_errs[10_000.0] < att_errs[5_000.0] < att_errs[2_000.0]

    # Empirical RK4 order between 2 kHz and 5 kHz should be close to 4.0
    order_2k_5k = math.log(omega_errs[2_000.0] / omega_errs[5_000.0]) / math.log(5_000.0 / 2_000.0)
    assert 3.7 <= order_2k_5k <= 4.3

    # Target 10,000 Hz accuracy check
    assert pos_errs[10_000.0] < 1e-9
    assert att_errs[10_000.0] < 1e-9
    assert omega_errs[10_000.0] < 1e-7


def test_run_physics_checks_script_smoke() -> None:
    script_path = PROJECT_ROOT / "scripts" / "run_physics_checks.py"
    spec = importlib.util.spec_from_file_location("run_physics_checks", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--project-root", str(PROJECT_ROOT)]) == 0
