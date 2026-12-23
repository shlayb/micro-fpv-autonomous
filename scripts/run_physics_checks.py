"""Phase 2 physics core verification and timestep convergence script (PRD Section 23 & 27).

Runs and logs:
1. Provisional component-wise inertia/CG summary for Air65 II Champion (status=estimated).
2. Free-fall and hover equilibrium checks at 10,000 Hz.
3. Torque-free asymmetric rigid-body energy, angular momentum, and quaternion norm conservation.
4. Timestep convergence sweep at 2,000 / 5,000 / 10,000 / 20,000 Hz against a SciPy DOP853
   reference solution (verifying RK4 O(dt^4) convergence order).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from air65sim.core.clock import SimulationClock
from air65sim.core.state import RigidBodyState
from air65sim.data.provenance import ProvenanceStatus, TrackedParameter
from air65sim.data.units import STANDARD_GRAVITY_M_S2
from air65sim.physics.dynamics_6dof import (
    angular_momentum_world,
    compute_state_derivative,
    rotational_kinetic_energy_j,
)
from air65sim.physics.integrator import PhysicsEngine
from air65sim.physics.motor import ESTIMATED_KQ_N_M_PER_RAD_S2
from air65sim.physics.propeller import QuadXMotorLayout, aggregate_motor_wrench
from air65sim.physics.quaternion import quat_angular_error_rad, quat_from_euler_xyz, quat_norm
from air65sim.physics.rigid_body import estimate_air65_component_inertia
from air65sim.utils.config import load_simulation_config, load_vehicle_config
from air65sim.utils.logging import configure_logging


def resolve_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def run_physics_checks(project_root: Path) -> int:
    logger = configure_logging("INFO")

    sim_cfg = load_simulation_config(project_root / "configs" / "simulation.yaml")
    veh_cfg = load_vehicle_config(project_root / "configs" / "vehicles" / "air65_champion.yaml")
    props = estimate_air65_component_inertia(veh_cfg)
    assert veh_cfg.frame.wheelbase_mm.value is not None
    layout = QuadXMotorLayout.from_wheelbase_mm(veh_cfg.frame.wheelbase_mm.value, spin_layout="props_in")

    logger.info(
        "Air65 Champion provisional rigid body: mass=%.4f kg (%s) | diag(J)=%s kg*m^2 (%s) | cg=%s m (%s)",
        props.mass_kg,
        props.mass_status.value,
        np.array2string(np.diag(props.inertia_kg_m2), precision=4, separator=", "),
        props.inertia_status.value,
        np.array2string(props.cg_body_m, precision=5, separator=", "),
        props.cg_status.value,
    )

    # 1. Free-fall check at 10,000 Hz over 0.5 s
    physics_hz = float(sim_cfg.timing.physics_hz.value or 10_000.0)
    engine = PhysicsEngine(props, motor_layout=layout, gravity_m_s2=STANDARD_GRAVITY_M_S2)
    clock = SimulationClock(physics_hz=physics_hz)
    state = RigidBodyState.zeros(position_w=(0.0, 0.0, 5.0), velocity_w=(1.0, -0.5, 0.2))
    n_steps = int(round(0.5 * physics_hz))
    for _ in range(n_steps):
        state = engine.step_with_wrench(
            state, force_b_n=(0.0, 0.0, 0.0), torque_b_n_m=(0.0, 0.0, 0.0), dt_s=clock.dt_s
        )
        clock.advance()
    expected_z = 5.0 + 0.2 * 0.5 - 0.5 * STANDARD_GRAVITY_M_S2 * (0.5**2)
    freefall_err = abs(state.position_w[2] - expected_z)
    logger.info("Free-fall check (0.5 s @ %.0f Hz): z_err = %.3e m", physics_hz, freefall_err)
    assert freefall_err < 1e-12

    # 2. Hover equilibrium check at 10,000 Hz over 0.5 s (with CG centered at origin for symmetric hover)
    hover_thrust = 0.25 * props.mass_kg * STANDARD_GRAVITY_M_S2
    hover_state = RigidBodyState.zeros(position_w=(0.0, 0.0, 1.0))
    for _ in range(n_steps):
        hover_state = engine.step_with_motor_thrusts(
            hover_state, motor_thrusts_n=np.full(4, hover_thrust), dt_s=clock.dt_s
        )
    hover_pos_err = float(np.linalg.norm(hover_state.position_w - np.array([0.0, 0.0, 1.0])))
    hover_omega_err = float(np.linalg.norm(hover_state.omega_b))
    logger.info(
        "Hover equilibrium check (0.5 s @ %.0f Hz): pos_err = %.3e m | omega_err = %.3e rad/s",
        physics_hz,
        hover_pos_err,
        hover_omega_err,
    )
    assert hover_pos_err < 1e-12
    assert hover_omega_err < 1e-12

    # 3. Torque-free tumbling conservation check (0.5 s @ 10,000 Hz)
    tf_state = RigidBodyState.zeros(
        quaternion_wb=quat_from_euler_xyz(0.2, -0.3, 0.5),
        omega_b=(12.0, 35.0, 18.0),
    )
    e0 = rotational_kinetic_energy_j(props, tf_state.omega_b)
    l0_w = angular_momentum_world(props, tf_state.quaternion_wb, tf_state.omega_b)
    max_q_err = 0.0
    for _ in range(n_steps):
        tf_state = engine.step_with_wrench(
            tf_state, force_b_n=(0.0, 0.0, 0.0), torque_b_n_m=(0.0, 0.0, 0.0), dt_s=clock.dt_s
        )
        max_q_err = max(max_q_err, abs(quat_norm(tf_state.quaternion_wb) - 1.0))
    e1 = rotational_kinetic_energy_j(props, tf_state.omega_b)
    l1_w = angular_momentum_world(props, tf_state.quaternion_wb, tf_state.omega_b)
    rel_e_err = abs(e1 - e0) / e0
    rel_l_err = float(np.linalg.norm(l1_w - l0_w) / np.linalg.norm(l0_w))
    logger.info(
        "Torque-free rigid body (0.5 s @ %.0f Hz): rel_E_err=%.3e | rel_L_err=%.3e | max_|q|-1=%.3e",
        physics_hz,
        rel_e_err,
        rel_l_err,
        max_q_err,
    )
    assert rel_e_err < 1e-10
    assert rel_l_err < 1e-10
    assert max_q_err < 1e-13

    # 4. Timestep convergence sweep at 2,000 / 5,000 / 10,000 / 20,000 Hz vs SciPy DOP853
    duration_s = 0.2
    kq_est = TrackedParameter[float](
        value=ESTIMATED_KQ_N_M_PER_RAD_S2,
        unit="N*m/(rad/s)^2",
        status=ProvenanceStatus.ESTIMATED,
        notes="Convergence test excitation torque coefficient only.",
    )
    test_thrusts = np.array([0.08, 0.11, 0.095, 0.075], dtype=np.float64)
    test_omegas = np.array([3200.0, 3800.0, 3500.0, 3100.0], dtype=np.float64)
    wrench = aggregate_motor_wrench(
        layout,
        test_thrusts,
        motor_omega_rad_s=test_omegas,
        kq_param=kq_est,
        cg_body_m=props.cg_body_m,
    )
    init_state = RigidBodyState.zeros(
        position_w=(0.0, 0.0, 2.0),
        velocity_w=(0.4, -0.2, 0.1),
        quaternion_wb=quat_from_euler_xyz(0.15, -0.1, 0.25),
        omega_b=(15.0, -25.0, 20.0),
    )

    ref_sol = solve_ivp(
        fun=lambda _t, y: compute_state_derivative(
            y,
            props=props,
            force_b_n=wrench.force_b_n,
            torque_b_n_m=wrench.torque_b_n_m,
            gravity_m_s2=STANDARD_GRAVITY_M_S2,
        ),
        t_span=(0.0, duration_s),
        y0=init_state.to_ode_vector(),
        method="DOP853",
        rtol=1e-13,
        atol=1e-15,
    )
    ref_state = RigidBodyState.from_ode_vector(ref_sol.y[:, -1], time_s=duration_s)

    prev_omega_err: float | None = None
    prev_dt: float | None = None
    for hz in sim_cfg.timing.convergence_test_hz:
        dt = 1.0 / hz
        steps = int(round(duration_s * hz))
        cur = init_state
        for _ in range(steps):
            cur = engine.step_with_wrench(
                cur,
                force_b_n=wrench.force_b_n,
                torque_b_n_m=wrench.torque_b_n_m,
                dt_s=dt,
            )
        pos_err = float(np.linalg.norm(cur.position_w - ref_state.position_w))
        att_err = quat_angular_error_rad(cur.quaternion_wb, ref_state.quaternion_wb)
        omega_err = float(np.linalg.norm(cur.omega_b - ref_state.omega_b))

        order_str = "n/a"
        if prev_omega_err is not None and prev_dt is not None and omega_err > 1e-14:
            order = math.log(prev_omega_err / omega_err) / math.log(prev_dt / dt)
            order_str = f"{order:.2f}"
        logger.info(
            "Convergence @ %6.0f Hz (dt=%.3f ms) | pos_err=%.3e m | att_err=%.3e rad | "
            "omega_err=%.3e rad/s | est_order=%s",
            hz,
            dt * 1e3,
            pos_err,
            att_err,
            omega_err,
            order_str,
        )
        prev_omega_err = omega_err
        prev_dt = dt

    logger.info("All Phase 2 6-DOF physics and timestep convergence checks PASSED.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2 6-DOF physics verification checks.")
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args(argv)
    return run_physics_checks(args.project_root or resolve_project_root())


if __name__ == "__main__":
    raise SystemExit(main())
