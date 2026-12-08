"""6-DOF rigid-body equations of motion in SI units (Phase 2, optimized scalar hot path).

Implements PROMPT_AND_PRD.md (v0.2-draft), Section 17.2:
    dp_W / dt      = v_W
    dv_W / dt      = (R_WB @ F_B) / m + g_W + F_env_W / m
    dq_WB / dt     = 0.5 * q_WB (x) [0, omega_B]
    domega_B / dt  = J^{-1} @ (tau_B + tau_env_B - omega_B x (J @ omega_B))

Conventions:
- World frame: right-handed ENU (`g_W = [0, 0, -g]`).
- Body frame: right-handed FLU.
- Quaternion: `[w, x, y, z]`, Body (FLU) -> World (ENU).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.core.state import RigidBodyState
from air65sim.data.units import STANDARD_GRAVITY_M_S2
from air65sim.physics.environment_forces import EnvironmentForceModel, ZeroEnvironmentForces
from air65sim.physics.quaternion import quat_to_rotation_matrix
from air65sim.physics.rigid_body import RigidBodyProperties


def compute_state_derivative_tuple(
    y: tuple[float, ...],
    *,
    inv_mass: float,
    j00: float,
    j01: float,
    j02: float,
    j10: float,
    j11: float,
    j12: float,
    j20: float,
    j21: float,
    j22: float,
    ji00: float,
    ji01: float,
    ji02: float,
    ji10: float,
    ji11: float,
    ji12: float,
    ji20: float,
    ji21: float,
    ji22: float,
    fbx: float,
    fby: float,
    fbz: float,
    tbx: float,
    tby: float,
    tbz: float,
    gravity_m_s2: float,
    fex: float = 0.0,
    fey: float = 0.0,
    fez: float = 0.0,
    tex: float = 0.0,
    tey: float = 0.0,
    tez: float = 0.0,
) -> tuple[float, ...]:
    """Allocation-free scalar float64 6-DOF state derivative (exact same equations)."""
    vx, vy, vz = y[3], y[4], y[5]
    qw, qx, qy, qz = y[6], y[7], y[8], y[9]
    p, q, r = y[10], y[11], y[12]

    # Normalize quaternion for exact SO(3) rotation matrix on intermediate RK4 stages
    q_inv_norm = 1.0 / math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    w = qw * q_inv_norm
    x = qx * q_inv_norm
    yy = qy * q_inv_norm
    z = qz * q_inv_norm

    xx, y2, zz = x * x, yy * yy, z * z
    xy, xz, yz = x * yy, x * z, yy * z
    wx, wy, wz = w * x, w * yy, w * z

    r00 = 1.0 - 2.0 * (y2 + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + y2)

    dvx = (r00 * fbx + r01 * fby + r02 * fbz + fex) * inv_mass
    dvy = (r10 * fbx + r11 * fby + r12 * fbz + fey) * inv_mass
    dvz = (r20 * fbx + r21 * fby + r22 * fbz + fez) * inv_mass - gravity_m_s2

    # dq/dt = 0.5 * q_unit (x) [0, p, q, r]
    dqw = 0.5 * (-x * p - yy * q - z * r)
    dqx = 0.5 * (w * p + yy * r - z * q)
    dqy = 0.5 * (w * q - x * r + z * p)
    dqz = 0.5 * (w * r + x * q - yy * p)

    # J @ omega_B
    jw0 = j00 * p + j01 * q + j02 * r
    jw1 = j10 * p + j11 * q + j12 * r
    jw2 = j20 * p + j21 * q + j22 * r

    # net_tau = tau_B + tau_env_B - omega_B x (J @ omega_B)
    nt0 = tbx + tex - (q * jw2 - r * jw1)
    nt1 = tby + tey - (r * jw0 - p * jw2)
    nt2 = tbz + tez - (p * jw1 - q * jw0)

    dp = ji00 * nt0 + ji01 * nt1 + ji02 * nt2
    dq = ji10 * nt0 + ji11 * nt1 + ji12 * nt2
    dr = ji20 * nt0 + ji21 * nt1 + ji22 * nt2

    return (vx, vy, vz, dvx, dvy, dvz, dqw, dqx, dqy, dqz, dp, dq, dr)


def compute_state_derivative(
    y: ArrayLike,
    *,
    props: RigidBodyProperties,
    force_b_n: ArrayLike,
    torque_b_n_m: ArrayLike,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
    env_force_w_n: ArrayLike | None = None,
    env_torque_b_n_m: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Compute time derivative `dy/dt` of the 13-element 6-DOF rigid-body state vector."""
    state_vec = np.asarray(y, dtype=np.float64)
    if state_vec.shape != (13,):
        raise ValueError(f"State vector y must have shape (13,), got {state_vec.shape}.")

    f_b = np.asarray(force_b_n, dtype=np.float64)
    tau_b = np.asarray(torque_b_n_m, dtype=np.float64)
    if env_force_w_n is None:
        fex = fey = fez = 0.0
    else:
        fe = np.asarray(env_force_w_n, dtype=np.float64)
        fex, fey, fez = float(fe[0]), float(fe[1]), float(fe[2])
    if env_torque_b_n_m is None:
        tex = tey = tez = 0.0
    else:
        te = np.asarray(env_torque_b_n_m, dtype=np.float64)
        tex, tey, tez = float(te[0]), float(te[1]), float(te[2])

    j = props.inertia_kg_m2
    ji = props.inertia_inv_kg_m2
    dy = compute_state_derivative_tuple(
        tuple(float(v) for v in state_vec),
        inv_mass=1.0 / props.mass_kg,
        j00=float(j[0, 0]),
        j01=float(j[0, 1]),
        j02=float(j[0, 2]),
        j10=float(j[1, 0]),
        j11=float(j[1, 1]),
        j12=float(j[1, 2]),
        j20=float(j[2, 0]),
        j21=float(j[2, 1]),
        j22=float(j[2, 2]),
        ji00=float(ji[0, 0]),
        ji01=float(ji[0, 1]),
        ji02=float(ji[0, 2]),
        ji10=float(ji[1, 0]),
        ji11=float(ji[1, 1]),
        ji12=float(ji[1, 2]),
        ji20=float(ji[2, 0]),
        ji21=float(ji[2, 1]),
        ji22=float(ji[2, 2]),
        fbx=float(f_b[0]),
        fby=float(f_b[1]),
        fbz=float(f_b[2]),
        tbx=float(tau_b[0]),
        tby=float(tau_b[1]),
        tbz=float(tau_b[2]),
        gravity_m_s2=float(gravity_m_s2),
        fex=fex,
        fey=fey,
        fez=fez,
        tex=tex,
        tey=tey,
        tez=tez,
    )
    return np.array(dy, dtype=np.float64)


def evaluate_state_derivative(
    state: RigidBodyState,
    *,
    props: RigidBodyProperties,
    force_b_n: ArrayLike,
    torque_b_n_m: ArrayLike,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
    env_forces: EnvironmentForceModel | None = None,
) -> NDArray[np.float64]:
    """Convenience wrapper evaluating `dy/dt` from a `RigidBodyState` snapshot."""
    env_model = env_forces if env_forces is not None else ZeroEnvironmentForces()
    env_w = env_model.compute_wrench(state)
    return compute_state_derivative(
        state.to_ode_vector(),
        props=props,
        force_b_n=force_b_n,
        torque_b_n_m=torque_b_n_m,
        gravity_m_s2=gravity_m_s2,
        env_force_w_n=env_w.force_w_n,
        env_torque_b_n_m=env_w.torque_b_n_m,
    )


def rotational_kinetic_energy_j(
    props: RigidBodyProperties,
    omega_b: ArrayLike,
) -> float:
    """Compute rotational kinetic energy `T_rot = 0.5 * omega_B^T J omega_B` [J]."""
    w = np.asarray(omega_b, dtype=np.float64)
    return 0.5 * float(w @ (props.inertia_kg_m2 @ w))


def translational_kinetic_energy_j(
    props: RigidBodyProperties,
    velocity_w: ArrayLike,
) -> float:
    """Compute translational kinetic energy `T_trans = 0.5 * m * ||v_W||^2` [J]."""
    v = np.asarray(velocity_w, dtype=np.float64)
    return 0.5 * props.mass_kg * float(np.dot(v, v))


def angular_momentum_body(
    props: RigidBodyProperties,
    omega_b: ArrayLike,
) -> NDArray[np.float64]:
    """Compute angular momentum in Body FLU frame `L_B = J @ omega_B` [N*m*s]."""
    w = np.asarray(omega_b, dtype=np.float64)
    return props.inertia_kg_m2 @ w


def angular_momentum_world(
    props: RigidBodyProperties,
    quaternion_wb: ArrayLike,
    omega_b: ArrayLike,
) -> NDArray[np.float64]:
    """Compute angular momentum in World ENU frame `L_W = R_WB @ (J @ omega_B)` [N*m*s]."""
    return quat_to_rotation_matrix(quaternion_wb) @ angular_momentum_body(props, omega_b)
