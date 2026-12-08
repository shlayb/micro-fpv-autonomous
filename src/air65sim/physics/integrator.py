"""Fixed-step numerical integrators and PhysicsEngine facade (Phase 2, optimized hot path).

Implements fixed-step 4th-order Runge-Kutta (RK4) and explicit Euler integration
for the 6-DOF rigid-body equations, with unit-quaternion renormalization after
every step. Targets 10,000 Hz (dt = 0.1 ms) per PRD Section 22, verified by
timestep convergence checks at 2,000 / 5,000 / 10,000 / 20,000 Hz (Section 27).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.core.state import BatteryState, RigidBodyState
from air65sim.data.provenance import TrackedParameter
from air65sim.data.units import STANDARD_GRAVITY_M_S2
from air65sim.physics.dynamics_6dof import (
    compute_state_derivative,
    compute_state_derivative_tuple,
)
from air65sim.physics.environment_forces import EnvironmentForceModel, ZeroEnvironmentForces
from air65sim.physics.propeller import QuadXMotorLayout, aggregate_motor_wrench
from air65sim.physics.quaternion import quat_normalize
from air65sim.physics.rigid_body import RigidBodyProperties

IntegratorMethod = Literal["rk4", "euler"]
RHSFunction = Callable[[float, NDArray[np.float64]], NDArray[np.float64]]


def _enforce_quaternion_continuity(
    q_prev: NDArray[np.float64],
    q_next: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Normalize `q_next` and keep it in the same hemisphere as `q_prev`."""
    q_unit = quat_normalize(q_next)
    if float(np.dot(q_prev, q_unit)) < 0.0:
        q_unit = -q_unit
    return q_unit


def rk4_step(
    state: RigidBodyState,
    rhs: RHSFunction,
    dt_s: float,
    *,
    motor_omega_rad_s: ArrayLike | None = None,
    motor_thrust_n: ArrayLike | None = None,
    battery: BatteryState | None = None,
    next_time_s: float | None = None,
) -> RigidBodyState:
    """Advance `RigidBodyState` by one fixed step `dt_s` using classical 4th-order RK4."""
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s!r}.")

    t0 = state.time_s
    y0 = state.to_ode_vector()

    k1 = rhs(t0, y0)
    k2 = rhs(t0 + 0.5 * dt_s, y0 + 0.5 * dt_s * k1)
    k3 = rhs(t0 + 0.5 * dt_s, y0 + 0.5 * dt_s * k2)
    k4 = rhs(t0 + dt_s, y0 + dt_s * k3)

    y_next = y0 + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    y_next[6:10] = _enforce_quaternion_continuity(y0[6:10], y_next[6:10])

    return RigidBodyState.from_ode_vector(
        y_next,
        time_s=(t0 + dt_s) if next_time_s is None else float(next_time_s),
        motor_omega_rad_s=(
            state.motor_omega_rad_s if motor_omega_rad_s is None else motor_omega_rad_s
        ),
        motor_thrust_n=(state.motor_thrust_n if motor_thrust_n is None else motor_thrust_n),
        battery=state.battery if battery is None else battery,
    )


def euler_step(
    state: RigidBodyState,
    rhs: RHSFunction,
    dt_s: float,
    *,
    motor_omega_rad_s: ArrayLike | None = None,
    motor_thrust_n: ArrayLike | None = None,
    battery: BatteryState | None = None,
    next_time_s: float | None = None,
) -> RigidBodyState:
    """Advance `RigidBodyState` by one fixed step `dt_s` using 1st-order explicit Euler."""
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s!r}.")

    t0 = state.time_s
    y0 = state.to_ode_vector()
    y_next = y0 + dt_s * rhs(t0, y0)
    y_next[6:10] = _enforce_quaternion_continuity(y0[6:10], y_next[6:10])

    return RigidBodyState.from_ode_vector(
        y_next,
        time_s=(t0 + dt_s) if next_time_s is None else float(next_time_s),
        motor_omega_rad_s=(
            state.motor_omega_rad_s if motor_omega_rad_s is None else motor_omega_rad_s
        ),
        motor_thrust_n=(state.motor_thrust_n if motor_thrust_n is None else motor_thrust_n),
        battery=state.battery if battery is None else battery,
    )


class PhysicsEngine:
    """Pure 6-DOF rigid-body physics stepper (strictly separated from controller & RL).

    Consumes body-frame wrenches or 4-motor thrust/RPM vectors and returns a new
    immutable `RigidBodyState` snapshot. Uses an allocation-free scalar RK4 fast
    path when `env_forces` is `ZeroEnvironmentForces` or exposes
    `compute_body_wrench_tuple` (e.g. `WhoopAerodynamicsModel`), mathematically
    identical in float64 to the generic NumPy RK4 path.
    """

    def __init__(
        self,
        props: RigidBodyProperties,
        *,
        motor_layout: QuadXMotorLayout | None = None,
        kq_param: TrackedParameter[float] | None = None,
        gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
        env_forces: EnvironmentForceModel | None = None,
        method: IntegratorMethod = "rk4",
    ) -> None:
        self.props = props
        self.motor_layout = motor_layout
        self.kq_param = kq_param
        self.gravity_m_s2 = float(gravity_m_s2)
        self.env_forces: EnvironmentForceModel = (
            env_forces if env_forces is not None else ZeroEnvironmentForces()
        )
        self.method: IntegratorMethod = method

        # Pre-unpack scalar inertia constants for fast zero-allocation RK4 integration
        self._inv_mass = 1.0 / props.mass_kg
        j = props.inertia_kg_m2
        ji = props.inertia_inv_kg_m2
        self._j_flat: tuple[float, ...] = (
            float(j[0, 0]),
            float(j[0, 1]),
            float(j[0, 2]),
            float(j[1, 0]),
            float(j[1, 1]),
            float(j[1, 2]),
            float(j[2, 0]),
            float(j[2, 1]),
            float(j[2, 2]),
        )
        self._ji_flat: tuple[float, ...] = (
            float(ji[0, 0]),
            float(ji[0, 1]),
            float(ji[0, 2]),
            float(ji[1, 0]),
            float(ji[1, 1]),
            float(ji[1, 2]),
            float(ji[2, 0]),
            float(ji[2, 1]),
            float(ji[2, 2]),
        )

    def rk4_step_tuple(
        self,
        y0: tuple[float, ...],
        *,
        fbx: float,
        fby: float,
        fbz: float,
        tbx: float,
        tby: float,
        tbz: float,
        dt_s: float,
        aero_fn: Callable[[tuple[float, ...], float], tuple[float, float, float, float, float, float]] | None = None,
        total_thrust_n: float = 0.0,
    ) -> tuple[float, ...]:
        """Allocation-free float64 RK4 step on a 13-float tuple (zero or fast body-frame aero)."""
        inv_m = self._inv_mass
        j00, j01, j02, j10, j11, j12, j20, j21, j22 = self._j_flat
        ji00, ji01, ji02, ji10, ji11, ji12, ji20, ji21, ji22 = self._ji_flat
        g = self.gravity_m_s2

        if aero_fn is None:
            k1 = compute_state_derivative_tuple(
                y0,
                inv_mass=inv_m,
                j00=j00, j01=j01, j02=j02, j10=j10, j11=j11, j12=j12, j20=j20, j21=j21, j22=j22,
                ji00=ji00, ji01=ji01, ji02=ji02, ji10=ji10, ji11=ji11, ji12=ji12, ji20=ji20, ji21=ji21, ji22=ji22,
                fbx=fbx, fby=fby, fbz=fbz, tbx=tbx, tby=tby, tbz=tbz, gravity_m_s2=g,
            )
            half_dt = 0.5 * dt_s
            y2 = tuple(y0[i] + half_dt * k1[i] for i in range(13))
            k2 = compute_state_derivative_tuple(
                y2,
                inv_mass=inv_m,
                j00=j00, j01=j01, j02=j02, j10=j10, j11=j11, j12=j12, j20=j20, j21=j21, j22=j22,
                ji00=ji00, ji01=ji01, ji02=ji02, ji10=ji10, ji11=ji11, ji12=ji12, ji20=ji20, ji21=ji21, ji22=ji22,
                fbx=fbx, fby=fby, fbz=fbz, tbx=tbx, tby=tby, tbz=tbz, gravity_m_s2=g,
            )
            y3 = tuple(y0[i] + half_dt * k2[i] for i in range(13))
            k3 = compute_state_derivative_tuple(
                y3,
                inv_mass=inv_m,
                j00=j00, j01=j01, j02=j02, j10=j10, j11=j11, j12=j12, j20=j20, j21=j21, j22=j22,
                ji00=ji00, ji01=ji01, ji02=ji02, ji10=ji10, ji11=ji11, ji12=ji12, ji20=ji20, ji21=ji21, ji22=ji22,
                fbx=fbx, fby=fby, fbz=fbz, tbx=tbx, tby=tby, tbz=tbz, gravity_m_s2=g,
            )
            y4 = tuple(y0[i] + dt_s * k3[i] for i in range(13))
            k4 = compute_state_derivative_tuple(
                y4,
                inv_mass=inv_m,
                j00=j00, j01=j01, j02=j02, j10=j10, j11=j11, j12=j12, j20=j20, j21=j21, j22=j22,
                ji00=ji00, ji01=ji01, ji02=ji02, ji10=ji10, ji11=ji11, ji12=ji12, ji20=ji20, ji21=ji21, ji22=ji22,
                fbx=fbx, fby=fby, fbz=fbz, tbx=tbx, tby=tby, tbz=tbz, gravity_m_s2=g,
            )
        else:
            ax1, ay1, az1, tax1, tay1, taz1 = aero_fn(y0, total_thrust_n)
            k1 = compute_state_derivative_tuple(
                y0,
                inv_mass=inv_m,
                j00=j00, j01=j01, j02=j02, j10=j10, j11=j11, j12=j12, j20=j20, j21=j21, j22=j22,
                ji00=ji00, ji01=ji01, ji02=ji02, ji10=ji10, ji11=ji11, ji12=ji12, ji20=ji20, ji21=ji21, ji22=ji22,
                fbx=fbx + ax1, fby=fby + ay1, fbz=fbz + az1,
                tbx=tbx + tax1, tby=tby + tay1, tbz=tbz + taz1,
                gravity_m_s2=g,
            )
            half_dt = 0.5 * dt_s
            y2 = tuple(y0[i] + half_dt * k1[i] for i in range(13))
            ax2, ay2, az2, tax2, tay2, taz2 = aero_fn(y2, total_thrust_n)
            k2 = compute_state_derivative_tuple(
                y2,
                inv_mass=inv_m,
                j00=j00, j01=j01, j02=j02, j10=j10, j11=j11, j12=j12, j20=j20, j21=j21, j22=j22,
                ji00=ji00, ji01=ji01, ji02=ji02, ji10=ji10, ji11=ji11, ji12=ji12, ji20=ji20, ji21=ji21, ji22=ji22,
                fbx=fbx + ax2, fby=fby + ay2, fbz=fbz + az2,
                tbx=tbx + tax2, tby=tby + tay2, tbz=tbz + taz2,
                gravity_m_s2=g,
            )
            y3 = tuple(y0[i] + half_dt * k2[i] for i in range(13))
            ax3, ay3, az3, tax3, tay3, taz3 = aero_fn(y3, total_thrust_n)
            k3 = compute_state_derivative_tuple(
                y3,
                inv_mass=inv_m,
                j00=j00, j01=j01, j02=j02, j10=j10, j11=j11, j12=j12, j20=j20, j21=j21, j22=j22,
                ji00=ji00, ji01=ji01, ji02=ji02, ji10=ji10, ji11=ji11, ji12=ji12, ji20=ji20, ji21=ji21, ji22=ji22,
                fbx=fbx + ax3, fby=fby + ay3, fbz=fbz + az3,
                tbx=tbx + tax3, tby=tby + tay3, tbz=tbz + taz3,
                gravity_m_s2=g,
            )
            y4 = tuple(y0[i] + dt_s * k3[i] for i in range(13))
            ax4, ay4, az4, tax4, tay4, taz4 = aero_fn(y4, total_thrust_n)
            k4 = compute_state_derivative_tuple(
                y4,
                inv_mass=inv_m,
                j00=j00, j01=j01, j02=j02, j10=j10, j11=j11, j12=j12, j20=j20, j21=j21, j22=j22,
                ji00=ji00, ji01=ji01, ji02=ji02, ji10=ji10, ji11=ji11, ji12=ji12, ji20=ji20, ji21=ji21, ji22=ji22,
                fbx=fbx + ax4, fby=fby + ay4, fbz=fbz + az4,
                tbx=tbx + tax4, tby=tby + tay4, tbz=tbz + taz4,
                gravity_m_s2=g,
            )

        c = dt_s / 6.0
        px = y0[0] + c * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        py = y0[1] + c * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        pz = y0[2] + c * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        vx = y0[3] + c * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        vy = y0[4] + c * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
        vz = y0[5] + c * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])
        qw = y0[6] + c * (k1[6] + 2.0 * k2[6] + 2.0 * k3[6] + k4[6])
        qx = y0[7] + c * (k1[7] + 2.0 * k2[7] + 2.0 * k3[7] + k4[7])
        qy = y0[8] + c * (k1[8] + 2.0 * k2[8] + 2.0 * k3[8] + k4[8])
        qz = y0[9] + c * (k1[9] + 2.0 * k2[9] + 2.0 * k3[9] + k4[9])
        p = y0[10] + c * (k1[10] + 2.0 * k2[10] + 2.0 * k3[10] + k4[10])
        q = y0[11] + c * (k1[11] + 2.0 * k2[11] + 2.0 * k3[11] + k4[11])
        r = y0[12] + c * (k1[12] + 2.0 * k2[12] + 2.0 * k3[12] + k4[12])

        inv_qn = 1.0 / math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        qw *= inv_qn
        qx *= inv_qn
        qy *= inv_qn
        qz *= inv_qn
        if (y0[6] * qw + y0[7] * qx + y0[8] * qy + y0[9] * qz) < 0.0:
            qw, qx, qy, qz = -qw, -qx, -qy, -qz

        return (px, py, pz, vx, vy, vz, qw, qx, qy, qz, p, q, r)

    def step_with_wrench(
        self,
        state: RigidBodyState,
        *,
        force_b_n: ArrayLike,
        torque_b_n_m: ArrayLike,
        dt_s: float,
        motor_omega_rad_s: ArrayLike | None = None,
        motor_thrust_n: ArrayLike | None = None,
        battery: BatteryState | None = None,
        next_time_s: float | None = None,
    ) -> RigidBodyState:
        """Integrate 6-DOF dynamics over `dt_s` under held body wrench `(force_b_n, torque_b_n_m)`."""
        if dt_s <= 0.0:
            raise ValueError(f"dt_s must be positive, got {dt_s!r}.")

        fast_aero_fn = getattr(self.env_forces, "compute_body_wrench_tuple", None)
        if self.method == "rk4" and (
            isinstance(self.env_forces, ZeroEnvironmentForces) or callable(fast_aero_fn)
        ):
            p_w = state.position_w
            v_w = state.velocity_w
            q_wb = state.quaternion_wb
            o_b = state.omega_b
            y0 = (
                float(p_w[0]), float(p_w[1]), float(p_w[2]),
                float(v_w[0]), float(v_w[1]), float(v_w[2]),
                float(q_wb[0]), float(q_wb[1]), float(q_wb[2]), float(q_wb[3]),
                float(o_b[0]), float(o_b[1]), float(o_b[2]),
            )
            use_aero = None if isinstance(self.env_forces, ZeroEnvironmentForces) else fast_aero_fn
            total_t = float(np.sum(state.motor_thrust_n)) if use_aero is not None else 0.0
            y_next = self.rk4_step_tuple(
                y0,
                fbx=float(force_b_n[0]),
                fby=float(force_b_n[1]),
                fbz=float(force_b_n[2]),
                tbx=float(torque_b_n_m[0]),
                tby=float(torque_b_n_m[1]),
                tbz=float(torque_b_n_m[2]),
                dt_s=dt_s,
                aero_fn=use_aero,
                total_thrust_n=total_t,
            )
            return RigidBodyState.from_ode_vector(
                y_next,
                time_s=(state.time_s + dt_s) if next_time_s is None else float(next_time_s),
                motor_omega_rad_s=(
                    state.motor_omega_rad_s if motor_omega_rad_s is None else motor_omega_rad_s
                ),
                motor_thrust_n=(state.motor_thrust_n if motor_thrust_n is None else motor_thrust_n),
                battery=state.battery if battery is None else battery,
            )

        f_b = np.asarray(force_b_n, dtype=np.float64)
        tau_b = np.asarray(torque_b_n_m, dtype=np.float64)

        def rhs(t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
            stage_state = RigidBodyState.from_ode_vector(
                y,
                time_s=t,
                motor_omega_rad_s=state.motor_omega_rad_s,
                motor_thrust_n=state.motor_thrust_n,
                battery=state.battery,
            )
            env_w = self.env_forces.compute_wrench(stage_state)
            return compute_state_derivative(
                y,
                props=self.props,
                force_b_n=f_b,
                torque_b_n_m=tau_b,
                gravity_m_s2=self.gravity_m_s2,
                env_force_w_n=env_w.force_w_n,
                env_torque_b_n_m=env_w.torque_b_n_m,
            )

        stepper = rk4_step if self.method == "rk4" else euler_step
        return stepper(
            state,
            rhs,
            dt_s,
            motor_omega_rad_s=motor_omega_rad_s,
            motor_thrust_n=motor_thrust_n,
            battery=battery,
            next_time_s=next_time_s,
        )

    def step_with_motor_thrusts(
        self,
        state: RigidBodyState,
        *,
        motor_thrusts_n: ArrayLike,
        dt_s: float,
        motor_omega_rad_s: ArrayLike | None = None,
        battery: BatteryState | None = None,
    ) -> RigidBodyState:
        """Aggregate 4-motor thrusts via `motor_layout` and integrate 6-DOF dynamics over `dt_s`."""
        if self.motor_layout is None:
            raise ValueError("motor_layout must be provided to call step_with_motor_thrusts().")

        wrench = aggregate_motor_wrench(
            self.motor_layout,
            motor_thrusts_n,
            motor_omega_rad_s=motor_omega_rad_s,
            kq_param=self.kq_param,
            cg_body_m=self.props.cg_body_m,
        )
        return self.step_with_wrench(
            state,
            force_b_n=wrench.force_b_n,
            torque_b_n_m=wrench.torque_b_n_m,
            dt_s=dt_s,
            motor_omega_rad_s=motor_omega_rad_s,
            motor_thrust_n=wrench.thrust_per_motor_n,
            battery=battery,
        )
