"""Fixed-step numerical integrators and PhysicsEngine facade (Phase 2, optimized hot path).

Implements fixed-step 4th-order Runge-Kutta (RK4) and explicit Euler integration
for the 6-DOF rigid-body equations, with unit-quaternion renormalization after
every step. Targets 10,000 Hz (dt = 0.1 ms) per PRD Section 22, verified by
timestep convergence checks at 2,000 / 5,000 / 10,000 / 20,000 Hz (Section 27).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.core.state import BatteryState, RigidBodyState
from air65sim.data.provenance import TrackedParameter
from air65sim.data.units import STANDARD_GRAVITY_M_S2
from air65sim.physics.aerodynamics import WhoopAerodynamicsModel
from air65sim.physics.dynamics_6dof import compute_state_derivative
from air65sim.physics.environment_forces import EnvironmentForceModel, ZeroEnvironmentForces
from air65sim.physics.fast_rk4 import RK4Stepper, build_rk4_stepper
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
    immutable `RigidBodyState` snapshot. Uses the scalar RK4 stepper from `fast_rk4`
    when `env_forces` is `ZeroEnvironmentForces` or `WhoopAerodynamicsModel`; it solves
    the same equations as the generic NumPy RK4 path (parity-tested to 1e-14).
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

        # Flat scalar inertia constants for the RK4 fast path
        self._inv_mass = 1.0 / props.mass_kg
        self._j_flat: tuple[float, ...] = tuple(props.inertia_kg_m2.ravel().tolist())
        self._ji_flat: tuple[float, ...] = tuple(props.inertia_inv_kg_m2.ravel().tolist())

        #: Scalar RK4 stepper, or None when the configuration needs the generic NumPy path.
        self.fast_step: RK4Stepper | None = None
        is_whoop_aero = isinstance(self.env_forces, WhoopAerodynamicsModel)
        if method == "rk4" and (is_whoop_aero or isinstance(self.env_forces, ZeroEnvironmentForces)):
            self.fast_step = build_rk4_stepper(
                inv_mass=self._inv_mass,
                inertia_flat=self._j_flat,
                inertia_inv_flat=self._ji_flat,
                gravity_m_s2=self.gravity_m_s2,
                aero=self.env_forces if is_whoop_aero else None,
            )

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

        if self.fast_step is not None:
            y_next = self.fast_step(
                tuple(state.to_ode_vector().tolist()),
                (
                    float(force_b_n[0]),
                    float(force_b_n[1]),
                    float(force_b_n[2]),
                    float(torque_b_n_m[0]),
                    float(torque_b_n_m[1]),
                    float(torque_b_n_m[2]),
                ),
                dt_s,
                float(np.sum(state.motor_thrust_n)),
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
