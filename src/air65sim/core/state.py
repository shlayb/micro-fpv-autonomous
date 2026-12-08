"""Authoritative simulation state dataclasses in SI units (Phase 2).

Conventions (PRD Section 17.1 & 17.3):
- `position_w`: World ENU `[x, y, z]` [m]
- `velocity_w`: World ENU `[vx, vy, vz]` [m/s]
- `quaternion_wb`: Attitude `[w, x, y, z]` rotating Body (FLU) -> World (ENU)
- `omega_b`: Body FLU angular velocity `[p, q, r]` [rad/s]
- `motor_omega_rad_s`: Rotor speeds `[m1, m2, m3, m4]` [rad/s]
- `motor_thrust_n`: Static/instantaneous rotor thrusts `[m1, m2, m3, m4]` [N]
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

_IDENTITY_QUAT: NDArray[np.float64] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _normalize_quat_wxyz(q: ArrayLike) -> NDArray[np.float64]:
    arr = np.array(q, dtype=np.float64, copy=True)
    if arr.shape != (4,):
        raise ValueError(f"quaternion_wb must have shape (4,) in [w, x, y, z] order, got {arr.shape}.")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"Cannot normalize zero or non-finite quaternion: {arr!r}.")
    return arr / norm


@dataclass(frozen=True)
class BatteryState:
    """Placeholder battery telemetry state vector (full model added in Phase 4)."""

    soc: float = 1.0
    terminal_voltage_v: float = 4.2
    current_a: float = 0.0
    temperature_c: float = 25.0


@dataclass(frozen=True)
class RigidBodyState:
    """Immutable snapshot of 6-DOF rigid-body physical state in SI units.

    Read-only snapshots ensure downstream consumers (sensors, loggers, and later
    the Panda3D renderer) cannot mutate simulation physics state.
    """

    position_w: NDArray[np.float64]
    velocity_w: NDArray[np.float64]
    quaternion_wb: NDArray[np.float64]
    omega_b: NDArray[np.float64]
    time_s: float = 0.0
    motor_omega_rad_s: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(4, dtype=np.float64)
    )
    motor_thrust_n: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(4, dtype=np.float64)
    )
    battery: BatteryState = field(default_factory=BatteryState)

    def __post_init__(self) -> None:
        pos = np.array(self.position_w, dtype=np.float64, copy=True)
        vel = np.array(self.velocity_w, dtype=np.float64, copy=True)
        quat = _normalize_quat_wxyz(self.quaternion_wb)
        omega = np.array(self.omega_b, dtype=np.float64, copy=True)
        m_omega = np.array(self.motor_omega_rad_s, dtype=np.float64, copy=True)
        m_thrust = np.array(self.motor_thrust_n, dtype=np.float64, copy=True)

        if pos.shape != (3,):
            raise ValueError(f"position_w must have shape (3,), got {pos.shape}.")
        if vel.shape != (3,):
            raise ValueError(f"velocity_w must have shape (3,), got {vel.shape}.")
        if omega.shape != (3,):
            raise ValueError(f"omega_b must have shape (3,), got {omega.shape}.")
        if m_omega.shape != (4,):
            raise ValueError(f"motor_omega_rad_s must have shape (4,), got {m_omega.shape}.")
        if m_thrust.shape != (4,):
            raise ValueError(f"motor_thrust_n must have shape (4,), got {m_thrust.shape}.")

        for arr in (pos, vel, quat, omega, m_omega, m_thrust):
            arr.setflags(write=False)

        object.__setattr__(self, "position_w", pos)
        object.__setattr__(self, "velocity_w", vel)
        object.__setattr__(self, "quaternion_wb", quat)
        object.__setattr__(self, "omega_b", omega)
        object.__setattr__(self, "motor_omega_rad_s", m_omega)
        object.__setattr__(self, "motor_thrust_n", m_thrust)
        object.__setattr__(self, "time_s", float(self.time_s))

    @classmethod
    def zeros(
        cls,
        *,
        position_w: ArrayLike = (0.0, 0.0, 0.0),
        velocity_w: ArrayLike = (0.0, 0.0, 0.0),
        quaternion_wb: ArrayLike = _IDENTITY_QUAT,
        omega_b: ArrayLike = (0.0, 0.0, 0.0),
        time_s: float = 0.0,
    ) -> RigidBodyState:
        """Construct a clean initial rigid-body state."""
        return cls(
            position_w=np.asarray(position_w, dtype=np.float64),
            velocity_w=np.asarray(velocity_w, dtype=np.float64),
            quaternion_wb=np.asarray(quaternion_wb, dtype=np.float64),
            omega_b=np.asarray(omega_b, dtype=np.float64),
            time_s=time_s,
        )

    def to_ode_vector(self) -> NDArray[np.float64]:
        """Pack `[p_W(3), v_W(3), q_WB(4), omega_B(3)]` into a flat 13-element float64 array."""
        return np.concatenate(
            (self.position_w, self.velocity_w, self.quaternion_wb, self.omega_b)
        )

    @classmethod
    def from_ode_vector(
        cls,
        y: ArrayLike,
        *,
        time_s: float,
        motor_omega_rad_s: ArrayLike | None = None,
        motor_thrust_n: ArrayLike | None = None,
        battery: BatteryState | None = None,
    ) -> RigidBodyState:
        """Unpack a 13-element ODE state vector into a normalized `RigidBodyState`."""
        arr = np.asarray(y, dtype=np.float64)
        if arr.shape != (13,):
            raise ValueError(f"ODE vector must have shape (13,), got {arr.shape}.")
        return cls(
            position_w=arr[0:3],
            velocity_w=arr[3:6],
            quaternion_wb=arr[6:10],
            omega_b=arr[10:13],
            time_s=time_s,
            motor_omega_rad_s=(
                np.zeros(4, dtype=np.float64)
                if motor_omega_rad_s is None
                else np.asarray(motor_omega_rad_s, dtype=np.float64)
            ),
            motor_thrust_n=(
                np.zeros(4, dtype=np.float64)
                if motor_thrust_n is None
                else np.asarray(motor_thrust_n, dtype=np.float64)
            ),
            battery=battery or BatteryState(),
        )
