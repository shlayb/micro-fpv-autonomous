"""Scalar float64 RK4 stepper for the 6-DOF equations of motion (10 kHz hot path).

Solves exactly the equations in `dynamics_6dof.compute_state_derivative_tuple`, plus the
gyroscopic torque of the spinning rotors. The rotation matrix is built once per stage and
shared between the rigid-body and aerodynamic terms. A plain-Python closure is used on
purpose: it keeps the project free of compiled dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from air65sim.physics.aerodynamics import WhoopAerodynamicsModel

State13 = tuple[float, ...]
Wrench6 = tuple[float, float, float, float, float, float]
RK4Stepper = Callable[..., State13]


def build_rk4_stepper(
    *,
    inv_mass: float,
    inertia_flat: tuple[float, ...],
    inertia_inv_flat: tuple[float, ...],
    gravity_m_s2: float,
    aero: WhoopAerodynamicsModel | None = None,
) -> RK4Stepper:
    """Return `step(y, wrench_b, dt_s, total_thrust_n=0.0, rotor_h_z=0.0) -> y_next`.

    `rotor_h_z` is the net rotor angular momentum along Body +Z [N*m*s].
    """
    sqrt = math.sqrt
    j00, j01, j02, j10, j11, j12, j20, j21, j22 = inertia_flat
    i00, i01, i02, i10, i11, i12, i20, i21, i22 = inertia_inv_flat
    diagonal = not any((j01, j02, j10, j12, j20, j21))
    # Euler-equation coefficients for a principal-axis inertia tensor
    e0, e1, e2 = j22 - j11, j00 - j22, j11 - j00
    aero_core = None if aero is None else aero.body_wrench_from_kinematics

    def deriv(
        pz, vx, vy, vz, w, x, y, z, p, q, r,
        fx, fy, fz, tx, ty, tz, thrust, h, wx, wy, wz,
    ):  # fmt: skip
        s = 2.0 / (w * w + x * x + y * y + z * z)
        sx, sy, sz = s * x, s * y, s * z
        xx, yy, zz = sx * x, sy * y, sz * z
        xy, xz, yz = sx * y, sx * z, sy * z
        swx, swy, swz = sx * w, sy * w, sz * w
        r00, r01, r02 = 1.0 - yy - zz, xy - swz, xz + swy
        r10, r11, r12 = xy + swz, 1.0 - xx - zz, yz - swx
        r20, r21, r22 = xz - swy, yz + swx, 1.0 - xx - yy

        if aero_core is not None:
            ax, ay, az = vx - wx, vy - wy, vz - wz
            dfx, dfy, dfz, dtx, dty, dtz = aero_core(
                r00 * ax + r10 * ay + r20 * az,
                r01 * ax + r11 * ay + r21 * az,
                r02 * ax + r12 * ay + r22 * az,
                p, q, r, r22, pz, thrust,
            )  # fmt: skip
            fx += dfx
            fy += dfy
            fz += dfz
            tx += dtx
            ty += dty
            tz += dtz

        # tau - omega x (J omega + h e_z)
        if diagonal:
            dp = i00 * (tx - q * (r * e0 + h))
            dq = i11 * (ty - p * (r * e1 - h))
            dr = i22 * (tz - p * q * e2)
        else:
            l0 = j00 * p + j01 * q + j02 * r
            l1 = j10 * p + j11 * q + j12 * r
            l2 = j20 * p + j21 * q + j22 * r + h
            n0 = tx - q * l2 + r * l1
            n1 = ty - r * l0 + p * l2
            n2 = tz - p * l1 + q * l0
            dp = i00 * n0 + i01 * n1 + i02 * n2
            dq = i10 * n0 + i11 * n1 + i12 * n2
            dr = i20 * n0 + i21 * n1 + i22 * n2

        c = 0.5 * sqrt(0.5 * s)  # 0.5 / |q|
        return (
            (r00 * fx + r01 * fy + r02 * fz) * inv_mass,
            (r10 * fx + r11 * fy + r12 * fz) * inv_mass,
            (r20 * fx + r21 * fy + r22 * fz) * inv_mass - gravity_m_s2,
            c * (-x * p - y * q - z * r),
            c * (w * p + y * r - z * q),
            c * (w * q - x * r + z * p),
            c * (w * r + x * q - y * p),
            dp,
            dq,
            dr,
        )

    def step(
        state: State13,
        wrench_b: Wrench6,
        dt: float,
        thrust: float = 0.0,
        h: float = 0.0,
    ) -> State13:
        px, py, pz, vx, vy, vz, w, x, y, z, p, q, r = state
        fx, fy, fz, tx, ty, tz = wrench_b
        wx, wy, wz = (0.0, 0.0, 0.0) if aero is None else aero.wind_w
        hd = 0.5 * dt

        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9 = deriv(
            pz, vx, vy, vz, w, x, y, z, p, q, r,
            fx, fy, fz, tx, ty, tz, thrust, h, wx, wy, wz,
        )  # fmt: skip
        ux2, uy2, uz2 = vx + hd * a0, vy + hd * a1, vz + hd * a2
        b0, b1, b2, b3, b4, b5, b6, b7, b8, b9 = deriv(
            pz + hd * vz, ux2, uy2, uz2,
            w + hd * a3, x + hd * a4, y + hd * a5, z + hd * a6,
            p + hd * a7, q + hd * a8, r + hd * a9,
            fx, fy, fz, tx, ty, tz, thrust, h, wx, wy, wz,
        )  # fmt: skip
        ux3, uy3, uz3 = vx + hd * b0, vy + hd * b1, vz + hd * b2
        c0, c1, c2, c3, c4, c5, c6, c7, c8, c9 = deriv(
            pz + hd * uz2, ux3, uy3, uz3,
            w + hd * b3, x + hd * b4, y + hd * b5, z + hd * b6,
            p + hd * b7, q + hd * b8, r + hd * b9,
            fx, fy, fz, tx, ty, tz, thrust, h, wx, wy, wz,
        )  # fmt: skip
        ux4, uy4, uz4 = vx + dt * c0, vy + dt * c1, vz + dt * c2
        d0, d1, d2, d3, d4, d5, d6, d7, d8, d9 = deriv(
            pz + dt * uz3, ux4, uy4, uz4,
            w + dt * c3, x + dt * c4, y + dt * c5, z + dt * c6,
            p + dt * c7, q + dt * c8, r + dt * c9,
            fx, fy, fz, tx, ty, tz, thrust, h, wx, wy, wz,
        )  # fmt: skip

        k = dt / 6.0
        qw = w + k * (a3 + 2.0 * (b3 + c3) + d3)
        qx = x + k * (a4 + 2.0 * (b4 + c4) + d4)
        qy = y + k * (a5 + 2.0 * (b5 + c5) + d5)
        qz = z + k * (a6 + 2.0 * (b6 + c6) + d6)
        inv_n = 1.0 / sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if w * qw + x * qx + y * qy + z * qz < 0.0:
            inv_n = -inv_n
        return (
            px + k * (vx + 2.0 * (ux2 + ux3) + ux4),
            py + k * (vy + 2.0 * (uy2 + uy3) + uy4),
            pz + k * (vz + 2.0 * (uz2 + uz3) + uz4),
            vx + k * (a0 + 2.0 * (b0 + c0) + d0),
            vy + k * (a1 + 2.0 * (b1 + c1) + d1),
            vz + k * (a2 + 2.0 * (b2 + c2) + d2),
            qw * inv_n, qx * inv_n, qy * inv_n, qz * inv_n,
            p + k * (a7 + 2.0 * (b7 + c7) + d7),
            q + k * (a8 + 2.0 * (b8 + c8) + d8),
            r + k * (a9 + 2.0 * (b9 + c9) + d9),
        )  # fmt: skip

    return step
