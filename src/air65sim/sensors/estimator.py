"""Complementary IMU attitude estimator (Phase 4, audited & tuned).

Fuses virtual gyroscope angular rates and accelerometer specific force into an
estimated Body (FLU) -> World (ENU) quaternion `q_WB = [w, x, y, z]` using a
Mahony-style proportional gravity correction gated near 1 g and low angular rate.

MULTIROTOR ACCELEROMETER PHYSICS NOTE:
In a zero-drag multirotor, the only non-gravitational force during flight is
rotor thrust along Body +Z, so `f_spec_B = [0, 0, +T/m]` regardless of bank
angle. Consequently, an overly aggressive `kp_accel` (e.g. 1.5 rad/s) pulls the
estimated roll/pitch falsely toward level during sustained banked flight.
Default `kp_accel = 0.08 rad/s` (time constant ~12.5 s, comparable to Betaflight
DCM in-flight tuning) plus angular-rate gating prevents bank-angle washout while
still rejecting slow gyro-bias tilt drift at hover and on the ground.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.data.units import STANDARD_GRAVITY_M_S2
from air65sim.physics.quaternion import IDENTITY_QUATERNION, quat_normalize


@dataclass(frozen=True)
class AttitudeEstimatorConfig:
    """Mahony-style complementary attitude estimator settings."""

    kp_accel: float = 0.08  # gentle in-flight DCM gain (avoids zero-drag bank washout)
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2
    accel_gate_min_g: float = 0.85
    accel_gate_max_g: float = 1.15
    max_omega_for_accel_rad_s: float = 1.5  # gate accel correction during fast rotations


class ComplementaryAttitudeEstimator:
    """Quaternion complementary filter estimating `q_WB` from virtual IMU readings."""

    def __init__(self, config: AttitudeEstimatorConfig | None = None) -> None:
        self.config = config or AttitudeEstimatorConfig()
        self._qw: float = 1.0
        self._qx: float = 0.0
        self._qy: float = 0.0
        self._qz: float = 0.0
        self._inv_g: float = 1.0 / self.config.gravity_m_s2
        self._max_omega_sq: float = self.config.max_omega_for_accel_rad_s**2

    @property
    def quaternion_wb(self) -> NDArray[np.float64]:
        """Current estimated attitude quaternion `[w, x, y, z]` (copy)."""
        return np.array([self._qw, self._qx, self._qy, self._qz], dtype=np.float64)

    def reset(self, initial_quaternion_wb: ArrayLike = IDENTITY_QUATERNION) -> NDArray[np.float64]:
        q = quat_normalize(initial_quaternion_wb)
        self._qw, self._qx, self._qy, self._qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        return q

    def update(
        self,
        gyro_rad_s: ArrayLike,
        accel_m_s2: ArrayLike,
        dt_s: float,
    ) -> NDArray[np.float64]:
        """Advance estimated attitude quaternion by `dt_s` from IMU measurements."""
        if dt_s <= 0.0:
            raise ValueError(f"dt_s must be positive, got {dt_s!r}.")

        ox, oy, oz = float(gyro_rad_s[0]), float(gyro_rad_s[1]), float(gyro_rad_s[2])
        ax, ay, az = float(accel_m_s2[0]), float(accel_m_s2[1]), float(accel_m_s2[2])

        accel_norm = math.sqrt(ax * ax + ay * ay + az * az)
        g_ratio = accel_norm * self._inv_g
        omega_sq = ox * ox + oy * oy + oz * oz

        kp = self.config.kp_accel
        if (
            kp > 0.0
            and self.config.accel_gate_min_g <= g_ratio <= self.config.accel_gate_max_g
            and omega_sq <= self._max_omega_sq
        ):
            inv_a = 1.0 / accel_norm
            ahx, ahy, ahz = ax * inv_a, ay * inv_a, az * inv_a

            # R_WB^T @ [0, 0, 1] == third row of R_WB == [2(xz - wy), 2(yz + wx), 1 - 2(xx + yy)]
            w, x, y, z = self._qw, self._qx, self._qy, self._qz
            ux = 2.0 * (x * z - w * y)
            uy = 2.0 * (y * z + w * x)
            uz = 1.0 - 2.0 * (x * x + y * y)

            # err_b = accel_hat_b x up_est_b
            ox += kp * (ahy * uz - ahz * uy)
            oy += kp * (ahz * ux - ahx * uz)
            oz += kp * (ahx * uy - ahy * ux)

        w, x, y, z = self._qw, self._qx, self._qy, self._qz
        half_dt = 0.5 * dt_s
        nw = w + half_dt * (-x * ox - y * oy - z * oz)
        nx = x + half_dt * (w * ox + y * oz - z * oy)
        ny = y + half_dt * (w * oy - x * oz + z * ox)
        nz = z + half_dt * (w * oz + x * oy - y * ox)

        inv_n = 1.0 / math.sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
        self._qw = nw * inv_n
        self._qx = nx * inv_n
        self._qy = ny * inv_n
        self._qz = nz * inv_n
        return self.quaternion_wb
