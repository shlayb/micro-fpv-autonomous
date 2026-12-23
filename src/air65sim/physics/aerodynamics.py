"""Explicit provenance-tagged whoop aerodynamics submodel (PRD Section 17.5).

All velocities are relative to the surrounding air (`v_air = v - wind`).

Models:
1. Rotor drag, linear in airspeed and proportional to rotor speed (`sqrt(rho * T)`):
   in-plane H-force / duct momentum drag, and axial thrust loss in climb. Vanishes with
   stopped rotors.
2. Parasitic drag of the bare airframe, `0.5 * rho * CdA_i * |v| * v_i`.
3. Rate damping. A rotor at arm `a` sees an inflow `p * y` when the body rolls, so the
   axial rotor drag also resists rotation: `k_roll = k_z * a^2`, `k_yaw = k_x * r^2`.
4. Cheeseman-Bennett ground effect `1 / (1 - (R / 4z)^2)`, scaled by `cos(tilt)` and zero
   when the rotors do not face the floor.

Default coefficients are bounded by first principles for a 65 mm airframe (see
`docs/PHYSICS_AUDIT.md`), but they stay `estimated` and are excluded from
physical-accuracy claims until calibrated against real Air65 II flight logs in Phase 8.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from air65sim.core.state import RigidBodyState
from air65sim.data.provenance import ProvenanceStatus
from air65sim.physics.environment_forces import EnvironmentWrench
from air65sim.physics.quaternion import quat_to_rotation_matrix


@dataclass(frozen=True)
class WhoopAerodynamicsConfig:
    """Provisional estimated aerodynamic parameters for a 65 mm shrouded whoop."""

    enable_translational_drag: bool = True
    enable_rotational_damping: bool = True
    enable_ground_effect: bool = True
    # Linear rotor drag at `reference_thrust_n` [N / (m/s)] in Body FLU (X fwd, Y left, Z up)
    linear_drag_b_n_per_m_s: tuple[float, float, float] = (0.012, 0.012, 0.022)
    # Quadratic parasitic drag `0.5 * rho * CdA` [N / (m/s)^2] in Body FLU.
    # CdA = 14.5 cm^2 frontal / 24.5 cm^2 planform (solid parts only, open rotor disks).
    quadratic_drag_b_n_per_m2_s2: tuple[float, float, float] = (0.0009, 0.0009, 0.0015)
    # Rotational damping at `reference_thrust_n` [N*m / (rad/s)]: k_z * a^2, k_x * r^2
    # with a = 22.98 mm and r = 32.5 mm.
    rotational_damping_b_n_m_per_rad_s: tuple[float, float, float] = (1.16e-5, 1.16e-5, 1.27e-5)
    # Total thrust at which the rotor-speed-dependent coefficients are specified (24.8 g hover)
    reference_thrust_n: float = 0.2432
    # Ground effect parameters (31 mm prop -> R = 15.5 mm)
    prop_radius_m: float = 0.0155
    ground_z_m: float = 0.0
    ground_effect_max_multiplier: float = 1.25
    ground_effect_cutoff_z_m: float = 0.15
    status: ProvenanceStatus = ProvenanceStatus.ESTIMATED
    notes: str = (
        "Provisional Air65 II whoop aerodynamic drag, rotational damping, and ground-effect "
        "submodel with status='estimated'; calibrate from real flight tests in Phase 8."
    )

    def __post_init__(self) -> None:
        for name, vec in (
            ("linear_drag_b_n_per_m_s", self.linear_drag_b_n_per_m_s),
            ("quadratic_drag_b_n_per_m2_s2", self.quadratic_drag_b_n_per_m2_s2),
            ("rotational_damping_b_n_m_per_rad_s", self.rotational_damping_b_n_m_per_rad_s),
        ):
            if any(v < 0.0 for v in vec):
                raise ValueError(f"{name} must be non-negative, got {vec!r}.")
        if self.prop_radius_m <= 0.0:
            raise ValueError("prop_radius_m must be positive.")
        if self.reference_thrust_n <= 0.0:
            raise ValueError("reference_thrust_n must be positive.")
        if self.ground_effect_max_multiplier < 1.0:
            raise ValueError("ground_effect_max_multiplier must be >= 1.0.")


class WhoopAerodynamicsModel:
    """Explicit `EnvironmentForceModel` adding drag, rotational damping, and ground effect."""

    def __init__(
        self,
        config: WhoopAerodynamicsConfig | None = None,
        *,
        density_ratio: float = 1.0,
    ) -> None:
        self.config = config or WhoopAerodynamicsConfig()
        cfg = self.config
        #: Ambient air velocity in World ENU [m/s]; updated by the simulator every substep.
        self.wind_w: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._density_ratio = float(density_ratio)
        # Pre-unpacked scalars for the 10 kHz RK4 hot path
        self._kl0, self._kl1, self._kl2 = (float(v) for v in cfg.linear_drag_b_n_per_m_s)
        self._kq0, self._kq1, self._kq2 = (
            float(v) * self._density_ratio for v in cfg.quadratic_drag_b_n_per_m2_s2
        )
        self._kr0, self._kr1, self._kr2 = (
            float(v) for v in cfg.rotational_damping_b_n_m_per_rad_s
        )
        if not cfg.enable_translational_drag:
            self._kl0 = self._kl1 = self._kl2 = self._kq0 = self._kq1 = self._kq2 = 0.0
        if not cfg.enable_rotational_damping:
            self._kr0 = self._kr1 = self._kr2 = 0.0
        self._rotor_scale_sq: float = self._density_ratio / cfg.reference_thrust_n
        self._ge_top_z: float = (
            cfg.ground_z_m + cfg.ground_effect_cutoff_z_m
            if cfg.enable_ground_effect
            else -math.inf
        )

    def body_wrench_from_kinematics(
        self,
        vbx: float,
        vby: float,
        vbz: float,
        p: float,
        q: float,
        r: float,
        up_z: float,
        altitude_z: float,
        total_thrust_n: float,
    ) -> tuple[float, float, float, float, float, float]:
        """Core model: Body FLU wrench from air-relative body velocity and body rates.

        `up_z` is `R_WB[2, 2]`, the cosine of the tilt angle.
        """
        rotor = math.sqrt(total_thrust_n * self._rotor_scale_sq) if total_thrust_n > 0.0 else 0.0
        speed = math.sqrt(vbx * vbx + vby * vby + vbz * vbz)
        fbz = -(self._kl2 * rotor + self._kq2 * speed) * vbz
        if altitude_z < self._ge_top_z and up_z > 0.0 and total_thrust_n > 0.0:
            gain = self.ground_effect_multiplier(altitude_z - self.config.ground_z_m) - 1.0
            fbz += gain * up_z * total_thrust_n
        return (
            -(self._kl0 * rotor + self._kq0 * speed) * vbx,
            -(self._kl1 * rotor + self._kq1 * speed) * vby,
            fbz,
            -self._kr0 * rotor * p,
            -self._kr1 * rotor * q,
            -self._kr2 * rotor * r,
        )

    def compute_body_wrench_tuple(
        self,
        y: tuple[float, ...],
        total_thrust_n: float,
    ) -> tuple[float, float, float, float, float, float]:
        """Body FLU aerodynamic wrench `(fbx, fby, fbz, tbx, tby, tbz)` for a 13-state tuple."""
        wind = self.wind_w
        vx, vy, vz = y[3] - wind[0], y[4] - wind[1], y[5] - wind[2]
        w, x, yy, z = y[6], y[7], y[8], y[9]
        s = 2.0 / (w * w + x * x + yy * yy + z * z)
        # v_b = R_WB^T @ v_air
        up_z = 1.0 - s * (x * x + yy * yy)
        return self.body_wrench_from_kinematics(
            (1.0 - s * (yy * yy + z * z)) * vx + s * (x * yy + w * z) * vy + s * (x * z - w * yy) * vz,
            s * (x * yy - w * z) * vx + (1.0 - s * (x * x + z * z)) * vy + s * (yy * z + w * x) * vz,
            s * (x * z + w * yy) * vx + s * (yy * z - w * x) * vy + up_z * vz,
            y[10],
            y[11],
            y[12],
            up_z,
            y[2],
            total_thrust_n,
        )

    def ground_effect_multiplier(self, altitude_above_ground_m: float) -> float:
        """Cheeseman-Bennett thrust multiplier `>= 1.0` with a C1 fade-out at the cutoff."""
        cfg = self.config
        h = float(altitude_above_ground_m)
        cutoff = cfg.ground_effect_cutoff_z_m
        if not cfg.enable_ground_effect or h >= cutoff:
            return 1.0
        # At rest the rotor plane still sits ~0.75 R above the floor on the ducts and battery.
        ratio = cfg.prop_radius_m / (4.0 * max(h, 0.75 * cfg.prop_radius_m))
        gain = min(cfg.ground_effect_max_multiplier, 1.0 / (1.0 - ratio * ratio)) - 1.0
        fade_start = 0.65 * cutoff
        if h > fade_start:
            t = (h - fade_start) / (cutoff - fade_start)
            gain *= 1.0 - t * t * (3.0 - 2.0 * t)
        return 1.0 + gain

    def compute_wrench(self, state: RigidBodyState) -> EnvironmentWrench:
        """Compute World ENU aerodynamic force [N] and Body FLU damping torque [N*m]."""
        fx, fy, fz, tx, ty, tz = self.compute_body_wrench_tuple(
            tuple(state.to_ode_vector().tolist()), float(np.sum(state.motor_thrust_n))
        )
        rot_wb = quat_to_rotation_matrix(state.quaternion_wb)
        return EnvironmentWrench(
            force_w_n=rot_wb @ np.array([fx, fy, fz], dtype=np.float64),
            torque_b_n_m=np.array([tx, ty, tz], dtype=np.float64),
        )
