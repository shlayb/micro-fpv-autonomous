"""Explicit provenance-tagged whoop aerodynamics submodel (PRD Section 17.5).

Models:
1. Anisotropic translational airframe drag in Body FLU (linear rotor induced drag +
   quadratic bluff-body/duct parasitic drag), transformed to World ENU.
2. Rotational aerodynamic damping torque in Body FLU (`-k_rot * omega_b`).
3. Cheeseman-Bennett inspired ground effect thrust cushion near `z < 3*R`.

Every parameter carries explicit `status = ProvenanceStatus.ESTIMATED` provenance
and is excluded from physical-accuracy claims until calibrated against real
Air65 II flight logs in Phase 8.
"""

from __future__ import annotations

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
    # Linear rotor/frame induced drag [N / (m/s)] in Body FLU (X fwd, Y left, Z up)
    linear_drag_b_n_per_m_s: tuple[float, float, float] = (0.012, 0.012, 0.022)
    # Quadratic parasitic drag [N / (m/s)^2] in Body FLU
    quadratic_drag_b_n_per_m2_s2: tuple[float, float, float] = (0.008, 0.008, 0.018)
    # Rotational aerodynamic damping [N*m / (rad/s)] in Body FLU
    rotational_damping_b_n_m_per_rad_s: tuple[float, float, float] = (1.5e-6, 1.5e-6, 2.5e-6)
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
        if self.ground_effect_max_multiplier < 1.0:
            raise ValueError("ground_effect_max_multiplier must be >= 1.0.")


class WhoopAerodynamicsModel:
    """Explicit `EnvironmentForceModel` adding drag, rotational damping, and ground effect."""

    def __init__(self, config: WhoopAerodynamicsConfig | None = None) -> None:
        self.config = config or WhoopAerodynamicsConfig()
        self._k_lin = np.array(self.config.linear_drag_b_n_per_m_s, dtype=np.float64)
        self._k_quad = np.array(self.config.quadratic_drag_b_n_per_m2_s2, dtype=np.float64)
        self._k_rot = np.array(self.config.rotational_damping_b_n_m_per_rad_s, dtype=np.float64)
        # Pre-unpacked scalars for allocation-free 10 kHz RK4 hot path
        self._kl0, self._kl1, self._kl2 = (
            float(self._k_lin[0]),
            float(self._k_lin[1]),
            float(self._k_lin[2]),
        )
        self._kq0, self._kq1, self._kq2 = (
            float(self._k_quad[0]),
            float(self._k_quad[1]),
            float(self._k_quad[2]),
        )
        self._kr0, self._kr1, self._kr2 = (
            float(self._k_rot[0]),
            float(self._k_rot[1]),
            float(self._k_rot[2]),
        )
        self._en_drag: bool = bool(self.config.enable_translational_drag)
        self._en_ge: bool = bool(self.config.enable_ground_effect)
        self._en_rot: bool = bool(self.config.enable_rotational_damping)
        self._ground_z: float = float(self.config.ground_z_m)
        self._ge_cutoff: float = float(self.config.ground_effect_cutoff_z_m)
        self._ge_fade_start: float = 0.65 * self._ge_cutoff
        self._ge_inv_fade_span: float = (
            1.0 / (self._ge_cutoff - self._ge_fade_start)
            if self._ge_cutoff > self._ge_fade_start
            else 0.0
        )
        self._prop_r: float = float(self.config.prop_radius_m)
        self._min_h_eff: float = 0.75 * self._prop_r
        self._ge_max_mult: float = float(self.config.ground_effect_max_multiplier)

    def compute_body_wrench_tuple(
        self,
        y: tuple[float, ...],
        total_thrust_n: float,
    ) -> tuple[float, float, float, float, float, float]:
        """Allocation-free Body FLU aerodynamic wrench `(fbx, fby, fbz, tbx, tby, tbz)`."""
        fbx = 0.0
        fby = 0.0
        fbz = 0.0
        if self._en_drag:
            vx, vy, vz = y[3], y[4], y[5]
            qw, qx, qy, qz = y[6], y[7], y[8], y[9]
            inv_n = 1.0 / (qw * qw + qx * qx + qy * qy + qz * qz) ** 0.5
            w, x, yy, z = qw * inv_n, qx * inv_n, qy * inv_n, qz * inv_n
            xx, y2, zz = x * x, yy * yy, z * z
            xy, xz, yz = x * yy, x * z, yy * z
            wx, wy, wz = w * x, w * yy, w * z
            # v_b = R_WB^T @ v_w
            vbx = (1.0 - 2.0 * (y2 + zz)) * vx + (2.0 * (xy + wz)) * vy + (2.0 * (xz - wy)) * vz
            vby = (2.0 * (xy - wz)) * vx + (1.0 - 2.0 * (xx + zz)) * vy + (2.0 * (yz + wx)) * vz
            vbz = (2.0 * (xz + wy)) * vx + (2.0 * (yz - wx)) * vy + (1.0 - 2.0 * (xx + y2)) * vz
            fbx = -(self._kl0 * vbx + self._kq0 * abs(vbx) * vbx)
            fby = -(self._kl1 * vby + self._kq1 * abs(vby) * vby)
            fbz = -(self._kl2 * vbz + self._kq2 * abs(vbz) * vbz)

        if self._en_ge and total_thrust_n > 0.0:
            h = y[2] - self._ground_z
            if h < self._ge_cutoff:
                h_eff = h if h > self._min_h_eff else self._min_h_eff
                ratio = self._prop_r / (4.0 * h_eff)
                denom = 1.0 - ratio * ratio
                if denom < 1e-3:
                    denom = 1e-3
                raw_mult = 1.0 / denom
                if raw_mult > self._ge_max_mult:
                    raw_mult = self._ge_max_mult
                if h > self._ge_fade_start:
                    mult = 1.0 + (raw_mult - 1.0) * (1.0 - (h - self._ge_fade_start) * self._ge_inv_fade_span)
                else:
                    mult = raw_mult
                if mult > 1.0:
                    fbz += (mult - 1.0) * total_thrust_n

        if self._en_rot:
            tbx = -self._kr0 * y[10]
            tby = -self._kr1 * y[11]
            tbz = -self._kr2 * y[12]
        else:
            tbx = 0.0
            tby = 0.0
            tbz = 0.0
        return (fbx, fby, fbz, tbx, tby, tbz)

    def ground_effect_multiplier(self, altitude_above_ground_m: float) -> float:
        """Compute smooth Cheeseman-Bennett thrust multiplier `>= 1.0` near ground."""
        cfg = self.config
        if not cfg.enable_ground_effect:
            return 1.0
        h = float(altitude_above_ground_m)
        if h >= cfg.ground_effect_cutoff_z_m:
            return 1.0
        h_eff = max(h, 0.75 * cfg.prop_radius_m)
        ratio = cfg.prop_radius_m / (4.0 * h_eff)
        denom = max(1e-3, 1.0 - ratio * ratio)
        raw_mult = min(cfg.ground_effect_max_multiplier, 1.0 / denom)
        # Smooth cosine taper to 1.0 approaching cutoff altitude (C1 continuous)
        fade_start = 0.65 * cfg.ground_effect_cutoff_z_m
        if h > fade_start:
            frac = (h - fade_start) / (cfg.ground_effect_cutoff_z_m - fade_start)
            return 1.0 + (raw_mult - 1.0) * (1.0 - frac)
        return float(raw_mult)

    def compute_wrench(self, state: RigidBodyState) -> EnvironmentWrench:
        """Compute World ENU aerodynamic force [N] and Body FLU damping torque [N*m]."""
        cfg = self.config
        rot_wb = quat_to_rotation_matrix(state.quaternion_wb)
        force_b = np.zeros(3, dtype=np.float64)
        torque_b = np.zeros(3, dtype=np.float64)

        if cfg.enable_translational_drag:
            v_b = rot_wb.T @ state.velocity_w
            force_b -= self._k_lin * v_b + self._k_quad * np.abs(v_b) * v_b

        if cfg.enable_ground_effect:
            total_thrust_n = float(np.sum(state.motor_thrust_n))
            if total_thrust_n > 0.0:
                h_agl = float(state.position_w[2]) - cfg.ground_z_m
                mult = self.ground_effect_multiplier(h_agl)
                if mult > 1.0:
                    force_b[2] += (mult - 1.0) * total_thrust_n

        if cfg.enable_rotational_damping:
            torque_b -= self._k_rot * state.omega_b

        force_w = rot_wb @ force_b
        return EnvironmentWrench(force_w_n=force_w, torque_b_n_m=torque_b)
