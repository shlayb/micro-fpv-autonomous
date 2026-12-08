"""Quad-X motor layout geometry and body-frame thrust/torque aggregation (Phase 2).

Conventions (PRD Section 17.2 & 17.3, Body frame FLU: +X Forward, +Y Left, +Z Up):
- Standard Betaflight Quad-X motor indices (1-based M1..M4 -> array indices 0..3):
  - M1 (index 0, Rear-Right):  `r_B = [-a, -a, 0]`
  - M2 (index 1, Front-Right): `r_B = [+a, -a, 0]`
  - M3 (index 2, Rear-Left):   `r_B = [-a, +a, 0]`
  - M4 (index 3, Front-Left):  `r_B = [+a, +a, 0]`
  where `a = (wheelbase_m / 2) / sqrt(2)`. Opposite motor spacing is `2 * sqrt(2) * a = wheelbase_m`.
- Thrust of motor `i` acts along body `+Z`: `F_i = [0, 0, T_i]`.
- Lever-arm torque in FLU: `r_i x F_i = [y_i * T_i, -x_i * T_i, 0]`:
  - Left motors (`y > 0`) produce `+tau_x` (lifts left wing -> rolls right `+p`).
  - Front motors (`x > 0`) produce `-tau_y` (lifts nose -> pitches nose up `-q`).
  - Rear motors (`x < 0`) produce `+tau_y` (lifts tail -> pitches nose down `+q`).
- Reaction yaw torque (Newton's 3rd law, viewed from above `+Z`):
  - A propeller spinning **CW** (`spin_sign = -1`) exerts a **CCW (`+Z`)** reaction torque
    on the airframe (`+kQ * omega^2`).
  - A propeller spinning **CCW** (`spin_sign = +1`) exerts a **CW (`-Z`)** reaction torque
    on the airframe (`-kQ * omega^2`).
- `kQ` is `unknown` in vendor data (PRD Section 39). By default `kq_n_m_per_rad_s2` is
  `None` (yielding zero yaw reaction torque) unless an explicit `TrackedParameter[float]`
  with status `estimated` or `measured` is provided.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.data.provenance import ProvenanceStatus, TrackedParameter
from air65sim.data.units import mm_to_m

SpinDirection = Literal["CW", "CCW"]
SpinLayoutName = Literal["props_in", "props_out"]


@dataclass(frozen=True)
class MotorSlot:
    """Explicit physical position and spin direction of one rotor in Body FLU frame."""

    motor_id: int  # 1..4 (Betaflight Quad-X numbering)
    label: str
    position_body_m: NDArray[np.float64]
    spin_direction: SpinDirection

    def __post_init__(self) -> None:
        pos = np.array(self.position_body_m, dtype=np.float64, copy=True)
        if pos.shape != (3,):
            raise ValueError(f"position_body_m must have shape (3,), got {pos.shape}.")
        pos.setflags(write=False)
        object.__setattr__(self, "position_body_m", pos)

    @property
    def reaction_yaw_sign(self) -> float:
        """Sign of airframe yaw reaction torque along Body +Z.

        CW rotor -> +1.0 (+Z CCW reaction on airframe).
        CCW rotor -> -1.0 (-Z CW reaction on airframe).
        """
        return 1.0 if self.spin_direction == "CW" else -1.0


@dataclass(frozen=True)
class BodyWrench:
    """Aggregated body-frame (FLU) force [N] and torque [N*m] from all four rotors."""

    force_b_n: NDArray[np.float64]
    torque_b_n_m: NDArray[np.float64]
    thrust_per_motor_n: NDArray[np.float64]
    yaw_torque_per_motor_n_m: NDArray[np.float64]
    kq_status: ProvenanceStatus


@dataclass(frozen=True)
class QuadXMotorLayout:
    """Explicit Quad-X rotor geometry and configurable spin direction layout."""

    wheelbase_m: float
    spin_layout: SpinLayoutName
    slots: tuple[MotorSlot, MotorSlot, MotorSlot, MotorSlot]
    spin_layout_status: ProvenanceStatus = ProvenanceStatus.ESTIMATED

    @classmethod
    def from_wheelbase_mm(
        cls,
        wheelbase_mm: float = 65.0,
        *,
        spin_layout: SpinLayoutName = "props_in",
        motor_z_offset_m: float = 0.0,
    ) -> QuadXMotorLayout:
        """Construct symmetric Quad-X layout from diagonal wheelbase [mm].

        Args:
            wheelbase_mm: Diagonal motor-to-motor wheelbase (65.0 mm for Air65 II).
            spin_layout: `"props_in"` (Betaflight default: M1=CW, M2=CCW, M3=CCW, M4=CW)
                or `"props_out"` (common whoop setup: M1=CCW, M2=CW, M3=CW, M4=CCW).
            motor_z_offset_m: Rotor plane vertical offset in Body FLU [m].
        """
        if wheelbase_mm <= 0.0:
            raise ValueError(f"wheelbase_mm must be positive, got {wheelbase_mm!r}.")

        wb_m = mm_to_m(wheelbase_mm)
        arm = (0.5 * wb_m) / math.sqrt(2.0)

        if spin_layout == "props_in":
            spins: tuple[SpinDirection, SpinDirection, SpinDirection, SpinDirection] = (
                "CW",
                "CCW",
                "CCW",
                "CW",
            )
        elif spin_layout == "props_out":
            spins = ("CCW", "CW", "CW", "CCW")
        else:
            raise ValueError(f"Unsupported spin_layout={spin_layout!r}.")

        slots = (
            MotorSlot(1, "rear_right", np.array([-arm, -arm, motor_z_offset_m]), spins[0]),
            MotorSlot(2, "front_right", np.array([+arm, -arm, motor_z_offset_m]), spins[1]),
            MotorSlot(3, "rear_left", np.array([-arm, +arm, motor_z_offset_m]), spins[2]),
            MotorSlot(4, "front_left", np.array([+arm, +arm, motor_z_offset_m]), spins[3]),
        )
        return cls(wheelbase_m=wb_m, spin_layout=spin_layout, slots=slots)

    def allocation_matrix(self, kq_over_kt_m: float = 0.0) -> NDArray[np.float64]:
        """Return 4x4 allocation matrix mapping `[T1, T2, T3, T4]` [N] -> `[Fz, tau_x, tau_y, tau_z]`.

        Note: `kq_over_kt_m = kQ / kT` [m] relates reaction torque `tau_z = +- (kQ/kT) * T`
        only when quadratic thrust & drag laws hold. For direct omega-driven yaw torque,
        use `aggregate_motor_wrench` with explicit `motor_omega_rad_s` and `kq_param`.
        """
        mat = np.zeros((4, 4), dtype=np.float64)
        for i, slot in enumerate(self.slots):
            x, y, _ = slot.position_body_m
            mat[0, i] = 1.0
            mat[1, i] = y
            mat[2, i] = -x
            mat[3, i] = slot.reaction_yaw_sign * float(kq_over_kt_m)
        return mat


def aggregate_motor_wrench(
    layout: QuadXMotorLayout,
    motor_thrusts_n: ArrayLike,
    *,
    motor_omega_rad_s: ArrayLike | None = None,
    kq_param: TrackedParameter[float] | None = None,
    cg_body_m: ArrayLike = (0.0, 0.0, 0.0),
) -> BodyWrench:
    """Aggregate 4-motor thrust forces and torques in Body FLU frame about the CG.

    Args:
        layout: Explicit Quad-X motor geometry and spin directions.
        motor_thrusts_n: Four non-negative motor thrusts `[T1, T2, T3, T4]` in SI Newtons.
        motor_omega_rad_s: Optional rotor angular velocities `[w1, w2, w3, w4]` [rad/s]
            used for reaction yaw torque when `kq_param` has a non-None value.
        kq_param: Optional `TrackedParameter[float]` for propeller torque coefficient `kQ`
            [N*m/(rad/s)^2]. Defaults to `unknown` (zero reaction yaw torque).
        cg_body_m: Center-of-gravity offset in the same FLU reference frame as `layout`.
    """
    thrusts = np.asarray(motor_thrusts_n, dtype=np.float64)
    if thrusts.shape != (4,):
        raise ValueError(f"motor_thrusts_n must have shape (4,), got {thrusts.shape}.")
    if np.any(thrusts < 0.0) or not np.all(np.isfinite(thrusts)):
        raise ValueError(f"motor_thrusts_n must be finite and non-negative, got {thrusts!r}.")

    cg = np.asarray(cg_body_m, dtype=np.float64)
    if cg.shape != (3,):
        raise ValueError(f"cg_body_m must have shape (3,), got {cg.shape}.")

    kq_status = ProvenanceStatus.UNKNOWN if kq_param is None else kq_param.status
    kq_val = 0.0 if (kq_param is None or kq_param.value is None) else float(kq_param.value)
    if kq_val < 0.0:
        raise ValueError(f"kQ must be non-negative, got {kq_val!r}.")

    if motor_omega_rad_s is not None:
        omegas = np.asarray(motor_omega_rad_s, dtype=np.float64)
        if omegas.shape != (4,):
            raise ValueError(f"motor_omega_rad_s must have shape (4,), got {omegas.shape}.")
        if np.any(omegas < 0.0) or not np.all(np.isfinite(omegas)):
            raise ValueError(f"motor_omega_rad_s must be finite and non-negative, got {omegas!r}.")
    else:
        omegas = np.zeros(4, dtype=np.float64)

    total_fz = 0.0
    total_tx = 0.0
    total_ty = 0.0
    total_tz = 0.0
    yaw_torques = np.zeros(4, dtype=np.float64)
    cgx, cgy = float(cg[0]), float(cg[1])

    for idx, slot in enumerate(layout.slots):
        t_i = float(thrusts[idx])
        rx = float(slot.position_body_m[0]) - cgx
        ry = float(slot.position_body_m[1]) - cgy
        # r_i x [0, 0, T_i] = [ry * T_i, -rx * T_i, 0]
        total_fz += t_i
        total_tx += ry * t_i
        total_ty -= rx * t_i

        om_i = float(omegas[idx])
        tau_yaw_z = slot.reaction_yaw_sign * kq_val * (om_i * om_i)
        yaw_torques[idx] = tau_yaw_z
        total_tz += tau_yaw_z

    return BodyWrench(
        force_b_n=np.array([0.0, 0.0, total_fz], dtype=np.float64),
        torque_b_n_m=np.array([total_tx, total_ty, total_tz], dtype=np.float64),
        thrust_per_motor_n=thrusts.copy(),
        yaw_torque_per_motor_n_m=yaw_torques,
        kq_status=kq_status,
    )
