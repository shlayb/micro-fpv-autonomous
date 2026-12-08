"""Rigid-body inertial properties and component-wise provisional estimator (Phase 2).

Implements PROMPT_AND_PRD.md (v0.2-draft), Section 17.6:
- Vendor data does NOT provide measured CG or inertia tensor for Air65 II.
- Validated decision: Phases M2-M6 proceed using a transparent, component-wise
  `estimated` placeholder clearly flagged in provenance and excluded from any
  claim of physical accuracy, to be replaced once balance-fixture and
  bifilar/trifilar pendulum measurements exist (PRD Section 39).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.data.provenance import ProvenanceStatus
from air65sim.data.units import g_to_kg, mm_to_m
from air65sim.utils.config import VehicleConfig


@dataclass(frozen=True)
class RigidBodyProperties:
    """Validated SI rigid-body mass, CG, and inertia tensor with provenance."""

    mass_kg: float
    inertia_kg_m2: NDArray[np.float64]
    inertia_inv_kg_m2: NDArray[np.float64]
    cg_body_m: NDArray[np.float64]
    mass_status: ProvenanceStatus
    inertia_status: ProvenanceStatus
    cg_status: ProvenanceStatus
    notes: str

    @classmethod
    def create(
        cls,
        *,
        mass_kg: float,
        inertia_kg_m2: ArrayLike,
        cg_body_m: ArrayLike = (0.0, 0.0, 0.0),
        mass_status: ProvenanceStatus = ProvenanceStatus.DERIVED,
        inertia_status: ProvenanceStatus = ProvenanceStatus.ESTIMATED,
        cg_status: ProvenanceStatus = ProvenanceStatus.ESTIMATED,
        notes: str = "",
    ) -> RigidBodyProperties:
        """Create and physically validate `RigidBodyProperties` (positive-definite symmetric J)."""
        m = float(mass_kg)
        if m <= 0.0 or not math.isfinite(m):
            raise ValueError(f"mass_kg must be finite and positive, got {mass_kg!r}.")

        j = np.array(inertia_kg_m2, dtype=np.float64, copy=True)
        if j.shape != (3, 3):
            raise ValueError(f"inertia_kg_m2 must have shape (3, 3), got {j.shape}.")
        if not np.allclose(j, j.T, atol=1e-15):
            raise ValueError("Inertia tensor must be symmetric (J == J^T).")

        eigvals = np.linalg.eigvalsh(j)
        if np.any(eigvals <= 0.0):
            raise ValueError(f"Inertia tensor must be positive definite, eigenvalues={eigvals}.")
        # Rigid-body triangle inequalities on principal moments
        i1, i2, i3 = float(eigvals[0]), float(eigvals[1]), float(eigvals[2])
        if i1 + i2 < i3 - 1e-15:
            raise ValueError(
                f"Principal moments violate rigid-body triangle inequality: {eigvals}."
            )

        cg = np.array(cg_body_m, dtype=np.float64, copy=True)
        if cg.shape != (3,):
            raise ValueError(f"cg_body_m must have shape (3,), got {cg.shape}.")

        j_inv = np.linalg.inv(j)
        j.setflags(write=False)
        j_inv.setflags(write=False)
        cg.setflags(write=False)

        return cls(
            mass_kg=m,
            inertia_kg_m2=j,
            inertia_inv_kg_m2=j_inv,
            cg_body_m=cg,
            mass_status=mass_status,
            inertia_status=inertia_status,
            cg_status=cg_status,
            notes=notes,
        )


def _cuboid_inertia_about_cg(mass_kg: float, lx: float, ly: float, lz: float) -> NDArray[np.float64]:
    """Inertia tensor of a uniform solid cuboid (dimensions lx, ly, lz [m]) about its CG."""
    return (mass_kg / 12.0) * np.diag([ly**2 + lz**2, lx**2 + lz**2, lx**2 + ly**2])


def _parallel_axis(
    inertia_local: NDArray[np.float64],
    mass_kg: float,
    offset_m: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Shift inertia tensor by offset `r` [m] using the parallel-axis theorem."""
    r2 = float(np.dot(offset_m, offset_m))
    return inertia_local + mass_kg * (r2 * np.eye(3) - np.outer(offset_m, offset_m))


def estimate_air65_component_inertia(vehicle_cfg: VehicleConfig) -> RigidBodyProperties:
    """Build a transparent, component-wise `estimated` inertia/CG placeholder for Air65 II.

    Follows PRD Section 17.6 Option 1 (non-blocking development placeholder):
    - Uses vendor/derived component masses and known physical dimensions from `vehicle_cfg`.
    - Components modeled in FLU body frame about the geometric center:
      1. **Frame** (`frame.mass_g`): modeled as 4 thin ducts (radius 16.5 mm, height 3.8 mm)
         centered at the 4 motor arm positions `(+-a, +-a, 0)` where `a = wheelbase / (2*sqrt(2))`.
      2. **Battery** (`battery.mass_g = 8.2 g`): solid cuboid `64 x 10 x 6 mm` aligned along
         body +X (forward-aft) mounted below the frame at `z = -8.0 mm` (estimated mount offset).
      3. **FC/ESC board** (`fc_solder_free_g = 4.1 g`): flat `25.5 x 25.5 x 2.0 mm` plate at `z = 0`.
      4. **4 Motors + props** (`4 * 1.85 g = 7.4 g` provisional motor+prop+screw share):
         point/compact cylinders at the 4 arm tips `(+-a, +-a, +2.0 mm)`.
      5. **Canopy + C03 camera + wires** (remainder of `auw_g` so sum of components equals
         exact derived `auw_g`): compact cuboid centered at `(0, 0, +8.0 mm)`.
    - Returns `inertia_status = ProvenanceStatus.ESTIMATED` and `cg_status = ProvenanceStatus.ESTIMATED`.
      Excluded from any physical-accuracy claim until replaced by balance/pendulum tests.
    """
    assert vehicle_cfg.mass.auw_g.value is not None
    assert vehicle_cfg.mass.battery_g.value is not None
    assert vehicle_cfg.frame.mass_g.value is not None
    assert vehicle_cfg.frame.wheelbase_mm.value is not None
    assert vehicle_cfg.frame.duct_diameter_mm.value is not None
    assert vehicle_cfg.frame.duct_height_mm.value is not None
    assert vehicle_cfg.mass.fc_solder_free_g.value is not None

    m_total = g_to_kg(vehicle_cfg.mass.auw_g.value)
    m_batt = g_to_kg(vehicle_cfg.mass.battery_g.value)
    m_frame = g_to_kg(vehicle_cfg.frame.mass_g.value)
    m_fc = g_to_kg(vehicle_cfg.mass.fc_solder_free_g.value)
    # Provisional motor + prop + screw share (vendor motor table shows 1.50-1.59 g bare motor)
    m_motors_total = g_to_kg(4.0 * 1.85)
    m_canopy_cam = m_total - (m_batt + m_frame + m_fc + m_motors_total)
    if m_canopy_cam <= 0.0:
        raise ValueError(
            f"Component mass sum exceeds derived AUW ({vehicle_cfg.mass.auw_g.value} g)."
        )

    wheelbase_m = mm_to_m(vehicle_cfg.frame.wheelbase_mm.value)
    arm_xy = (0.5 * wheelbase_m) / math.sqrt(2.0)
    duct_r = 0.5 * mm_to_m(vehicle_cfg.frame.duct_diameter_mm.value)
    duct_h = mm_to_m(vehicle_cfg.frame.duct_height_mm.value)

    arm_positions = [
        np.array([-arm_xy, -arm_xy, 0.0]),
        np.array([+arm_xy, -arm_xy, 0.0]),
        np.array([-arm_xy, +arm_xy, 0.0]),
        np.array([+arm_xy, +arm_xy, 0.0]),
    ]

    # Collect (mass_kg, pos_m, local_inertia_about_component_cg)
    components: list[tuple[float, NDArray[np.float64], NDArray[np.float64]]] = []

    # 1. Frame: 4 cylindrical duct shells
    m_duct = 0.25 * m_frame
    i_duct_local = np.diag(
        [
            m_duct * (0.5 * duct_r**2 + (duct_h**2) / 12.0),
            m_duct * (0.5 * duct_r**2 + (duct_h**2) / 12.0),
            m_duct * (duct_r**2),
        ]
    )
    for pos in arm_positions:
        components.append((m_duct, pos, i_duct_local))

    # 2. Battery: 64 x 10 x 6 mm cuboid mounted under frame
    batt_pos = np.array([0.0, 0.0, -0.008], dtype=np.float64)
    i_batt_local = _cuboid_inertia_about_cg(m_batt, 0.064, 0.010, 0.006)
    components.append((m_batt, batt_pos, i_batt_local))

    # 3. FC/ESC board: 25.5 x 25.5 x 2.0 mm square plate at geometric origin
    fc_pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    i_fc_local = _cuboid_inertia_about_cg(m_fc, 0.0255, 0.0255, 0.002)
    components.append((m_fc, fc_pos, i_fc_local))

    # 4. 4 Motors + props at arm tips (r ~ 4.5 mm cylinder, h ~ 8 mm)
    m_motor = 0.25 * m_motors_total
    r_mot, h_mot = 0.0045, 0.008
    i_mot_local = np.diag(
        [
            m_motor * (0.25 * r_mot**2 + (h_mot**2) / 12.0),
            m_motor * (0.25 * r_mot**2 + (h_mot**2) / 12.0),
            0.5 * m_motor * (r_mot**2),
        ]
    )
    for pos in arm_positions:
        mot_pos = pos + np.array([0.0, 0.0, 0.002], dtype=np.float64)
        components.append((m_motor, mot_pos, i_mot_local))

    # 5. Canopy + C03 camera + wires
    canopy_pos = np.array([0.0, 0.0, 0.008], dtype=np.float64)
    i_canopy_local = _cuboid_inertia_about_cg(m_canopy_cam, 0.028, 0.022, 0.012)
    components.append((m_canopy_cam, canopy_pos, i_canopy_local))

    # Compute combined CG in FLU geometric frame, then shift all component inertias to CG
    cg_geom = sum(m * p for m, p, _ in components) / m_total
    j_about_cg = np.zeros((3, 3), dtype=np.float64)
    for m, p, i_loc in components:
        j_about_cg += _parallel_axis(i_loc, m, p - cg_geom)

    # Zero tiny numerical asymmetries (<1e-20) from symmetric arms
    j_about_cg = 0.5 * (j_about_cg + j_about_cg.T)
    j_about_cg[np.abs(j_about_cg) < 1e-20] = 0.0

    return RigidBodyProperties.create(
        mass_kg=m_total,
        inertia_kg_m2=j_about_cg,
        cg_body_m=cg_geom,
        mass_status=vehicle_cfg.mass.auw_g.status,
        inertia_status=ProvenanceStatus.ESTIMATED,
        cg_status=ProvenanceStatus.ESTIMATED,
        notes=(
            f"Component-wise provisional estimated inertia/CG for {vehicle_cfg.vehicle.id} "
            "(PRD Section 17.6 Option 1). Excluded from physical-accuracy claims; replace "
            "once balance-fixture CG and bifilar/trifilar pendulum measurements are recorded."
        ),
    )
