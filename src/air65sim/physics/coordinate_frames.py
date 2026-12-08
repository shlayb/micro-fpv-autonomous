"""Coordinate frame definitions and explicit conversion functions (Phase 2).

Implements PROMPT_AND_PRD.md (v0.2-draft), Section 17.3:
- Internal World frame: right-handed **ENU** (+X East, +Y North, +Z Up).
- Internal Body frame: right-handed **FLU** (+X Forward, +Y Left, +Z Up).
- Attitude quaternion `q_WB = [w, x, y, z]` maps Body (FLU) vectors into World (ENU):
  `v_W = R_WB @ v_B`.

Never mix ENU/NED or FLU/FRD silently. All external sensor/firmware frame conversions
MUST pass through the named functions in this module.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.data.units import STANDARD_GRAVITY_M_S2

# World-frame ENU unit basis vectors
ENU_EAST: NDArray[np.float64] = np.array([1.0, 0.0, 0.0], dtype=np.float64)
ENU_NORTH: NDArray[np.float64] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
ENU_UP: NDArray[np.float64] = np.array([0.0, 0.0, 1.0], dtype=np.float64)

# Body-frame FLU unit basis vectors
FLU_FORWARD: NDArray[np.float64] = np.array([1.0, 0.0, 0.0], dtype=np.float64)
FLU_LEFT: NDArray[np.float64] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
FLU_UP: NDArray[np.float64] = np.array([0.0, 0.0, 1.0], dtype=np.float64)

# Constant orthogonal change-of-basis matrices (det = +1, right-handed)
# ENU [E, N, U] <-> NED [N, E, D]: swap X/Y and negate Z
_R_NED_FROM_ENU: NDArray[np.float64] = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)

# FLU [F, L, U] <-> FRD [F, R, D]: preserve X, negate Y and Z (180 deg about X)
_R_FRD_FROM_FLU: NDArray[np.float64] = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


def _as_vec3(vec: ArrayLike, name: str = "vector") -> NDArray[np.float64]:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}.")
    return arr


def gravity_vector_enu(gravity_m_s2: float = STANDARD_GRAVITY_M_S2) -> NDArray[np.float64]:
    """Return the gravitational acceleration vector in World ENU [m/s^2].

    Points strictly along -Z (Down): `[0, 0, -g]`.
    """
    if gravity_m_s2 <= 0.0:
        raise ValueError(f"gravity_m_s2 must be positive, got {gravity_m_s2!r}.")
    return np.array([0.0, 0.0, -float(gravity_m_s2)], dtype=np.float64)


def enu_to_ned(vec_enu: ArrayLike) -> NDArray[np.float64]:
    """Convert a 3D vector from World ENU [E, N, U] to NED [N, E, D]."""
    v = _as_vec3(vec_enu, "vec_enu")
    return _R_NED_FROM_ENU @ v


def ned_to_enu(vec_ned: ArrayLike) -> NDArray[np.float64]:
    """Convert a 3D vector from NED [N, E, D] to World ENU [E, N, U]."""
    v = _as_vec3(vec_ned, "vec_ned")
    return _R_NED_FROM_ENU.T @ v


def flu_to_frd(vec_flu: ArrayLike) -> NDArray[np.float64]:
    """Convert a 3D vector from Body FLU [F, L, U] to FRD [F, R, D]."""
    v = _as_vec3(vec_flu, "vec_flu")
    return _R_FRD_FROM_FLU @ v


def frd_to_flu(vec_frd: ArrayLike) -> NDArray[np.float64]:
    """Convert a 3D vector from Body FRD [F, R, D] to FLU [F, L, U]."""
    v = _as_vec3(vec_frd, "vec_frd")
    return _R_FRD_FROM_FLU.T @ v


def is_right_handed_rotation_matrix(
    rot: ArrayLike,
    *,
    atol: float = 1e-9,
) -> bool:
    """Return True if `rot` is a proper 3x3 orthogonal rotation matrix (SO(3))."""
    m = np.asarray(rot, dtype=np.float64)
    if m.shape != (3, 3):
        return False
    ortho_ok = bool(np.allclose(m.T @ m, np.eye(3), atol=atol))
    det_ok = bool(np.isclose(np.linalg.det(m), 1.0, atol=atol))
    return ortho_ok and det_ok
