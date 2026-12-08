"""Unit quaternion utilities using scalar-first `[w, x, y, z]` order (Phase 2).

Conventions (PRD Section 17.3):
- Quaternion layout: `q = [w, x, y, z]` (Hamilton convention).
- Attitude quaternion `q_WB` rotates a vector from Body (FLU) to World (ENU):
  `v_W = R_WB @ v_B = quat_rotate_vector(q_WB, v_B)`.
- Body-frame angular velocity `omega_B = [p, q, r]` [rad/s] drives kinematics via:
  `dq_WB / dt = 0.5 * q_WB (x) [0, p, q, r]`.
- Intrinsic Z-Y-X Euler angles `(roll, pitch, yaw)` in radians correspond to
  `R_WB = R_z(yaw) @ R_y(pitch) @ R_x(roll)` in ENU/FLU.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

IDENTITY_QUATERNION: NDArray[np.float64] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _as_quat(q: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(q, dtype=np.float64)
    if arr.shape != (4,):
        raise ValueError(f"Quaternion must have shape (4,) in [w, x, y, z] order, got {arr.shape}.")
    return arr


def _as_vec3(v: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"Vector must have shape (3,), got {arr.shape}.")
    return arr


def quat_norm(q: ArrayLike) -> float:
    """Return Euclidean norm of quaternion `q = [w, x, y, z]`."""
    return float(np.linalg.norm(_as_quat(q)))


def quat_normalize(
    q: ArrayLike,
    *,
    canonical_hemisphere: bool = False,
) -> NDArray[np.float64]:
    """Normalize a quaternion to unit length.

    Args:
        q: Quaternion `[w, x, y, z]`.
        canonical_hemisphere: If True, ensure `w >= 0` (useful for logging/comparison,
            though raw integration preserves sign continuity without artificial flips).

    Raises:
        ValueError: If quaternion norm is zero or non-finite.
    """
    arr = _as_quat(q)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"Cannot normalize zero or non-finite quaternion: {arr!r}.")
    unit = arr / norm
    if canonical_hemisphere and unit[0] < 0.0:
        unit = -unit
    return unit


def quat_conjugate(q: ArrayLike) -> NDArray[np.float64]:
    """Return conjugate `[w, -x, -y, -z]` (equals inverse for unit quaternions)."""
    w, x, y, z = _as_quat(q)
    return np.array([w, -x, -y, -z], dtype=np.float64)


def quat_multiply(q1: ArrayLike, q2: ArrayLike) -> NDArray[np.float64]:
    """Hamilton product `q1 (x) q2` in `[w, x, y, z]` order."""
    w1, x1, y1, z1 = _as_quat(q1)
    w2, x2, y2, z2 = _as_quat(q2)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_to_rotation_matrix(q_wb: ArrayLike) -> NDArray[np.float64]:
    """Convert unit quaternion `q_WB = [w, x, y, z]` to 3x3 matrix `R_WB` (Body -> World)."""
    w, x, y, z = quat_normalize(q_wb)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def quat_rotate_vector(q_wb: ArrayLike, vec_b: ArrayLike) -> NDArray[np.float64]:
    """Rotate a body-frame vector into world frame: `v_W = R_WB @ v_B`."""
    return quat_to_rotation_matrix(q_wb) @ _as_vec3(vec_b)


def quat_rotate_vector_inverse(q_wb: ArrayLike, vec_w: ArrayLike) -> NDArray[np.float64]:
    """Rotate a world-frame vector into body frame: `v_B = R_WB^T @ v_W`."""
    return quat_to_rotation_matrix(q_wb).T @ _as_vec3(vec_w)


def quat_derivative(q_wb: ArrayLike, omega_b: ArrayLike) -> NDArray[np.float64]:
    """Time derivative `dq_WB / dt = 0.5 * q_WB (x) [0, p, q, r]` for body rates `omega_B`."""
    p, q, r = _as_vec3(omega_b)
    omega_quat = np.array([0.0, p, q, r], dtype=np.float64)
    return 0.5 * quat_multiply(q_wb, omega_quat)


def quat_from_axis_angle(axis: ArrayLike, angle_rad: float) -> NDArray[np.float64]:
    """Construct unit quaternion `[w, x, y, z]` from rotation axis and angle [rad]."""
    ax = _as_vec3(axis)
    norm = float(np.linalg.norm(ax))
    if norm <= 0.0:
        raise ValueError("Rotation axis must be non-zero.")
    u = ax / norm
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    return np.array([math.cos(half), u[0] * s, u[1] * s, u[2] * s], dtype=np.float64)


def quat_from_euler_xyz(roll_rad: float, pitch_rad: float, yaw_rad: float) -> NDArray[np.float64]:
    """Construct `q_WB` from intrinsic Z-Y-X Euler angles `(roll, pitch, yaw)` [rad].

    Satisfies `R_WB = R_z(yaw) @ R_y(pitch) @ R_x(roll)`.
    """
    cr, sr = math.cos(0.5 * roll_rad), math.sin(0.5 * roll_rad)
    cp, sp = math.cos(0.5 * pitch_rad), math.sin(0.5 * pitch_rad)
    cy, sy = math.cos(0.5 * yaw_rad), math.sin(0.5 * yaw_rad)

    return quat_normalize(
        np.array(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dtype=np.float64,
        )
    )


def quat_to_euler_xyz(q_wb: ArrayLike) -> tuple[float, float, float]:
    """Extract intrinsic Z-Y-X Euler angles `(roll_rad, pitch_rad, yaw_rad)` from `q_WB`."""
    w, x, y, z = quat_normalize(q_wb)

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(0.5 * math.pi, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def quat_angular_error_rad(q1: ArrayLike, q2: ArrayLike) -> float:
    """Return geodesic rotation angle [rad] in `[0, pi]` between two unit quaternions.

    Uses the numerically stable `2 * atan2(||vec(q1* q2)||, |w(q1* q2)|)` form rather
    than `acos(|q1 . q2|)` to preserve full float64 precision for tiny angles (< 1e-8 rad).
    """
    u1 = quat_normalize(q1)
    u2 = quat_normalize(q2)
    q_rel = quat_multiply(quat_conjugate(u1), u2)
    vec_norm = float(np.linalg.norm(q_rel[1:4]))
    w_abs = abs(float(q_rel[0]))
    return 2.0 * math.atan2(vec_norm, w_abs)
