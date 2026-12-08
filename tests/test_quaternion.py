"""Phase 2 tests for scalar-first [w, x, y, z] quaternion algebra and kinematics."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from air65sim.physics.coordinate_frames import is_right_handed_rotation_matrix
from air65sim.physics.quaternion import (
    IDENTITY_QUATERNION,
    quat_angular_error_rad,
    quat_conjugate,
    quat_derivative,
    quat_from_axis_angle,
    quat_from_euler_xyz,
    quat_multiply,
    quat_norm,
    quat_normalize,
    quat_rotate_vector,
    quat_rotate_vector_inverse,
    quat_to_euler_xyz,
    quat_to_rotation_matrix,
)


def test_quaternion_identity_norm_conjugate_and_inverse() -> None:
    assert quat_norm(IDENTITY_QUATERNION) == pytest.approx(1.0)
    assert np.allclose(quat_to_rotation_matrix(IDENTITY_QUATERNION), np.eye(3))

    q = quat_normalize([2.0, -1.0, 3.0, 0.5])
    assert quat_norm(q) == pytest.approx(1.0, abs=1e-15)
    prod = quat_multiply(q, quat_conjugate(q))
    assert np.allclose(prod, IDENTITY_QUATERNION, atol=1e-15)

    with pytest.raises(ValueError, match="Cannot normalize"):
        quat_normalize([0.0, 0.0, 0.0, 0.0])


def test_flu_to_enu_euler_axis_sign_conventions() -> None:
    # +90 deg roll about +X (Forward): Left (+Y) rotates to Up (+Z) -> right wing down
    q_roll = quat_from_euler_xyz(0.5 * math.pi, 0.0, 0.0)
    assert np.allclose(quat_rotate_vector(q_roll, [0.0, 1.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-14)
    assert np.allclose(quat_rotate_vector(q_roll, [0.0, 0.0, 1.0]), [0.0, -1.0, 0.0], atol=1e-14)

    # +90 deg pitch about +Y (Left): Forward (+X) rotates to Down (-Z) -> nose down
    q_pitch = quat_from_euler_xyz(0.0, 0.5 * math.pi, 0.0)
    assert np.allclose(quat_rotate_vector(q_pitch, [1.0, 0.0, 0.0]), [0.0, 0.0, -1.0], atol=1e-14)
    assert np.allclose(quat_rotate_vector(q_pitch, [0.0, 0.0, 1.0]), [1.0, 0.0, 0.0], atol=1e-14)

    # +90 deg yaw about +Z (Up): Forward (+X) rotates to Left (+Y) -> CCW from above / nose left
    q_yaw = quat_from_euler_xyz(0.0, 0.0, 0.5 * math.pi)
    assert np.allclose(quat_rotate_vector(q_yaw, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-14)


def test_quaternion_matches_scipy_rotation_and_round_trips_euler() -> None:
    roll, pitch, yaw = 0.35, -0.42, 1.15
    q_wxyz = quat_from_euler_xyz(roll, pitch, yaw)
    rot_ours = quat_to_rotation_matrix(q_wxyz)
    assert is_right_handed_rotation_matrix(rot_ours)

    # SciPy uses scalar-last [x, y, z, w]
    q_xyzw = [q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]
    rot_scipy = Rotation.from_quat(q_xyzw).as_matrix()
    assert np.allclose(rot_ours, rot_scipy, atol=1e-14)

    r_out, p_out, y_out = quat_to_euler_xyz(q_wxyz)
    assert (r_out, p_out, y_out) == pytest.approx((roll, pitch, yaw), abs=1e-13)

    v = np.array([1.2, -3.4, 0.9])
    v_w = quat_rotate_vector(q_wxyz, v)
    assert np.allclose(quat_rotate_vector_inverse(q_wxyz, v_w), v, atol=1e-14)


def test_quaternion_rk4_kinematics_preserves_unit_norm_and_matches_analytic() -> None:
    omega_b = np.array([4.0, -7.5, 11.0], dtype=np.float64)
    dt = 1e-4  # 10,000 Hz
    steps = 5_000  # 0.5 s
    q = IDENTITY_QUATERNION.copy()

    max_norm_err = 0.0
    for _ in range(steps):
        k1 = quat_derivative(q, omega_b)
        k2 = quat_derivative(q + 0.5 * dt * k1, omega_b)
        k3 = quat_derivative(q + 0.5 * dt * k2, omega_b)
        k4 = quat_derivative(q + dt * k3, omega_b)
        q = quat_normalize(q + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
        max_norm_err = max(max_norm_err, abs(quat_norm(q) - 1.0))

    assert max_norm_err < 1e-14

    # Constant body angular velocity integrates analytically to axis-angle rotation ||omega|| * T
    total_time = steps * dt
    angle = float(np.linalg.norm(omega_b)) * total_time
    q_exact = quat_from_axis_angle(omega_b, angle)
    assert quat_angular_error_rad(q, q_exact) < 1e-12
