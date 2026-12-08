"""Phase 2 tests for ENU/FLU coordinate conventions and explicit frame conversions."""

from __future__ import annotations

import numpy as np
import pytest

from air65sim.data.units import STANDARD_GRAVITY_M_S2
from air65sim.physics.coordinate_frames import (
    ENU_EAST,
    ENU_NORTH,
    ENU_UP,
    FLU_FORWARD,
    FLU_LEFT,
    FLU_UP,
    enu_to_ned,
    flu_to_frd,
    frd_to_flu,
    gravity_vector_enu,
    is_right_handed_rotation_matrix,
    ned_to_enu,
)


def test_enu_and_flu_bases_are_right_handed() -> None:
    assert np.allclose(np.cross(ENU_EAST, ENU_NORTH), ENU_UP)
    assert np.allclose(np.cross(FLU_FORWARD, FLU_LEFT), FLU_UP)


def test_gravity_vector_enu_points_negative_z() -> None:
    g = gravity_vector_enu()
    assert g.shape == (3,)
    assert np.allclose(g, [0.0, 0.0, -STANDARD_GRAVITY_M_S2], atol=1e-15)
    assert np.linalg.norm(g) == pytest.approx(STANDARD_GRAVITY_M_S2, rel=1e-12)

    with pytest.raises(ValueError, match="positive"):
        gravity_vector_enu(-9.81)


def test_enu_ned_explicit_conversions_and_round_trip() -> None:
    # East [1,0,0] -> NED East [0,1,0]
    assert np.allclose(enu_to_ned([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])
    # North [0,1,0] -> NED North [1,0,0]
    assert np.allclose(enu_to_ned([0.0, 1.0, 0.0]), [1.0, 0.0, 0.0])
    # Up [0,0,1] -> NED Down [0,0,-1]
    assert np.allclose(enu_to_ned([0.0, 0.0, 1.0]), [0.0, 0.0, -1.0])

    sample = np.array([2.5, -1.3, 4.7])
    assert np.allclose(ned_to_enu(enu_to_ned(sample)), sample, atol=1e-15)
    assert np.allclose(enu_to_ned(ned_to_enu(sample)), sample, atol=1e-15)

    # Change-of-basis matrix must preserve vector norms and right-handedness (det = +1)
    r_mat = np.column_stack([enu_to_ned(e) for e in np.eye(3)])
    assert is_right_handed_rotation_matrix(r_mat)


def test_flu_frd_explicit_conversions_and_round_trip() -> None:
    # Forward [1,0,0] -> FRD Forward [1,0,0]
    assert np.allclose(flu_to_frd([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0])
    # Left [0,1,0] -> FRD Right [0,-1,0]
    assert np.allclose(flu_to_frd([0.0, 1.0, 0.0]), [0.0, -1.0, 0.0])
    # Up [0,0,1] -> FRD Down [0,0,-1]
    assert np.allclose(flu_to_frd([0.0, 0.0, 1.0]), [0.0, 0.0, -1.0])

    sample = np.array([-0.8, 3.1, -2.2])
    assert np.allclose(frd_to_flu(flu_to_frd(sample)), sample, atol=1e-15)
    assert np.allclose(flu_to_frd(frd_to_flu(sample)), sample, atol=1e-15)

    r_mat = np.column_stack([flu_to_frd(e) for e in np.eye(3)])
    assert is_right_handed_rotation_matrix(r_mat)
