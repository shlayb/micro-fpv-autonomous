"""Tests for the CAD airframe: asset geometry, rotor directions, and unchanged policy images."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from air65sim.core.state import RigidBodyState
from air65sim.physics import QuadXMotorLayout
from air65sim.utils.config import load_vehicle_config
from air65sim.visualization import FPVCameraConfig, Panda3DRenderer, RendererConfig
from air65sim.visualization.cad_air65 import (
    build_air65_airframe,
    build_cad_air65,
    load_cad_model,
    split_policy_view,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_cad_model_matches_racing_vendor_dimensions() -> None:
    frame_cfg = load_vehicle_config(PROJECT_ROOT / "configs/vehicles/air65_racing.yaml").frame
    meta, arrays = load_cad_model()

    motors = meta["motor_positions_m"]
    diagonal = math.dist(motors["front_left"], motors["rear_right"])
    assert diagonal * 1e3 == pytest.approx(frame_cfg.wheelbase_mm.value, abs=0.05)
    assert motors["front_left"][0] > 0.0 and motors["front_left"][1] > 0.0

    frame = arrays["frame/vertices"]
    size_mm = np.ptp(frame, axis=0) * 1e3
    assert np.all(size_mm <= np.array(frame_cfg.max_dimensions_mm.value) + 0.05)
    assert np.all(size_mm >= np.array(frame_cfg.max_dimensions_mm.value) - 1.0)
    # The frame rests on z = 0, the skid plane of ground_contact.py
    assert frame[:, 2].min() == pytest.approx(0.0, abs=2e-5)

    # The camera looks forward, 27 degrees up, from the front half of the drone
    assert meta["camera_tilt_deg"] == pytest.approx(27.0, abs=0.1)
    assert meta["camera_position_m"][0] > 0.0
    assert meta["camera_position_m"][1] == pytest.approx(0.0, abs=1e-6)


def test_cad_meshes_are_well_formed() -> None:
    _, arrays = load_cad_model()
    for layer in {name.split("/")[0] for name in arrays}:
        vertices = arrays[f"{layer}/vertices"]
        triangles = arrays[f"{layer}/triangles"]
        assert np.all(np.isfinite(vertices))
        assert triangles.max() < len(vertices)
        lengths = np.linalg.norm(arrays[f"{layer}/normals"] / 32767.0, axis=1)
        assert np.allclose(lengths, 1.0, atol=1e-2)


@pytest.mark.parametrize("spin_layout", ["props_in", "props_out"])
def test_propeller_handedness_follows_the_physics_layout(spin_layout: str) -> None:
    from panda3d.core import NodePath

    layout = QuadXMotorLayout.from_wheelbase_mm(65.0, spin_layout=spin_layout)  # type: ignore[arg-type]
    rig = build_cad_air65(NodePath("test_root"), layout)
    for slot, rotor, sign in zip(layout.slots, rig.propeller_nodes, rig.spin_signs, strict=True):
        assert not rotor.find(f"cad_prop_{slot.spin_direction.lower()}").isEmpty()
        assert sign == (1.0 if slot.spin_direction == "CCW" else -1.0)
        x, y, _ = rotor.getPos()
        assert np.allclose([x, y], slot.position_body_m[:2], atol=1e-6)


@pytest.mark.parametrize(("layer", "spin"), [("prop_ccw", 1.0), ("prop_cw", -1.0)])
def test_propellers_push_air_down(layer: str, spin: float) -> None:
    """The upper blade surface must slope down towards the leading edge."""
    _, arrays = load_cad_model()
    vertices = arrays[f"{layer}/vertices"].astype(np.float64)
    normals = arrays[f"{layer}/normals"] / 32767.0
    radius = np.hypot(vertices[:, 0], vertices[:, 1])
    upper_blade = (radius > 0.006) & (radius < 0.014) & (normals[:, 2] > 0.5)
    motion = spin * np.stack([-vertices[:, 1], vertices[:, 0]], axis=1) / radius[:, None]
    forward_lean = np.sum(normals[upper_blade, :2] * motion[upper_blade], axis=1)
    # Lift points up and drag points back, so the upper normal of a pitched blade leans backwards
    assert np.mean(forward_lean) < -0.05


def test_cad_layout_mismatch_is_rejected() -> None:
    from panda3d.core import NodePath

    with pytest.raises(ValueError, match="CAD motor"):
        build_cad_air65(NodePath("test_root"), QuadXMotorLayout.from_wheelbase_mm(75.0))


def test_renderer_draws_cad_airframe_and_keeps_procedural_default() -> None:
    assert RendererConfig().airframe == "procedural"
    layout = QuadXMotorLayout.from_wheelbase_mm(65.0)
    state = RigidBodyState.zeros(position_w=(0.0, 0.0, 0.8))
    images = {}
    for airframe in ("cad", "procedural"):
        config = RendererConfig(
            airframe=airframe,  # type: ignore[arg-type]
            enable_fpv_camera=False,
            enable_chase_camera=True,
            chase_width=160,
            chase_height=120,
        )
        with Panda3DRenderer(layout, config=config) as renderer:
            images[airframe] = renderer.capture_chase_rgb(state)
    assert not np.array_equal(images["cad"], images["procedural"])


def test_policy_camera_never_sees_the_cad_airframe() -> None:
    """The viewer may show the CAD model without changing one pixel of the policy's image."""
    from panda3d.core import BitMask32, Camera

    layout = QuadXMotorLayout.from_wheelbase_mm(65.0)
    state = RigidBodyState.zeros(position_w=(0.0, 0.0, 0.8))
    config = RendererConfig(fpv_camera=FPVCameraConfig(width=128, height=96, tilt_deg=15.0))
    policy_mask = BitMask32.bit(1)

    with Panda3DRenderer(layout, config=config) as renderer:
        expected = renderer.capture_fpv(state)
        assert expected is not None and renderer.visual_rig is not None
        cad = build_air65_airframe(renderer._render_np, layout, airframe="cad")
        policy_camera = renderer._fpv_backend.camera_np.node()  # type: ignore[union-attr]
        cad.update_from_state(state)
        both = renderer.capture_fpv(state)
        assert both is not None and not np.array_equal(both.image, expected.image)

        policy_camera.setCameraMask(policy_mask)
        people_camera = Camera("people")
        rig = split_policy_view(
            cad, renderer.visual_rig, people_camera=people_camera, policy_mask=policy_mask
        )
        rig.update_from_state(state)
        split = renderer.capture_fpv(state)
        assert split is not None and np.array_equal(split.image, expected.image)

        # People see the CAD rig alone
        people_mask = people_camera.getCameraMask()
        assert not (rig.root_np.node().getDrawControlMask() & people_mask & policy_mask)
        assert (renderer.visual_rig.root_np.node().getDrawShowMask() & people_mask).isZero()
