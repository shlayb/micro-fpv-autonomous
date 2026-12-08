"""Phase 5 tests for Panda3D procedural Air65 visualization, FPV camera, and headless parity.

Verifies every acceptance criterion in PROMPT_AND_PRD.md (v0.2-draft), Section 30 & 32:
1. Drone pose visually tracks physics pose (ENU position & [w,x,y,z] quaternion).
2. FPV camera is mounted at configurable FLU offset/tilt and points forward (+X) tilted up (+Z).
3. Motor/propeller animation follows RPM state and spin directions.
4. Virtual FPV camera returns real rendered frames of documented shape, dtype=uint8, and color_order.
5. Renderer is strictly read-only: headless vs rendered runs produce bit-for-bit identical trajectories.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from air65sim.core import SimulationCore
from air65sim.core.state import RigidBodyState
from air65sim.physics import QuadXMotorLayout, quat_from_euler_xyz
from air65sim.utils.config import load_vehicle_config
from air65sim.visualization import (
    FPVCameraConfig,
    Panda3DRenderer,
    RendererConfig,
    format_hud_text,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_disabled_renderer_mode_and_hud_formatting() -> None:
    layout = QuadXMotorLayout.from_wheelbase_mm(65.0)
    state = RigidBodyState.zeros(position_w=(1.0, -0.5, 1.25), time_s=0.42)
    with Panda3DRenderer(layout, config=RendererConfig(mode="disabled")) as renderer:
        assert renderer.is_enabled is False
        assert renderer.capture_fpv(state) is None
        assert renderer.capture_chase_rgb(state) is None
        hud = format_hud_text(state)
        assert "AIR65 II SIM" in hud
        assert "+1.25" in hud


def test_drone_pose_prop_animation_and_fpv_camera_alignment() -> None:
    veh_cfg = load_vehicle_config(PROJECT_ROOT / "configs" / "vehicles" / "air65_champion.yaml")
    layout = QuadXMotorLayout.from_wheelbase_mm(65.0, spin_layout="props_in")

    cam_cfg = FPVCameraConfig(
        width=128,
        height=96,
        hfov_deg=110.0,
        mount_position_body_m=(0.022, 0.0, 0.011),
        tilt_deg=25.0,
        color_order="RGB",
    )
    with Panda3DRenderer(
        layout,
        vehicle_cfg=veh_cfg,
        config=RendererConfig(
            mode="offscreen",
            enable_fpv_camera=True,
            fpv_camera=cam_cfg,
            enable_chase_camera=True,
            chase_width=160,
            chase_height=120,
        ),
    ) as renderer:
        assert renderer.is_enabled is True
        assert renderer.visual_rig is not None
        assert renderer.fpv_camera is not None

        # Verify FPV camera forward (+Y_cam) points along FLU [cos(25 deg), 0, +sin(25 deg)]
        from panda3d.core import LVector3f

        cam_np = renderer._fpv_backend.camera_np  # type: ignore[union-attr]
        rig_np = renderer.visual_rig.root_np
        cam_fwd_in_flu = rig_np.getRelativeVector(cam_np, LVector3f(0, 1, 0))
        cam_right_in_flu = rig_np.getRelativeVector(cam_np, LVector3f(1, 0, 0))
        expected_fwd = np.array(
            [math.cos(math.radians(25.0)), 0.0, math.sin(math.radians(25.0))], dtype=np.float64
        )
        assert np.allclose(
            [cam_fwd_in_flu.x, cam_fwd_in_flu.y, cam_fwd_in_flu.z], expected_fwd, atol=1e-5
        )
        # Camera right (+X_cam) aligns with FLU Right (-Y)
        assert np.allclose(
            [cam_right_in_flu.x, cam_right_in_flu.y, cam_right_in_flu.z], [0.0, -1.0, 0.0], atol=1e-5
        )

        # Verify drone visual pose tracks physics state exactly
        q_test = quat_from_euler_xyz(0.1, -0.15, 0.6)
        s0 = RigidBodyState(
            position_w=np.array([0.5, -0.25, 0.8]),
            velocity_w=np.zeros(3),
            quaternion_wb=q_test,
            omega_b=np.zeros(3),
            time_s=0.0,
            motor_omega_rad_s=np.array([3000.0, 3000.0, 3000.0, 3000.0]),
        )
        frame0 = renderer.capture_fpv(s0)
        assert frame0 is not None
        assert frame0.image.shape == (96, 128, 3)
        assert frame0.image.dtype == np.uint8
        assert frame0.color_order == "RGB"
        # Rendered scene has real non-constant RGB pixels
        assert float(np.std(frame0.image)) > 5.0

        p_node = rig_np.getPos()
        q_node = rig_np.getQuat()
        assert np.allclose([p_node.x, p_node.y, p_node.z], s0.position_w, atol=1e-5)
        assert np.allclose([q_node.getR(), q_node.getI(), q_node.getJ(), q_node.getK()], q_test, atol=1e-5)

        # Chase camera also captures valid non-blank RGB image
        chase_rgb = renderer.capture_chase_rgb(s0)
        assert chase_rgb is not None
        assert chase_rgb.shape == (120, 160, 3)
        assert chase_rgb.dtype == np.uint8
        assert float(np.std(chase_rgb)) > 5.0

        # Advance time with spinning motors: propeller angles rotate in CW/CCW spin directions
        angles_before = list(renderer.visual_rig.prop_angles_deg)
        s1 = RigidBodyState(
            position_w=np.array([0.5, -0.25, 0.8]),
            velocity_w=np.zeros(3),
            quaternion_wb=quat_from_euler_xyz(0.1, -0.15, 1.8),  # rotated yaw -> scene changes
            omega_b=np.zeros(3),
            time_s=0.016,
            motor_omega_rad_s=np.array([3000.0, 3000.0, 3000.0, 3000.0]),
        )
        frame1 = renderer.capture_fpv(s1)
        assert frame1 is not None
        assert renderer.visual_rig.prop_angles_deg != angles_before
        # Visual image changes when yaw changes
        assert not np.array_equal(frame0.image, frame1.image)


def test_grayscale_fpv_camera_and_deterministic_pixel_noise() -> None:
    layout = QuadXMotorLayout.from_wheelbase_mm(65.0)
    cam_cfg = FPVCameraConfig(width=80, height=60, color_order="GRAY")
    state = RigidBodyState.zeros(position_w=(0.0, 0.0, 0.6))

    with Panda3DRenderer(
        layout,
        config=RendererConfig(
            mode="offscreen",
            enable_fpv_camera=True,
            fpv_camera=cam_cfg,
            fpv_noise_std_u8=4.0,
            camera_seed=123,
        ),
    ) as renderer:
        f1 = renderer.capture_fpv(state)
        assert f1 is not None
        assert f1.image.shape == (60, 80)
        assert f1.image.dtype == np.uint8
        assert f1.color_order == "GRAY"

        # Resetting camera RNG reproduces the exact same noisy frame
        assert renderer.fpv_camera is not None
        renderer.fpv_camera.reset(seed=123)
        f2 = renderer.capture_fpv(state)
        assert f2 is not None
        assert np.array_equal(f1.image, f2.image)


def test_headless_and_rendered_modes_produce_identical_physics_trajectory() -> None:
    """PRD Section 32 & Master Prompt Phase 5: renderer must NEVER alter simulated trajectory."""
    sim_headless = SimulationCore.from_project_configs(
        PROJECT_ROOT, vehicle_name="air65_champion", seed=42
    )
    sim_rendered = SimulationCore.from_project_configs(
        PROJECT_ROOT, vehicle_name="air65_champion", seed=42
    )

    init = RigidBodyState.zeros(position_w=(0.0, 0.0, 1.5))
    sim_headless.reset(initial_state=init, seed=42)
    sim_rendered.reset(initial_state=init, seed=42)

    actions = [
        np.array([0.0, 0.0, 0.0, -0.35]),
        np.array([0.3, -0.1, 0.0, -0.30]),
        np.array([0.3, -0.1, 0.15, -0.30]),
        np.array([-0.2, 0.2, 0.0, -0.32]),
        np.array([0.0, 0.0, 0.0, -0.35]),
    ]

    veh_cfg = load_vehicle_config(PROJECT_ROOT / "configs" / "vehicles" / "air65_champion.yaml")
    with Panda3DRenderer(
        sim_rendered.motor_layout,
        vehicle_cfg=veh_cfg,
        config=RendererConfig(
            mode="offscreen",
            enable_fpv_camera=True,
            fpv_camera=FPVCameraConfig(width=96, height=72),
            enable_chase_camera=True,
            chase_width=128,
            chase_height=96,
        ),
    ) as renderer:
        for act in actions:
            res_h = sim_headless.step_action(act)
            res_r = sim_rendered.step_action(act)

            # Render both FPV and chase frames + HUD from read-only snapshot
            fpv = renderer.capture_fpv(res_r.state, res_r.sensor_observation)
            chase = renderer.capture_chase_rgb(res_r.state, res_r.sensor_observation)
            assert fpv is not None and chase is not None

            # Bit-for-bit identical physics & sensor trajectories
            assert np.array_equal(res_h.state.position_w, res_r.state.position_w)
            assert np.array_equal(res_h.state.velocity_w, res_r.state.velocity_w)
            assert np.array_equal(res_h.state.quaternion_wb, res_r.state.quaternion_wb)
            assert np.array_equal(res_h.state.omega_b, res_r.state.omega_b)
            assert np.array_equal(res_h.state.motor_omega_rad_s, res_r.state.motor_omega_rad_s)
            assert res_h.state.battery.soc == res_r.state.battery.soc
            assert np.array_equal(
                res_h.sensor_observation.gyro_rad_s, res_r.sensor_observation.gyro_rad_s
            )
