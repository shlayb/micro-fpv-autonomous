"""Read-only Panda3D visualization renderer (Phase 5).

Implements PRD Section 16, Section 21, and Section 32:
- `Panda3DRenderer` is a strictly **read-only** consumer of immutable `RigidBodyState`
  snapshots; it NEVER writes back to `SimulationCore` or alters physics state.
- Supports three explicit modes:
  * `"disabled"`: pure no-op headless mode (zero Panda3D import/overhead).
  * `"offscreen"`: headless Panda3D offscreen `GraphicsEngine` rendering (no GUI
    window required; supports FPV camera and external chase-camera frame capture).
  * `"window"`: interactive Panda3D window (optional display mode).
- Clean context-manager teardown via `close()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from air65sim.core.state import RigidBodyState
from air65sim.physics.arena import DEFAULT_ARENA, ArenaSpec
from air65sim.physics.propeller import QuadXMotorLayout
from air65sim.sensors.camera import CameraFrame, VirtualFPVCamera
from air65sim.sensors.imu import SensorObservation
from air65sim.utils.config import VehicleConfig
from air65sim.visualization.cad_air65 import AirframeModel, build_air65_airframe
from air65sim.visualization.fpv_camera import (
    FPVCameraConfig,
    Panda3DFPVCamera,
    extract_rgb_from_texture,
)
from air65sim.visualization.hud import TelemetryHUD
from air65sim.visualization.procedural_air65 import Air65VisualRig
from air65sim.visualization.scene import build_engineering_arena

RenderMode = Literal["disabled", "offscreen", "window"]

_PRC_CONFIGURED: bool = False


def _configure_panda_prc() -> None:
    """Configure Panda3D PRC variables once before initializing any pipe/engine."""
    global _PRC_CONFIGURED
    if _PRC_CONFIGURED:
        return
    from panda3d.core import loadPrcFileData

    loadPrcFileData(
        "air65sim_prc",
        "\n".join(
            [
                "audio-library-name null",
                "notify-level-glgsg warning",
                "notify-level-display warning",
                "sync-video #f",
            ]
        ),
    )
    _PRC_CONFIGURED = True


@dataclass(frozen=True)
class RendererConfig:
    """Configuration for `Panda3DRenderer`."""

    mode: RenderMode = "offscreen"
    render_fps: float = 60.0
    arena: ArenaSpec = DEFAULT_ARENA
    show_net: bool = True  # the net on the open west side is planned, not installed yet
    enable_fpv_camera: bool = True
    fpv_camera: FPVCameraConfig = field(default_factory=FPVCameraConfig)
    enable_chase_camera: bool = False
    chase_width: int = 320
    chase_height: int = 240
    chase_offset_world_m: tuple[float, float, float] = (-0.28, -0.22, 0.14)
    fpv_noise_std_u8: float = 0.0
    camera_seed: int = 0
    # "cad" draws the Air65 II Racing CAD model. Trained policies expect "procedural".
    airframe: AirframeModel = "procedural"


class Panda3DRenderer:
    """Read-only Panda3D renderer for Air65 II physics snapshots."""

    def __init__(
        self,
        layout: QuadXMotorLayout,
        *,
        vehicle_cfg: VehicleConfig | None = None,
        config: RendererConfig | None = None,
    ) -> None:
        self.layout = layout
        self.vehicle_cfg = vehicle_cfg
        self.config = config or RendererConfig()

        self._engine: Any = None
        self._pipe: Any = None
        self._render_np: Any = None
        self._arena_np: Any = None
        self._rig: Air65VisualRig | None = None
        self._fpv_backend: Panda3DFPVCamera | None = None
        self._fpv_sensor: VirtualFPVCamera | None = None
        self._chase_buffer: Any = None
        self._chase_tex: Any = None
        self._chase_cam_np: Any = None
        self._window: Any = None
        self._hud = TelemetryHUD(aspect2d=None)
        self._closed: bool = False
        self._last_render_time_s: float | None = None

        if self.config.mode != "disabled":
            self._init_panda3d()

    def _init_panda3d(self) -> None:
        _configure_panda_prc()
        from panda3d.core import (
            Camera,
            FrameBufferProperties,
            GraphicsEngine,
            GraphicsOutput,
            GraphicsPipe,
            GraphicsPipeSelection,
            NodePath,
            PerspectiveLens,
            Texture,
            WindowProperties,
        )

        self._pipe = GraphicsPipeSelection.getGlobalPtr().makeDefaultPipe()
        if self._pipe is None:
            raise RuntimeError("Panda3D failed to create a default GraphicsPipe.")
        self._engine = GraphicsEngine.getGlobalPtr()

        self._render_np = NodePath("air65_render_root")
        arena_kwargs: dict[str, Any] = {
            "fog_color": self.config.fpv_camera.sky_color_rgba[:3],
            "arena": self.config.arena,
            "show_net": self.config.show_net,
        }
        self._arena_np = build_engineering_arena(self._render_np, **arena_kwargs)
        self._rig = build_air65_airframe(
            self._render_np, self.layout, self.vehicle_cfg, airframe=self.config.airframe
        )

        if self.config.enable_fpv_camera:
            self._fpv_backend = Panda3DFPVCamera(
                graphics_engine=self._engine,
                graphics_pipe=self._pipe,
                drone_root_np=self._rig.root_np,
                config=self.config.fpv_camera,
            )
            self._fpv_sensor = VirtualFPVCamera(
                self._fpv_backend,
                noise_std_u8=self.config.fpv_noise_std_u8,
                seed=self.config.camera_seed,
            )

        if self.config.enable_chase_camera or self.config.mode == "window":
            fb_props = FrameBufferProperties()
            fb_props.setRgbColor(True)
            fb_props.setRgbaBits(8, 8, 8, 8)
            fb_props.setDepthBits(24)
            win_props = WindowProperties.size(self.config.chase_width, self.config.chase_height)
            flags = (
                GraphicsPipe.BFRequireWindow
                if self.config.mode == "window"
                else GraphicsPipe.BFRefuseWindow
            )
            self._chase_buffer = self._engine.makeOutput(
                self._pipe,
                "air65_chase_view",
                0,
                fb_props,
                win_props,
                flags,
            )
            if self._chase_buffer is None:
                raise RuntimeError("Panda3D failed to create chase view output.")

            if self.config.mode == "offscreen":
                self._chase_tex = Texture("air65_chase_color")
                self._chase_buffer.addRenderTexture(
                    self._chase_tex,
                    GraphicsOutput.RTMCopyRam,
                    GraphicsOutput.RTPColor,
                )

            lens = PerspectiveLens()
            lens.setFov(60.0)
            lens.setAspectRatio(float(self.config.chase_width) / float(self.config.chase_height))
            lens.setNearFar(0.01, 100.0)
            cam = Camera("chase_cam", lens)
            self._chase_cam_np = self._render_np.attachNewNode(cam)

            dr = self._chase_buffer.makeDisplayRegion()
            dr.setCamera(self._chase_cam_np)
            dr.setClearColorActive(True)
            dr.setClearColor((0.65, 0.78, 0.92, 1.0))
            dr.setClearDepthActive(True)

    @property
    def is_enabled(self) -> bool:
        return self.config.mode != "disabled" and (not self._closed)

    @property
    def visual_rig(self) -> Air65VisualRig | None:
        return self._rig

    @property
    def fpv_camera(self) -> VirtualFPVCamera | None:
        return self._fpv_sensor

    @property
    def hud_text(self) -> str:
        return self._hud.last_text

    def sync_state(
        self,
        state: RigidBodyState,
        sensor_obs: SensorObservation | None = None,
    ) -> None:
        """Read-only synchronization of Panda3D scene pose, prop animation, and HUD."""
        self._hud.update(state, sensor_obs)
        if not self.is_enabled or self._rig is None:
            return

        if self._last_render_time_s is None:
            dt_render = 0.0
        else:
            dt_render = max(0.0, state.time_s - self._last_render_time_s)
        self._last_render_time_s = state.time_s

        self._rig.update_from_state(state, dt_render_s=dt_render)

        if self._chase_cam_np is not None:
            from panda3d.core import LPoint3f

            p = state.position_w
            ox, oy, oz = self.config.chase_offset_world_m
            self._chase_cam_np.setPos(float(p[0] + ox), float(p[1] + oy), float(p[2] + oz))
            self._chase_cam_np.lookAt(LPoint3f(float(p[0]), float(p[1]), float(p[2])))

    def capture_fpv(self, state: RigidBodyState, sensor_obs: SensorObservation | None = None) -> CameraFrame | None:
        """Synchronize pose (read-only) and capture one virtual FPV camera frame."""
        self.sync_state(state, sensor_obs)
        if not self.is_enabled or self._fpv_sensor is None:
            return None
        return self._fpv_sensor.capture(state.time_s)

    def capture_chase_rgb(
        self,
        state: RigidBodyState,
        sensor_obs: SensorObservation | None = None,
    ) -> NDArray[np.uint8] | None:
        """Synchronize pose (read-only) and capture an offscreen third-person RGB frame."""
        self.sync_state(state, sensor_obs)
        if not self.is_enabled or self._chase_tex is None or self._engine is None:
            return None
        self._engine.renderFrame()
        return extract_rgb_from_texture(
            self._chase_tex, self.config.chase_width, self.config.chase_height
        )

    def render_window_frame(
        self,
        state: RigidBodyState,
        sensor_obs: SensorObservation | None = None,
    ) -> None:
        """Advance interactive window display frame without touching simulation state."""
        self.sync_state(state, sensor_obs)
        if self.is_enabled and self._engine is not None:
            self._engine.renderFrame()

    def update_gate_poses(self, gates: tuple[Any, ...]) -> None:
        """Synchronize 3D Panda3D gate node poses `(center_xy, heading_deg)` with physics specs."""
        if not self.is_enabled or self._arena_np is None:
            return
        for g in gates:
            np_gate = self._arena_np.find(f"**/{g.name}")
            if not np_gate.isEmpty():
                np_gate.setPos(float(g.center_xy[0]), float(g.center_xy[1]), 0.0)
                np_gate.setH(float(g.heading_deg))

    def close(self) -> None:
        """Release Panda3D offscreen buffers and scene-graph resources cleanly."""
        if self._closed:
            return
        self._closed = True
        self._hud.destroy()
        if self._fpv_backend is not None:
            self._fpv_backend.close()
            self._fpv_backend = None
        if self._chase_buffer is not None and self._engine is not None:
            self._engine.removeWindow(self._chase_buffer)
            self._chase_buffer = None
        if self._render_np is not None:
            self._render_np.removeNode()
            self._render_np = None
        self._rig = None

    def __enter__(self) -> Panda3DRenderer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
