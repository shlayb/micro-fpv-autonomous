"""Optional Panda3D 3D visualization, procedural and CAD Air65 rigs, FPV camera, and HUD (Phase 5)."""

from air65sim.visualization.cad_air65 import (
    AirframeModel,
    build_air65_airframe,
    build_cad_air65,
)
from air65sim.visualization.fpv_camera import (
    ColorOrder,
    FPVCameraConfig,
    Panda3DFPVCamera,
)
from air65sim.visualization.hud import EngineeringCockpitHUD, TelemetryHUD, format_hud_text
from air65sim.visualization.procedural_air65 import Air65VisualRig, build_procedural_air65
from air65sim.visualization.renderer import Panda3DRenderer, RendererConfig, RenderMode
from air65sim.visualization.scene import build_engineering_arena

__all__ = [
    "Air65VisualRig",
    "AirframeModel",
    "ColorOrder",
    "EngineeringCockpitHUD",
    "FPVCameraConfig",
    "Panda3DFPVCamera",
    "Panda3DRenderer",
    "RenderMode",
    "RendererConfig",
    "TelemetryHUD",
    "build_air65_airframe",
    "build_cad_air65",
    "build_engineering_arena",
    "build_procedural_air65",
    "format_hud_text",
]
