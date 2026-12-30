"""Panda3D offscreen FPV camera and FLU-to-Panda3D camera mount alignment (Phase 5).

Coordinate alignment (PRD Section 17.3 & Section 21):
- Drone root node is built in Body FLU (`+X` Forward, `+Y` Left, `+Z` Up).
- Panda3D `Camera` looks along its local **`+Y`** axis with **`+Z`** Up and **`+X`** Right.
- Mounting the camera as a child of the FLU drone node with `H = -90 deg`, `P = +tilt_deg`, `R = 0 deg`:
  * At `tilt_deg = 0`: camera forward (`+Y_cam`) aligns with FLU `+X` (Forward),
    camera right (`+X_cam`) aligns with FLU `-Y` (Right), camera up (`+Z_cam`) aligns with FLU `+Z` (Up).
  * Positive `tilt_deg > 0` pitches the FPV camera lens UP toward Body `+Z`.
- Returned frame arrays have documented shape `(H, W, 3)` (`RGB`) or `(H, W)` (`GRAY`),
  `dtype = uint8`, standard top-to-bottom row order.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from air65sim.sensors.camera import ColorOrder, FPVCameraConfig


def extract_rgb_from_texture(texture: Any, width: int, height: int) -> NDArray[np.uint8]:
    """Read an offscreen Panda3D `Texture` into a top-to-bottom `(H, W, 3)` uint8 RGB array."""
    raw = texture.getRamImageAs("RGB")
    buf = np.frombuffer(raw, dtype=np.uint8)
    expected = width * height * 3
    if buf.size != expected:
        raise RuntimeError(
            f"Unexpected Panda3D texture buffer size: got {buf.size}, expected {expected}."
        )
    # Panda3D stores OpenGL textures bottom-up; flip vertically to standard image order
    img = buf.reshape((height, width, 3))[::-1, :, :].copy()
    return img


class Panda3DFPVCamera:
    """Offscreen Panda3D camera mounted to the procedural Air65 FLU node."""

    def __init__(
        self,
        *,
        graphics_engine: Any,
        graphics_pipe: Any,
        drone_root_np: Any,
        config: FPVCameraConfig | None = None,
        name: str = "air65_fpv",
        alone: bool = False,
    ) -> None:
        from panda3d.core import (
            Camera,
            FrameBufferProperties,
            GraphicsOutput,
            GraphicsPipe,
            PerspectiveLens,
            Texture,
            WindowProperties,
        )

        self.config = config or FPVCameraConfig()
        self._engine = graphics_engine
        self._name = name
        self._alone = bool(alone)  # render only on `capture`, and nothing else then

        fb_props = FrameBufferProperties()
        fb_props.setRgbColor(True)
        fb_props.setRgbaBits(8, 8, 8, 8)
        fb_props.setDepthBits(24)

        win_props = WindowProperties.size(self.config.width, self.config.height)
        self._buffer = self._engine.makeOutput(
            graphics_pipe,
            f"{name}_buffer",
            -10,
            fb_props,
            win_props,
            GraphicsPipe.BFRefuseWindow,
        )
        if self._buffer is None:
            raise RuntimeError("Failed to create Panda3D offscreen GraphicsBuffer for FPV camera.")

        self._texture = Texture(f"{name}_color")
        self._buffer.addRenderTexture(
            self._texture,
            GraphicsOutput.RTMCopyRam,
            GraphicsOutput.RTPColor,
        )

        lens = PerspectiveLens()
        lens.setFov(self.config.hfov_deg)
        lens.setAspectRatio(float(self.config.width) / float(self.config.height))
        lens.setNearFar(self.config.near_clip_m, self.config.far_clip_m)

        cam = Camera(f"{name}_cam", lens)
        self.camera_np = drone_root_np.attachNewNode(cam)
        mx, my, mz = self.config.mount_position_body_m
        self.camera_np.setPos(float(mx), float(my), float(mz))
        # FLU (+X forward, +Y left, +Z up) -> Panda3D cam (+Y forward, +X right, +Z up)
        self.camera_np.setHpr(-90.0, float(self.config.tilt_deg), 0.0)

        self._buffer.setActive(not self._alone)
        dr = self._buffer.makeDisplayRegion()
        dr.setCamera(self.camera_np)
        dr.setClearColorActive(True)
        dr.setClearColor(self.config.sky_color_rgba)
        dr.setClearDepthActive(True)

    def _render_alone(self) -> None:
        """Draw this small picture only.

        Otherwise the engine would redraw the viewer's window (and wait for the monitor) for
        every camera frame, and this camera for every window frame.
        """
        windows = [self._engine.getWindow(i) for i in range(self._engine.getNumWindows())]
        others = [w for w in windows if w != self._buffer and w.isActive()]
        for window in others:
            window.setActive(False)
        self._buffer.setActive(True)
        try:
            self._engine.renderFrame()
        finally:
            self._buffer.setActive(False)
            for window in others:
                window.setActive(True)

    def capture(self) -> NDArray[np.uint8]:
        """Render the current scene graph into RAM and return `(H, W, 3)` RGB or `(H, W)` GRAY uint8."""
        if self._alone:
            self._render_alone()
        else:
            self._engine.renderFrame()
        rgb = extract_rgb_from_texture(self._texture, self.config.width, self.config.height)
        if self.config.color_order == "GRAY":
            # Standard Rec.601 luminance weights
            gray = (
                0.299 * rgb[:, :, 0].astype(np.float32)
                + 0.587 * rgb[:, :, 1].astype(np.float32)
                + 0.114 * rgb[:, :, 2].astype(np.float32)
            )
            return np.clip(np.round(gray), 0, 255).astype(np.uint8)
        return rgb

    def close(self) -> None:
        if self._buffer is not None:
            self._engine.removeWindow(self._buffer)
            self._buffer = None
