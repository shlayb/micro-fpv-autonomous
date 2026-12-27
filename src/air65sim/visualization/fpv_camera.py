"""Panda3D offscreen FPV camera and FLU-to-Panda3D camera mount alignment (Phase 5).

Coordinate alignment (PRD Section 17.3 & Section 21):
- Drone root node is built in Body FLU (`+X` Forward, `+Y` Left, `+Z` Up).
- Panda3D `Camera` looks along its local **`+Y`** axis with **`+Z`** Up and **`+X`** Right.
- Mounting the camera as a child of the FLU drone node with `H = -90 deg`, `P = +tilt_deg`, `R = 0 deg`:
  * At `tilt_deg = 0`: camera forward (`+Y_cam`) aligns with FLU `+X` (Forward),
    camera right (`+X_cam`) aligns with FLU `-Y` (Right), camera up (`+Z_cam`) aligns with FLU `+Z` (Up).
  * Positive `tilt_deg > 0` pitches the FPV camera lens UP toward Body `+Z`.
- Lens: a GPU only draws rectilinear images, which cannot hold the C03's 160 deg diagonal fisheye.
  The fisheye is drawn in two passes: the scene through a left and a right perspective view,
  side by side in one texture, then a mesh that bends that texture into the equidistant image.
- Returned frame arrays have documented shape `(H, W, 3)` (`RGB`) or `(H, W)` (`GRAY`),
  `dtype = uint8`, standard top-to-bottom row order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from air65sim.sensors.camera import ColorOrder, FPVCameraConfig


_FISHEYE_MESH_STEP_PX = 4  # mesh cell size; tests check the bend stays within 0.1 px
_FISHEYE_EDGE_MARGIN_PX = 2  # spare source pixels so filtering never reads the other view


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


def _build_mesh(ndc: NDArray[np.float64], uv: NDArray[np.float64]) -> Any:
    """Textured triangle grid in the XZ plane from `(rows, cols, 2)` positions and texture coordinates."""
    from panda3d.core import (
        Geom,
        GeomNode,
        GeomTriangles,
        GeomVertexData,
        GeomVertexFormat,
        GeomVertexWriter,
    )

    vdata = GeomVertexData("fisheye_mesh", GeomVertexFormat.getV3t2(), Geom.UHStatic)
    vertex = GeomVertexWriter(vdata, "vertex")
    texcoord = GeomVertexWriter(vdata, "texcoord")
    for (x, z), (u, v) in zip(ndc.reshape(-1, 2).tolist(), uv.reshape(-1, 2).tolist(), strict=True):
        vertex.addData3(x, 0.0, z)
        texcoord.addData2(u, v)

    rows, cols = ndc.shape[:2]
    tris = GeomTriangles(Geom.UHStatic)
    for r in range(rows - 1):
        for c in range(cols - 1):
            i = r * cols + c
            tris.addVertices(i, i + 1, i + cols)
            tris.addVertices(i + 1, i + cols + 1, i + cols)
    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode("fisheye_mesh")
    node.addGeom(geom)
    return node


@dataclass(frozen=True)
class FisheyeHalf:
    """One half of the fisheye image and the perspective view it is sampled from.

    `ndc` holds mesh points on the output image in [-1, 1] and `tangent` the matching points on
    the source view's image plane at unit distance. Both are `(rows, cols, 2)`, x right, y up.
    """

    yaw_deg: float  # turn of the source view about the camera's up axis, positive to the left
    ndc: NDArray[np.float64]
    tangent: NDArray[np.float64]


def fisheye_halves(config: FPVCameraConfig) -> tuple[FisheyeHalf, FisheyeHalf]:
    """Split the equidistant image into a left and a right half, each seen by its own view."""
    f = config.focal_length_px
    half_w, half_h = 0.5 * config.width, 0.5 * config.height
    cols = max(2, math.ceil(half_w / _FISHEYE_MESH_STEP_PX) + 1)
    rows = max(2, math.ceil(config.height / _FISHEYE_MESH_STEP_PX) + 1)
    halves = []
    for side in (-1.0, 1.0):
        inner_to_outer = np.linspace(0.0, side * half_w, cols)
        x, y = np.meshgrid(np.sort(inner_to_outer), np.linspace(-half_h, half_h, rows))
        r = np.hypot(x, y)
        theta = r / f  # equidistant lens: distance from the centre is proportional to the angle
        sin_over_r = np.divide(np.sin(theta), r, out=np.full_like(r, 1.0 / f), where=r > 0.0)
        right, forward, up = x * sin_over_r, np.cos(theta), y * sin_over_r

        yaw = -side * math.radians(0.25 * config.hfov_deg)
        depth = forward * math.cos(yaw) - right * math.sin(yaw)
        if float(depth.min()) < 0.1:
            raise ValueError(
                f"A {config.width}x{config.height} fisheye image with hfov_deg={config.hfov_deg!r} "
                "is too tall to render."
            )
        tangent = np.stack(
            [(right * math.cos(yaw) + forward * math.sin(yaw)) / depth, up / depth], axis=-1
        )
        ndc = np.stack([x / half_w, y / half_h], axis=-1)
        halves.append(FisheyeHalf(math.degrees(yaw), ndc, tangent))
    return halves[0], halves[1]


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
    ) -> None:
        from panda3d.core import GraphicsOutput

        self.config = config or FPVCameraConfig()
        self._engine = graphics_engine
        self._pipe = graphics_pipe
        self._name = name
        self._scene_cameras: list[Any] = []
        self._scene_buffer: Any = None  # fisheye only: the two perspective views

        # The optical axis. FLU (+X forward, +Y left, +Z up) -> Panda3D (+Y forward, +X right, +Z up)
        self.camera_np = drone_root_np.attachNewNode(f"{name}_mount")
        mx, my, mz = self.config.mount_position_body_m
        self.camera_np.setPos(float(mx), float(my), float(mz))
        self.camera_np.setHpr(-90.0, float(self.config.tilt_deg), 0.0)

        size = (self.config.width, self.config.height)
        if self.config.projection == "rectilinear":
            tangent = 0.5 * np.array(size) / self.config.focal_length_px
            self._buffer, self._texture = self._make_buffer(
                "color", size, GraphicsOutput.RTMCopyRam, sort=-10
            )
            self._add_scene_view(self._buffer, (0.0, 1.0), 0.0, -tangent, tangent)
        else:
            self._init_fisheye(size)

    def _make_buffer(
        self, label: str, size: tuple[int, int], mode: Any, *, sort: int, share_with: Any = None
    ) -> tuple[Any, Any]:
        from panda3d.core import (
            FrameBufferProperties,
            GraphicsOutput,
            GraphicsPipe,
            SamplerState,
            Texture,
            WindowProperties,
        )

        fb_props = FrameBufferProperties()
        fb_props.setRgbColor(True)
        fb_props.setRgbaBits(8, 8, 8, 8)
        fb_props.setDepthBits(24)
        args = [
            self._pipe,
            f"{self._name}_{label}_buffer",
            sort,
            fb_props,
            WindowProperties.size(*size),
            GraphicsPipe.BFRefuseWindow,
        ]
        if share_with is not None:  # same graphics context, so the texture can be read on the GPU
            args += [share_with.getGsg(), share_with]
        buffer = self._engine.makeOutput(*args)
        if buffer is None:
            raise RuntimeError("Failed to create Panda3D offscreen GraphicsBuffer for FPV camera.")

        texture = Texture(f"{self._name}_{label}")
        texture.setWrapU(SamplerState.WM_clamp)
        texture.setWrapV(SamplerState.WM_clamp)
        texture.setMinfilter(SamplerState.FT_linear)
        texture.setMagfilter(SamplerState.FT_linear)
        buffer.addRenderTexture(texture, mode, GraphicsOutput.RTPColor)
        return buffer, texture

    def _add_scene_view(
        self,
        buffer: Any,
        x_range: tuple[float, float],
        yaw_deg: float,
        tangent_min: NDArray[np.float64],
        tangent_max: NDArray[np.float64],
    ) -> None:
        """Draw the scene into a vertical strip of `buffer` through one perspective view."""
        from panda3d.core import Camera, PerspectiveLens

        lens = PerspectiveLens()
        lens.setFilmSize(*(float(v) for v in tangent_max - tangent_min))
        lens.setFilmOffset(*(float(v) for v in 0.5 * (tangent_max + tangent_min)))
        lens.setFocalLength(1.0)
        lens.setNearFar(self.config.near_clip_m, self.config.far_clip_m)
        cam_np = self.camera_np.attachNewNode(Camera(f"{self._name}_cam", lens))
        cam_np.setH(yaw_deg)
        self._scene_cameras.append(cam_np)

        dr = buffer.makeDisplayRegion(*x_range, 0.0, 1.0)
        dr.setCamera(cam_np)
        dr.setClearColorActive(True)
        dr.setClearColor(self.config.sky_color_rgba)
        dr.setClearDepthActive(True)

    def _init_fisheye(self, size: tuple[int, int]) -> None:
        from panda3d.core import Camera, GraphicsOutput, NodePath, OrthographicLens, TextureStage

        halves = fisheye_halves(self.config)
        # Give the source views at least one pixel per output pixel wherever the bend is tightest
        spacing = min(
            float(np.linalg.norm(np.diff(h.tangent, axis=axis), axis=-1).min())
            / float(np.abs(np.diff(h.ndc, axis=axis) * 0.5 * np.array(size)).max())
            for h in halves
            for axis in (0, 1)
        )
        margin = _FISHEYE_EDGE_MARGIN_PX * spacing
        bounds = [
            (h.tangent.min(axis=(0, 1)) - margin, h.tangent.max(axis=(0, 1)) + margin)
            for h in halves
        ]
        view_w, view_h = (math.ceil(v) for v in (bounds[0][1] - bounds[0][0]) / spacing)

        self._scene_buffer, scene_tex = self._make_buffer(
            "scene", (2 * view_w, view_h), GraphicsOutput.RTMBindOrCopy, sort=-11
        )
        for i, (half, (lo, hi)) in enumerate(zip(halves, bounds, strict=True)):
            self._add_scene_view(self._scene_buffer, (0.5 * i, 0.5 * (i + 1)), half.yaw_deg, lo, hi)
        # Panda3D may pad the texture to a power of two; only a first render settles its layout
        self._engine.renderFrame()
        self._buffer, self._texture = self._make_buffer(
            "color", size, GraphicsOutput.RTMCopyRam, sort=-10, share_with=self._scene_buffer
        )

        self._mesh_root = NodePath(f"{self._name}_fisheye")
        self._mesh_root.setTexture(scene_tex)
        self._mesh_root.setTexScale(TextureStage.getDefault(), scene_tex.getTexScale())
        self._mesh_root.setDepthTest(False)
        self._mesh_root.setDepthWrite(False)
        self._mesh_root.setTwoSided(True)
        for i, (half, (lo, hi)) in enumerate(zip(halves, bounds, strict=True)):
            uv = (half.tangent - lo) / (hi - lo)
            uv[..., 0] = 0.5 * (uv[..., 0] + i)
            self._mesh_root.attachNewNode(_build_mesh(half.ndc, uv))

        lens = OrthographicLens()
        lens.setFilmSize(2.0, 2.0)
        lens.setNearFar(-1.0, 1.0)
        mesh_cam = self._mesh_root.attachNewNode(Camera(f"{self._name}_mesh_cam", lens))
        self._buffer.makeDisplayRegion().setCamera(mesh_cam)

    def set_camera_mask(self, mask: Any) -> None:
        """Limit which scene nodes this camera sees."""
        for cam_np in self._scene_cameras:
            cam_np.node().setCameraMask(mask)

    @property
    def texture(self) -> Any:
        """The finished camera picture as a Panda3D texture."""
        return self._texture

    def set_active(self, active: bool) -> None:
        """Pause or resume drawing, for a view that is not on screen."""
        for buffer in (self._buffer, self._scene_buffer):
            if buffer is not None:
                buffer.setActive(active)

    def capture(self) -> NDArray[np.uint8]:
        """Render the current scene graph into RAM and return `(H, W, 3)` RGB or `(H, W)` GRAY uint8."""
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
        for buffer in (self._buffer, self._scene_buffer):
            if buffer is not None:
                self._engine.removeWindow(buffer)
        self._buffer = self._scene_buffer = None
