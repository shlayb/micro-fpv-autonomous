"""Batched FPV camera that renders only what `HSVContourGateDetector` thresholds.

The detector never looks at an image beyond its binary "gate colored" mask, so this module
ray-casts the race gates of every environment in one Warp kernel, shades them like the Panda3D
scene (`visualization/scene.py`), and applies the detector's HSV thresholds on the device. The
masks then go through the detector's own contour code (`HSVContourGateDetector.detect_mask`).

The drone's own translucent ducts are gate colored too. The detector masks them out except for a
rim a few pixels high, which is drawn here: the walls always count as gate colored, and the top
face is blended with what lies behind it. Analog interference bands are not modeled.
`tests/test_warp_race_env.py` compares the result with Panda3D frames.
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp
from numpy.typing import NDArray

from air65sim.gpu.device import run_sharded
from air65sim.perception.gate_detector import HSVGateDetectorConfig
from air65sim.physics.arena import (
    CEILING_COLOR,
    DEFAULT_ARENA,
    FLOOR_COLOR,
    GLASS_COLOR,
    OFFICE_WALL_COLOR,
    OFFICE_WALL_HEIGHT_M,
    PVC_COLOR,
    WALL_COLOR,
    WINDOW_CENTERS_X_M,
    WINDOW_HEIGHT_M,
    WINDOW_SILL_M,
    WINDOW_WIDTH_M,
    ArenaSpec,
)
from air65sim.physics.obstacles import GateObstacleSpec
from air65sim.physics.propeller import QuadXMotorLayout
from air65sim.sensors.camera import FPVCameraConfig

wp.set_module_options({"enable_backward": False})

# Colors and lights of visualization/scene.py
_FRAME_COLOR = wp.constant(wp.vec3f(0.22, 0.74, 0.97))
_AMBIENT = wp.constant(wp.vec3f(0.40, 0.44, 0.50))
_SUN_COLOR = wp.constant(wp.vec3f(0.92, 0.90, 0.86))
_RIM_COLOR = wp.constant(wp.vec3f(0.28, 0.38, 0.52))
_SUN_DIR = (-1.2, -1.6, -2.8)
_RIM_DIR = (1.5, 1.2, -1.0)
_FOG_DENSITY = 0.032
# Upper outer edge of the duct ring of visualization/procedural_air65.py, relative to its motor
_DUCT_RADIUS_M, _DUCT_BOTTOM_M, _DUCT_TOP_M = 0.0172, -0.0044, 0.0043
_DUCT_INNER_RADIUS_M = 0.01655
_DUCT_COLOR = wp.constant(wp.vec3f(0.31, 0.72, 0.99))
_DUCT_ALPHA = 0.66
# Backgrounds behind the rim that are never gate colored themselves. Pipes, beams, the lamp, the
# door and the net are left out: they hardly change the blended color.
_FLOOR_COLOR = wp.constant(wp.vec3f(*FLOOR_COLOR))
_CEILING_COLOR = wp.constant(wp.vec3f(*CEILING_COLOR))
_WALL_COLOR = wp.constant(wp.vec3f(*WALL_COLOR))
_OFFICE_COLOR = wp.constant(wp.vec3f(*OFFICE_WALL_COLOR))
_GLASS_COLOR = wp.constant(wp.vec3f(*GLASS_COLOR))
_LEG_COLOR = wp.constant(wp.vec3f(*PVC_COLOR))
_OFFICE_HEIGHT = float(OFFICE_WALL_HEIGHT_M)
_WINDOW_X = wp.constant(wp.vec2f(*WINDOW_CENTERS_X_M))
_WINDOW_HALF_W, _WINDOW_LO = 0.5 * WINDOW_WIDTH_M, float(WINDOW_SILL_M)
_WINDOW_HI = WINDOW_SILL_M + WINDOW_HEIGHT_M

# x, y, cos(heading), sin(heading), half outer, border, half depth, bottom z, leg r, leg inset,
# half foot length
GATE_FIELDS = 11


@wp.struct
class _Scene:
    mount: wp.vec3f
    tilt_cos: wp.float32
    tilt_sin: wp.float32
    focal_px: wp.float32
    width: wp.int32
    height: wp.int32
    near: wp.float32
    sky: wp.vec3f
    sun_dir: wp.vec3f
    rim_dir: wp.vec3f
    room_lo: wp.vec3f
    room_hi: wp.vec3f
    hsv_lo: wp.vec3f
    hsv_hi: wp.vec3f


@wp.struct
class _Hit:
    t: wp.float32
    kind: wp.int32  # 0 none, 1 frame color, 3 other (never gate colored)
    normal: wp.vec3f


def _to_vec3(values: tuple[float, ...]) -> wp.vec3f:
    return wp.vec3f(float(values[0]), float(values[1]), float(values[2]))


def _unit(values: tuple[float, float, float]) -> wp.vec3f:
    n = math.sqrt(sum(v * v for v in values))
    return _to_vec3(tuple(v / n for v in values))


@wp.func
def _box_entry(o: wp.vec3f, inv_d: wp.vec3f, lo: wp.vec3f, hi: wp.vec3f) -> wp.vec2f:
    """Ray/box slab test: `(entry distance, entry axis)`, or `(-1, 0)` for a miss."""
    a = wp.cw_mul(lo - o, inv_d)
    b = wp.cw_mul(hi - o, inv_d)
    near = wp.min(a, b)
    far = wp.max(a, b)
    t0 = wp.max(near[0], wp.max(near[1], near[2]))
    t1 = wp.min(far[0], wp.min(far[1], far[2]))
    if t1 < t0:
        return wp.vec2f(-1.0, 0.0)
    if near[0] == t0:
        return wp.vec2f(t0, 0.0)
    if near[1] == t0:
        return wp.vec2f(t0, 1.0)
    return wp.vec2f(t0, 2.0)


@wp.func
def _axis_normal(axis: wp.float32, d: wp.vec3f) -> wp.vec3f:
    if axis == 0.0:
        return wp.vec3f(-wp.sign(d[0]), 0.0, 0.0)
    if axis == 1.0:
        return wp.vec3f(0.0, -wp.sign(d[1]), 0.0)
    return wp.vec3f(0.0, 0.0, -wp.sign(d[2]))


@wp.func
def _safe_inverse(d: wp.vec3f) -> wp.vec3f:
    x = wp.where(wp.abs(d[0]) < 1.0e-9, 1.0e-9, d[0])
    y = wp.where(wp.abs(d[1]) < 1.0e-9, 1.0e-9, d[1])
    z = wp.where(wp.abs(d[2]) < 1.0e-9, 1.0e-9, d[2])
    return wp.vec3f(1.0 / x, 1.0 / y, 1.0 / z)


@wp.func
def _cast_box(
    hit: _Hit, o: wp.vec3f, d: wp.vec3f, inv_d: wp.vec3f, lo: wp.vec3f, hi: wp.vec3f,
    t_min: wp.float32, kind: wp.int32,
) -> _Hit:  # fmt: skip
    e = _box_entry(o, inv_d, lo, hi)
    if e[0] > t_min and e[0] < hit.t:
        closer = _Hit()
        closer.t = e[0]
        closer.kind = kind
        closer.normal = _axis_normal(e[1], d)
        return closer
    return hit


@wp.func
def _cast_leg(
    hit: _Hit, o: wp.vec3f, d: wp.vec3f, cx: wp.float32, radius: wp.float32, top: wp.float32,
    t_min: wp.float32,
) -> _Hit:  # fmt: skip
    ox = o[0] - cx
    a = d[0] * d[0] + d[1] * d[1]
    b = ox * d[0] + o[1] * d[1]
    c = ox * ox + o[1] * o[1] - radius * radius
    disc = b * b - a * c
    if disc <= 0.0 or a < 1.0e-12:
        return hit
    t = (-b - wp.sqrt(disc)) / a
    z = o[2] + t * d[2]
    if t > t_min and t < hit.t and z >= 0.0 and z <= top:
        closer = _Hit()
        closer.t = t
        closer.kind = 3
        closer.normal = wp.vec3f((ox + t * d[0]) / radius, (o[1] + t * d[1]) / radius, 0.0)
        return closer
    return hit


@wp.func
def _room_color(p: wp.vec3f, axis: wp.int32, d: wp.vec3f) -> wp.vec3f:
    """Surface color of the room at `p`, where a ray along `d` leaves it through `axis`."""
    if axis == 2:
        if d[2] < 0.0:
            return wp.vec3f(_FLOOR_COLOR)
        return wp.vec3f(_CEILING_COLOR)
    if axis == 1 and d[1] < 0.0 and p[2] < _OFFICE_HEIGHT:
        if p[2] > _WINDOW_LO and p[2] < _WINDOW_HI:
            offset = wp.min(wp.abs(p[0] - _WINDOW_X[0]), wp.abs(p[0] - _WINDOW_X[1]))
            if offset < _WINDOW_HALF_W:
                return wp.vec3f(_GLASS_COLOR)
        return wp.vec3f(_OFFICE_COLOR)
    return wp.vec3f(_WALL_COLOR)


@wp.func
def _is_gate_colored(rgb: wp.vec3f, scene: _Scene) -> wp.bool:
    """OpenCV 8-bit `cvtColor(RGB2HSV)` followed by `inRange`; `rgb` holds integers 0..255."""
    v = wp.max(rgb[0], wp.max(rgb[1], rgb[2]))
    delta = v - wp.min(rgb[0], wp.min(rgb[1], rgb[2]))
    if v <= 0.0 or delta <= 0.0:
        return False
    s = wp.floor(255.0 * delta / v + 0.5)
    h = 0.0
    if v == rgb[0]:
        h = 30.0 * (rgb[1] - rgb[2]) / delta
    elif v == rgb[1]:
        h = 60.0 + 30.0 * (rgb[2] - rgb[0]) / delta
    else:
        h = 120.0 + 30.0 * (rgb[0] - rgb[1]) / delta
    if h < 0.0:
        h = h + 180.0
    h = wp.floor(h + 0.5)
    return (
        h >= scene.hsv_lo[0] and h <= scene.hsv_hi[0]
        and s >= scene.hsv_lo[1] and s <= scene.hsv_hi[1]
        and v >= scene.hsv_lo[2] and v <= scene.hsv_hi[2]
    )  # fmt: skip


@wp.func
def _light(normal: wp.vec3f, scene: _Scene) -> wp.vec3f:
    sun = wp.max(0.0, -wp.dot(normal, scene.sun_dir))
    rim = wp.max(0.0, -wp.dot(normal, scene.rim_dir))
    return _AMBIENT + _SUN_COLOR * sun + _RIM_COLOR * rim


@wp.kernel
def _render_gate_masks(
    scene: _Scene,
    position: wp.array(dtype=wp.vec3f),
    quat_xyzw: wp.array(dtype=wp.quatf),
    gates: wp.array(dtype=wp.float32, ndim=3),
    noise_std: wp.array(dtype=wp.float32),
    brightness: wp.array(dtype=wp.float32),
    scanline: wp.array(dtype=wp.float32),
    seed: wp.int32,
    ducts: wp.array(dtype=wp.uint8, ndim=2),
    mask: wp.array(dtype=wp.uint8, ndim=3),
):
    env, row, col = wp.tid()
    duct = ducts[row, col]
    if duct == wp.uint8(1):
        mask[env, row, col] = wp.uint8(255)
        return
    q = quat_xyzw[env]
    o = position[env] + wp.quat_rotate(q, scene.mount)
    # Pixel center in the camera frame (x right, y forward, z up), then tilted into Body FLU
    cx = (float(col) + 0.5 - 0.5 * float(scene.width)) / scene.focal_px
    cz = (0.5 * float(scene.height) - float(row) - 0.5) / scene.focal_px
    d = wp.quat_rotate(
        q,
        wp.vec3f(
            scene.tilt_cos - cz * scene.tilt_sin, -cx, scene.tilt_sin + cz * scene.tilt_cos
        ),
    )
    # `d` has unit length along the optical axis, so ray distances are eye-space depths.

    hit = _Hit()
    hit.t = 1.0e6
    for g in range(gates.shape[1]):
        c = gates[env, g, 2]
        s = gates[env, g, 3]
        dx = o[0] - gates[env, g, 0]
        dy = o[1] - gates[env, g, 1]
        lo_ = wp.vec3f(c * dx + s * dy, -s * dx + c * dy, o[2])
        ld = wp.vec3f(c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2])
        inv = _safe_inverse(ld)
        half = gates[env, g, 4]
        border = gates[env, g, 5]
        depth = gates[env, g, 6]
        bottom = gates[env, g, 7]
        leg = gates[env, g, 8]
        leg_x = half - gates[env, g, 9]
        foot = gates[env, g, 10]
        top = bottom + 2.0 * half
        inner = half - border
        reach = wp.max(depth, wp.max(leg, foot))
        around = _box_entry(lo_, inv, wp.vec3f(-half, -reach, 0.0), wp.vec3f(half, reach, top))
        if around[0] == -1.0 or around[0] > hit.t:
            continue
        before = hit.t
        hit = _cast_box(
            hit, lo_, ld, inv,
            wp.vec3f(-half, -depth, top - border), wp.vec3f(half, depth, top), scene.near, 1,
        )  # fmt: skip
        hit = _cast_box(
            hit, lo_, ld, inv,
            wp.vec3f(-half, -depth, bottom), wp.vec3f(half, depth, bottom + border), scene.near, 1,
        )  # fmt: skip
        hit = _cast_box(
            hit, lo_, ld, inv,
            wp.vec3f(-half, -depth, bottom + border), wp.vec3f(-inner, depth, top - border),
            scene.near, 1,
        )  # fmt: skip
        hit = _cast_box(
            hit, lo_, ld, inv,
            wp.vec3f(inner, -depth, bottom + border), wp.vec3f(half, depth, top - border),
            scene.near, 1,
        )  # fmt: skip
        hit = _cast_leg(hit, lo_, ld, -leg_x, leg, bottom, scene.near)
        hit = _cast_leg(hit, lo_, ld, leg_x, leg, bottom, scene.near)
        if foot > 0.0:
            hit = _cast_box(
                hit, lo_, ld, inv,
                wp.vec3f(-leg_x - leg, -foot, 0.0), wp.vec3f(-leg_x + leg, foot, 2.0 * leg),
                scene.near, 3,
            )  # fmt: skip
            hit = _cast_box(
                hit, lo_, ld, inv,
                wp.vec3f(leg_x - leg, -foot, 0.0), wp.vec3f(leg_x + leg, foot, 2.0 * leg),
                scene.near, 3,
            )  # fmt: skip
        if hit.t < before:
            n = hit.normal
            hit.normal = wp.vec3f(c * n[0] - s * n[1], s * n[0] + c * n[1], n[2])

    value = wp.uint8(0)
    if hit.kind == 1 or duct == wp.uint8(2):
        base = wp.vec3f(_FRAME_COLOR)
        if hit.kind == 3:
            base = wp.vec3f(_LEG_COLOR)
        elif hit.kind == 0:
            inv_d = _safe_inverse(d)
            far = wp.max(
                wp.cw_mul(scene.room_lo - o, inv_d), wp.cw_mul(scene.room_hi - o, inv_d)
            )
            axis = 2
            if far[0] < far[1] and far[0] < far[2]:
                axis = 0
            elif far[1] < far[2]:
                axis = 1
            if axis != 0 or d[0] > 0.0:  # the west side is open: nothing but fog behind the net
                hit.t = far[axis]
                hit.normal = _axis_normal(float(axis), d)
                base = _room_color(o + d * hit.t, axis, d)
        lit = wp.min(wp.cw_mul(base, _light(hit.normal, scene)), wp.vec3f(1.0, 1.0, 1.0))
        fog = wp.exp(-_FOG_DENSITY * hit.t)
        color = lit * fog + scene.sky * (1.0 - fog)
        if duct == wp.uint8(2):
            body_up = wp.quat_rotate(q, wp.vec3f(0.0, 0.0, 1.0))
            rim_lit = wp.cw_mul(_DUCT_COLOR, _light(body_up, scene))
            rim_lit = wp.min(rim_lit, wp.vec3f(1.0, 1.0, 1.0))
            color = rim_lit * _DUCT_ALPHA + color * (1.0 - _DUCT_ALPHA)
        rgb = color * 255.0
        rgb = wp.vec3f(wp.floor(rgb[0] + 0.5), wp.floor(rgb[1] + 0.5), wp.floor(rgb[2] + 0.5))
        # Analog video effects, in the order of communication/video/image_effects.py
        std = noise_std[env]
        gain = 1.0
        if row % 2 == 1:
            gain = scanline[env]
        if std > 0.0 or brightness[env] != 0.0 or gain != 1.0:
            rng = wp.rand_init(seed, (env * scene.height + row) * scene.width + col)
            n0 = wp.randn(rng)
            n1 = wp.randn(rng)
            n2 = wp.randn(rng)
            b = brightness[env]
            rgb = (rgb + wp.vec3f(b + std * n0, b + std * n1, b + std * n2)) * gain
            rgb = wp.vec3f(
                wp.clamp(wp.floor(rgb[0] + 0.5), 0.0, 255.0),
                wp.clamp(wp.floor(rgb[1] + 0.5), 0.0, 255.0),
                wp.clamp(wp.floor(rgb[2] + 0.5), 0.0, 255.0),
            )
        if _is_gate_colored(rgb, scene):
            value = wp.uint8(255)
    mask[env, row, col] = value


def duct_silhouette(
    camera: FPVCameraConfig, layout: QuadXMotorLayout, *, outer_radius_m: float = _DUCT_RADIUS_M
) -> NDArray[np.uint8]:
    """`(H, W)` map of the drone's own ducts: 0 not in view, 1 duct wall, 2 top face.

    The ducts are so close to the lens that the near clipping plane cuts them. Tilting the
    camera up moves them behind it: at 30 deg nothing of them is left in the picture.
    """
    tilt = math.radians(camera.tilt_deg)
    focal = 0.5 * camera.width / math.tan(0.5 * math.radians(camera.hfov_deg))
    right = (np.arange(camera.width) + 0.5 - 0.5 * camera.width) / focal
    up = ((0.5 * camera.height - np.arange(camera.height) - 0.5) / focal)[:, None]
    dx = np.broadcast_to(math.cos(tilt) - up * math.sin(tilt), (camera.height, camera.width))
    dy = np.broadcast_to(-right, dx.shape)
    dz = np.broadcast_to(math.sin(tilt) + up * math.cos(tilt), dx.shape)
    seen = np.zeros(dx.shape, dtype=np.uint8)
    for slot in layout.slots:
        ox, oy, oz = (
            m - float(p) for m, p in zip(camera.mount_position_body_m, slot.position_body_m)
        )
        a = dx * dx + dy * dy
        b = ox * dx + oy * dy
        disc = b * b - a * (ox * ox + oy * oy - outer_radius_m**2)
        root = np.sqrt(np.maximum(disc, 0.0))
        for t in ((-b - root) / a, (-b + root) / a):  # near and far side of the wall
            z = oz + t * dz
            on_wall = (z >= _DUCT_BOTTOM_M) & (z <= _DUCT_TOP_M)
            seen[(disc > 0.0) & (t >= camera.near_clip_m) & on_wall] = 1
        with np.errstate(divide="ignore"):
            t = (_DUCT_TOP_M - oz) / dz
        radius = np.hypot(ox + t * dx, oy + t * dy)
        seen[(t >= camera.near_clip_m) & (radius >= _DUCT_INNER_RADIUS_M) & (radius <= outer_radius_m)] = 2
    return seen


def pack_gates(gates: tuple[GateObstacleSpec, ...]) -> NDArray[np.float64]:
    """`(n_gates, GATE_FIELDS)` geometry rows consumed by the render kernel."""
    return np.array(
        [
            (
                g.center_xy[0],
                g.center_xy[1],
                math.cos(math.radians(g.heading_deg)),
                math.sin(math.radians(g.heading_deg)),
                0.5 * g.outer_size_m,
                g.frame_thickness_m,
                0.5 * g.beam_depth_m,
                g.gate_bottom_height_m,
                g.leg_radius_m,
                g.leg_inset_m,
                g.foot_half_length_m,
            )
            for g in gates
        ],
        dtype=np.float64,
    )


class GateMaskCamera:
    """Renders the detector's binary gate mask for a batch of drones on one Warp device."""

    def __init__(
        self,
        camera: FPVCameraConfig,
        detector: HSVGateDetectorConfig,
        layout: QuadXMotorLayout,
        *,
        device: str,
        seed: int = 0,
        arena: ArenaSpec = DEFAULT_ARENA,
    ) -> None:
        self.device = device
        tilt = math.radians(camera.tilt_deg)
        scene = _Scene()
        scene.mount = _to_vec3(camera.mount_position_body_m)
        scene.tilt_cos, scene.tilt_sin = math.cos(tilt), math.sin(tilt)
        scene.focal_px = 0.5 * camera.width / math.tan(0.5 * math.radians(camera.hfov_deg))
        scene.width, scene.height = camera.width, camera.height
        scene.near = camera.near_clip_m
        scene.sky = _to_vec3(camera.sky_color_rgba)
        scene.sun_dir, scene.rim_dir = _unit(_SUN_DIR), _unit(_RIM_DIR)
        scene.room_lo = wp.vec3f(arena.x_min_m, arena.y_min_m, 0.0)
        scene.room_hi = wp.vec3f(arena.x_max_m, arena.y_max_m, arena.ceiling_m)
        scene.hsv_lo, scene.hsv_hi = _to_vec3(detector.hsv_lower), _to_vec3(detector.hsv_upper)
        self._scene = scene
        self._seed = int(seed)
        self._frame = 0
        self._ducts = wp.array(duct_silhouette(camera, layout), dtype=wp.uint8, device=device)

    def render(
        self,
        position_w: NDArray[np.float64],
        quaternion_wb: NDArray[np.float64],
        gates: NDArray[np.float64],
        *,
        noise_std: NDArray[np.float64] | None = None,
        brightness: NDArray[np.float64] | None = None,
        scanline_gain: NDArray[np.float64] | None = None,
    ) -> NDArray[np.uint8]:
        """Return `(n, H, W)` uint8 masks for `n` drone poses and their `pack_gates` geometry."""
        n = len(position_w)
        quat = np.asarray(quaternion_wb, dtype=np.float32)[:, [1, 2, 3, 0]]
        pos = np.asarray(position_w, dtype=np.float32)
        geometry = np.asarray(gates, dtype=np.float32)
        per_env = [
            np.full(n, default, dtype=np.float32) if v is None else np.asarray(v, dtype=np.float32)
            for v, default in ((noise_std, 0.0), (brightness, 0.0), (scanline_gain, 1.0))
        ]
        self._frame += 1

        def launch(rows: slice) -> NDArray[np.uint8]:
            shape = (rows.stop - rows.start, self._scene.height, self._scene.width)
            mask = wp.empty(shape, dtype=wp.uint8, device=self.device)
            wp.launch(
                _render_gate_masks,
                dim=shape,
                inputs=[
                    self._scene,
                    wp.array(pos[rows], dtype=wp.vec3f, device=self.device),
                    wp.array(quat[rows], dtype=wp.quatf, device=self.device),
                    wp.array(geometry[rows], dtype=wp.float32, ndim=3, device=self.device),
                    *(wp.array(v[rows], dtype=wp.float32, device=self.device) for v in per_env),
                    (self._seed + 7919 * self._frame + 104_729 * rows.start) % (2**31 - 1),
                    self._ducts,
                    mask,
                ],
                device=self.device,
            )
            return mask.numpy()

        return np.concatenate(run_sharded(launch, n, self.device))
