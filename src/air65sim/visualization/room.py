"""Panda3D model of the real flying room (`physics/arena.py`), matching the 3D design.

Walls, floor and ceiling are single-sided and face inward, so a viewer camera outside the room
looks straight through them. Everything in here is appearance only: the drone is kept inside by
`ArenaSpec.contains`, not by these meshes. No color may fall into the gate detector's HSV range.
"""

from __future__ import annotations

from typing import Any

from air65sim.physics.arena import (
    CEILING_COLOR,
    FLOOR_COLOR,
    GLASS_COLOR,
    OFFICE_WALL_COLOR,
    OFFICE_WALL_HEIGHT_M,
    WALL_COLOR,
    WINDOW_CENTERS_X_M,
    WINDOW_HEIGHT_M,
    WINDOW_SILL_M,
    WINDOW_WIDTH_M,
    ArenaSpec,
)
from air65sim.visualization.procedural_air65 import _build_box_geom, _build_tube_along_curve

Vec3 = tuple[float, float, float]
_FRAME = (0.925, 0.933, 0.929)
_CONCRETE = (0.878, 0.875, 0.855)
_ORANGE = (0.77, 0.455, 0.12)
_GREEN = (0.12, 0.54, 0.357)
_STEEL = (0.60, 0.62, 0.65)
_SHUTTER, _SHUTTER_GAP = (0.79, 0.81, 0.84), (0.50, 0.52, 0.55)

# Door in the east wall: 0.15 m of wall between it and the black wall
_DOOR_Y, _DOOR_HEIGHT = (-1.10, 1.40), 2.4
# (center x, width, drop below the ceiling) of the concrete beams across the room
_BEAMS = ((-2.325, 0.35, 0.45), (1.175, 0.35, 0.45), (4.425, 0.15, 0.55))
# Decorative wire on the black wall, as (x, z) polylines
_WIRES = (
    ((4.49, 1.200), (4.346, 1.502), (4.176, 1.080), (3.902, 1.781), (3.523, 0.856), (3.402, 1.052)),
    ((2.775, 2.132), (2.500, 2.632), (2.162, 2.144)),
    ((1.434, 1.062), (1.330, 0.951), (1.012, 1.595), (0.934, 1.603), (0.595, 2.560), (0.383, 2.145)),
    ((-0.157, 1.066), (-0.511, 0.370), (-0.853, 1.050)),
    ((-1.590, 1.951), (-1.811, 2.457), (-2.164, 0.965), (-2.367, 1.874), (-2.480, 1.394)),
)
_NET_MESH_M, _NET_CORD_M, _NET_HEIGHT_M = 0.06, 0.003, 2.8


def _quad(name: str, corners: tuple[Vec3, Vec3, Vec3, Vec3], normal: Vec3, color: Vec3) -> Any:
    """Single-sided rectangle; `corners` run counter-clockwise as seen from the `normal` side."""
    from panda3d.core import (
        Geom,
        GeomNode,
        GeomTriangles,
        GeomVertexData,
        GeomVertexFormat,
        GeomVertexWriter,
    )

    data = GeomVertexData(name, GeomVertexFormat.getV3n3c4(), Geom.UHStatic)
    writers = [GeomVertexWriter(data, column) for column in ("vertex", "normal", "color")]
    for corner in corners:
        writers[0].addData3f(*corner)
        writers[1].addData3f(*normal)
        writers[2].addData4f(*color, 1.0)
    triangles = GeomTriangles(Geom.UHStatic)
    triangles.addVertices(0, 1, 2)
    triangles.addVertices(0, 2, 3)
    geom = Geom(data)
    geom.addPrimitive(triangles)
    node = GeomNode(name)
    node.addGeom(geom)
    return node


def _smooth(points: list[Vec3], steps: int = 6) -> list[Vec3]:
    """Catmull-Rom curve through `points`."""
    ends = [points[0], *points, points[-1]]
    curve = []
    for a, b, c, d in zip(ends, ends[1:], ends[2:], ends[3:], strict=False):
        for k in range(steps):
            t = k / steps
            curve.append(tuple(
                0.5 * (2 * q + (r - p) * t + (2 * p - 5 * q + 4 * r - s) * t**2
                       + (3 * q - p - 3 * r + s) * t**3)
                for p, q, r, s in zip(a, b, c, d, strict=True)
            ))  # fmt: skip
    return [*curve, points[-1]]


def build_room(
    parent_np: Any, arena: ArenaSpec, *, show_net: bool = True, flatten: bool = True
) -> Any:
    """Attach the room to `parent_np`; `show_net` draws the planned net on the open west side.

    `flatten=False` keeps one named node per part, which `scripts/bake_room_light.py` needs.
    """
    room = parent_np.attachNewNode("room")
    x0, x1, y0, y1, top = (
        arena.x_min_m, arena.x_max_m, arena.y_min_m, arena.y_max_m, arena.ceiling_m
    )  # fmt: skip

    def box(name: str, lo: Vec3, hi: Vec3, color: Vec3, parent: Any = room) -> None:
        size = [b - a for a, b in zip(lo, hi, strict=True)]
        node = parent.attachNewNode(_build_box_geom(name, *size, (*color, 1.0)))
        node.setPos(*(0.5 * (a + b) for a, b in zip(lo, hi, strict=True)))

    def tube(name: str, points: list[Vec3], diameter: float, color: Vec3) -> None:
        room.attachNewNode(
            _build_tube_along_curve(name, points, 0.5 * diameter, (*color, 1.0), segments=14)
        )

    def south(name: str, xa: float, xb: float, za: float, zb: float, y: float, color: Vec3) -> None:
        corners = ((xb, y, za), (xa, y, za), (xa, y, zb), (xb, y, zb))
        room.attachNewNode(_quad(name, corners, (0.0, 1.0, 0.0), color))

    # Shell
    floor = ((x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0))
    room.attachNewNode(_quad("floor", floor, (0.0, 0.0, 1.0), FLOOR_COLOR))
    ceiling = ((x0, y1, top), (x1, y1, top), (x1, y0, top), (x0, y0, top))
    room.attachNewNode(_quad("ceiling", ceiling, (0.0, 0.0, -1.0), CEILING_COLOR))
    north = ((x0, y1, 0.0), (x1, y1, 0.0), (x1, y1, top), (x0, y1, top))
    room.attachNewNode(_quad("wall_north", north, (0.0, -1.0, 0.0), WALL_COLOR))
    east = ((x1, y1, 0.0), (x1, y0, 0.0), (x1, y0, top), (x1, y1, top))
    room.attachNewNode(_quad("wall_east", east, (-1.0, 0.0, 0.0), WALL_COLOR))
    south("wall_office", x0, x1, 0.0, OFFICE_WALL_HEIGHT_M, y0, OFFICE_WALL_COLOR)
    south("wall_south_top", x0, x1, OFFICE_WALL_HEIGHT_M, top, y0, WALL_COLOR)

    # Office windows with three panes each
    bar = 0.05
    z_lo, z_hi = WINDOW_SILL_M, WINDOW_SILL_M + WINDOW_HEIGHT_M
    for i, center in enumerate(WINDOW_CENTERS_X_M):
        xa, xb = center - 0.5 * WINDOW_WIDTH_M, center + 0.5 * WINDOW_WIDTH_M
        south(f"window_{i}_glass", xa, xb, z_lo, z_hi, y0 + 0.004, GLASS_COLOR)
        for z in (z_lo, z_hi - bar):
            box(f"window_{i}_rail", (xa, y0, z), (xb, y0 + 0.015, z + bar), _FRAME)
        for k in range(4):
            x = xa + k * (WINDOW_WIDTH_M - bar) / 3.0
            box(f"window_{i}_post", (x, y0, z_lo), (x + bar, y0 + 0.015, z_hi), _FRAME)
    for i, wire in enumerate(_WIRES):
        tube(f"wire_{i}", [(x, y0 + 0.006, z) for x, z in wire], 0.010, (0.79, 0.80, 0.81))

    # Rolling door, closed
    door_y0, door_y1 = _DOOR_Y
    box("door", (x1 - 0.008, door_y0, 0.0), (x1, door_y1, _DOOR_HEIGHT), _SHUTTER)
    for k in range(1, 24):
        z = 0.1 * k
        box("door_gap", (x1 - 0.016, door_y0, z), (x1 - 0.008, door_y1, z + 0.012), _SHUTTER_GAP)

    # Below the ceiling: beams, pipes, air conditioner and the one tube lamp
    for i, (x, width, drop) in enumerate(_BEAMS):
        box(f"beam_{i}", (x - width / 2, y0, top - drop), (x + width / 2, y1, top), _CONCRETE)
    tube("drain_main", [(-1.74, 2.75, 2.7), (4.15, 2.75, 2.7)], 0.11, _ORANGE)
    tube("drain_cross", [(0.62, 2.75, 2.7), (0.62, -1.235, 2.7)], 0.11, _ORANGE)
    tube("drain_office", [(0.78, -1.10, 2.7), (1.70, -1.10, 2.7)], 0.108, _ORANGE)
    tube("drain_down_1", [(-1.55, 3.08, 3.25), (-1.55, 3.08, 2.7), (-1.55, 2.75, 2.7)], 0.108, _ORANGE)
    tube("drain_down_2", [(-1.0, 2.9, 3.25), (-1.0, 2.9, 2.96), (-0.9, 2.75, 2.7)], 0.108, _ORANGE)
    tube("water_pipe", [(-1.0, 2.66, 3.25), (-1.0, 2.66, 2.765), (-1.0, -1.248, 2.765)], 0.032, _GREEN)
    hose = [(4.30, 3.19, 3.18), (4.305, 3.17, 2.60), (4.37, 2.99, 1.75), (4.43, 2.629, 1.106),
            (4.45, 2.119, 0.385), (4.44, 1.808, 0.04)]  # fmt: skip
    tube("green_hose", _smooth(hose), 0.05, _GREEN)
    box("air_conditioner", (0.70, -0.84, 2.84), (0.97, -0.06, 3.225), (0.894, 0.894, 0.875))
    box("lamp", (0.94, 1.195, 2.86), (1.0, 2.425, 2.99), (0.925, 0.918, 0.894))
    tube_lamp = room.attachNewNode("lamp_tube")
    box("lamp_glow", (0.912, 1.215, 2.827), (0.938, 2.405, 2.853), (1.0, 0.945, 0.863), tube_lamp)
    tube_lamp.setLightOff()

    if show_net:
        net = room.attachNewNode("net")
        half = 0.5 * _NET_CORD_M
        for k in range(1, int((y1 - y0) / _NET_MESH_M)):
            y = y0 + k * _NET_MESH_M
            box("cord", (x0 - half, y - half, 0.0), (x0 + half, y + half, _NET_HEIGHT_M), _FRAME, net)
        for k in range(1, int(_NET_HEIGHT_M / _NET_MESH_M) + 1):
            z = k * _NET_MESH_M
            box("cord", (x0 - half, y0, z - half), (x0 + half, y1, z + half), _FRAME, net)
        for y in (y0, y0 + 1.483, y1 - 1.533, y1 - 0.05):
            box("net_post", (x0 - 0.05, y, 0.0), (x0, y + 0.05, _NET_HEIGHT_M), _STEEL, net)
        for z in (0.0, _NET_HEIGHT_M - 0.05):
            box("net_rail", (x0 - 0.05, y0, z), (x0, y1, z + 0.05), _STEEL, net)
        if flatten:
            net.flattenStrong()
    if flatten:
        room.flattenStrong()
    return room
