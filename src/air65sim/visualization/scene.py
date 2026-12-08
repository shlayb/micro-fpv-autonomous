"""Panda3D World ENU engineering arena scene builder (Phase 5, aesthetic polish).

Builds a sleek modern robotics/FPV flight-lab arena in World ENU (+X East, +Y North, +Z Up):
- Low-contrast slate-and-charcoal checkerboard test-lab floor at `z = 0` with
  subtle safety boundary markers so the drone silhouette pops cleanly.
- Compact ENU origin coordinate axes gizmo (+X Coral, +Y Emerald, +Z Cyan).
- Three-point inspired ambient + key sun + cool rim lighting and optional horizon fog.
- Two square FPV flight gates (picture-frame obstacles) mounted on support legs,
  placed one after another along +Y from the origin (`gate_distances_m`),
  matching the hand-drawn 120 cm x 120 cm outer / 20 cm thick frame / 80 cm
  opening spec.
"""

from __future__ import annotations

from typing import Any

from air65sim.visualization.procedural_air65 import _build_box_geom, _build_cylinder_geom


def _build_flight_gate(
    parent_np: Any,
    *,
    center_xy: tuple[float, float] = (0.0, 2.0),
    heading_deg: float = 0.0,
    outer_size_m: float = 1.2,
    frame_thickness_m: float = 0.2,
    beam_depth_m: float = 0.05,
    gate_bottom_height_m: float = 0.3,
    frame_color: tuple[float, float, float, float] = (0.22, 0.74, 0.97, 1.0),
    leg_color: tuple[float, float, float, float] = (0.26, 0.31, 0.39, 1.0),
    leg_radius_m: float = 0.045,
    name_prefix: str = "flight_gate",
) -> Any:
    """Build a square picture-frame FPV gate standing on two ground legs.

    Matches the hand-sketched spec: a 120 cm x 120 cm outer square frame,
    20 cm thick border on all four sides (so an 80 cm x 80 cm clear
    opening), standing with its bottom edge `gate_bottom_height_m` above
    the floor, held up by two vertical legs planted at z = 0.

    The whole gate is built in a local frame centered on its own vertical
    axis, then placed at `center_xy` and rotated by `heading_deg` around Z
    (Panda3D "heading"). With `heading_deg = 0.0` the gate plane faces
    along +Y (flown through travelling north); `heading_deg = 90.0` turns
    it a quarter turn so it instead faces along +X (flown through
    travelling east) -- e.g. for a second gate set perpendicular to the
    first one in a racing line.
    """
    outer = float(outer_size_m)
    border = float(frame_thickness_m)
    inner = outer - 2.0 * border
    if inner <= 0.0:
        raise ValueError("frame_thickness_m is too large for outer_size_m")

    gate_np = parent_np.attachNewNode(name_prefix)
    gate_np.setPos(center_xy[0], center_xy[1], 0.0)
    gate_np.setH(float(heading_deg))

    frame_root = gate_np.attachNewNode(f"{name_prefix}_frame")

    frame_bottom_z = float(gate_bottom_height_m)
    frame_center_z = frame_bottom_z + outer / 2.0

    # Top and bottom horizontal beams span the full outer width. All
    # positions below are local to gate_np (i.e. relative to its own
    # center), so setH above rotates the whole frame as a rigid body.
    top = frame_root.attachNewNode(
        _build_box_geom(f"{name_prefix}_top", outer, beam_depth_m, border, frame_color)
    )
    top.setPos(0.0, 0.0, frame_bottom_z + outer - border / 2.0)

    bottom = frame_root.attachNewNode(
        _build_box_geom(f"{name_prefix}_bottom", outer, beam_depth_m, border, frame_color)
    )
    bottom.setPos(0.0, 0.0, frame_bottom_z + border / 2.0)

    # Left and right vertical beams fill the middle, between the top/bottom beams.
    left = frame_root.attachNewNode(
        _build_box_geom(f"{name_prefix}_left", border, beam_depth_m, inner, frame_color)
    )
    left.setPos(-outer / 2.0 + border / 2.0, 0.0, frame_center_z)

    right = frame_root.attachNewNode(
        _build_box_geom(f"{name_prefix}_right", border, beam_depth_m, inner, frame_color)
    )
    right.setPos(outer / 2.0 - border / 2.0, 0.0, frame_center_z)

    frame_root.flattenStrong()

    # Two support legs rising from z = 0 to the frame's bottom corners.
    # (_build_cylinder_geom is vertically centered at z = 0, so place center at 0.5 * height.)
    for leg_name, leg_x in (
        (f"{name_prefix}_leg_w", -outer / 2.0 + border / 2.0),
        (f"{name_prefix}_leg_e", outer / 2.0 - border / 2.0),
    ):
        leg = gate_np.attachNewNode(
            _build_cylinder_geom(
                leg_name,
                radius=leg_radius_m,
                height=frame_bottom_z,
                color=leg_color,
                segments=16,
            )
        )
        leg.setPos(leg_x, 0.0, 0.5 * frame_bottom_z)

    return gate_np


def build_engineering_arena(
    render_np: Any,
    *,
    half_extent_m: float = 4.0,
    enable_fog: bool = True,
    fog_color: tuple[float, float, float] = (0.11, 0.15, 0.22),
    enable_flight_gate: bool = True,
    # Default 4-gate clockwise closed racing loop (2.0 m x 2.0 m square centered at (1.0, 1.0)):
    # Gate 1 (0, 1) 0 deg -> Gate 2 (1, 2) 90 deg -> Gate 3 (2, 1) 180 deg -> Gate 4 (1, 0) 270 deg -> Gate 1
    gate_distances_m: tuple[float, ...] = (1.0, 2.0, 1.0, 0.0),
    gate_headings_deg: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0),
    gate_x_offsets_m: tuple[float, ...] = (0.0, 1.0, 2.0, 1.0),
    gate_outer_size_m: float = 1.2,
    gate_frame_thickness_m: float = 0.2,
    gate_bottom_height_m: float = 0.3,
) -> Any:
    """Attach modern ENU robotics-lab flight arena, lighting, and landmarks to `render_np`."""
    from panda3d.core import AmbientLight, DirectionalLight, Fog, LVector3f

    arena_np = render_np.attachNewNode("engineering_arena")

    # Three-point inspired studio lighting
    amb = AmbientLight("arena_ambient")
    amb.setColor((0.40, 0.44, 0.50, 1.0))
    render_np.setLight(render_np.attachNewNode(amb))

    sun = DirectionalLight("arena_key_light")
    sun.setColor((0.92, 0.90, 0.86, 1.0))
    sun_np = render_np.attachNewNode(sun)
    sun_np.lookAt(LVector3f(-1.2, -1.6, -2.8))
    render_np.setLight(sun_np)

    rim = DirectionalLight("arena_rim_light")
    rim.setColor((0.28, 0.38, 0.52, 1.0))
    rim_np = render_np.attachNewNode(rim)
    rim_np.lookAt(LVector3f(1.5, 1.2, -1.0))
    render_np.setLight(rim_np)

    # Soft distance fog blending far tiles cleanly into horizon sky
    if enable_fog:
        fog = Fog("arena_horizon_fog")
        fog.setColor(float(fog_color[0]), float(fog_color[1]), float(fog_color[2]))
        fog.setExpDensity(0.032)
        render_np.setFog(fog)

    # Sleek modern dark-slate test-lab floor tiles at z = 0 (0.5 m x 0.5 m,
    # finer than the original 1 m tiles so a small 5 m x 5 m arena still
    # gets an even checkerboard with no leftover sliver at the edges)
    tile_size = 0.5
    n_half = max(1, int(round(half_extent_m / tile_size)))
    c_light = (0.20, 0.24, 0.30, 1.0)
    c_dark = (0.14, 0.17, 0.22, 1.0)
    c_border = (0.22, 0.65, 0.85, 1.0)

    tiles_root = arena_np.attachNewNode("ground_tiles")
    for ix in range(-n_half, n_half):
        for iy in range(-n_half, n_half):
            color = c_light if ((ix + iy) % 2 == 0) else c_dark
            tile = tiles_root.attachNewNode(
                _build_box_geom(f"tile_{ix}_{iy}", tile_size - 0.012, tile_size - 0.012, 0.01, color)
            )
            tile.setPos((ix + 0.5) * tile_size, (iy + 0.5) * tile_size, -0.005)

    # Subtle cyan perimeter frame marking arena boundary
    arena_r = min(4.0, float(half_extent_m) - 0.5)
    for name, pos, size in (
        ("bound_n", (0.0, arena_r, 0.003), (2.0 * arena_r, 0.035, 0.006)),
        ("bound_s", (0.0, -arena_r, 0.003), (2.0 * arena_r, 0.035, 0.006)),
        ("bound_e", (arena_r, 0.0, 0.003), (0.035, 2.0 * arena_r, 0.006)),
        ("bound_w", (-arena_r, 0.0, 0.003), (0.035, 2.0 * arena_r, 0.006)),
    ):
        b_np = tiles_root.attachNewNode(_build_box_geom(name, *size, c_border))
        b_np.setPos(*pos)

    # Launch pad ring centered at (0, 0, 0)
    pad = tiles_root.attachNewNode(
        _build_cylinder_geom(
            "launch_pad_ring",
            radius=0.35,
            height=0.006,
            color=(0.18, 0.78, 0.52, 1.0),
            segments=32,
            hollow_inner_radius=0.31,
        )
    )
    pad.setPos(0.0, 0.0, 0.003)
    tiles_root.flattenStrong()

    # Compact ENU origin gizmo (unobtrusive beneath hovering drone)
    axes_np = arena_np.attachNewNode("enu_axes_gizmo")
    x_bar = axes_np.attachNewNode(_build_box_geom("axis_east_x", 0.45, 0.012, 0.012, (0.94, 0.27, 0.27, 1.0)))
    x_bar.setPos(0.225, 0.0, 0.008)
    y_bar = axes_np.attachNewNode(_build_box_geom("axis_north_y", 0.012, 0.45, 0.012, (0.13, 0.77, 0.37, 1.0)))
    y_bar.setPos(0.0, 0.225, 0.008)
    z_bar = axes_np.attachNewNode(_build_box_geom("axis_up_z", 0.012, 0.012, 0.22, (0.22, 0.74, 0.97, 1.0)))
    z_bar.setPos(0.0, 0.0, 0.11)

    # Two square FPV flight gates (picture-frame obstacles), matching the
    # hand-drawn spec: 120 cm outer x 120 cm outer, 20 cm thick border,
    # 80 cm clear opening, each standing on two legs with its bottom edge
    # 30 cm above the floor. Placed one after another along +Y from the
    # origin, per `gate_distances_m`, and each rotated per `gate_headings_deg`
    # so gate 2 stands perpendicular (90 deg) to gate 1 instead of parallel.
    # Gate 2 is also shifted right (`gate_x_offsets_m`) so it lines up with
    # gate 1's own right-hand leg rather than sitting centered behind it --
    # the course turns a corner, like "__|", instead of running straight.
    if enable_flight_gate:
        headings = list(gate_headings_deg)
        x_offsets = list(gate_x_offsets_m)
        for i, dist_m in enumerate(gate_distances_m, start=1):
            heading = headings[(i - 1) % len(headings)] if headings else 0.0
            x_off = x_offsets[(i - 1) % len(x_offsets)] if x_offsets else 0.0
            _build_flight_gate(
                arena_np,
                center_xy=(float(x_off), float(dist_m)),
                heading_deg=heading,
                outer_size_m=gate_outer_size_m,
                frame_thickness_m=gate_frame_thickness_m,
                gate_bottom_height_m=gate_bottom_height_m,
                name_prefix=f"flight_gate_{i}",
            )

    return arena_np
