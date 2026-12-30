"""Panda3D World ENU engineering arena scene builder (Phase 5, aesthetic polish).

Builds the real flying room in World ENU (+X East, +Y North, +Z Up):
- 7 m x 4.5 m cement floor, walls, ceiling, pipes and the planned net (`visualization/room.py`).
- Three-point inspired ambient + key sun + cool rim lighting and optional horizon fog.
- Four square FPV flight gates standing on PVC feet: 100 cm x 100 cm outer, 20 cm wide cardboard
  border, 60 cm opening, bottom edge 10 cm above the floor.
"""

from __future__ import annotations

from typing import Any

from air65sim.physics.arena import DEFAULT_ARENA, PVC_COLOR, ArenaSpec
from air65sim.visualization.procedural_air65 import _build_box_geom, _build_cylinder_geom
from air65sim.visualization.room import build_room


def _build_flight_gate(
    parent_np: Any,
    *,
    center_xy: tuple[float, float] = (0.0, 2.0),
    heading_deg: float = 0.0,
    outer_size_m: float = 1.0,
    frame_thickness_m: float = 0.2,
    beam_depth_m: float = 0.05,
    gate_bottom_height_m: float = 0.1,
    frame_color: tuple[float, float, float, float] = (0.22, 0.74, 0.97, 1.0),
    leg_color: tuple[float, float, float, float] = (*PVC_COLOR, 1.0),
    leg_radius_m: float = 0.02,
    leg_inset_m: float = 0.02,
    foot_half_length_m: float = 0.3,
    name_prefix: str = "flight_gate",
) -> Any:
    """Build a square picture-frame FPV gate standing on two ground legs.

    Matches `physics.obstacles.GateObstacleSpec` and the real gate of 1 inch PVC pipe and
    cardboard: a 100 cm x 100 cm outer square, 20 cm wide border on all four sides (so a
    60 cm x 60 cm clear opening), standing with its bottom edge `gate_bottom_height_m` above
    the floor on two legs whose feet lie on the floor.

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
        (f"{name_prefix}_leg_w", -outer / 2.0 + leg_inset_m),
        (f"{name_prefix}_leg_e", outer / 2.0 - leg_inset_m),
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
        foot = gate_np.attachNewNode(
            _build_cylinder_geom(
                leg_name.replace("_leg_", "_foot_"),
                radius=leg_radius_m,
                height=2.0 * foot_half_length_m,
                color=leg_color,
                segments=16,
            )
        )
        foot.setPos(leg_x, 0.0, leg_radius_m)
        foot.setP(90.0)

    return gate_np


def build_engineering_arena(
    render_np: Any,
    *,
    arena: ArenaSpec = DEFAULT_ARENA,
    show_net: bool = True,
    flatten: bool = True,
    enable_fog: bool = True,
    fog_color: tuple[float, float, float] = (0.11, 0.15, 0.22),
    enable_flight_gate: bool = True,
    gates: tuple[Any, ...] | None = None,  # a course from physics.obstacles.COURSES
    # Default 4-gate clockwise closed racing loop (2.0 m x 2.0 m square centered at (1.0, 1.0)):
    # Gate 1 (0, 1) 0 deg -> Gate 2 (1, 2) 90 deg -> Gate 3 (2, 1) 180 deg -> Gate 4 (1, 0) 270 deg -> Gate 1
    gate_distances_m: tuple[float, ...] = (1.0, 2.0, 1.0, 0.0),
    gate_headings_deg: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0),
    gate_x_offsets_m: tuple[float, ...] = (0.0, 1.0, 2.0, 1.0),
    gate_outer_size_m: float = 1.0,
    gate_frame_thickness_m: float = 0.2,
    gate_bottom_height_m: float = 0.1,
) -> Any:
    """Attach the real flying room, its lighting, and the four race gates to `render_np`."""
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

    build_room(arena_np, arena, show_net=show_net, flatten=flatten)

    # Four square FPV flight gates (picture-frame obstacles) with the geometry of
    # `physics.obstacles.DEFAULT_ARENA_GATES`, each rotated per `gate_headings_deg`.
    if enable_flight_gate and gates is not None:
        for i, g in enumerate(gates, start=1):
            _build_flight_gate(
                arena_np,
                center_xy=tuple(g.center_xy),
                heading_deg=float(g.heading_deg),
                outer_size_m=g.outer_size_m,
                frame_thickness_m=g.frame_thickness_m,
                beam_depth_m=g.beam_depth_m,
                gate_bottom_height_m=g.gate_bottom_height_m,
                leg_radius_m=g.leg_radius_m,
                leg_inset_m=g.leg_inset_m,
                foot_half_length_m=g.foot_half_length_m,
                name_prefix=f"flight_gate_{i}",
            )
    elif enable_flight_gate:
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
