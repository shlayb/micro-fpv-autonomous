"""High-detail procedural Panda3D BETAFPV Air65 II 3D model built purely in Python (Phase 5).

Implements PRD Section 21 with >=90% visual fidelity to real BETAFPV Air65 II hardware:
- No Blender runtime or external asset export required — 100% procedural Python `Geom` meshes
  with smooth Phong normals, Panda3D `Material` specular highlights, and layered translucency.
- Built directly in **Body FLU** coordinates (`+X` Forward, `+Y` Left, `+Z` Up) in SI meters:
  * Translucent sky-blue injection-molded Air65 II frame (4 tall beveled whoop ducts, 4-spoke
    motor spiders, flush downward arched landing fins, curved inter-duct perimeter ribs, 45-deg
    diamond FC standoffs, sleek underslung battery cradle).
  * 4x 0702 brushless motors (brushed satin silver-titanium bell with subtle micro-grooves,
    anodized ice-blue top crown with 3 cooling spokes, copper stator core, steel shaft, black
    motor wire boot & 3 parallel curved black silicone motor leads).
  * 4x frosted milky-white 3-blade swept & twisted airfoil 31 mm whoop propellers.
  * 45-deg diamond-mounted matte-black 5-in-1 AIO FC PCB (25.5x25.5 mm) with amber damping
    grommets, terracotta-red ELRS/RF module, STM32/IMU/MOSFET chips, gold SMD pads, and rear
    white BT2.0 battery connector + silicone power leads.
  * Iconic translucent frosted-clear skeletonized Air Canopy (4 circular mounting tabs with
    stainless M1.4 screws, wide flattened sweeping wishbone arch ribbons, sleek camera collar)
    cradling the matte-black C03 micro FPV camera with stepped bezel & dark convex glass lens.
  * Rear angled VTX dipole antenna emerging from inside the canopy spine (tapered matte-black
    heat-shrink boot + exposed silver coax whip tip).
- Pure visualization representation ONLY — never used as physics collider and never mutates
  `RigidBodyState`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from air65sim.core.state import RigidBodyState
from air65sim.data.units import mm_to_m
from air65sim.physics.propeller import QuadXMotorLayout
from air65sim.utils.config import VehicleConfig

# =============================================================================
# Reusable Procedural CAD Geometry Primitives (V3n3c4 with smooth normals)
# =============================================================================


def _normalize3(vx: float, vy: float, vz: float) -> tuple[float, float, float]:
    n = math.sqrt(vx * vx + vy * vy + vz * vz)
    if n < 1e-12:
        return (0.0, 0.0, 1.0)
    inv = 1.0 / n
    return (vx * inv, vy * inv, vz * inv)


def _cross3(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cubic_bezier(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
    steps: int = 16,
) -> list[tuple[float, float, float]]:
    """Sample a 3D cubic Bezier curve uniformly in parameter t in [0, 1]."""
    pts: list[tuple[float, float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        b0 = u * u * u
        b1 = 3.0 * u * u * t
        b2 = 3.0 * u * t * t
        b3 = t * t * t
        pts.append(
            (
                b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
                b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
                b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2],
            )
        )
    return pts


def _make_specular_material(
    name: str,
    specular: tuple[float, float, float, float],
    shininess: float,
    emission: tuple[float, float, float, float] | None = None,
) -> Any:
    """Create a Panda3D specular-only `Material` that preserves V3n3c4 vertex colors."""
    from panda3d.core import Material

    mat = Material(name)
    mat.setSpecular(specular)
    mat.setShininess(float(shininess))
    if emission is not None:
        mat.setEmission(emission)
    return mat


def _build_box_geom(
    name: str,
    sx: float,
    sy: float,
    sz: float,
    color: tuple[float, float, float, float],
) -> Any:
    """Create a procedural axis-aligned box `GeomNode` centered at the origin."""
    from panda3d.core import (
        Geom,
        GeomNode,
        GeomTriangles,
        GeomVertexData,
        GeomVertexFormat,
        GeomVertexWriter,
    )

    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    vdata = GeomVertexData(name, GeomVertexFormat.getV3n3c4(), Geom.UHStatic)
    vdata.setNumRows(24)

    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    col = GeomVertexWriter(vdata, "color")

    faces = [
        ((1, 0, 0), ((hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz))),
        ((-1, 0, 0), ((-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz))),
        ((0, 1, 0), ((hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz))),
        ((0, -1, 0), ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz))),
        ((0, 0, 1), ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz))),
        ((0, 0, -1), ((-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz))),
    ]

    tris = GeomTriangles(Geom.UHStatic)
    base_idx = 0
    for n, corners in faces:
        for c in corners:
            vertex.addData3f(*c)
            normal.addData3f(*n)
            col.addData4f(*color)
        tris.addVertices(base_idx, base_idx + 1, base_idx + 2)
        tris.addVertices(base_idx, base_idx + 2, base_idx + 3)
        base_idx += 4

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    return node


def _build_cylinder_geom(
    name: str,
    radius: float,
    height: float,
    color: tuple[float, float, float, float],
    *,
    segments: int = 24,
    hollow_inner_radius: float = 0.0,
) -> Any:
    """Create a procedural Z-aligned cylinder or hollow duct ring `GeomNode` (smooth normals)."""
    from panda3d.core import (
        Geom,
        GeomNode,
        GeomTriangles,
        GeomVertexData,
        GeomVertexFormat,
        GeomVertexWriter,
    )

    hz = 0.5 * height
    vdata = GeomVertexData(name, GeomVertexFormat.getV3n3c4(), Geom.UHStatic)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    col = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)

    idx = 0
    angles = [2.0 * math.pi * k / segments for k in range(segments + 1)]

    def add_smooth_quad(
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        p3: tuple[float, float, float],
        n0: tuple[float, float, float],
        n1: tuple[float, float, float],
    ) -> None:
        nonlocal idx
        for p, n in ((p0, n0), (p1, n1), (p2, n1), (p3, n0)):
            vertex.addData3f(*p)
            normal.addData3f(*n)
            col.addData4f(*color)
        tris.addVertices(idx, idx + 1, idx + 2)
        tris.addVertices(idx, idx + 2, idx + 3)
        idx += 4

    for k in range(segments):
        a0, a1 = angles[k], angles[k + 1]
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        add_smooth_quad(
            (radius * c0, radius * s0, -hz),
            (radius * c1, radius * s1, -hz),
            (radius * c1, radius * s1, +hz),
            (radius * c0, radius * s0, +hz),
            (c0, s0, 0.0),
            (c1, s1, 0.0),
        )

    if hollow_inner_radius > 0.0:
        r_in = hollow_inner_radius
        for k in range(segments):
            a0, a1 = angles[k], angles[k + 1]
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            add_smooth_quad(
                (r_in * c1, r_in * s1, -hz),
                (r_in * c0, r_in * s0, -hz),
                (r_in * c0, r_in * s0, +hz),
                (r_in * c1, r_in * s1, +hz),
                (-c1, -s1, 0.0),
                (-c0, -s0, 0.0),
            )
            add_smooth_quad(
                (r_in * c0, r_in * s0, +hz),
                (radius * c0, radius * s0, +hz),
                (radius * c1, radius * s1, +hz),
                (r_in * c1, r_in * s1, +hz),
                (0.0, 0.0, 1.0),
                (0.0, 0.0, 1.0),
            )
            add_smooth_quad(
                (radius * c0, radius * s0, -hz),
                (r_in * c0, r_in * s0, -hz),
                (r_in * c1, r_in * s1, -hz),
                (radius * c1, radius * s1, -hz),
                (0.0, 0.0, -1.0),
                (0.0, 0.0, -1.0),
            )
    else:
        for sign_z in (1.0, -1.0):
            center_idx = idx
            vertex.addData3f(0.0, 0.0, sign_z * hz)
            normal.addData3f(0.0, 0.0, sign_z)
            col.addData4f(*color)
            idx += 1
            ring_start = idx
            for k in range(segments + 1):
                c0, s0 = math.cos(angles[k]), math.sin(angles[k])
                vertex.addData3f(radius * c0, radius * s0, sign_z * hz)
                normal.addData3f(0.0, 0.0, sign_z)
                col.addData4f(*color)
                idx += 1
            for k in range(segments):
                if sign_z > 0.0:
                    tris.addVertices(center_idx, ring_start + k, ring_start + k + 1)
                else:
                    tris.addVertices(center_idx, ring_start + k + 1, ring_start + k)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    return node


def _build_lathe_geom(
    name: str,
    profile_rz: list[tuple[float, float]],
    color: tuple[float, float, float, float],
    *,
    segments: int = 32,
) -> Any:
    """Create a smooth surface of revolution around +Z from a `(r, z)` profile."""
    from panda3d.core import (
        Geom,
        GeomNode,
        GeomTriangles,
        GeomVertexData,
        GeomVertexFormat,
        GeomVertexWriter,
    )

    n_prof = len(profile_rz)
    vdata = GeomVertexData(name, GeomVertexFormat.getV3n3c4(), Geom.UHStatic)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    col = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)

    angles = [2.0 * math.pi * k / segments for k in range(segments + 1)]
    cos_a = [math.cos(a) for a in angles]
    sin_a = [math.sin(a) for a in angles]

    idx = 0
    for i in range(n_prof - 1):
        r0, z0 = profile_rz[i]
        r1, z1 = profile_rz[i + 1]
        dr, dz = r1 - r0, z1 - z0
        seg_len = math.hypot(dr, dz)
        if seg_len < 1e-12:
            continue
        nr = dz / seg_len
        nz = -dr / seg_len

        row0 = idx
        for k in range(segments + 1):
            c, s = cos_a[k], sin_a[k]
            vertex.addData3f(r0 * c, r0 * s, z0)
            normal.addData3f(nr * c, nr * s, nz)
            col.addData4f(*color)
            idx += 1

        row1 = idx
        for k in range(segments + 1):
            c, s = cos_a[k], sin_a[k]
            vertex.addData3f(r1 * c, r1 * s, z1)
            normal.addData3f(nr * c, nr * s, nz)
            col.addData4f(*color)
            idx += 1

        for k in range(segments):
            v00, v01 = row0 + k, row0 + k + 1
            v10, v11 = row1 + k, row1 + k + 1
            if r0 > 1e-9 or r1 > 1e-9:
                tris.addVertices(v00, v01, v11)
                tris.addVertices(v00, v11, v10)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    return node


def _build_tube_along_curve(
    name: str,
    points: list[tuple[float, float, float]],
    radii: float | list[float],
    color: tuple[float, float, float, float],
    *,
    segments: int = 10,
    aspect_b: float = 1.0,
    up_hint: tuple[float, float, float] | None = None,
    cap_ends: bool = True,
) -> Any:
    """Sweep a smooth circular or flattened ribbon cross-section along a 3D curve (Bishop frames)."""
    from panda3d.core import (
        Geom,
        GeomNode,
        GeomTriangles,
        GeomVertexData,
        GeomVertexFormat,
        GeomVertexWriter,
    )

    n_pts = len(points)
    if n_pts < 2:
        raise ValueError("Curve requires at least 2 points.")
    rad_list = [float(radii)] * n_pts if isinstance(radii, (int, float)) else [float(r) for r in radii]

    tangents: list[tuple[float, float, float]] = []
    for i in range(n_pts):
        p_prev = points[max(0, i - 1)]
        p_next = points[min(n_pts - 1, i + 1)]
        tangents.append(_normalize3(p_next[0] - p_prev[0], p_next[1] - p_prev[1], p_next[2] - p_prev[2]))

    t0 = tangents[0]
    ref = up_hint if up_hint is not None else ((0.0, 0.0, 1.0) if abs(t0[2]) < 0.92 else (1.0, 0.0, 0.0))
    b_vec = _normalize3(*_cross3(t0, ref))
    n_vec = _normalize3(*_cross3(b_vec, t0))

    frames_n = [n_vec]
    frames_b = [b_vec]
    for i in range(1, n_pts):
        ti = tangents[i]
        if up_hint is not None and abs(_dot3(ti, up_hint)) < 0.96:
            bi = _normalize3(*_cross3(ti, up_hint))
            ni = _normalize3(*_cross3(bi, ti))
        else:
            d = _dot3(frames_n[-1], ti)
            ni = _normalize3(
                frames_n[-1][0] - d * ti[0],
                frames_n[-1][1] - d * ti[1],
                frames_n[-1][2] - d * ti[2],
            )
            bi = _normalize3(*_cross3(ti, ni))
        frames_n.append(ni)
        frames_b.append(bi)

    vdata = GeomVertexData(name, GeomVertexFormat.getV3n3c4(), Geom.UHStatic)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    col = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)

    angles = [2.0 * math.pi * k / segments for k in range(segments + 1)]
    cos_a = [math.cos(a) for a in angles]
    sin_a = [math.sin(a) for a in angles]

    idx = 0
    ring_starts: list[int] = []
    for i in range(n_pts):
        px, py, pz = points[i]
        ra = rad_list[i]
        rb = ra * aspect_b
        ni = frames_n[i]
        bi = frames_b[i]
        ring_starts.append(idx)
        for k in range(segments + 1):
            c, s = cos_a[k], sin_a[k]
            ox = ra * c * ni[0] + rb * s * bi[0]
            oy = ra * c * ni[1] + rb * s * bi[1]
            oz = ra * c * ni[2] + rb * s * bi[2]
            nn = _normalize3(
                (c / max(ra, 1e-6)) * ni[0] + (s / max(rb, 1e-6)) * bi[0],
                (c / max(ra, 1e-6)) * ni[1] + (s / max(rb, 1e-6)) * bi[1],
                (c / max(ra, 1e-6)) * ni[2] + (s / max(rb, 1e-6)) * bi[2],
            )
            vertex.addData3f(px + ox, py + oy, pz + oz)
            normal.addData3f(*nn)
            col.addData4f(*color)
            idx += 1

    for i in range(n_pts - 1):
        r0 = ring_starts[i]
        r1 = ring_starts[i + 1]
        for k in range(segments):
            tris.addVertices(r0 + k, r0 + k + 1, r1 + k + 1)
            tris.addVertices(r0 + k, r1 + k + 1, r1 + k)

    if cap_ends:
        for end_i, flip in ((0, True), (n_pts - 1, False)):
            px, py, pz = points[end_i]
            ti = tangents[end_i]
            cap_n = (-ti[0], -ti[1], -ti[2]) if flip else ti
            ra = rad_list[end_i]
            rb = ra * aspect_b
            ni = frames_n[end_i]
            bi = frames_b[end_i]
            c_idx = idx
            vertex.addData3f(px, py, pz)
            normal.addData3f(*cap_n)
            col.addData4f(*color)
            idx += 1
            r_start = idx
            for k in range(segments + 1):
                c, s = cos_a[k], sin_a[k]
                vertex.addData3f(
                    px + ra * c * ni[0] + rb * s * bi[0],
                    py + ra * c * ni[1] + rb * s * bi[1],
                    pz + ra * c * ni[2] + rb * s * bi[2],
                )
                normal.addData3f(*cap_n)
                col.addData4f(*color)
                idx += 1
            for k in range(segments):
                if flip:
                    tris.addVertices(c_idx, r_start + k + 1, r_start + k)
                else:
                    tris.addVertices(c_idx, r_start + k, r_start + k + 1)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    return node


def _build_rounded_diamond_pcb(
    name: str,
    corner_r_m: float,
    thickness_m: float,
    color: tuple[float, float, float, float],
) -> Any:
    """Create a 45-deg diamond-oriented 25.5x25.5 mm whoop AIO PCB with scalloped rounded ears."""
    from panda3d.core import (
        Geom,
        GeomNode,
        GeomTriangles,
        GeomVertexData,
        GeomVertexFormat,
        GeomVertexWriter,
    )

    ear_r = 0.0032
    ear_centers = [
        (corner_r_m, 0.0, 0.0),
        (0.0, corner_r_m, 0.5 * math.pi),
        (-corner_r_m, 0.0, math.pi),
        (0.0, -corner_r_m, 1.5 * math.pi),
    ]
    outline: list[tuple[float, float]] = []
    arc_steps = 6
    for cx, cy, base_ang in ear_centers:
        for j in range(arc_steps + 1):
            a = base_ang - 0.36 * math.pi + (0.72 * math.pi) * (j / arc_steps)
            outline.append((cx + ear_r * math.cos(a), cy + ear_r * math.sin(a)))

    n_out = len(outline)
    hz = 0.5 * thickness_m

    vdata = GeomVertexData(name, GeomVertexFormat.getV3n3c4(), Geom.UHStatic)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    col = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)
    idx = 0

    for sign_z in (1.0, -1.0):
        c_idx = idx
        vertex.addData3f(0.0, 0.0, sign_z * hz)
        normal.addData3f(0.0, 0.0, sign_z)
        col.addData4f(*color)
        idx += 1
        ring = idx
        for x, y in outline:
            vertex.addData3f(x, y, sign_z * hz)
            normal.addData3f(0.0, 0.0, sign_z)
            col.addData4f(*color)
            idx += 1
        for k in range(n_out):
            k_next = (k + 1) % n_out
            if sign_z > 0.0:
                tris.addVertices(c_idx, ring + k, ring + k_next)
            else:
                tris.addVertices(c_idx, ring + k_next, ring + k)

    for k in range(n_out):
        x0, y0 = outline[k]
        x1, y1 = outline[(k + 1) % n_out]
        dx, dy = x1 - x0, y1 - y0
        en = _normalize3(dy, -dx, 0.0)
        base = idx
        for px, py, pz in (
            (x0, y0, -hz),
            (x1, y1, -hz),
            (x1, y1, +hz),
            (x0, y0, +hz),
        ):
            vertex.addData3f(px, py, pz)
            normal.addData3f(*en)
            col.addData4f(*color)
            idx += 1
        tris.addVertices(base, base + 1, base + 2)
        tris.addVertices(base, base + 2, base + 3)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    return node


def _build_sculpted_whoop_blade_geom(
    name: str,
    blade_radius_m: float,
    spin_sign: float,
    color: tuple[float, float, float, float],
) -> Any:
    """Create a realistic swept, twisted, cambered 31 mm whoop propeller blade along +X."""
    from panda3d.core import (
        Geom,
        GeomNode,
        GeomTriangles,
        GeomVertexData,
        GeomVertexFormat,
        GeomVertexWriter,
    )

    r_root = 0.0020
    r_tip = max(r_root + 0.004, blade_radius_m)
    n_span = 12
    n_prof = 12

    prof_angles = [2.0 * math.pi * k / n_prof for k in range(n_prof + 1)]

    vdata = GeomVertexData(name, GeomVertexFormat.getV3n3c4(), Geom.UHStatic)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    col = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)

    rings: list[list[tuple[float, float, float]]] = []
    centers: list[tuple[float, float, float]] = []
    for i in range(n_span):
        u = i / (n_span - 1)
        r = r_root + u * (r_tip - r_root)

        # Organic Gemfan 1219S / HQ 31mm paddle chord envelope
        if u < 0.16:
            chord = 0.0020 + (u / 0.16) * 0.0032
        elif u < 0.74:
            s = (u - 0.16) / 0.58
            chord = 0.0052 + 0.0019 * math.sin(math.pi * s)
        else:
            s = (u - 0.74) / 0.26
            chord = max(0.0005, 0.0052 * math.sqrt(max(0.0, 1.0 - s * s)))

        thick = max(0.00026, 0.00068 * (1.0 - 0.58 * u))
        sweep_y = spin_sign * 0.0021 * math.sin(math.pi * u) * (1.0 - 0.42 * u)
        pitch_rad = spin_sign * math.radians(30.0 - 15.0 * u)
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)

        centers.append((r, sweep_y, 0.0))
        ring_pts: list[tuple[float, float, float]] = []
        for k in range(n_prof + 1):
            a = prof_angles[k]
            c_loc = 0.5 * math.cos(a) * chord
            camber = 0.075 * chord * (1.0 - (2.0 * c_loc / max(chord, 1e-6)) ** 2)
            t_loc = 0.5 * math.sin(a) * thick + camber
            yl = sweep_y + c_loc * cp - t_loc * sp
            zl = c_loc * sp + t_loc * cp
            ring_pts.append((r, yl, zl))
        rings.append(ring_pts)

    idx = 0
    ring_starts: list[int] = []
    for i in range(n_span):
        ring_starts.append(idx)
        cx, cy, cz = centers[i]
        for k in range(n_prof + 1):
            p = rings[i][k]
            p_prev = rings[i][(k - 1) % n_prof]
            p_next = rings[i][(k + 1) % n_prof]
            i_prev = max(0, i - 1)
            i_next = min(n_span - 1, i + 1)
            dr_v = (
                rings[i_next][k][0] - rings[i_prev][k][0],
                rings[i_next][k][1] - rings[i_prev][k][1],
                rings[i_next][k][2] - rings[i_prev][k][2],
            )
            dc_v = (p_next[0] - p_prev[0], p_next[1] - p_prev[1], p_next[2] - p_prev[2])
            nn = _normalize3(*_cross3(dc_v, dr_v))
            # Ensure normal always points outward away from blade centerline
            out_hint = (p[0] - cx, p[1] - cy, p[2] - cz)
            if _dot3(nn, out_hint) < 0.0:
                nn = (-nn[0], -nn[1], -nn[2])
            vertex.addData3f(*p)
            normal.addData3f(*nn)
            col.addData4f(*color)
            idx += 1

    for i in range(n_span - 1):
        r0 = ring_starts[i]
        r1 = ring_starts[i + 1]
        for k in range(n_prof):
            # Outward-facing CCW winding around closed airfoil skin
            tris.addVertices(r0 + k, r1 + k + 1, r0 + k + 1)
            tris.addVertices(r0 + k, r1 + k, r1 + k + 1)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    return node


def _build_3blade_prop_node(
    name: str,
    blade_radius_m: float,
    color: tuple[float, float, float, float],
    *,
    spin_sign: float = 1.0,
) -> Any:
    """Create a realistic frosted-white 3-blade swept whoop propeller `NodePath`."""
    from panda3d.core import NodePath

    prop_root = NodePath(name)

    hub_profile = [
        (0.0000, -0.0011),
        (0.0023, -0.0011),
        (0.0024, +0.0005),
        (0.0021, +0.0015),
        (0.0014, +0.0022),
        (0.0000, +0.0024),
    ]
    prop_root.attachNewNode(_build_lathe_geom(f"{name}_hub", hub_profile, color, segments=18))

    shaft_cap = _build_cylinder_geom(
        f"{name}_shaft_dot",
        radius=0.00058,
        height=0.0004,
        color=(0.76, 0.80, 0.85, 1.0),
        segments=10,
    )
    sc_np = prop_root.attachNewNode(shaft_cap)
    sc_np.setPos(0.0, 0.0, 0.0023)

    for b in range(3):
        b_np = prop_root.attachNewNode(f"{name}_blade_{b}")
        b_np.setH(b * 120.0)
        b_np.attachNewNode(
            _build_sculpted_whoop_blade_geom(
                f"{name}_blade_mesh_{b}",
                blade_radius_m=blade_radius_m,
                spin_sign=spin_sign,
                color=color,
            )
        )

    return prop_root


# =============================================================================
# High-Detail BETAFPV Air65 II Visual Rig
# =============================================================================


@dataclass
class Air65VisualRig:
    """Panda3D Air65 II scene-graph rig (strictly read-only on physics state)."""

    root_np: Any  # panda3d.core.NodePath in World ENU
    propeller_nodes: tuple[Any, Any, Any, Any]
    spin_signs: tuple[float, float, float, float]
    prop_angles_deg: list[float]
    # Lens position (Body FLU) and uptilt of the modeled camera, if the model defines them
    camera_position_m: tuple[float, float, float] | None = None
    camera_tilt_deg: float | None = None

    def update_from_state(self, state: RigidBodyState, dt_render_s: float = 0.0) -> None:
        """Update visual pose and propeller spin angles from an immutable `RigidBodyState`."""
        from panda3d.core import LPoint3f, LQuaternionf

        p = state.position_w
        q = state.quaternion_wb  # [w, x, y, z], Body FLU -> World ENU
        self.root_np.setPos(LPoint3f(float(p[0]), float(p[1]), float(p[2])))
        # Panda3D LQuaternionf constructor takes (r, i, j, k) == (w, x, y, z)
        self.root_np.setQuat(LQuaternionf(float(q[0]), float(q[1]), float(q[2]), float(q[3])))

        if dt_render_s > 0.0:
            for i in range(4):
                omega = float(state.motor_omega_rad_s[i])
                # Visual spin angle integration (CW = -Z, CCW = +Z in FLU)
                delta_deg = math.degrees(self.spin_signs[i] * omega * dt_render_s)
                self.prop_angles_deg[i] = (self.prop_angles_deg[i] + delta_deg) % 360.0
                self.propeller_nodes[i].setH(self.prop_angles_deg[i])


def build_procedural_air65(
    parent_np: Any,
    layout: QuadXMotorLayout,
    vehicle_cfg: VehicleConfig | None = None,
) -> Air65VisualRig:
    """Build a >=90% photo-faithful procedural BETAFPV Air65 II model in Body FLU coordinates."""
    from panda3d.core import TransparencyAttrib

    cfg_duct_r = (
        0.5 * mm_to_m(vehicle_cfg.frame.duct_diameter_mm.value)
        if (vehicle_cfg is not None and vehicle_cfg.frame.duct_diameter_mm.value is not None)
        else 0.0165
    )
    duct_inner_r = max(0.0163, cfg_duct_r - 0.0001)
    duct_outer_r = duct_inner_r + 0.00105
    prop_radius = duct_inner_r - 0.0008  # 31 mm props inside ~34.7 mm outer translucent shrouds

    root = parent_np.attachNewNode("air65_drone")

    # Layered scene hierarchy so translucent parts sort cleanly over opaque electronics
    opaque_root = root.attachNewNode("air65_opaque")
    frame_root = root.attachNewNode("air65_frame_translucent")
    props_root = root.attachNewNode("air65_props_translucent")
    canopy_root = root.attachNewNode("air65_canopy_translucent")

    # Hardware-matched BETAFPV Air65 II Material Palette
    c_frame_duct = (0.31, 0.72, 0.99, 0.66)       # Translucent crystal sky-blue whoop shroud
    c_frame_rib = (0.28, 0.69, 0.97, 0.84)        # Slightly denser sky-blue for struts & feet
    c_canopy_clear = (0.93, 0.96, 0.99, 0.72)     # Frosted-clear injection-molded Air Canopy
    c_prop_white = (0.95, 0.97, 1.00, 0.86)       # Frosted milky-white 3-blade props
    c_pcb_black = (0.09, 0.10, 0.12, 1.0)         # Matte-black 5-in-1 AIO PCB
    c_chip_dark = (0.14, 0.15, 0.18, 1.0)         # STM32 / IMU / MOSFET packages
    c_elrs_red = (0.76, 0.22, 0.16, 1.0)          # Signature terracotta-red ELRS/RF block
    c_gold_pad = (0.86, 0.68, 0.25, 1.0)          # Gold/copper solder pads
    c_grommet_yel = (0.76, 0.58, 0.18, 1.0)       # Subtle amber rubber damping grommets
    c_steel = (0.86, 0.89, 0.93, 1.0)             # Stainless M1.4 screws & motor shaft
    c_motor_silver = (0.79, 0.82, 0.86, 1.0)      # Brushed satin silver-titanium 0702 bell
    c_motor_groove = (0.56, 0.60, 0.66, 1.0)      # Subtle CNC vertical ventilation grooves
    c_motor_blue = (0.24, 0.67, 0.95, 1.0)        # Anodized ice-blue 0702 bell crown
    c_copper = (0.74, 0.42, 0.16, 1.0)            # Copper stator windings inside bell
    c_wire_black = (0.09, 0.10, 0.12, 1.0)        # Matte black silicone wires & antenna boot
    c_cam_black = (0.12, 0.13, 0.15, 1.0)         # Matte charcoal C03 camera bezel & housing
    c_lens_glass = (0.07, 0.10, 0.15, 1.0)        # Dark recessed convex optical glass lens
    c_lens_glint = (0.36, 0.54, 0.68, 1.0)        # Subtle realistic optical AR reflection
    c_bt20_white = (0.94, 0.95, 0.97, 1.0)        # White BT2.0 battery plug housing
    c_ant_whip = (0.84, 0.87, 0.90, 1.0)          # Exposed active coax dipole whip tip
    c_batt_pack = (0.20, 0.24, 0.30, 1.0)         # Compact low-profile 1S LiHV pouch underneath

    mat_frame = _make_specular_material("air65_frame_mat", (0.75, 0.92, 1.0, 1.0), 56.0)
    mat_canopy = _make_specular_material("air65_canopy_mat", (0.95, 0.98, 1.0, 1.0), 74.0)
    mat_prop = _make_specular_material("air65_prop_mat", (0.92, 0.95, 1.0, 1.0), 58.0)
    mat_metal = _make_specular_material("air65_metal_mat", (0.98, 0.99, 1.0, 1.0), 96.0)
    mat_anodized = _make_specular_material("air65_anodized_mat", (0.58, 0.88, 1.0, 1.0), 84.0)
    mat_glass = _make_specular_material("air65_glass_mat", (1.0, 1.0, 1.0, 1.0), 120.0)
    mat_matte = _make_specular_material("air65_matte_mat", (0.14, 0.15, 0.17, 1.0), 16.0)

    for layer_np, mat, bin_order in (
        (frame_root, mat_frame, 10),
        (props_root, mat_prop, 20),
        (canopy_root, mat_canopy, 30),
    ):
        layer_np.setMaterial(mat)
        layer_np.setTransparency(TransparencyAttrib.MAlpha)
        layer_np.setBin("transparent", bin_order)

    opaque_root.setMaterial(mat_matte)

    # =========================================================================
    # 1. CENTRAL 45-DEG DIAMOND 5-IN-1 AIO FLIGHT CONTROLLER PCB (25.5x25.5 mm)
    # =========================================================================
    fc_corner_r = 0.01803  # 25.5 mm / sqrt(2) -> 4 cardinal screw posts at (+/-18, 0), (0, +/-18)
    fc_z = 0.0004
    pcb_np = opaque_root.attachNewNode(
        _build_rounded_diamond_pcb("fc_diamond_pcb", fc_corner_r, 0.0011, c_pcb_black)
    )
    pcb_np.setPos(0.0, 0.0, fc_z)

    # Signature terracotta-red ELRS / shielded RF rectangular block on PCB
    elrs_np = opaque_root.attachNewNode(_build_box_geom("fc_elrs_red", 0.0094, 0.0038, 0.0019, c_elrs_red))
    elrs_np.setPos(-0.0020, -0.0020, fc_z + 0.00145)
    elrs_np.setH(45.0)

    for dx_s, dy_s in ((-0.0046, -0.0046), (0.0006, 0.0006)):
        clip = opaque_root.attachNewNode(_build_box_geom("fc_rf_clip", 0.0014, 0.0011, 0.0011, c_steel))
        clip.setPos(dx_s, dy_s, fc_z + 0.00105)
        clip.setH(45.0)
        clip.setMaterial(mat_metal, 1)

    # Black STM32 MCU + ICM42688P IMU + 4 ESC MOSFET chips
    mcu_np = opaque_root.attachNewNode(_build_box_geom("fc_mcu", 0.0052, 0.0052, 0.00085, c_chip_dark))
    mcu_np.setPos(-0.0072, 0.0024, fc_z + 0.0009)
    mcu_np.setH(45.0)

    imu_np = opaque_root.attachNewNode(_build_box_geom("fc_imu", 0.0030, 0.0030, 0.0008, c_chip_dark))
    imu_np.setPos(0.0052, 0.0014, fc_z + 0.00088)
    imu_np.setH(45.0)

    for mx_c, my_c in ((0.0056, -0.0056), (-0.0056, -0.0056), (0.0056, 0.0056), (-0.0056, 0.0056)):
        fet = opaque_root.attachNewNode(_build_box_geom("fc_mosfet", 0.0028, 0.0024, 0.0007, c_chip_dark))
        fet.setPos(mx_c, my_c, fc_z + 0.00085)
        fet.setH(45.0)

    # Gold solder pads & micro SMD capacitors/resistors along diamond PCB edges
    smd_specs = [
        (0.0085, -0.0038, 0.0016, 0.0010, c_gold_pad),
        (0.0068, -0.0082, 0.0015, 0.0010, c_gold_pad),
        (0.0025, -0.0102, 0.0017, 0.0010, c_steel),
        (-0.0025, -0.0102, 0.0017, 0.0010, c_gold_pad),
        (-0.0078, -0.0078, 0.0015, 0.0010, c_gold_pad),
        (-0.0102, -0.0025, 0.0016, 0.0010, c_steel),
        (-0.0102, 0.0032, 0.0016, 0.0010, c_gold_pad),
        (-0.0040, 0.0088, 0.0016, 0.0010, c_gold_pad),
        (0.0038, 0.0088, 0.0016, 0.0010, c_steel),
        (0.0088, 0.0038, 0.0016, 0.0010, c_gold_pad),
        (0.0012, -0.0065, 0.0012, 0.0008, c_steel),
        (-0.0042, 0.0042, 0.0013, 0.0009, c_gold_pad),
    ]
    for sx_p, sy_p, w_p, l_p, col_p in smd_specs:
        pad = opaque_root.attachNewNode(_build_box_geom("fc_smd", w_p, l_p, 0.00048, col_p))
        pad.setPos(sx_p, sy_p, fc_z + 0.00076)
        pad.setH(45.0)
        pad.setMaterial(mat_metal, 1)

    # 4 Cardinal Diamond FC Standoffs, subtle Rubber Grommets, & Brushed Silver M1.4 Screws
    cardinal_mounts = [
        (+fc_corner_r, 0.0),   # Front (+X)
        (0.0, -fc_corner_r),   # Right (-Y)
        (-fc_corner_r, 0.0),   # Rear (-X)
        (0.0, +fc_corner_r),   # Left (+Y)
    ]
    for m_idx, (cx, cy) in enumerate(cardinal_mounts):
        post = frame_root.attachNewNode(
            _build_cylinder_geom(f"fc_post_{m_idx}", 0.0022, 0.0038, c_frame_rib, segments=14)
        )
        post.setPos(cx, cy, -0.0023)

        # Subtle amber damping grommet tucked neatly around PCB ear
        grom = opaque_root.attachNewNode(
            _build_cylinder_geom(f"fc_grommet_{m_idx}", 0.0022, 0.0019, c_grommet_yel, segments=16)
        )
        grom.setPos(cx, cy, fc_z + 0.0001)

        # Flat stainless M1.4 button-head screw atop the clear canopy ear
        screw_profile = [
            (0.0000, 0.0000),
            (0.00185, 0.0000),
            (0.00185, 0.00055),
            (0.00145, 0.00095),
            (0.0000, 0.00095),
        ]
        screw = opaque_root.attachNewNode(
            _build_lathe_geom(f"fc_screw_{m_idx}", screw_profile, c_steel, segments=18)
        )
        screw.setPos(cx, cy, fc_z + 0.00215)
        screw.setMaterial(mat_metal, 1)

        for rot_h in (0.0, 90.0):
            slot_np = opaque_root.attachNewNode(
                _build_box_geom(f"screw_slot_{m_idx}_{rot_h:.0f}", 0.0014, 0.00026, 0.00014, c_motor_groove)
            )
            slot_np.setPos(cx, cy, fc_z + 0.00312)
            slot_np.setH(rot_h)

    # =========================================================================
    # 2. TRANSLUCENT SKY-BLUE AIR65 II WHOOP FRAME (ALL 4 DUCTS, BRIDGES, FEET)
    # =========================================================================
    duct_profile = [
        (duct_inner_r + 0.0002, -0.0044),
        (duct_outer_r - 0.0002, -0.0044),
        (duct_outer_r, -0.0039),
        (duct_outer_r, +0.0038),
        (duct_outer_r - 0.0002, +0.0043),
        (duct_inner_r + 0.0002, +0.0043),
        (duct_inner_r, +0.0038),
        (duct_inner_r, -0.0039),
        (duct_inner_r + 0.0002, -0.0044),
    ]

    prop_nodes: list[Any] = []
    spin_signs: list[float] = []

    for slot in layout.slots:
        mx = float(slot.position_body_m[0])
        my = float(slot.position_body_m[1])
        mz = float(slot.position_body_m[2])
        m_id = slot.motor_id

        # 2a. Fresh GeomNode per duct so ALL 4 circular shrouds render at their exact motor centers
        d_np = frame_root.attachNewNode(
            _build_lathe_geom(f"air65_duct_ring_{m_id}", duct_profile, c_frame_duct, segments=40)
        )
        d_np.setPos(mx, my, mz)

        # 2b. Sky-blue circular motor cup + 4 radial spider struts joining cleanly to duct bottom rim
        cup = frame_root.attachNewNode(
            _build_cylinder_geom(
                f"motor_cup_{m_id}",
                radius=0.0054,
                height=0.0017,
                color=c_frame_rib,
                segments=18,
                hollow_inner_radius=0.0020,
            )
        )
        cup.setPos(mx, my, mz - 0.0036)

        base_out_ang = math.atan2(my, mx)
        for sp_k in range(4):
            a = base_out_ang + sp_k * 0.5 * math.pi + 0.25 * math.pi
            p_in = (mx + 0.0047 * math.cos(a), my + 0.0047 * math.sin(a), mz - 0.0037)
            p_mid = (mx + 0.0110 * math.cos(a), my + 0.0110 * math.sin(a), mz - 0.0040)
            p_out = (mx + (duct_inner_r + 0.0003) * math.cos(a), my + (duct_inner_r + 0.0003) * math.sin(a), mz - 0.0038)
            frame_root.attachNewNode(
                _build_tube_along_curve(
                    f"spider_{m_id}_{sp_k}",
                    [p_in, p_mid, p_out],
                    [0.00095, 0.00080, 0.00085],
                    c_frame_rib,
                    segments=8,
                    aspect_b=0.68,
                    up_hint=(0.0, 0.0, 1.0),
                )
            )

        # 2c. Two sleek flush downward arched landing fins under each outer duct rim (matched to photo)
        for foot_off_deg in (-24.0, +24.0):
            a_c = base_out_ang + math.radians(foot_off_deg)
            a_l = a_c - 0.095
            a_r = a_c + 0.095
            r_f = duct_outer_r - 0.0005
            foot_pts = _cubic_bezier(
                (mx + r_f * math.cos(a_l), my + r_f * math.sin(a_l), mz - 0.0041),
                (mx + r_f * math.cos(a_l + 0.025), my + r_f * math.sin(a_l + 0.025), mz - 0.0072),
                (mx + r_f * math.cos(a_r - 0.025), my + r_f * math.sin(a_r - 0.025), mz - 0.0072),
                (mx + r_f * math.cos(a_r), my + r_f * math.sin(a_r), mz - 0.0041),
                steps=10,
            )
            frame_root.attachNewNode(
                _build_tube_along_curve(
                    f"landing_foot_{m_id}_{foot_off_deg:+.0f}",
                    foot_pts,
                    0.00068,
                    c_frame_rib,
                    segments=7,
                    aspect_b=0.58,
                )
            )

        # 2d. Seamless curved structural sky-blue ribs tying each duct wall cleanly to its two cardinal FC posts
        sx_sign = 1.0 if mx >= 0.0 else -1.0
        sy_sign = 1.0 if my >= 0.0 else -1.0
        for (px, py) in ((sx_sign * fc_corner_r, 0.0), (0.0, sy_sign * fc_corner_r)):
            ang_to_post = math.atan2(py - my, px - mx)
            d_pt = (
                mx + (duct_outer_r - 0.0004) * math.cos(ang_to_post),
                my + (duct_outer_r - 0.0004) * math.sin(ang_to_post),
                -0.0033,
            )
            p_end = (px, py, -0.0031)
            p_mid = (0.5 * (d_pt[0] + px), 0.5 * (d_pt[1] + py), -0.0034)
            frame_root.attachNewNode(
                _build_tube_along_curve(
                    f"frame_brace_{m_id}_{px:+.3f}_{py:+.3f}",
                    [d_pt, p_mid, p_end],
                    [0.00110, 0.00095, 0.00110],
                    c_frame_rib,
                    segments=8,
                    aspect_b=0.68,
                    up_hint=(0.0, 0.0, 1.0),
                )
            )

        # =====================================================================
        # 3. 0702 BRUSHLESS MOTOR (BRUSHED SILVER BELL + ICE-BLUE CROWN + 3 WIRES)
        # =====================================================================
        m_root = opaque_root.attachNewNode(f"motor_0702_{m_id}")
        m_root.setPos(mx, my, mz)

        stator = m_root.attachNewNode(
            _build_cylinder_geom(f"stator_{m_id}", 0.0033, 0.0035, c_copper, segments=16)
        )
        stator.setPos(0.0, 0.0, -0.0002)
        stator.setMaterial(mat_metal, 1)

        bell_profile = [
            (0.0039, -0.0026),
            (0.0046, -0.0022),
            (0.0046, +0.0015),
            (0.0043, +0.0019),
            (0.0034, +0.0019),
        ]
        bell = m_root.attachNewNode(
            _build_lathe_geom(f"motor_bell_{m_id}", bell_profile, c_motor_silver, segments=26)
        )
        bell.setMaterial(mat_metal, 1)

        # Subtle machined silver-grey micro-grooves around brushed 0702 bell
        for sl_k in range(10):
            a_sl = sl_k * (2.0 * math.pi / 10.0)
            sl_np = m_root.attachNewNode(
                _build_box_geom(f"bell_slot_{m_id}_{sl_k}", 0.00025, 0.00065, 0.0022, c_motor_groove)
            )
            sl_np.setPos(0.00456 * math.cos(a_sl), 0.00456 * math.sin(a_sl), -0.00035)
            sl_np.setH(math.degrees(a_sl))
            sl_np.setMaterial(mat_metal, 1)

        # Anodized ice-blue top crown ring + 3 radial cooling spokes
        crown = m_root.attachNewNode(
            _build_cylinder_geom(
                f"motor_crown_{m_id}",
                radius=0.00445,
                height=0.0007,
                color=c_motor_blue,
                segments=24,
                hollow_inner_radius=0.0025,
            )
        )
        crown.setPos(0.0, 0.0, 0.00205)
        crown.setMaterial(mat_anodized, 1)

        for sp_k in range(3):
            sp_np = m_root.attachNewNode(
                _build_box_geom(f"crown_spoke_{m_id}_{sp_k}", 0.0032, 0.00085, 0.0006, c_motor_blue)
            )
            sp_np.setPos(0.0, 0.0, 0.00205)
            sp_np.setH(sp_k * 120.0)
            sp_np.setMaterial(mat_anodized, 1)

        hub_boss = m_root.attachNewNode(
            _build_cylinder_geom(f"crown_hub_{m_id}", 0.0014, 0.0009, c_motor_blue, segments=14)
        )
        hub_boss.setPos(0.0, 0.0, 0.0021)
        hub_boss.setMaterial(mat_anodized, 1)

        shaft = m_root.attachNewNode(
            _build_cylinder_geom(f"motor_shaft_{m_id}", 0.00055, 0.0036, c_steel, segments=10)
        )
        shaft.setPos(0.0, 0.0, 0.0033)
        shaft.setMaterial(mat_metal, 1)

        # Black motor wire plug boot + 3 parallel curved matte-black silicone leads flowing to FC PCB
        ang_in = math.atan2(-my, -mx)
        c_in, s_in = math.cos(ang_in), math.sin(ang_in)
        perp_x, perp_y = -s_in, c_in

        boot = opaque_root.attachNewNode(_build_box_geom(f"motor_boot_{m_id}", 0.0032, 0.0036, 0.0019, c_wire_black))
        boot.setPos(mx + 0.0056 * c_in, my + 0.0056 * s_in, mz - 0.0026)
        boot.setH(math.degrees(ang_in))

        for w_idx, w_lat in enumerate((-0.00105, 0.0, +0.00105)):
            p0 = (
                mx + 0.0066 * c_in + w_lat * perp_x,
                my + 0.0066 * s_in + w_lat * perp_y,
                mz - 0.0026,
            )
            p1 = (
                mx + 0.0125 * c_in + w_lat * 1.12 * perp_x,
                my + 0.0125 * s_in + w_lat * 1.12 * perp_y,
                mz - 0.0028,
            )
            p2 = (
                0.42 * mx + w_lat * 1.05 * perp_x,
                0.42 * my + w_lat * 1.05 * perp_y,
                fc_z - 0.0010,
            )
            p3 = (
                0.34 * mx + w_lat * 0.90 * perp_x,
                0.34 * my + w_lat * 0.90 * perp_y,
                fc_z - 0.0002,
            )
            wire_pts = _cubic_bezier(p0, p1, p2, p3, steps=10)
            opaque_root.attachNewNode(
                _build_tube_along_curve(f"motor_wire_{m_id}_{w_idx}", wire_pts, 0.00038, c_wire_black, segments=6)
            )

        # =====================================================================
        # 4. FROSTED MILKY-WHITE 3-BLADE SWEPT WHOOP PROPELLER (31 mm)
        # =====================================================================
        spin_sign = -1.0 if str(slot.spin_direction).upper() == "CW" else 1.0
        prop_np = _build_3blade_prop_node(
            f"prop_{m_id}",
            blade_radius_m=prop_radius,
            color=c_prop_white,
            spin_sign=spin_sign,
        )
        prop_np.reparentTo(props_root)
        prop_np.setPos(mx, my, mz + 0.0029)
        prop_np.setH((m_id - 1) * 37.0)
        prop_nodes.append(prop_np)
        spin_signs.append(spin_sign)

    # Inner diamond frame rails & graceful curved inter-duct outer bridge arcs
    for c_idx in range(4):
        p_a = cardinal_mounts[c_idx]
        p_b = cardinal_mounts[(c_idx + 1) % 4]
        rail_pts = _cubic_bezier(
            (p_a[0], p_a[1], -0.0032),
            (0.75 * p_a[0] + 0.25 * p_b[0], 0.75 * p_a[1] + 0.25 * p_b[1], -0.0034),
            (0.25 * p_a[0] + 0.75 * p_b[0], 0.25 * p_a[1] + 0.75 * p_b[1], -0.0034),
            (p_b[0], p_b[1], -0.0032),
            steps=8,
        )
        frame_root.attachNewNode(
            _build_tube_along_curve(
                f"fc_subframe_rail_{c_idx}",
                rail_pts,
                0.00105,
                c_frame_rib,
                segments=8,
                aspect_b=0.68,
                up_hint=(0.0, 0.0, 1.0),
            )
        )

    # 4 concave scalloped outer bridges curving smoothly inward via each cardinal FC standoff
    arm_xy = 0.02298
    bridge_defs = [
        ((+arm_xy, +arm_xy), (+arm_xy, -arm_xy), (+0.0195, 0.0)),   # Front bridge
        ((-arm_xy, +arm_xy), (-arm_xy, -arm_xy), (-0.0195, 0.0)),   # Rear bridge
        ((+arm_xy, +arm_xy), (-arm_xy, +arm_xy), (0.0, +0.0195)),   # Left bridge
        ((+arm_xy, -arm_xy), (-arm_xy, -arm_xy), (0.0, -0.0195)),   # Right bridge
    ]
    for b_idx, ((x1, y1), (x2, y2), (bx, by)) in enumerate(bridge_defs):
        a1 = math.atan2(by - y1, bx - x1)
        a2 = math.atan2(by - y2, bx - x2)
        p_s = (x1 + (duct_outer_r - 0.0005) * math.cos(a1), y1 + (duct_outer_r - 0.0005) * math.sin(a1), -0.0030)
        p_e = (x2 + (duct_outer_r - 0.0005) * math.cos(a2), y2 + (duct_outer_r - 0.0005) * math.sin(a2), -0.0030)
        ctrl = (bx, by, -0.0032)
        b_pts = _cubic_bezier(p_s, ctrl, ctrl, p_e, steps=10)
        frame_root.attachNewNode(
            _build_tube_along_curve(
                f"outer_duct_bridge_{b_idx}",
                b_pts,
                0.00105,
                c_frame_rib,
                segments=8,
                aspect_b=0.65,
                up_hint=(0.0, 0.0, 1.0),
            )
        )

    # Compact underslung sky-blue battery cage + sleek low-profile 1S 320mAh pouch tucked neatly under belly
    for side_y in (-0.0058, +0.0058):
        cage_pts = [
            (-0.011, side_y, -0.0035),
            (-0.011, side_y, -0.0088),
            (+0.011, side_y, -0.0088),
            (+0.011, side_y, -0.0035),
        ]
        frame_root.attachNewNode(
            _build_tube_along_curve(f"batt_cage_{side_y:+.4f}", cage_pts, 0.00075, c_frame_rib, segments=6)
        )
    for x_bar in (-0.009, +0.009):
        frame_root.attachNewNode(
            _build_tube_along_curve(
                f"batt_strap_{x_bar:+.3f}",
                [(x_bar, -0.0058, -0.0088), (x_bar, +0.0058, -0.0088)],
                0.00075,
                c_frame_rib,
                segments=6,
            )
        )

    batt_np = opaque_root.attachNewNode(_build_box_geom("battery_1s_320", 0.032, 0.0098, 0.0046, c_batt_pack))
    batt_np.setPos(-0.001, 0.0, -0.0061)
    batt_label = opaque_root.attachNewNode(
        _build_box_geom("battery_lava_stripe", 0.018, 0.0100, 0.0019, c_motor_blue)
    )
    batt_label.setPos(-0.001, 0.0, -0.0061)

    # =========================================================================
    # 5. ICONIC TRANSLUCENT FROSTED-CLEAR SKELETONIZED AIR65 II CANOPY
    # =========================================================================
    cam_pos = (0.0100, 0.0, 0.0112)
    cam_tilt_deg = 22.0

    # 5a. 4 flattened circular frosted-clear canopy mounting ears
    for e_idx, (ex, ey) in enumerate(cardinal_mounts):
        ear = canopy_root.attachNewNode(
            _build_cylinder_geom(
                f"canopy_ear_{e_idx}",
                radius=0.0037,
                height=0.0012,
                color=c_canopy_clear,
                segments=20,
                hollow_inner_radius=0.0013,
            )
        )
        ear.setPos(ex, ey, fc_z + 0.00165)

    # 5b. Sleek sculpted frosted-clear C03 camera hood / shroud hugging the lens bezel cleanly
    hood_pivot = canopy_root.attachNewNode("canopy_camera_hood_pivot")
    hood_pivot.setPos(*cam_pos)
    hood_pivot.setH(-90.0)
    hood_pivot.setP(cam_tilt_deg)
    hood_mesh_root = hood_pivot.attachNewNode("hood_mesh_orient")
    hood_mesh_root.setP(-90.0)
    hood_profile = [
        (0.0047, -0.0022),
        (0.0058, -0.0020),
        (0.0062, +0.0002),
        (0.0059, +0.0024),
        (0.0052, +0.0035),
        (0.0047, +0.0034),
        (0.0047, -0.0022),
    ]
    hood_mesh_root.attachNewNode(
        _build_lathe_geom("canopy_cam_hood", hood_profile, c_canopy_clear, segments=30)
    )

    # 5c. Front twin sculpted Y-ribbons dropping from camera cheeks to Front (+X) screw ear
    for side in (-1.0, +1.0):
        front_leg = _cubic_bezier(
            (0.0178, side * 0.0015, fc_z + 0.0017),
            (0.0156, side * 0.0044, fc_z + 0.0038),
            (0.0138, side * 0.0054, fc_z + 0.0072),
            (0.0110, side * 0.0046, 0.0108),
            steps=14,
        )
        canopy_root.attachNewNode(
            _build_tube_along_curve(
                f"canopy_front_leg_{side:+.0f}",
                front_leg,
                [0.0018, 0.0016, 0.00145, 0.00135, 0.00130, 0.00130, 0.00135,
                 0.00140, 0.00145, 0.00150, 0.00155, 0.00160, 0.00165, 0.00170, 0.00175],
                c_canopy_clear,
                segments=10,
                aspect_b=0.38,
            )
        )

    # 5d. Clean minimalist Air65 II skeletonized side arches (wide open side view of black PCB)
    for side in (-1.0, +1.0):
        # Single graceful sweeping outer arch ribbon (Camera Crown -> Left/Right Screw Ear)
        upper_arch = _cubic_bezier(
            (0.0084, side * 0.0044, 0.0164),
            (0.0018, side * 0.0082, 0.0172),
            (-0.0010, side * 0.0156, 0.0096),
            (0.0000, side * fc_corner_r, fc_z + 0.0018),
            steps=18,
        )
        canopy_root.attachNewNode(
            _build_tube_along_curve(
                f"canopy_side_arch_{side:+.0f}",
                upper_arch,
                0.00215,
                c_canopy_clear,
                segments=10,
                aspect_b=0.32,
            )
        )

        # Flat sculpted rear perimeter skirt rail (Left/Right Ear -> Rear Ear)
        rear_rail = _cubic_bezier(
            (0.0000, side * fc_corner_r, fc_z + 0.0018),
            (-0.0055, side * 0.0148, fc_z + 0.0022),
            (-0.0125, side * 0.0088, fc_z + 0.0022),
            (-fc_corner_r, 0.0, fc_z + 0.0018),
            steps=14,
        )
        canopy_root.attachNewNode(
            _build_tube_along_curve(
                f"canopy_rear_rail_{side:+.0f}",
                rear_rail,
                0.00185,
                c_canopy_clear,
                segments=10,
                aspect_b=0.32,
                up_hint=(0.0, 0.0, 1.0),
            )
        )

        # Slim rear dorsal brace framing VTX antenna cleanly down to Rear (-X) screw ear
        dorsal_leg = _cubic_bezier(
            (0.0062, side * 0.0028, 0.0170),
            (-0.0022, side * 0.0040, 0.0158),
            (-0.0112, side * 0.0036, 0.0092),
            (-fc_corner_r, side * 0.0010, fc_z + 0.0018),
            steps=16,
        )
        canopy_root.attachNewNode(
            _build_tube_along_curve(
                f"canopy_dorsal_leg_{side:+.0f}",
                dorsal_leg,
                0.00140,
                c_canopy_clear,
                segments=10,
                aspect_b=0.36,
            )
        )

    # Top sculpted crown arch over camera collar
    crown_pts = _cubic_bezier(
        (0.0086, -0.0046, 0.0165),
        (0.0074, -0.0018, 0.0182),
        (0.0074, +0.0018, 0.0182),
        (0.0086, +0.0046, 0.0165),
        steps=10,
    )
    canopy_root.attachNewNode(
        _build_tube_along_curve("canopy_crown_bridge", crown_pts, 0.00185, c_canopy_clear, segments=10, aspect_b=0.38)
    )

    # =========================================================================
    # 6. BETAFPV C03 MICRO FPV CAMERA (STEPPED BLACK BEZEL + OPTICAL GLASS LENS)
    # =========================================================================
    cam_pivot = opaque_root.attachNewNode("c03_camera_pivot")
    cam_pivot.setPos(*cam_pos)
    cam_pivot.setH(-90.0)
    cam_pivot.setP(cam_tilt_deg)

    cam_body = cam_pivot.attachNewNode(_build_box_geom("c03_body", 0.0080, 0.0056, 0.0080, c_cam_black))
    cam_body.setPos(0.0, -0.0012, 0.0)

    cam_barrel_root = cam_pivot.attachNewNode("c03_barrel_orient")
    cam_barrel_root.setP(-90.0)
    barrel_profile = [
        (0.0000, -0.0008),
        (0.0047, -0.0008),
        (0.0047, +0.0036),
        (0.0045, +0.0044),
        (0.0045, +0.0059),
        (0.0038, +0.0066),
        (0.0029, +0.0066),
        (0.0025, +0.0057),
        (0.0000, +0.0057),
    ]
    cam_barrel_root.attachNewNode(
        _build_lathe_geom("c03_lens_barrel", barrel_profile, c_cam_black, segments=28)
    )

    # Dark convex optical glass lens dome + subtle realistic AR glint
    lens_profile = [
        (0.0025, +0.0057),
        (0.0021, +0.0063),
        (0.0012, +0.0067),
        (0.0000, +0.0068),
    ]
    lens_np = cam_barrel_root.attachNewNode(
        _build_lathe_geom("c03_optical_glass", lens_profile, c_lens_glass, segments=24)
    )
    lens_np.setMaterial(mat_glass, 1)

    glint = cam_barrel_root.attachNewNode(
        _build_cylinder_geom("c03_lens_glint", 0.00048, 0.00014, c_lens_glint, segments=12)
    )
    glint.setPos(0.00050, -0.00042, 0.00674)
    glint.setMaterial(mat_glass, 1)

    # Tiny red & yellow micro camera harness wires tucked cleanly down to FC
    for w_col, y_off in (((0.84, 0.18, 0.16, 1.0), -0.0016), ((0.90, 0.74, 0.14, 1.0), +0.0015)):
        cwire = _cubic_bezier(
            (0.0064, y_off, 0.0084),
            (0.0046, y_off * 1.35, 0.0052),
            (0.0054, y_off * 1.15, 0.0026),
            (0.0062, y_off * 0.85, fc_z + 0.0006),
            steps=8,
        )
        opaque_root.attachNewNode(
            _build_tube_along_curve(f"cam_wire_{y_off:+.4f}", cwire, 0.00032, w_col, segments=6)
        )

    # =========================================================================
    # 7. REAR ANGLED VTX DIPOLE ANTENNA & WHITE BT2.0 POWER CONNECTOR
    # =========================================================================
    # Anchored inside rear PCB cavity & tilted backward (-X) and upward (+Z) at 44 deg
    # (In Panda3D: H=+90 aligns local +Y with FLU -X Rear; P=-44 tilts local +Z toward local +Y == -X)
    ant_root = opaque_root.attachNewNode("vtx_dipole_antenna")
    ant_root.setPos(-0.0020, -0.0008, 0.0045)
    ant_root.setH(84.0)
    ant_root.setR(0.0)
    ant_root.setP(-44.0)

    boot_profile = [
        (0.0000, 0.0000),
        (0.0010, 0.0000),
        (0.0011, 0.0085),
        (0.0020, 0.0120),
        (0.0022, 0.0205),
        (0.0014, 0.0240),
        (0.00095, 0.0260),
        (0.0000, 0.0260),
    ]
    ant_root.attachNewNode(_build_lathe_geom("vtx_ant_boot", boot_profile, c_wire_black, segments=18))

    # Exposed silver-grey active dipole whip tip extending straight from the black boot
    whip = ant_root.attachNewNode(
        _build_cylinder_geom("vtx_ant_whip", 0.00046, 0.0135, c_ant_whip, segments=10)
    )
    whip.setPos(0.0, 0.0, 0.0260 + 0.00675)
    whip.setMaterial(mat_metal, 1)

    # White BT2.0 power connector tucked cleanly at rear-left behind Rear FC corner + blue/white leads
    bt20_np = opaque_root.attachNewNode(_build_box_geom("bt20_connector", 0.0090, 0.0060, 0.0040, c_bt20_white))
    bt20_np.setPos(-0.0218, +0.0055, -0.0018)
    bt20_np.setH(22.0)

    for p_col, y_p in (((0.18, 0.44, 0.90, 1.0), +0.0028), ((0.90, 0.92, 0.95, 1.0), +0.0050)):
        lead_pts = _cubic_bezier(
            (-0.0100, y_p, fc_z - 0.0003),
            (-0.0145, y_p + 0.0015, -0.0014),
            (-0.0175, y_p + 0.0015, -0.0020),
            (-0.0195, y_p + 0.0010, -0.0018),
            steps=8,
        )
        opaque_root.attachNewNode(
            _build_tube_along_curve(f"bt20_lead_{y_p:+.4f}", lead_pts, 0.00050, p_col, segments=6)
        )

    return Air65VisualRig(
        root_np=root,
        propeller_nodes=(prop_nodes[0], prop_nodes[1], prop_nodes[2], prop_nodes[3]),
        spin_signs=(spin_signs[0], spin_signs[1], spin_signs[2], spin_signs[3]),
        prop_angles_deg=[0.0, 0.0, 0.0, 0.0],
    )
