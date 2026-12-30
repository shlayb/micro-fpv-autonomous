"""Bake realistic light into the flying room for the viewer (`visualization/realistic_room.py`).

Ray-traces soft shadows and light bouncing between floor, walls and gates, for the light that the
photos of the real room show: one warm tube lamp, the bright workshop behind the half-open rolling
door, the lit office windows and the dim parking garage on the open side. Run it again after
changing the room, the gates or the lights below; it needs `panda3d` and `warp-lang`:

    python scripts/bake_room_light.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from air65sim.physics.arena import (  # noqa: E402
    CEILING_COLOR,
    DEFAULT_ARENA,
    OFFICE_WALL_HEIGHT_M,
    WALL_COLOR,
    WINDOW_CENTERS_X_M,
    WINDOW_HEIGHT_M,
    WINDOW_SILL_M,
    WINDOW_WIDTH_M,
)
from air65sim.visualization.realistic_room import (  # noqa: E402
    DOOR_OPEN_M,
    MATERIALS,
    MODEL_PATH,
)
from air65sim.visualization.room import (  # noqa: E402
    _BEAMS,
    _DOOR_HEIGHT,
    _DOOR_Y,
    _SHUTTER,
    _quad,
)

wp.set_module_options({"enable_backward": False})

# Radiance of the light sources (linear RGB; 1.0 is a white wall in good room light)
DOOR_LIGHT = (2.7, 2.75, 2.8)
OFFICE_LIGHT = (1.25, 1.36, 1.33)
GARAGE_LIGHT = (0.40, 0.41, 0.42)
LAMP_LIGHT = (46.0, 40.0, 32.0)
LAMP = ((0.925, 1.215, 2.84), (0.925, 2.405, 2.84), 0.026)  # both ends, diameter
# Longest triangle edge per material [m]: finer where shadows are seen up close
EDGE_M = {"floor": 0.04, "gate": 0.05, "pvc": 0.08, "white_wall": 0.09, "black_wall": 0.09}


def material_of(name: str) -> str | None:
    """Material of a node of the plain scene, or None to leave it out."""
    if name in ("floor",):
        return "floor"
    if name.startswith(("north_", "south_", "east_")):
        return "white_wall"
    if name == "wall_office":
        return "black_wall"
    if name.startswith(("ceiling_", "beam_")):
        return "ceiling"
    if name.endswith("_glass"):
        return "office"
    if name in ("shutter", "opening", "garage"):
        return {"shutter": "shutter", "opening": "workshop", "garage": "garage"}[name]
    if name == "lamp_glow":
        return "lamp"
    if name in ("wall_east", "wall_north", "wall_south_top", "ceiling", "door", "door_gap", "cord"):
        return None
    if name.startswith("flight_gate"):
        return "pvc" if ("_leg_" in name or "_foot_" in name) else "gate"
    return "paint"


def collect() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Triangles `(n, 3, 3)`, their corner normals and colors, and `(n,)` material ids."""
    from panda3d.core import GeomVertexReader, NodePath

    from air65sim.visualization.scene import build_engineering_arena

    root = NodePath("bake")
    build_engineering_arena(root, flatten=False, enable_fog=False)
    a = DEFAULT_ARENA
    x, y0, y1, top = a.x_max_m, a.y_min_m, a.y_max_m, a.ceiling_m
    d0, d1 = _DOOR_Y

    def east(name: str, ya: float, yb: float, za: float, zb: float, at: float, color: Any) -> None:
        corners = ((at, yb, za), (at, ya, za), (at, ya, zb), (at, yb, zb))
        root.attachNewNode(_quad(name, corners, (-1.0, 0.0, 0.0), color))

    # Walls and ceiling stop where the beams touch them, or light would leak along the edges
    under = top - _BEAMS[-1][2]
    east("east_south", y0, d0, 0.0, under, x, WALL_COLOR)
    east("east_north", d1, y1, 0.0, under, x, WALL_COLOR)
    east("east_top", d0, d1, _DOOR_HEIGHT, under, x, WALL_COLOR)
    cuts = [a.x_min_m]
    for center, width, _drop in _BEAMS:
        cuts += [max(center - width / 2, a.x_min_m), min(center + width / 2, x)]
    cuts.append(x)

    def across(name: str, xa: float, xb: float, za: float, zb: float, y: float) -> None:
        if xb - xa < 1e-6:
            return
        north = y == y1
        xs = (xa, xb) if north else (xb, xa)
        corners = ((xs[0], y, za), (xs[1], y, za), (xs[1], y, zb), (xs[0], y, zb))
        normal = (0.0, -1.0 if north else 1.0, 0.0)
        root.attachNewNode(_quad(name, corners, normal, WALL_COLOR))

    for k in range(len(cuts) - 1):
        xa, xb = cuts[k], cuts[k + 1]
        bottom = top - _BEAMS[k // 2][2] if k % 2 else top  # odd pieces lie behind a beam
        across("north_wall", xa, xb, 0.0, bottom, y1)
        if bottom > OFFICE_WALL_HEIGHT_M + 1e-6:
            across("south_wall", xa, xb, OFFICE_WALL_HEIGHT_M, bottom, y0)
        if k % 2 == 0 and xb - xa > 1e-6:
            corners = ((xa, y1, top), (xb, y1, top), (xb, y0, top), (xa, y0, top))
            root.attachNewNode(_quad("ceiling_part", corners, (0.0, 0.0, -1.0), CEILING_COLOR))
    deep = x + 0.10
    for name, y, n in (("east_jamb_s", d0, 1.0), ("east_jamb_n", d1, -1.0)):
        corners = ((deep, y, 0.0), (x, y, 0.0), (x, y, _DOOR_HEIGHT), (deep, y, _DOOR_HEIGHT))
        if n < 0.0:
            corners = (corners[1], corners[0], corners[3], corners[2])
        root.attachNewNode(_quad(name, corners, (0.0, n, 0.0), WALL_COLOR))
    sill = ((x, d0, 0.0), (deep, d0, 0.0), (deep, d1, 0.0), (x, d1, 0.0))
    root.attachNewNode(_quad("floor", sill, (0.0, 0.0, 1.0), (0.56, 0.56, 0.54)))
    east("shutter", d0, d1, DOOR_OPEN_M, _DOOR_HEIGHT, x + 0.05, _SHUTTER)
    east("opening", d0, d1, 0.0, DOOR_OPEN_M, deep, (0.0, 0.0, 0.0))
    w = a.x_min_m - 0.06
    corners = ((w, y0, 0.0), (w, y1, 0.0), (w, y1, 2.8), (w, y0, 2.8))
    root.attachNewNode(_quad("garage", corners, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)))

    tris: list[np.ndarray] = []
    norms: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    mats: list[int] = []
    for path in root.findAllMatches("**/+GeomNode"):
        name = path.getName()
        material = material_of(name)
        if material is None:
            continue
        to_world = path.getMat(root)
        for geom in path.node().getGeoms():
            data = geom.getVertexData()
            readers = [GeomVertexReader(data, c) for c in ("vertex", "normal", "color")]
            p, n, c = [], [], []
            while not readers[0].isAtEnd():
                p.append(tuple(to_world.xformPoint(readers[0].getData3())))
                n.append(tuple(to_world.xformVec(readers[1].getData3())))
                c.append(tuple(readers[2].getData4())[:3])
            pa, na, ca = np.array(p), np.array(n), np.array(c)
            for prim in geom.getPrimitives():
                prim = prim.decompose()
                index = np.array(prim.getVertexList()).reshape(-1, 3)
                tris.extend(pa[index])
                norms.extend(na[index])
                colors.extend(ca[index])
                mats.extend([MATERIALS.index(material)] * len(index))
    p, n, c, m = np.array(tris), np.array(norms), np.array(colors), np.array(mats)
    # Drop what faces out of the room, so that a camera outside looks in past beams and frames
    middle, facing = p.mean(axis=1), n.mean(axis=1)
    out = np.zeros(len(p), dtype=bool)
    for axis, lo, hi in ((0, a.x_min_m, 99.0), (1, y0, y1), (2, -99.0, top)):
        out |= (middle[:, axis] < lo + 2e-3) & (facing[:, axis] < -0.5)
        out |= (middle[:, axis] > hi - 2e-3) & (facing[:, axis] > 0.5)
    return p[~out], n[~out], c[~out], m[~out]


def refine(p: np.ndarray, n: np.ndarray, c: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, ...]:
    """Split every too long edge at its middle, so neighbors keep sharing their corners."""
    limit = np.array([EDGE_M.get(name, 0.12) for name in MATERIALS])
    for _ in range(40):
        lengths = np.linalg.norm(p[:, [1, 2, 0]] - p, axis=2)  # edges 01, 12, 20
        longest = lengths.argmax(axis=1)
        split = lengths.max(axis=1) > limit[m]
        if not split.any():
            break
        rows, k = np.nonzero(split)[0], longest[split]
        a, b, o = k, (k + 1) % 3, (k + 2) % 3
        parts = []
        for arr in (p, n, c):
            va, vb, vo = arr[rows, a], arr[rows, b], arr[rows, o]
            mid = 0.5 * (va + vb)
            new = np.concatenate([np.stack([va, mid, vo], 1), np.stack([mid, vb, vo], 1)])
            parts.append(np.concatenate([arr[~split], new]))
        p, n, c = parts
        m = np.concatenate([m[~split], m[rows], m[rows]])
    return p, n, c, m


@wp.func
def _frame_dir(n: wp.vec3f, u: wp.float32, v: wp.float32) -> wp.vec3f:
    """Cosine-distributed direction around `n`."""
    side = wp.where(wp.abs(n[2]) < 0.9, wp.vec3f(0.0, 0.0, 1.0), wp.vec3f(1.0, 0.0, 0.0))
    t = wp.normalize(wp.cross(side, n))
    r, a = wp.sqrt(u), 6.2831853 * v
    return t * (r * wp.cos(a)) + wp.cross(n, t) * (r * wp.sin(a)) + n * wp.sqrt(1.0 - u)


@wp.kernel
def _direct(
    mesh: wp.uint64,
    point: wp.array(dtype=wp.vec3f),
    normal: wp.array(dtype=wp.vec3f),
    corner: wp.vec3f,
    edge_u: wp.vec3f,
    edge_v: wp.vec3f,
    facing: wp.vec3f,  # zero: a tube along edge_u whose diameter is the length of edge_v
    light: wp.vec3f,
    nu: wp.int32,
    nv: wp.int32,
    out: wp.array(dtype=wp.vec3f),
):
    i = wp.tid()
    rng = wp.rand_init(11, i)
    tube = wp.length(facing) < 0.5
    area = wp.where(tube, wp.length(edge_u) * wp.length(edge_v), wp.length(wp.cross(edge_u, edge_v)))
    total = float(0.0)
    for a in range(nu):
        for b in range(nv):
            s = corner + edge_u * ((float(a) + wp.randf(rng)) / float(nu))
            if not tube:
                s = s + edge_v * ((float(b) + wp.randf(rng)) / float(nv))
            to = s - point[i]
            r = wp.length(to)
            d = to / r
            here = wp.dot(normal[i], d)
            there = -wp.dot(facing, d)
            if tube:
                along = wp.dot(d, wp.normalize(edge_u))
                there = wp.sqrt(wp.max(0.0, 1.0 - along * along))
            if here <= 0.0 or there <= 0.0:
                continue
            if not wp.mesh_query_ray_anyhit(mesh, point[i], d, r - 0.02):
                total += here * there / wp.max(r * r, 0.0025)
    out[i] += light * (total * area / float(nu * nv))


@wp.kernel
def _bounce(
    mesh: wp.uint64,
    point: wp.array(dtype=wp.vec3f),
    normal: wp.array(dtype=wp.vec3f),
    index: wp.array(dtype=wp.int32),
    radiosity: wp.array(dtype=wp.vec3f),
    samples: wp.int32,
    seed: wp.int32,
    out: wp.array(dtype=wp.vec3f),
):
    i = wp.tid()
    rng = wp.rand_init(seed, i)
    side = wp.int32(wp.sqrt(float(samples)))
    total = wp.vec3f()
    for a in range(side):
        for b in range(side):
            d = _frame_dir(
                normal[i],
                (float(a) + wp.randf(rng)) / float(side),
                (float(b) + wp.randf(rng)) / float(side),
            )
            hit = wp.mesh_query_ray(mesh, point[i], d, 30.0)
            if hit.result and hit.sign > 0.0:
                j = 3 * hit.face
                total += (
                    radiosity[index[j]] * hit.u
                    + radiosity[index[j + 1]] * hit.v
                    + radiosity[index[j + 2]] * (1.0 - hit.u - hit.v)
                )
    out[i] = total / float(side * side)


def bake(samples: int, bounces: int, device: str) -> dict[str, np.ndarray]:
    p, n, c, m = refine(*collect())
    # Merge equal corners
    key = np.concatenate(
        [np.round(p.reshape(-1, 3) * 1e4), np.round(n.reshape(-1, 3) * 100),
         np.round(c.reshape(-1, 3) * 255), np.repeat(m, 3)[:, None]], axis=1
    ).astype(np.int32)  # fmt: skip
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    pos, nor = p.reshape(-1, 3)[first], n.reshape(-1, 3)[first]
    col, mat = c.reshape(-1, 3)[first], np.repeat(m, 3)[first]
    nor = nor / np.linalg.norm(nor, axis=1, keepdims=True)
    # Sample a few millimeters inside each vertex's own surface, off the walls it touches
    center = np.zeros_like(pos)
    count = np.zeros(len(pos))
    np.add.at(center, inverse, np.repeat(p.mean(axis=1), 3, axis=0))
    np.add.at(count, inverse, 1.0)
    inward = center / count[:, None] - pos
    reach = np.linalg.norm(inward, axis=1, keepdims=True)
    start = pos + inward / np.maximum(reach, 1e-9) * np.minimum(reach * 0.5, 0.006) + 0.002 * nor
    print(f"{len(pos)} vertices, {len(p)} triangles")

    albedo = np.where(np.isin(mat, [MATERIALS.index(k) for k in ("office", "workshop", "garage", "lamp")])[:, None], 0.0, col**2.2)
    wp_index = wp.array(inverse.astype(np.int32), dtype=wp.int32, device=device)
    mesh = wp.Mesh(wp.array(pos.astype(np.float32), dtype=wp.vec3f, device=device), wp_index)
    point = wp.array(start.astype(np.float32), dtype=wp.vec3f, device=device)
    normal = wp.array(nor.astype(np.float32), dtype=wp.vec3f, device=device)

    a = DEFAULT_ARENA
    d0, d1 = _DOOR_Y
    lights: list[tuple[Any, ...]] = [
        ((a.x_max_m + 0.095, d0, 0.0), (0, d1 - d0, 0), (0, 0, DOOR_OPEN_M), (-1, 0, 0), DOOR_LIGHT, 12, 8),
        ((a.x_min_m - 0.055, a.y_min_m, 0.0), (0, a.y_max_m - a.y_min_m, 0), (0, 0, 2.8), (1, 0, 0), GARAGE_LIGHT, 14, 10),
        (LAMP[0], tuple(np.subtract(LAMP[1], LAMP[0])), (0, 0, LAMP[2]), (0, 0, 0), LAMP_LIGHT, 40, 1),
    ]  # fmt: skip
    for x in WINDOW_CENTERS_X_M:
        lights.append(((x - WINDOW_WIDTH_M / 2, a.y_min_m + 0.01, WINDOW_SILL_M), (WINDOW_WIDTH_M, 0, 0),
                       (0, 0, WINDOW_HEIGHT_M), (0, 1, 0), OFFICE_LIGHT, 9, 6))  # fmt: skip

    def smoothed(values: np.ndarray) -> np.ndarray:
        """Average with the neighbors on the same surface: hides ray noise, keeps edges."""
        for _ in range(3):
            around = np.zeros_like(values)
            np.add.at(around, inverse, np.repeat(values[inverse].reshape(-1, 3, 3).mean(1), 3, 0))
            values = around / count[:, None]
        return values

    first_light = np.zeros((len(pos), 3))
    for corner, u, v, facing, light, nu, nv in lights:
        direct = wp.zeros(len(pos), dtype=wp.vec3f, device=device)
        args = [mesh.id, point, normal, *(wp.vec3f(*map(float, q)) for q in (corner, u, v, facing, light)), nu, nv]
        wp.launch(_direct, len(pos), inputs=args, outputs=[direct], device=device)
        wide = light in (GARAGE_LIGHT, DOOR_LIGHT)  # large areas: soft shadows, but noisy
        first_light += smoothed(direct.numpy()) if wide else direct.numpy()
    total = first_light.copy()
    for k in range(bounces):
        radiosity = wp.array((albedo * total).astype(np.float32), dtype=wp.vec3f, device=device)
        gathered = wp.zeros(len(pos), dtype=wp.vec3f, device=device)
        wp.launch(
            _bounce, len(pos),
            inputs=[mesh.id, point, normal, wp_index, radiosity,
                    samples if k == bounces - 1 else samples // 4, 100 + k],
            outputs=[gathered], device=device,
        )  # fmt: skip
        total = first_light + smoothed(gathered.numpy())
    # Stored as light that a white surface would send back, i.e. irradiance / pi
    return {
        "position": pos.astype(np.float32),
        "normal": np.round(nor * 127).astype(np.int8),
        "color": np.round(col * 255).astype(np.uint8),
        "material": mat.astype(np.uint8),
        "light": (total / np.pi).astype(np.float16),
        "index": inverse.astype(np.uint32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--samples", type=int, default=256, help="rays per vertex for the last bounce")
    parser.add_argument("--bounces", type=int, default=5)
    parser.add_argument("--device", default="cuda" if wp.is_cuda_available() else "cpu")
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    began = time.perf_counter()
    np.savez_compressed(args.output, **bake(args.samples, args.bounces, args.device))
    size = args.output.stat().st_size / 1e6
    print(f"{args.output} ({size:.1f} MB) in {time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    main()
