"""Convert the Air65 II Racing CAD export into the mesh asset drawn by `cad_air65.py`.

The input is the mesh export (format "built", version 1) of the 3D Builds design: every part with
its triangles in millimeters, its place in the assembly, and its color. CAD axes are front = -Y,
left = +X, up = +Z, with z = 0 at the lowest point of the frame. The output is in Body FLU meters
with the same height origin, which is also the simulator's skid plane (`ground_contact.py`).

    python scripts/import_cad_airframe.py whoop.json
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "src/air65sim/visualization/models/air65_ii_racing.npz"
)
# CAD (front -Y, left +X) -> Body FLU (+X forward, +Y left)
CAD_TO_FLU = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
MM_TO_M = 1.0e-3

#: Drawing layer of each CAD part. Every part must be listed, so that a new one is never lost.
STATIC_LAYERS = {
    "frame_body": "frame",
    "canopy": "canopy",
    "motor_screws": "metal",
    "deck_screws": "metal",
    "clamp_screw": "metal",
    "bases": "matte",
    "rubbers": "matte",
    "board": "matte",
    "camera": "matte",
    "antenna": "matte",
    "battery": "matte",
    "lead_rl": "matte",
    "lead_rr": "matte",
    "lead_fr": "matte",
    "lead_fl": "matte",
    "power": "matte",
    "rx_wire": "matte",
}
#: One copy of each rotor part is kept, relative to its motor axis; the simulator places four.
ROTOR_PARTS = {"bells[0]": "bell", "props_ccw[0]": "prop_ccw", "props_cw[0]": "prop_cw"}


def _decode(text: str, dtype: str, columns: int) -> NDArray[Any]:
    return np.frombuffer(base64.b64decode(text), dtype=dtype).reshape(-1, columns)


def _body_mesh(
    body: dict[str, Any], shapes: dict[str, Any]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.uint32], NDArray[np.uint8]]:
    """Return positions [CAD mm], normals, triangles, and RGB colors of one placed part."""
    shape = shapes[body["shape"]]
    place = np.array(body["matrix"], dtype=np.float64).reshape(4, 4).T
    positions = _decode(shape["positions"], "<f4", 3) @ place[:3, :3].T + place[:3, 3]
    normals = _decode(shape["normals"], "<f4", 3) @ place[:3, :3].T
    triangles = _decode(shape["indices"], "<u4", 3)
    rgb = np.frombuffer(bytes.fromhex(body["color"].lstrip("#")), dtype=np.uint8)
    return positions, normals, triangles, np.tile(rgb, (len(positions), 1))


def _merge(parts: list[tuple[NDArray[Any], ...]], origin_mm: NDArray[np.float64]) -> dict[str, Any]:
    offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    positions = np.concatenate([p[0] for p in parts]) - origin_mm
    normals = np.concatenate([p[1] for p in parts]) @ CAD_TO_FLU.T
    return {
        "vertices": (positions @ CAD_TO_FLU.T * MM_TO_M).astype(np.float32),
        "normals": np.round(normals * 32767.0).astype(np.int16),
        "colors": np.concatenate([p[3] for p in parts]),
        "triangles": np.concatenate(
            [p[2] + offset for p, offset in zip(parts, offsets, strict=True)]
        ).astype(np.uint32),
    }


def convert(export: dict[str, Any], source: str) -> dict[str, NDArray[Any]]:
    """Return the arrays of the mesh asset, with its metadata as JSON text under `meta`."""
    if export.get("format") != "built 1":
        raise ValueError(f"Expected a 'built 1' export, got {export.get('format')!r}.")
    bodies = {b["id"].split("#", 1)[1]: b for b in export["bodies"]}
    axes = {j["name"]: np.array(j["axis"][0]) for j in export["joints"]}

    layers: dict[str, list[tuple[NDArray[Any], ...]]] = {}
    for name, body in bodies.items():
        part = name.split("[", 1)[0]
        if part in ("bells", "props_ccw", "props_cw"):
            continue
        if part not in STATIC_LAYERS:
            raise ValueError(f"CAD part {name!r} has no drawing layer in STATIC_LAYERS.")
        layers.setdefault(STATIC_LAYERS[part], []).append(_body_mesh(body, export["shapes"]))
    missing = set(STATIC_LAYERS) - {name.split("[", 1)[0] for name in bodies}
    if missing:
        raise ValueError(f"The CAD export lacks {sorted(missing)}.")

    origin = np.zeros(3)
    arrays: dict[str, NDArray[Any]] = {}
    for layer, parts in layers.items():
        arrays |= {f"{layer}/{key}": value for key, value in _merge(parts, origin).items()}
    for name, layer in ROTOR_PARTS.items():
        body = bodies[name]
        axis = np.array([body["matrix"][12], body["matrix"][13], 0.0])
        mesh = _merge([_body_mesh(body, export["shapes"])], axis)
        arrays |= {f"{layer}/{key}": value for key, value in mesh.items()}

    def to_flu_m(point_mm: NDArray[np.float64]) -> list[float]:
        return [round(float(v), 7) for v in CAD_TO_FLU @ point_mm * MM_TO_M]

    # The camera part's own frame sits at the lens front, with -Y along the line of sight
    camera = np.array(bodies["camera"]["matrix"], dtype=np.float64).reshape(4, 4).T
    sight = CAD_TO_FLU @ -camera[:3, 1]
    meta = {
        "format": 1,
        "source": source,
        "motor_positions_m": {
            label: to_flu_m(axes[joint] * [1.0, 1.0, 0.0])
            for label, joint in (
                ("rear_right", "spin_rr"),
                ("front_right", "spin_fr"),
                ("rear_left", "spin_rl"),
                ("front_left", "spin_fl"),
            )
        },
        "camera_position_m": to_flu_m(camera[:3, 3]),
        "camera_tilt_deg": round(math.degrees(math.atan2(sight[2], sight[0])), 3),
    }
    arrays["meta"] = np.array(json.dumps(meta))
    return arrays


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("export", type=Path, help="Mesh export of the CAD design (.json)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--source",
        default="3D Builds design 'Whoop 65 mm 1S'",
        help="Where the design came from, with its version",
    )
    args = parser.parse_args(argv)

    arrays = convert(json.loads(args.export.read_text(encoding="utf-8")), args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    triangles = sum(len(v) for k, v in arrays.items() if k.endswith("/triangles"))
    print(f"{args.output}: {triangles} triangles, {args.output.stat().st_size / 1e6:.2f} MB")
    print(arrays["meta"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
