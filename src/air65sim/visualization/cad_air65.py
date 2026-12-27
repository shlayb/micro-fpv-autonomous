"""Air65 II Racing airframe drawn from the CAD model, as an alternative to the procedural rig.

- The mesh asset `models/air65_ii_racing.npz` is written by `scripts/import_cad_airframe.py`, in
  Body FLU meters with z = 0 at the bottom of the frame. That is the skid plane of
  `ground_contact.py`, so a landed drone rests on the floor.
- Each rotor (motor bell and propeller) spins with its motor. The handedness of its propeller
  follows the spin direction in `QuadXMotorLayout`, not the CAD assembly.
- Visualization ONLY, like the procedural rig: it never changes physics or `RigidBodyState`.
- `Panda3DRenderer` keeps the procedural rig by default. Trained policies and the GPU camera
  (`gpu/camera.py`) expect its duct rims in the FPV image, and the CAD rims have another shape
  and color.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from air65sim.core.state import RigidBodyState
from air65sim.physics.propeller import QuadXMotorLayout
from air65sim.utils.config import VehicleConfig
from air65sim.visualization.procedural_air65 import (
    Air65VisualRig,
    _make_specular_material,
    build_procedural_air65,
)

AirframeModel = Literal["procedural", "cad"]

CAD_MODEL_PATH = Path(__file__).resolve().parent / "models" / "air65_ii_racing.npz"
_MOTOR_TOLERANCE_M = 0.5e-3

# Opacity, specular color, shininess, and draw order (None = opaque) of each layer
_LAYER_STYLE: dict[str, tuple[float, tuple[float, float, float, float], float, int | None]] = {
    "matte": (1.0, (0.22, 0.24, 0.28, 1.0), 24.0, None),
    "metal": (1.0, (0.98, 0.99, 1.0, 1.0), 96.0, None),
    "bell": (1.0, (0.98, 0.99, 1.0, 1.0), 96.0, None),
    "frame": (0.86, (0.92, 0.84, 1.0, 1.0), 56.0, 10),
    "prop_cw": (0.72, (0.92, 0.95, 1.0, 1.0), 58.0, 20),
    "prop_ccw": (0.72, (0.92, 0.95, 1.0, 1.0), 58.0, 20),
    "canopy": (0.80, (0.95, 0.98, 1.0, 1.0), 74.0, 30),
}
_VERTEX_DTYPE = np.dtype(
    [("vertex", "<f4", 3), ("normal", "<f4", 3), ("color", "u1", 4)], align=False
)


@dataclass
class SplitViewRig(Air65VisualRig):
    """A rig for people plus another one, moved together, that only the policy's camera sees."""

    policy_rig: Air65VisualRig | None = None

    def update_from_state(self, state: RigidBodyState, dt_render_s: float = 0.0) -> None:
        super().update_from_state(state, dt_render_s=dt_render_s)
        if self.policy_rig is not None:
            self.policy_rig.update_from_state(state, dt_render_s=dt_render_s)


@lru_cache(maxsize=2)
def load_cad_model(path: Path = CAD_MODEL_PATH) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Return the metadata and the read-only mesh arrays of the CAD asset."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files if name != "meta"}
        meta = json.loads(str(data["meta"]))
    if meta.get("format") != 1:
        raise ValueError(f"Unsupported CAD model format {meta.get('format')!r} in {path}.")
    for array in arrays.values():
        array.setflags(write=False)
    return meta, arrays


def _layer_node(layer: str, arrays: dict[str, NDArray[Any]]) -> Any:
    """Build one Panda3D `GeomNode` from the mesh arrays of a layer."""
    from panda3d.core import (
        Geom,
        GeomNode,
        GeomTriangles,
        GeomVertexArrayFormat,
        GeomVertexData,
        GeomVertexFormat,
        InternalName,
    )

    vertices = arrays[f"{layer}/vertices"]
    packed = np.empty(len(vertices), dtype=_VERTEX_DTYPE)
    packed["vertex"] = vertices
    packed["normal"] = arrays[f"{layer}/normals"] / 32767.0
    packed["color"][:, :3] = arrays[f"{layer}/colors"]
    packed["color"][:, 3] = round(255 * _LAYER_STYLE[layer][0])

    columns = GeomVertexArrayFormat()
    columns.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
    columns.addColumn(InternalName.getNormal(), 3, Geom.NTFloat32, Geom.CNormal)
    columns.addColumn(InternalName.getColor(), 4, Geom.NTUint8, Geom.CColor)
    vertex_format = GeomVertexFormat()
    vertex_format.addArray(columns)
    data = GeomVertexData(layer, GeomVertexFormat.registerFormat(vertex_format), Geom.UHStatic)
    data.uncleanSetNumRows(len(packed))
    data.modifyArrayHandle(0).copyDataFrom(packed.tobytes())

    triangles = arrays[f"{layer}/triangles"]
    primitive = GeomTriangles(Geom.UHStatic)
    primitive.setIndexType(Geom.NTUint32)
    indices = primitive.modifyVertices()
    indices.uncleanSetNumRows(triangles.size)
    indices.modifyHandle().copyDataFrom(triangles.astype("<u4").tobytes())

    geom = Geom(data)
    geom.addPrimitive(primitive)
    node = GeomNode(f"cad_{layer}")
    node.addGeom(geom)
    return node


def _attach_layer(parent_np: Any, layer: str, arrays: dict[str, NDArray[Any]]) -> Any:
    from panda3d.core import TransparencyAttrib

    _, specular, shininess, draw_order = _LAYER_STYLE[layer]
    layer_np = parent_np.attachNewNode(_layer_node(layer, arrays))
    layer_np.setMaterial(_make_specular_material(f"cad_{layer}_mat", specular, shininess))
    if draw_order is not None:
        layer_np.setTransparency(TransparencyAttrib.MAlpha)
        layer_np.setBin("transparent", draw_order)
    return layer_np


def build_cad_air65(
    parent_np: Any, layout: QuadXMotorLayout, *, model_path: Path = CAD_MODEL_PATH
) -> Air65VisualRig:
    """Build the CAD airframe in Body FLU coordinates, with four rotors placed by `layout`."""
    meta, arrays = load_cad_model(model_path)
    for slot in layout.slots:
        cad_xy = np.array(meta["motor_positions_m"][slot.label][:2])
        if np.linalg.norm(cad_xy - slot.position_body_m[:2]) > _MOTOR_TOLERANCE_M:
            raise ValueError(
                f"CAD motor {slot.label} is at {cad_xy.tolist()} m, but the physics layout has "
                f"{slot.position_body_m[:2].tolist()} m. Use airframe='procedural'."
            )

    root = parent_np.attachNewNode("air65_drone")
    for layer in ("matte", "metal", "frame", "canopy"):
        _attach_layer(root, layer, arrays)

    rotors: list[Any] = []
    for slot in layout.slots:
        rotor = root.attachNewNode(f"cad_rotor_m{slot.motor_id}")
        rotor.setPos(float(slot.position_body_m[0]), float(slot.position_body_m[1]), 0.0)
        _attach_layer(rotor, "bell", arrays)
        _attach_layer(rotor, f"prop_{slot.spin_direction.lower()}", arrays)
        rotors.append(rotor)

    return Air65VisualRig(
        root_np=root,
        propeller_nodes=(rotors[0], rotors[1], rotors[2], rotors[3]),
        spin_signs=tuple(1.0 if s.spin_direction == "CCW" else -1.0 for s in layout.slots),  # type: ignore[arg-type]
        prop_angles_deg=[0.0, 0.0, 0.0, 0.0],
        camera_position_m=tuple(meta["camera_position_m"]),
        camera_tilt_deg=float(meta["camera_tilt_deg"]),
    )


def build_air65_airframe(
    parent_np: Any,
    layout: QuadXMotorLayout,
    vehicle_cfg: VehicleConfig | None = None,
    *,
    airframe: AirframeModel = "procedural",
) -> Air65VisualRig:
    """Build the chosen drone model."""
    if airframe == "cad":
        return build_cad_air65(parent_np, layout)
    if airframe == "procedural":
        return build_procedural_air65(parent_np, layout, vehicle_cfg=vehicle_cfg)
    raise ValueError(f"Unsupported airframe={airframe!r}.")


def split_policy_view(
    rig: Air65VisualRig, policy_rig: Air65VisualRig, *, people_camera: Any, policy_mask: Any
) -> SplitViewRig:
    """Show `rig` to `people_camera` and `policy_rig` to cameras whose mask is `policy_mask`.

    A trained policy then gets exactly the image that it was trained on, whatever people see.
    """
    from panda3d.core import PandaNode

    people_mask = PandaNode.getAllCameraMask() & ~policy_mask
    people_camera.setCameraMask(people_mask)
    rig.root_np.hide(policy_mask)
    policy_rig.root_np.hide(people_mask)
    return SplitViewRig(
        root_np=rig.root_np,
        propeller_nodes=rig.propeller_nodes,
        spin_signs=rig.spin_signs,
        prop_angles_deg=rig.prop_angles_deg,
        camera_position_m=rig.camera_position_m,
        camera_tilt_deg=rig.camera_tilt_deg,
        policy_rig=policy_rig,
    )
