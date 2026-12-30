"""The flying room as people see it: ray-traced light, worn surfaces, reflections and tone mapping.

`scripts/bake_room_light.py` computes the light once and stores the lit mesh in
`models/room_light.npz`; this module only draws it, so it costs little and needs no Warp. It is for
people. The policy camera keeps the plain scene (`visualization/scene.py`), which training and the
Warp camera use.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from air65sim.physics.arena import DEFAULT_ARENA

MODEL_PATH = Path(__file__).resolve().parent / "models" / "room_light.npz"
DOOR_OPEN_M = 1.35  # the rolling door hangs half open, as in the photos
MATERIALS = (
    "floor", "white_wall", "black_wall", "ceiling", "paint", "gate", "pvc", "shutter",
    "office", "workshop", "garage", "lamp",
)  # fmt: skip

_VERTEX = """#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
in vec4 p3d_Vertex;
in vec3 p3d_Normal;
in vec4 p3d_Color;   // color, material id / 255
in vec3 light;
out vec3 v_pos; out vec3 v_normal; out vec3 v_color; out vec3 v_light;
flat out int v_material;
void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    v_pos = p3d_Vertex.xyz; v_normal = p3d_Normal; v_color = p3d_Color.rgb; v_light = light;
    v_material = int(p3d_Color.a * 255.0 + 0.5);
}
"""

_COMMON = """#version 130
uniform vec3 eye;
uniform sampler3D grain;  // random values, so that noise costs one look-up instead of 8 hashes
float hash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x) {
    vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
    return textureLod(grain, (i + f + 0.5) / 64.0, 0.0).r;
}
float fbm(vec3 p) { float s = 0.0, a = 0.5; for (int k = 0; k < 5; k++) { s += a * noise(p); p = p * 2.03 + 7.1; a *= 0.5; } return s / 0.97; }
vec3 develop(vec3 c) {  // exposure, filmic curve, display gamma
    c *= 1.18;
    c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);
    return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}
// Rooms seen through openings: follow the view ray to the inside of a box behind the opening
vec4 inside(vec3 p, vec3 d, vec3 lo, vec3 hi) {
    vec3 t = max((lo - p) / d, (hi - p) / d);
    float s = min(t.x, min(t.y, t.z));
    float face = s == t.z ? (d.z < 0.0 ? 0.0 : 1.0) : (s == t.x ? 2.0 : 3.0);
    return vec4(p + d * s, face);
}
vec3 office(vec3 p, vec3 d) {
    vec4 h = inside(p, d, vec3(-2.6, -4.6, 0.0), vec3(4.6, -1.24, 2.75));
    vec3 q = p + d * ((0.94 - p.z) / min(d.z, -1e-4));  // desks along the window
    if (d.z < 0.0 && q.y > -2.0) return vec3(0.22, 0.19, 0.16) * (0.7 + 0.5 * noise(q * vec3(5.0, 9.0, 1.0)));
    if (h.w == 0.0) return vec3(0.42, 0.45, 0.44);
    if (h.w == 1.0) return fract(h.x / 1.8) < 0.12 && fract(h.y / 1.6) < 0.7 ? vec3(2.2) : vec3(0.80, 0.86, 0.84);
    vec3 wall = vec3(0.74, 0.82, 0.79) * (0.80 + 0.20 * h.z / 2.75);
    float near = noise(vec3(floor(h.x * 4.0), floor(h.z * 5.0), 2.0));
    if (h.w == 3.0 && h.x > 2.2 && h.z < 2.3) {            // cabinets and boxes on shelves
        wall = vec3(0.50, 0.60, 0.65) * (fract(h.x * 1.4) < 0.03 || fract(h.z * 1.1) < 0.03 ? 0.6 : 1.0);
        if (h.z < 1.25) wall = mix(vec3(0.45, 0.50, 0.52), vec3(0.70, 0.66, 0.58), near);
    } else if (h.w == 3.0 && h.z > 0.95 && h.z < 2.05 && fract(h.x / 2.3) > 0.3) {
        wall = vec3(0.13, 0.17, 0.18) * (0.7 + 0.6 * h.z / 2.0);  // windows on the far side
    }
    return wall;
}
vec3 workshop(vec3 p, vec3 d) {
    vec4 h = inside(p, d, vec3(4.55, -5.0, 0.0), vec3(12.0, 6.0, 3.2));
    for (int k = 0; k < 4; k++) {                          // rows of tables, chairs and shelves
        float x = 6.6 + 1.35 * float(k);
        vec3 q = p + d * ((x - p.x) / d.x);
        float top = 0.72 + 0.30 * float(k) / 3.0, cell = 0.52;
        float id = floor(q.y / cell + 0.37 * float(k)), at = fract(q.y / cell + 0.37 * float(k));
        float kind = hash(vec3(id, float(k), 3.0));
        if (d.x <= 0.0 || q.z < 0.0) break;
        vec3 shade = vec3(0.9 - 0.1 * float(k));
        if (kind < 0.42) {                                 // blue chair on thin legs
            if (at > 0.14 && at < 0.86 && q.z > 0.50 && q.z < 0.90) return vec3(0.03, 0.12, 0.40) * shade * (0.8 + 0.5 * q.z);
            if (at > 0.12 && at < 0.88 && q.z > 0.40 && q.z < 0.46) return vec3(0.02, 0.09, 0.32) * shade;
            if ((abs(at - 0.18) < 0.02 || abs(at - 0.82) < 0.02) && q.z < 0.45) return vec3(0.35);
        } else if (kind < 0.80) {                          // table with things on it
            if (q.z > top - 0.05 && q.z < top) return vec3(0.75) * shade;
            float slot = floor(at * 4.0), tall = 0.05 + 0.24 * hash(vec3(id, slot, 7.0 + float(k)));
            if (q.z >= top && q.z < top + tall && fract(at * 4.0) < 0.8) {
                float hue = hash(vec3(slot, id, 9.0));
                vec3 thing = hue < 0.3 ? vec3(0.10, 0.11, 0.12) : (hue < 0.5 ? vec3(0.65, 0.32, 0.08) : (hue < 0.7 ? vec3(0.5) : vec3(0.14, 0.24, 0.30)));
                return thing * shade;
            }
            if ((at < 0.05 || at > 0.95) && q.z < top) return vec3(0.40);
        }
    }
    if (h.w == 0.0) {
        vec2 g = abs(fract(h.xy / 0.6) - 0.5), w = fwidth(h.xy / 0.6);
        float joint = smoothstep(0.49 - w.x, 0.5, g.x) + smoothstep(0.49 - w.y, 0.5, g.y);
        return vec3(0.80, 0.82, 0.84) * (1.0 - 0.22 * min(joint, 1.0)) * (0.85 + 0.25 * fbm(vec3(h.xy, 1.0)));
    }
    if (h.w == 1.0) return vec3(1.3);
    return vec3(0.88, 0.90, 0.92) * (h.z < 1.6 && noise(vec3(floor(h.y * 1.7), floor(h.z * 2.5), 5.0)) > 0.5 ? 0.45 : 1.0);
}
vec3 garage(vec3 p, vec3 d) {
    vec4 h = inside(p, d, vec3(-11.0, -6.0, 0.0), vec3(-2.5, 3.3, 2.9));
    if (h.w == 0.0) return vec3(0.115, 0.115, 0.11) * (0.6 + 0.8 * fbm(h.xyz * 1.3));
    if (h.w == 1.0) return vec3(0.17, 0.17, 0.175);
    vec3 wall = vec3(0.26, 0.26, 0.25) * (0.75 + 0.25 * smoothstep(0.0, 1.5, h.z));
    if (h.w == 2.0 && h.z < 2.2 && fract(h.y / 0.9) < 0.03) wall *= 0.4;  // white folding doors
    return wall;
}
"""

_FRAGMENT = _COMMON + """
uniform vec3 drone;
in vec3 v_pos; in vec3 v_normal; in vec3 v_color; in vec3 v_light;
flat in int v_material;
out vec4 color;
const vec2 DOOR_Y = vec2(-1.10, 1.40);
const float DOOR_TOP = 1.35;
float band(float x, float lo, float hi, float blur) { return smoothstep(lo - blur, lo + blur, x) - smoothstep(hi - blur, hi + blur, x); }
// What a dull mirror at p sees along r: the openings, softened with distance
vec3 mirrored(vec3 p, vec3 r, float rough) {
    vec3 seen = vec3(0.12);
    if (r.x > 1e-3) {
        float t = (4.5 - p.x) / r.x; vec3 q = p + r * t; float blur = 0.02 + rough * t;
        seen += vec3(1.25) * band(q.y, DOOR_Y.x, DOOR_Y.y, blur) * band(q.z, -1.0, DOOR_TOP, blur);
    }
    if (r.y < -1e-3) {
        float t = (-1.25 - p.y) / r.y; vec3 q = p + r * t; float blur = 0.02 + rough * t;
        float windows = band(q.x, -1.5, 0.5, blur) + band(q.x, 1.5, 3.5, blur);
        seen = mix(seen, vec3(0.03), 0.8 * band(q.z, -1.0, 2.8, blur));
        seen += vec3(0.75, 0.82, 0.80) * windows * band(q.z, 1.075, 2.125, blur);
    }
    if (r.z > 1e-3) {
        float t = (2.84 - p.z) / r.z; vec3 q = p + r * t; float blur = 0.03 + rough * t;
        seen += vec3(3.4, 3.0, 2.4) * (0.03 / blur) * band(q.y, 1.215, 2.405, blur) * exp(-pow((q.x - 0.925) / blur, 2.0));
    }
    return seen;
}
void main() {
    vec3 n = normalize(v_normal), view = normalize(eye - v_pos), base = pow(v_color, vec3(2.2)), light = v_light;
    float gloss = 0.0, rough = 0.25;
    if (v_material == 8)  { color = vec4(develop(office(v_pos, -view)), 1.0); return; }
    if (v_material == 9)  { color = vec4(develop(workshop(v_pos, -view)), 1.0); return; }
    if (v_material == 10) { color = vec4(develop(garage(v_pos, -view)), 1.0); return; }
    if (v_material == 11) { color = vec4(1.0, 0.97, 0.90, 1.0); return; }
    if (v_material == 0) {          // troweled cement: cloudy, stained, dull shine
        float cloud = fbm(vec3(v_pos.xy * 1.1, 2.0)), fine = fbm(vec3(v_pos.xy * 7.0, 5.0));
        float stain = smoothstep(0.55, 0.75, fbm(vec3(v_pos.xy * vec2(1.7, 2.6), 9.0)));
        float scratch = smoothstep(0.72, 0.80, noise(vec3(v_pos.x * 3.0, v_pos.y * 60.0, 1.0))) * smoothstep(0.5, 0.7, cloud);
        base *= vec3(1.0, 0.995, 0.985) * (0.74 + 0.36 * cloud + 0.22 * (fine - 0.5));
        base *= 1.0 - 0.30 * stain; base += 0.05 * scratch;
        base *= 0.93 + 0.14 * noise(v_pos * 220.0);
        gloss = 0.9 * (1.0 - 0.6 * stain) * (0.6 + 0.6 * fine); rough = 0.10 + 0.10 * cloud;
        vec2 off = v_pos.xy - drone.xy; float h = max(drone.z, 0.0);  // soft shadow of the drone
        float size = 0.032 + 0.30 * h;
        light *= 1.0 - 0.62 * min(1.0, 0.0022 / (size * size) + 0.0) * exp(-dot(off, off) / (2.0 * size * size));
    } else if (v_material == 1) {   // old white paint: grime and damp near the floor
        float along = v_pos.x + v_pos.y;
        float damp = smoothstep(0.42, 0.72, fbm(vec3(along * 2.3, v_pos.z * 3.2, 3.0))) * exp(-v_pos.z * 2.6);
        float smear = smoothstep(0.62, 0.80, fbm(vec3(along * 1.5, v_pos.z * 1.1, 8.0)));
        float mold = smoothstep(0.66, 0.78, fbm(vec3(along * 11.0, v_pos.z * 11.0, 1.0))) * exp(-pow((v_pos.z - 0.22) / 0.16, 2.0));
        base *= 0.97 + 0.06 * (fbm(vec3(along * 0.8, v_pos.z * 0.8, 6.0)) - 0.5);
        base = mix(base, base * vec3(0.52, 0.49, 0.43), 0.75 * damp);
        base = mix(base, base * vec3(0.78, 0.76, 0.72), 0.5 * smear);
        base = mix(base, vec3(0.05, 0.05, 0.045), 0.75 * mold);
    } else if (v_material == 2) {   // black paint: dusty, flaking at the bottom
        float dust = fbm(vec3(v_pos.x * 1.4, v_pos.z * 0.8, 2.0));
        float edge = 0.025 + 0.10 * smoothstep(0.50, 0.78, fbm(vec3(v_pos.x * 3.1, 4.0, 1.0)));
        base = base * (0.75 + 0.6 * dust) + 0.004 + 0.012 * smoothstep(1.4, 0.0, v_pos.z) * dust;
        if (v_pos.z < edge * smoothstep(0.35, 0.6, fbm(vec3(v_pos.x * 14.0, v_pos.z * 14.0, 6.0)))) base = vec3(0.45, 0.45, 0.43);
        gloss = 0.35; rough = 0.35;
    } else if (v_material == 3) {
        base *= 0.94 + 0.10 * fbm(v_pos * 1.3);
        base *= 1.0 - 0.10 * smoothstep(0.6, 0.8, fbm(v_pos * vec3(2.1, 2.9, 1.0)));
    } else if (v_material == 5) {   // painted corrugated cardboard
        float up = abs(n.z) > 0.5 ? v_pos.x + v_pos.y : v_pos.z;
        base *= 0.93 + 0.05 * sin(up * 900.0) * smoothstep(1.2, 0.3, length(eye - v_pos)) + 0.10 * (fbm(v_pos * 5.0) - 0.5);
        gloss = 0.25; rough = 0.35;
    } else if (v_material == 7) {   // rolling door: curved slats
        float s = fract(v_pos.z / 0.075) * 2.0 - 1.0;
        n = normalize(vec3(-1.0, 0.0, 0.75 * s));
        light *= 0.78 + 0.42 * (0.5 - 0.5 * s) - 0.55 * smoothstep(0.86, 1.0, abs(s));
        base *= 0.92 + 0.1 * noise(vec3(v_pos.y * 3.0, floor(v_pos.z / 0.075), 1.0));
        gloss = 0.8; rough = 0.3;
    } else { gloss = v_material == 6 ? 0.9 : 0.5; rough = 0.2; }
    vec3 result = base * light;
    if (gloss > 0.0) {
        float fresnel = 0.035 + 0.965 * pow(1.0 - max(dot(n, view), 0.0), 5.0);
        float lit = clamp(dot(light, vec3(0.33)) * 2.2, 0.15, 1.0);  // little light, little shine
        result += mirrored(v_pos, reflect(-view, n), rough) * min(fresnel, 0.45) * gloss * lit;
    }
    color = vec4(develop(result), 1.0);
}
"""

_NET_FRAGMENT = _COMMON + """
in vec3 v_pos; in vec3 v_normal; in vec3 v_color; in vec3 v_light;
flat in int v_material;
out vec4 color;
void main() {  // 3 mm cords, 6 cm apart: covered share of the pixel, so that it never flickers
    vec2 at = vec2(v_pos.y + 1.25, v_pos.z) / 0.06, w = fwidth(at) + 1e-5;
    vec2 cover = clamp((0.5 * (0.05 + w) - abs(fract(at + 0.5) - 0.5)) / w, 0.0, 1.0);
    cover = mix(cover, vec2(0.05), smoothstep(0.35, 1.0, w)) * min(vec2(1.0), max(0.05 / w, 0.05));
    cover = max(cover, vec2(0.05) * smoothstep(0.35, 1.0, w));
    color = vec4(develop(vec3(0.30)), clamp(cover.x + cover.y - cover.x * cover.y, 0.0, 1.0));
}
"""


class RealisticRoom:
    """The lit room below `parent_np`; call `update` every frame with the camera and the drone."""

    def __init__(self, parent_np: Any, *, show_net: bool = True, path: Path = MODEL_PATH) -> None:
        from panda3d.core import (
            Geom,
            GeomEnums,
            GeomNode,
            GeomTriangles,
            GeomVertexArrayFormat,
            GeomVertexData,
            GeomVertexFormat,
            InternalName,
            SamplerState,
            Shader,
            Texture,
            TransparencyAttrib,
        )

        with np.load(path) as saved:
            data = {name: saved[name] for name in saved.files}
        count = len(data["position"])
        layout = np.dtype(
            [("vertex", "<f4", 3), ("normal", "<f4", 3), ("color", "u1", 4), ("light", "<f4", 3)]
        )
        rows = np.zeros(count, dtype=layout)
        rows["vertex"] = data["position"]
        rows["normal"] = data["normal"] / 127.0
        rows["color"][:, :3] = data["color"]
        rows["color"][:, 3] = data["material"]
        rows["light"] = data["light"]

        array = GeomVertexArrayFormat()
        array.addColumn(InternalName.getVertex(), 3, GeomEnums.NTFloat32, GeomEnums.CPoint)
        array.addColumn(InternalName.getNormal(), 3, GeomEnums.NTFloat32, GeomEnums.CNormal)
        array.addColumn(InternalName.getColor(), 4, GeomEnums.NTUint8, GeomEnums.CColor)
        array.addColumn(InternalName.make("light"), 3, GeomEnums.NTFloat32, GeomEnums.COther)
        fmt = GeomVertexFormat()
        fmt.addArray(array)
        vertices = GeomVertexData("room", GeomVertexFormat.registerFormat(fmt), Geom.UHStatic)
        vertices.uncleanSetNumRows(count)
        memoryview(vertices.modifyArray(0)).cast("B")[:] = rows.tobytes()
        triangles = GeomTriangles(Geom.UHStatic)
        triangles.setIndexType(GeomEnums.NTUint32)
        indices = triangles.modifyVertices()
        indices.uncleanSetNumRows(len(data["index"]))
        memoryview(indices).cast("B")[:] = data["index"].astype("<u4").tobytes()
        geom = Geom(vertices)
        geom.addPrimitive(triangles)
        node = GeomNode("realistic_room")
        node.addGeom(geom)

        self.root_np = parent_np.attachNewNode(node)
        self.root_np.setLightOff()
        self.root_np.setFogOff()
        self.root_np.setShader(Shader.make(Shader.SL_GLSL, _VERTEX, _FRAGMENT))
        grain = Texture("grain")
        grain.setup3dTexture(64, 64, 64, Texture.TUnsignedByte, Texture.FLuminance)
        values = np.random.default_rng(3).integers(0, 256, 64**3, dtype=np.uint8)
        grain.setRamImage(values.tobytes())
        grain.setMinfilter(SamplerState.FTLinear)
        grain.setMagfilter(SamplerState.FTLinear)
        for wrap in (grain.setWrapU, grain.setWrapV, grain.setWrapW):
            wrap(SamplerState.WMRepeat)
        self.root_np.setShaderInput("grain", grain)
        self.root_np.setShaderInput("eye", (0.0, 0.0, 1.0))
        self.root_np.setShaderInput("drone", (0.0, 0.0, 1.0))
        if show_net:
            from air65sim.visualization.room import _quad

            a = DEFAULT_ARENA
            x, y0, y1 = a.x_min_m, a.y_min_m, a.y_max_m
            corners = ((x, y0, 0.0), (x, y1, 0.0), (x, y1, 2.8), (x, y0, 2.8))
            net = self.root_np.attachNewNode(_quad("net", corners, (1.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
            net.setShader(
                Shader.make(
                    Shader.SL_GLSL, _VERTEX.replace("in vec3 light;", "const vec3 light = vec3(1.0);"),
                    _NET_FRAGMENT,
                )
            )  # fmt: skip
            net.setTwoSided(True)
            net.setTransparency(TransparencyAttrib.MAlpha)
            net.setDepthWrite(False)

        # Light at the drone: a coarse look-up of the baked floor light
        floor = data["material"] == MATERIALS.index("floor")
        self._floor_xy = data["position"][floor][::7, :2]
        self._floor_light = data["light"][floor][::7].astype(np.float32)

    def light_at(self, position_w: Any) -> np.ndarray:
        """RGB light level around a point, from the floor below it."""
        d = np.sum((self._floor_xy - np.asarray(position_w, dtype=np.float32)[:2]) ** 2, axis=1)
        weight = np.exp(-d / 0.18)
        return (weight[:, None] * self._floor_light).sum(axis=0) / max(float(weight.sum()), 1e-6)

    def update(self, eye_w: Any, drone_w: Any) -> None:
        self.root_np.setShaderInput("eye", tuple(float(v) for v in eye_w))
        self.root_np.setShaderInput("drone", tuple(float(v) for v in drone_w))


class DroneLight:
    """Lights the drone model like the spot of the room that it flies through."""

    def __init__(self, render_np: Any, rig_np: Any) -> None:
        from panda3d.core import AmbientLight, DirectionalLight

        self._ambient = AmbientLight("room_ambient")
        self._key = DirectionalLight("room_from_door")
        self._top = DirectionalLight("room_from_lamp")
        rig_np.setLightOff()
        rig_np.setFogOff()
        for light, toward in ((self._ambient, None), (self._key, (-1, 0, 0.1)), (self._top, (-0.1, 0, -1))):
            light_np = render_np.attachNewNode(light)
            if toward is not None:
                light_np.lookAt(*toward)
            rig_np.setLight(light_np)

    def update(self, level: np.ndarray) -> None:
        # The model is drawn without tone mapping, so follow the display gamma instead
        seen = np.clip(1.25 * np.maximum(level, 0.0) ** 0.45, 0.25, 1.1)
        for light, share in ((self._ambient, 0.55), (self._key, 0.45), (self._top, 0.40)):
            light.setColor((*(float(v) * share for v in seen), 1.0))
