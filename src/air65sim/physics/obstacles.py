"""Solid 3D FPV gate obstacle geometry & swept collision checking (pure Python, headless-safe).

Single source of truth matching `air65sim.visualization.scene._build_flight_gate`:
The defaults are the real gate: a frame of 1 inch PVC pipe with cardboard borders on both faces.
- Gate outer square: `outer_size_m x outer_size_m` (default 1.00 m x 1.00 m)
- Border thickness: `frame_thickness_m` (default 0.20 m -> 0.60 m x 0.60 m clear opening)
- Frame beam depth: `beam_depth_m` (default 0.05 m), treated as solid
- Bottom height above floor: `gate_bottom_height_m` (default 0.10 m -> z in [0.10, 1.10] m)
- Two vertical support legs of radius `leg_radius_m` (0.02 m, the PVC fittings) at local
  x = +-(outer/2 - leg_inset_m), spanning z in [0.0, gate_bottom_height_m].
- Two feet lying on the floor under the legs, `2 * leg_radius_m` wide and high, reaching
  `foot_half_length_m` (0.30 m) to the front and back.
- Rotated around world +Z by `heading_deg` (matching Panda3D `setH(heading_deg)`):
  * `heading_deg = 0.0` -> gate plane spans local X, opening faces along +Y (North).
  * `heading_deg = 90.0` -> gate plane spans world Y, opening faces along +X (East).

Strictly headless (zero Panda3D import) so physics, RL training, and interactive 3D viewer
all share exact millimeter-identical solid collision geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class GateObstacleSpec:
    """Physical geometry specification of one standing square FPV gate in World ENU."""

    name: str
    center_xy: tuple[float, float]
    heading_deg: float = 0.0
    outer_size_m: float = 1.0
    frame_thickness_m: float = 0.2
    beam_depth_m: float = 0.05
    gate_bottom_height_m: float = 0.1
    leg_radius_m: float = 0.02
    leg_inset_m: float = 0.02  # from the outer edge of the frame to the leg axis
    foot_half_length_m: float = 0.3  # 0: no feet
    # Unit XY direction vector defining forward passage through the gate opening.
    # None defaults to clockwise compass heading from +Y North: (sin(h), cos(h)).
    pass_dir_xy: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.outer_size_m <= 2.0 * self.frame_thickness_m:
            raise ValueError("frame_thickness_m is too large for outer_size_m.")
        if self.beam_depth_m <= 0.0 or min(
            self.gate_bottom_height_m, self.leg_radius_m, self.leg_inset_m, self.foot_half_length_m
        ) < 0.0:
            raise ValueError("Gate dimensions must be physically non-negative/positive.")

    @property
    def opening_center_w(self) -> tuple[float, float, float]:
        """3D World ENU center of the clear 60x60 cm gate opening."""
        return (
            float(self.center_xy[0]),
            float(self.center_xy[1]),
            float(self.gate_bottom_height_m + 0.5 * self.outer_size_m),
        )

    @property
    def resolved_pass_dir_xy(self) -> tuple[float, float]:
        """Normalized 2D XY unit vector pointing in the forward flight direction through this gate."""
        if self.pass_dir_xy is not None:
            nx, ny = float(self.pass_dir_xy[0]), float(self.pass_dir_xy[1])
            norm = math.hypot(nx, ny)
            if norm > 1e-9:
                return (nx / norm, ny / norm)
        rad = math.radians(float(self.heading_deg))
        return (math.sin(rad), math.cos(rad))


# Default 4-gate clockwise symmetric closed racing loop matching `scene.build_engineering_arena`
# Dimensions are the `GateObstacleSpec` defaults. 2.0 m x 2.0 m square circuit centered at (1.0, 1.0):
#   Gate 1 (0.0, 1.0) North +Y -> Gate 2 (1.0, 2.0) East +X
#   -> Gate 3 (2.0, 1.0) South -Y -> Gate 4 (1.0, 0.0) West -X -> back to Gate 1 (endless laps!)
DEFAULT_ARENA_GATES: tuple[GateObstacleSpec, ...] = (
    GateObstacleSpec(
        name="flight_gate_1",
        center_xy=(0.0, 1.0),
        heading_deg=0.0,
        pass_dir_xy=(0.0, 1.0),  # West leg: South -> North (+Y)
    ),
    GateObstacleSpec(
        name="flight_gate_2",
        center_xy=(1.0, 2.0),
        heading_deg=90.0,
        pass_dir_xy=(1.0, 0.0),  # North leg: West -> East (+X)
    ),
    GateObstacleSpec(
        name="flight_gate_3",
        center_xy=(2.0, 1.0),
        heading_deg=180.0,
        pass_dir_xy=(0.0, -1.0),  # East leg: North -> South (-Y)
    ),
    GateObstacleSpec(
        name="flight_gate_4",
        center_xy=(1.0, 0.0),
        heading_deg=270.0,
        pass_dir_xy=(-1.0, 0.0),  # South leg: East -> West (-X) -> loops back to Gate 1!
    ),
)


# Figure-8 course ("8_turn"): four gates on a 2.5 m grid, two loops that cross in the middle of the
# room. Drone starts at the crossing, nose toward the top-right gate. Pass directions are given
# explicitly, so the gate headings only orient the frames: east/west passes stand the gate on Y.
EIGHT_TURN_ARENA_GATES: tuple[GateObstacleSpec, ...] = (
    GateObstacleSpec(name="flight_gate_1", center_xy=(2.5, 2.5), heading_deg=90.0, pass_dir_xy=(1.0, 0.0)),
    GateObstacleSpec(name="flight_gate_2", center_xy=(2.5, 0.0), heading_deg=270.0, pass_dir_xy=(-1.0, 0.0)),
    GateObstacleSpec(name="flight_gate_3", center_xy=(0.0, 2.5), heading_deg=270.0, pass_dir_xy=(-1.0, 0.0)),
    GateObstacleSpec(name="flight_gate_4", center_xy=(0.0, 0.0), heading_deg=90.0, pass_dir_xy=(1.0, 0.0)),
)

# Named courses for `--maps`, with the start point of the drone on each (world ENU, m)
COURSES: dict[str, tuple[tuple[GateObstacleSpec, ...], tuple[float, float, float]]] = {
    "basic_plus": (DEFAULT_ARENA_GATES, (0.0, 0.0, 0.55)),
    "8_turn": (EIGHT_TURN_ARENA_GATES, (1.25, 1.25, 0.55)),
}


@dataclass(frozen=True)
class GateCollisionResult:
    """Outcome of a solid gate collision check."""

    collided: bool
    gate_name: str | None = None
    part_name: str | None = None
    impact_position_w: tuple[float, float, float] | None = None


def _circle_hits_box_2d(
    px: float,
    py: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    r_sq: float,
) -> bool:
    """Exact 2D circle-vs-AABB overlap check (zero corner inflation)."""
    qx = x_min if px < x_min else (x_max if px > x_max else px)
    qy = y_min if py < y_min else (y_max if py > y_max else py)
    dx = px - qx
    dy = py - qy
    return (dx * dx + dy * dy) <= r_sq


class _CompiledGate:
    """Precomputed trigonometric & bounding-box constants for fast O(1) collision queries."""

    def __init__(self, spec: GateObstacleSpec) -> None:
        self.spec = spec
        self.cx = float(spec.center_xy[0])
        self.cy = float(spec.center_xy[1])
        rad = math.radians(float(spec.heading_deg))
        self.cos_h = math.cos(rad)
        self.sin_h = math.sin(rad)

        self.half_outer = 0.5 * float(spec.outer_size_m)
        self.border = float(spec.frame_thickness_m)
        self.half_inner = self.half_outer - self.border
        self.half_depth = 0.5 * float(spec.beam_depth_m)
        self.z_bottom = float(spec.gate_bottom_height_m)
        self.z_inner_bottom = self.z_bottom + self.border
        self.z_inner_top = self.z_bottom + float(spec.outer_size_m) - self.border
        self.z_top = self.z_bottom + float(spec.outer_size_m)
        self.leg_x = self.half_outer - float(spec.leg_inset_m)
        self.leg_r = float(spec.leg_radius_m)
        self.foot_half = float(spec.foot_half_length_m)

    def check_point(
        self,
        x: float,
        y: float,
        z: float,
        *,
        drone_radius_xy_m: float,
        drone_half_height_z_m: float,
    ) -> str | None:
        """Return collided solid part name (`top_beam`, `leg_w`, `foot_w`, ...) or `None` if clear."""
        # Fast vertical reject
        if z > self.z_top + drone_half_height_z_m or z < -drone_half_height_z_m:
            return None

        # Transform world (x, y) into gate local frame (inverse of Panda3D setH(+heading))
        dx = x - self.cx
        dy = y - self.cy
        lx = dx * self.cos_h + dy * self.sin_h
        ly = -dx * self.sin_h + dy * self.cos_h

        # Fast horizontal outer-bound reject
        max_extent_x = self.half_outer + drone_radius_xy_m
        max_extent_y = max(self.half_depth, self.leg_r, self.foot_half) + drone_radius_xy_m
        if abs(lx) > max_extent_x or abs(ly) > max_extent_y:
            return None

        r_xy_sq = drone_radius_xy_m * drone_radius_xy_m

        # 1. Exact cylinder-vs-AABB checks against all 4 square-frame beams
        if abs(ly) <= self.half_depth + drone_radius_xy_m:
            if (self.z_inner_top - drone_half_height_z_m) <= z <= (self.z_top + drone_half_height_z_m):
                if _circle_hits_box_2d(
                    lx, ly, -self.half_outer, self.half_outer, -self.half_depth, self.half_depth, r_xy_sq
                ):
                    return "top_beam"
            if (self.z_bottom - drone_half_height_z_m) <= z <= (self.z_inner_bottom + drone_half_height_z_m):
                if _circle_hits_box_2d(
                    lx, ly, -self.half_outer, self.half_outer, -self.half_depth, self.half_depth, r_xy_sq
                ):
                    return "bottom_beam"
            if (self.z_inner_bottom - drone_half_height_z_m) <= z <= (self.z_inner_top + drone_half_height_z_m):
                if _circle_hits_box_2d(
                    lx, ly, -self.half_outer, -self.half_inner, -self.half_depth, self.half_depth, r_xy_sq
                ):
                    return "left_beam"
                if _circle_hits_box_2d(
                    lx, ly, self.half_inner, self.half_outer, -self.half_depth, self.half_depth, r_xy_sq
                ):
                    return "right_beam"

        # 2. Exact cylinder-vs-cylinder checks against the 2 vertical ground support legs
        if self.leg_r > 0.0 and z <= self.z_bottom + drone_half_height_z_m:
            r_sum = self.leg_r + drone_radius_xy_m
            r_sum_sq = r_sum * r_sum
            dw_x = lx + self.leg_x
            if (dw_x * dw_x + ly * ly) <= r_sum_sq:
                return "leg_w"
            de_x = lx - self.leg_x
            if (de_x * de_x + ly * ly) <= r_sum_sq:
                return "leg_e"
            # 3. Feet lying on the floor below the legs
            if self.foot_half > 0.0 and z <= 2.0 * self.leg_r + drone_half_height_z_m:
                for name, foot_x in (("foot_w", -self.leg_x), ("foot_e", self.leg_x)):
                    if _circle_hits_box_2d(
                        lx, ly, foot_x - self.leg_r, foot_x + self.leg_r,
                        -self.foot_half, self.foot_half, r_xy_sq,
                    ):  # fmt: skip
                        return name

        return None


class GateCollisionChecker:
    """Swept-segment solid collision checker against one or more standing FPV gates.

    Default Air65 II bounding cylinder: `drone_radius_xy_m = 0.045 m` (90 mm outer duct
    envelope) and `drone_half_height_z_m = 0.018 m` (36 mm canopy-to-battery height).
    """

    def __init__(
        self,
        gates: tuple[GateObstacleSpec, ...] = DEFAULT_ARENA_GATES,
        *,
        drone_radius_xy_m: float = 0.045,
        drone_half_height_z_m: float = 0.018,
        sweep_step_m: float = 0.015,
    ) -> None:
        self.gates = tuple(gates)
        self._compiled = tuple(_CompiledGate(g) for g in self.gates)
        self.drone_radius_xy_m = float(drone_radius_xy_m)
        self.drone_half_height_z_m = float(drone_half_height_z_m)
        self.sweep_step_m = max(0.005, float(sweep_step_m))

    def _check_xyz(self, x: float, y: float, z: float) -> GateCollisionResult:
        for cg in self._compiled:
            part = cg.check_point(
                x,
                y,
                z,
                drone_radius_xy_m=self.drone_radius_xy_m,
                drone_half_height_z_m=self.drone_half_height_z_m,
            )
            if part is not None:
                return GateCollisionResult(
                    collided=True,
                    gate_name=cg.spec.name,
                    part_name=part,
                    impact_position_w=(x, y, z),
                )
        return GateCollisionResult(collided=False)

    def check_point(self, position_w: ArrayLike) -> GateCollisionResult:
        """Check whether a single drone center position overlaps any solid gate beam, leg or foot."""
        p = np.asarray(position_w, dtype=np.float64)
        return self._check_xyz(float(p[0]), float(p[1]), float(p[2]))

    def check_segment(
        self,
        prev_position_w: ArrayLike,
        curr_position_w: ArrayLike,
    ) -> GateCollisionResult:
        """Swept-segment check from `prev_position_w` to `curr_position_w` (prevents tunneling)."""
        p0 = np.asarray(prev_position_w, dtype=np.float64)
        p1 = np.asarray(curr_position_w, dtype=np.float64)
        x0, y0, z0 = float(p0[0]), float(p0[1]), float(p0[2])
        dx = float(p1[0]) - x0
        dy = float(p1[1]) - y0
        dz = float(p1[2]) - z0
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        n_samples = max(1, int(math.ceil(dist / self.sweep_step_m)))
        inv_n = 1.0 / float(n_samples)
        for i in range(1, n_samples + 1):
            alpha = float(i) * inv_n
            hit = self._check_xyz(x0 + alpha * dx, y0 + alpha * dy, z0 + alpha * dz)
            if hit.collided:
                return hit
        return GateCollisionResult(collided=False)


@dataclass(frozen=True)
class GatePassEvent:
    """Outcome of a sequential gate-plane passage check."""

    passed: bool
    gate_index: int | None = None
    gate_name: str | None = None
    center_error_m: float = 0.0
    total_gates_passed: int = 0
    laps_completed: int = 0


class GateProgressTracker:
    """Tracks ordered gate passages through an FPV gate course (supports landing after N laps)."""

    def __init__(
        self,
        gates: tuple[GateObstacleSpec, ...] = DEFAULT_ARENA_GATES,
        *,
        loop: bool = True,
        target_laps: int = 1,
        landing_pad_w: tuple[float, float, float] = (0.0, 0.0, 0.0),
        finish_offset_m: float = 0.75,
    ) -> None:
        self.gates = tuple(gates)
        self.loop = bool(loop)
        self.target_laps = max(0, int(target_laps))  # 0 = endless laps, >=1 = land on pad after N laps
        self.landing_pad_w = np.array(landing_pad_w, dtype=np.float64)
        self.finish_offset_m = float(finish_offset_m)
        self.gates_passed: int = 0

    def reset(self) -> None:
        self.gates_passed = 0

    @property
    def laps_completed(self) -> int:
        if not self.gates:
            return 0
        return self.gates_passed // len(self.gates)

    @property
    def ready_to_land(self) -> bool:
        """True once the drone has completed `target_laps` full circuits and should land on pad."""
        return bool(self.target_laps > 0 and self.laps_completed >= self.target_laps)

    @property
    def active_gate_index(self) -> int | None:
        if not self.gates or self.ready_to_land:
            return None
        if self.loop:
            return self.gates_passed % len(self.gates)
        return self.gates_passed if self.gates_passed < len(self.gates) else None

    @property
    def course_completed(self) -> bool:
        if not self.gates:
            return False
        if self.target_laps > 0:
            return self.laps_completed >= self.target_laps
        return self.gates_passed >= len(self.gates)

    @property
    def finish_position_w(self) -> NDArray[np.float64]:
        if self.ready_to_land:
            return self.landing_pad_w.copy()
        if not self.gates:
            return np.array([0.0, 0.0, 0.60], dtype=np.float64)
        last = self.gates[-1]
        cx, cy, cz = last.opening_center_w
        nx, ny = last.resolved_pass_dir_xy
        return np.array(
            [cx + self.finish_offset_m * nx, cy + self.finish_offset_m * ny, cz],
            dtype=np.float64,
        )

    def active_target_w(self) -> NDArray[np.float64]:
        """3D target center of the next gate (or launch pad when `ready_to_land` is True)."""
        idx = self.active_gate_index
        if idx is not None:
            return np.array(self.gates[idx].opening_center_w, dtype=np.float64)
        return self.finish_position_w

    def active_desired_yaw_rad(self, drone_pos_w: ArrayLike) -> float:
        """World yaw pointing straight at the active gate (smoothly aligning with pass normal)."""
        p = np.asarray(drone_pos_w, dtype=np.float64)
        tgt = self.active_target_w()
        dx = float(tgt[0] - p[0])
        dy = float(tgt[1] - p[1])
        dist_xy = math.hypot(dx, dy)
        if dist_xy > 0.25:
            return math.atan2(dy, dx)
        # Close to or past gate center: hold the active gate's forward pass heading
        idx = self.active_gate_index
        if idx is not None:
            nx, ny = self.gates[idx].resolved_pass_dir_xy
        elif self.gates:
            nx, ny = self.gates[-1].resolved_pass_dir_xy
        else:
            nx, ny = (0.0, 1.0)
        return math.atan2(ny, nx)

    def update(
        self,
        prev_position_w: ArrayLike,
        curr_position_w: ArrayLike,
    ) -> GatePassEvent:
        """Check if segment `prev -> curr` cleanly crossed the active gate opening forward."""
        idx = self.active_gate_index
        if idx is None:
            return GatePassEvent(
                passed=False,
                total_gates_passed=self.gates_passed,
                laps_completed=self.laps_completed,
            )

        g = self.gates[idx]
        p0 = np.asarray(prev_position_w, dtype=np.float64)
        p1 = np.asarray(curr_position_w, dtype=np.float64)
        cx, cy, cz = g.opening_center_w
        nx, ny = g.resolved_pass_dir_xy

        s0 = (float(p0[0]) - cx) * nx + (float(p0[1]) - cy) * ny
        s1 = (float(p1[0]) - cx) * nx + (float(p1[1]) - cy) * ny
        if not (s0 < 0.0 and s1 >= 0.0):
            return GatePassEvent(
                passed=False,
                total_gates_passed=self.gates_passed,
                laps_completed=self.laps_completed,
            )

        denom = max(1e-9, s1 - s0)
        alpha = -s0 / denom
        ix = float(p0[0]) + alpha * (float(p1[0]) - float(p0[0]))
        iy = float(p0[1]) + alpha * (float(p1[1]) - float(p0[1]))
        iz = float(p0[2]) + alpha * (float(p1[2]) - float(p0[2]))

        # Lateral offset orthogonal to pass normal + vertical offset from opening center
        tx, ty = -ny, nx
        lat = (ix - cx) * tx + (iy - cy) * ty
        dz = iz - cz
        half_inner = 0.5 * float(g.outer_size_m) - float(g.frame_thickness_m)
        if abs(lat) < half_inner and abs(dz) < half_inner:
            self.gates_passed += 1
            return GatePassEvent(
                passed=True,
                gate_index=idx,
                gate_name=g.name,
                center_error_m=math.hypot(lat, dz),
                total_gates_passed=self.gates_passed,
                laps_completed=self.laps_completed,
            )
        return GatePassEvent(
            passed=False,
            total_gates_passed=self.gates_passed,
            laps_completed=self.laps_completed,
        )
