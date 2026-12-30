"""The real indoor flying room: 7 m x 4.5 m floor, walls, ceiling (pure Python, headless-safe).

Single source of truth for where a drone can fly. The physics bounds of every environment, the
Panda3D scene and the Warp camera all read it. World ENU, with the start point at the origin; the
floor is centered on the gate loop, not on the start point.

Floor size and door width were given by the owner of the room. Heights (ceiling, beams, pipes,
door, windows) are estimates from photos: measure them before relying on them.
"""

from __future__ import annotations

from dataclasses import dataclass

from numpy.typing import ArrayLike


@dataclass(frozen=True)
class ArenaSpec:
    """Inner faces of the room. North (+Y) is the white wall, south the black office wall."""

    x_min_m: float = -2.5  # west: open side, closed by the (planned) net
    x_max_m: float = 4.5  # east: wall with the rolling door
    y_min_m: float = -1.25
    y_max_m: float = 3.25
    ceiling_m: float = 3.25
    # Highest safe altitude of the drone's center. The drain pipes and the beams hang lower than
    # the ceiling (lowest point 2.645 m); instead of modelling each, their level is the limit.
    max_altitude_m: float = 2.6

    def __post_init__(self) -> None:
        if self.x_min_m >= self.x_max_m or self.y_min_m >= self.y_max_m:
            raise ValueError("Arena walls must enclose a floor area.")
        if not 0.0 < self.max_altitude_m <= self.ceiling_m:
            raise ValueError("max_altitude_m must be above the floor and below the ceiling.")

    def flight_bounds(self, drone_radius_m: float = 0.045) -> tuple[float, float, float, float]:
        """`(x_min, x_max, y_min, y_max)` of a drone center that does not touch a wall."""
        r = float(drone_radius_m)
        return self.x_min_m + r, self.x_max_m - r, self.y_min_m + r, self.y_max_m - r

    def contains(self, position_w: ArrayLike, drone_radius_m: float = 0.045) -> bool:
        """True while a drone at `position_w` touches neither a wall, the net nor the pipes."""
        x, y, z = (float(v) for v in position_w)  # type: ignore[union-attr]
        x_min, x_max, y_min, y_max = self.flight_bounds(drone_radius_m)
        return x_min <= x <= x_max and y_min <= y <= y_max and z <= self.max_altitude_m


DEFAULT_ARENA = ArenaSpec()

# Looks of the room, shared by the Panda3D scene and the Warp camera
Color = tuple[float, float, float]
FLOOR_COLOR: Color = (0.56, 0.56, 0.54)  # smooth cement
WALL_COLOR: Color = (0.86, 0.86, 0.84)
CEILING_COLOR: Color = (0.88, 0.875, 0.855)
OFFICE_WALL_COLOR: Color = (0.17, 0.17, 0.185)
GLASS_COLOR: Color = (0.72, 0.80, 0.79)
PVC_COLOR: Color = (0.945, 0.953, 0.957)  # legs and feet of the gates
OFFICE_WALL_HEIGHT_M = 2.8  # black paint on the south wall, white above
WINDOW_CENTERS_X_M = (-0.5, 2.5)
WINDOW_WIDTH_M, WINDOW_SILL_M, WINDOW_HEIGHT_M = 2.0, 1.075, 1.05
