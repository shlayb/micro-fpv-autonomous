"""Imitation pretraining with a racing-style autopilot (30 deg bank limit).

`pretrain.py` teaches a careful pilot: line up with a gate, fly straight through, turn, repeat.
This version teaches a racing pilot. The four gates touch one circle, so the fast way around is a
single banked turn at constant speed:

- a smooth racing line runs through all gate centers along their pass directions,
- the turn is flown by banking (coordinated turn), never by stopping and yawing,
- the nose stays locked on the center of the gate and swings to the next one while passing,
- bank, yaw and body rates are fed forward instead of waiting for an error to build up.

    python -m air65sim.rl.racing_pretrain --backend warp

Everything else (DAgger rounds, critic fit, checkpoint format) is shared with `pretrain.py`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from air65sim.core.simulator import SimulationCore
from air65sim.physics.obstacles import GateProgressTracker
from air65sim.physics.quaternion import quat_to_euler_xyz
from air65sim.rl import pretrain

Vec3 = NDArray[np.float64]


@dataclass(frozen=True)
class RacingTeacherConfig:
    """Flying style of `RacingAutopilot`."""

    race_speed_m_s: float = 2.2
    # Commanded lean, roll and pitch combined; with overshoot the drone stays within 30 deg.
    max_tilt_deg: float = 28.0
    lookahead_s: float = 0.10  # covers stick slew, RC delay and motor lag
    line_gain: float = 4.0  # pull toward the racing line [1/s]
    speed_gain: float = 4.0
    climb_gain: float = 4.0
    max_climb_m_s: float = 2.0
    attitude_gain: float = 7.0
    yaw_gain: float = 7.0
    max_yaw_rate_rad_s: float = 4.0
    look_next_m: float = 0.8  # from this distance the nose moves on to the next gate
    # Landing: brake on the way to the pad, sink steadily, slow down just above the floor
    brake_gain: float = 2.2
    landing_descent_m_s: float = 1.0
    flare_height_m: float = 0.30
    flare_descent_m_s: float = 0.45

    def build_autopilot(self, sim: SimulationCore, hover_throttle_action: float) -> RacingAutopilot:
        del hover_throttle_action  # throttle comes from the motor curve instead
        return RacingAutopilot(sim, self)


class RacingAutopilot:
    """Racing-line follower with coordinated turns, reading simulator ground truth."""

    _SAMPLES = 33

    def __init__(self, sim: SimulationCore, config: RacingTeacherConfig | None = None) -> None:
        self.config = config or RacingTeacherConfig()
        self._rates = sim.config.controller.rates
        self._gravity = sim.config.gravity_m_s2
        self._mass = sim.props.mass_kg
        self._motors = sim.motor_lookup
        s = np.linspace(0.0, 1.0, self._SAMPLES)[:, None]
        self._basis = np.hstack(
            [2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2]
        )
        self._basis_d = np.hstack(
            [6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s, 3 * s**2 - 2 * s]
        )
        self._basis_dd = np.hstack([12 * s - 6, 6 * s - 4, -12 * s + 6, 6 * s - 2])

    # ------------------------------------------------------------------ racing line

    def _line_ahead(
        self, point: Vec3, tracker: GateProgressTracker, index: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        """Nearest point of the racing line: `(position xy, unit tangent xy, curvature)`."""
        gate = tracker.gates[index]
        end = np.array(gate.opening_center_w[:2])
        end_dir = np.array(gate.resolved_pass_dir_xy)
        if tracker.gates_passed == 0:
            start, start_dir = tracker.landing_pad_w[:2], end_dir  # straight off the launch pad
        else:
            previous = tracker.gates[index - 1]
            start = np.array(previous.opening_center_w[:2])
            start_dir = np.array(previous.resolved_pass_dir_xy)
        # Hermite arc; 1.17 x chord makes a quarter circle out of a 90 degree corner
        stretch = 1.17 * float(np.linalg.norm(end - start))
        control = np.stack([start, start_dir * stretch, end, end_dir * stretch])
        line = self._basis @ control
        k = int(np.argmin(np.sum((line - point[:2]) ** 2, axis=1)))
        d, dd = self._basis_d[k] @ control, self._basis_dd[k] @ control
        length = max(float(np.linalg.norm(d)), 1e-6)
        curvature = float(d[0] * dd[1] - d[1] * dd[0]) / length**3
        return line[k], d / length, curvature

    def _heading(self, point: Vec3, tracker: GateProgressTracker, index: int) -> float:
        """Yaw toward the active gate center, blending to the next target close to the gate."""
        gates = tracker.gates
        center = np.array(gates[index].opening_center_w[:2])
        last = index == len(gates) - 1
        if last and tracker.target_laps > 0 and tracker.laps_completed == tracker.target_laps - 1:
            following = tracker.landing_pad_w[:2]
        else:
            following = np.array(gates[(index + 1) % len(gates)].opening_center_w[:2])
        to_gate, to_next = center - point[:2], following - point[:2]
        distance = float(np.linalg.norm(to_gate))
        blend = min(max(1.0 - distance / self.config.look_next_m, 0.0), 1.0)
        aim = (1.0 - blend) * to_gate / max(distance, 1e-6)
        aim += blend * to_next / max(float(np.linalg.norm(to_next)), 1e-6)
        return math.atan2(aim[1], aim[0])

    # ------------------------------------------------------------------ control

    def _rate_to_stick(self, rate_rad_s: float, axis: str) -> float:
        """Invert the zero-expo Actual Rates curve of the flight controller."""
        curve = getattr(self._rates, axis)
        center = curve.center_sensitivity_deg_s
        span = curve.max_rate_deg_s - center
        rate = abs(math.degrees(rate_rad_s))
        stick = (math.sqrt(center * center + 4.0 * span * rate) - center) / (2.0 * span)
        return math.copysign(min(stick, 1.0), rate_rad_s)

    def _plan(
        self, position: Vec3, velocity: Vec3, tracker: GateProgressTracker
    ) -> tuple[Vec3, float, float]:
        """Desired `(world acceleration, heading, heading rate)`."""
        cfg = self.config
        ahead = position + cfg.lookahead_s * velocity
        index = tracker.active_gate_index
        if index is None:
            to_pad = tracker.active_target_w() - ahead
            wanted = cfg.brake_gain * to_pad[:2]
            speed = float(np.linalg.norm(wanted))
            wanted *= min(1.0, cfg.race_speed_m_s / max(speed, 1e-6))
            sink = cfg.landing_descent_m_s
            if position[2] < cfg.flare_height_m:
                sink = cfg.flare_descent_m_s
            accel_xy = cfg.speed_gain * (wanted - velocity[:2])
            accel_z = cfg.climb_gain * (-sink - velocity[2])
            nx, ny = tracker.gates[-1].resolved_pass_dir_xy
            return np.array([*accel_xy, accel_z]), math.atan2(ny, nx), 0.0

        height = float(tracker.gates[index].opening_center_w[2])
        climb = cfg.climb_gain * (height - ahead[2])
        climb = min(max(climb, -cfg.max_climb_m_s), cfg.max_climb_m_s)
        nearest, tangent, curvature = self._line_ahead(ahead, tracker, index)
        speed = cfg.race_speed_m_s
        if tracker.gates_passed == 0:
            # Launch: accelerate as the drone rises, so it never meets the lower beam
            speed *= min(1.0, max(0.0, position[2] / height) ** 2 + 0.05)
        wanted = speed * tangent + cfg.line_gain * (nearest - ahead[:2])
        left = np.array([-tangent[1], tangent[0]])
        along = float(velocity[:2] @ tangent)
        accel_xy = cfg.speed_gain * (wanted - velocity[:2]) + along * along * curvature * left
        accel_z = cfg.climb_gain * (climb - velocity[2])
        heading = self._heading(ahead, tracker, index)
        step = 0.02
        later = self._heading(ahead + step * velocity, tracker, index)
        heading_rate = math.remainder(later - heading, 2.0 * math.pi) / step
        return np.array([*accel_xy, accel_z]), heading, heading_rate

    def sticks(
        self,
        position: Vec3,
        velocity: Vec3,
        quaternion_wb: NDArray[np.float64],
        tracker: GateProgressTracker,
    ) -> NDArray[np.float32]:
        """`[roll, pitch, yaw, throttle]` sticks for a drone state and its course progress."""
        cfg, g = self.config, self._gravity
        roll, pitch, yaw = quat_to_euler_xyz(quaternion_wb)
        accel, heading, heading_rate = self._plan(position, velocity, tracker)

        # Thrust direction, leaning at most `max_tilt_deg` in any direction
        lift = min(max(g + accel[2], 0.3 * g), 2.5 * g)
        push = accel[:2] * min(
            1.0,
            lift
            * math.tan(math.radians(cfg.max_tilt_deg))
            / max(float(np.linalg.norm(accel[:2])), 1e-6),
        )
        forward = math.cos(yaw) * push[0] + math.sin(yaw) * push[1]
        left = -math.sin(yaw) * push[0] + math.cos(yaw) * push[1]
        total = math.sqrt(forward * forward + left * left + lift * lift)
        roll_sp, pitch_sp = -math.asin(left / total), math.atan2(forward, lift)

        # Coordinated turn: Euler angle rates converted to body rates
        turn = heading_rate + cfg.yaw_gain * math.remainder(heading - yaw, 2.0 * math.pi)
        turn = min(max(turn, -cfg.max_yaw_rate_rad_s), cfg.max_yaw_rate_rad_s)
        roll_dot = cfg.attitude_gain * (roll_sp - roll)
        pitch_dot = cfg.attitude_gain * (pitch_sp - pitch)
        p = roll_dot - turn * math.sin(pitch)
        q = pitch_dot * math.cos(roll) + turn * math.sin(roll) * math.cos(pitch)
        r = -pitch_dot * math.sin(roll) + turn * math.cos(roll) * math.cos(pitch)

        # Lift needs more thrust while leaning; the motor bench curve turns thrust into throttle
        upright = max(0.6, math.cos(roll) * math.cos(pitch))
        throttle = self._motors.estimate_hover_motor_command(self._mass * lift / (g * upright))
        return np.array(
            [
                self._rate_to_stick(p, "roll"),
                self._rate_to_stick(q, "pitch"),
                self._rate_to_stick(r, "yaw"),
                min(max(2.0 * throttle - 1.0, -1.0), 1.0),
            ],
            dtype=np.float32,
        )


def main(argv: Sequence[str] | None = None) -> int:
    config = Path(__file__).resolve().parents[3] / "configs" / "rl" / "racing_pretrain.yaml"
    return pretrain.main(argv, teacher=RacingTeacherConfig(), default_config=config)


if __name__ == "__main__":
    raise SystemExit(main())
