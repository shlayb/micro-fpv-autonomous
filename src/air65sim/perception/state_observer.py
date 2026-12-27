"""Turns the Kalman filter into a policy input, and keeps track of the course.

`StateObserver` is what runs on the laptop between the receivers and the policy: it feeds camera
corners, telemetry and the sticks it sent into `GateStateEstimator`, counts gates from the
*estimated* position, and describes the drone relative to the gate it has to fly through next.

During training the camera is by far the most expensive part, and a policy that sees position and
velocity does not need it. `SimulatedEstimate` therefore replaces the filter by ground truth plus
errors like the filter's own. Evaluation always uses the real filter.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from air65sim.perception.state_estimator import (
    AirframeModel,
    EstimatorConfig,
    GateStateEstimator,
    _exp,
    rotation_from_euler,
)
from air65sim.physics.obstacles import GateObstacleSpec
from air65sim.sensors.camera import FPVCameraConfig

Array = NDArray[np.float64]

STATE_FEATURE_NAMES: tuple[str, ...] = (
    "gate_along", "gate_left", "gate_up",  # position in the frame of the active gate [m]
    "vel_along", "vel_left", "vel_up",  # velocity in that frame [m/s]
    "nose_along", "nose_left", "nose_up",  # body +X in that frame
    "thrust_along", "thrust_left", "thrust_up",  # body +Z in that frame
    "next_along", "next_left", "next_up",  # the target after this gate, from this gate [m]
    "next_dir_along", "next_dir_left",  # direction to fly through it
    "rate_roll", "rate_pitch", "rate_yaw",  # gyro telemetry [10 rad/s]
    "prev_roll", "prev_pitch", "prev_yaw", "prev_throttle",  # last sticks sent
    "landing",
)  # fmt: skip
STATE_OBS_DIM = len(STATE_FEATURE_NAMES)
STATE_OBS_LIMIT = 10.0


class CourseMap:
    """Gate order of the course, and the policy input for a drone state on it."""

    def __init__(
        self,
        gates: Sequence[GateObstacleSpec],
        *,
        target_laps: int = 1,
        landing_pad_w: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.gates = tuple(gates)
        self.target_laps = int(target_laps)
        k = len(self.gates)
        # One extra row for the launch pad, approached the way the last gate was left
        self._center = np.array([*(g.opening_center_w for g in gates), tuple(landing_pad_w)])
        direction = [g.resolved_pass_dir_xy for g in gates]
        self._direction = np.array([*direction, direction[-1]])
        self._outer = np.array([0.5 * g.outer_size_m for g in gates])
        self._pad = k

    def target_index(self, passed: NDArray[np.int64]) -> NDArray[np.int64]:
        """Active gate per drone, or the index of the pad once all laps are flown."""
        k = len(self.gates)
        done = (self.target_laps > 0) & (passed >= self.target_laps * k)
        return np.where(done, self._pad, passed % k)

    def advance(self, passed: NDArray[np.int64], start: Array, end: Array) -> NDArray[np.int64]:
        """Count a gate when the estimated path crosses its plane forward, near the frame."""
        active = self.target_index(passed)
        flying = active != self._pad
        center, direction = self._center[active], self._direction[active]
        s0 = np.einsum("ni,ni->n", start[:, :2] - center[:, :2], direction)
        s1 = np.einsum("ni,ni->n", end[:, :2] - center[:, :2], direction)
        alpha = -s0 / np.maximum(s1 - s0, 1e-9)
        offset = start + alpha[:, None] * (end - start) - center
        lateral = np.abs(-offset[:, 0] * direction[:, 1] + offset[:, 1] * direction[:, 0])
        reach = self._outer[np.minimum(active, len(self.gates) - 1)]
        near = (lateral < reach) & (np.abs(offset[:, 2]) < reach)
        return passed + (flying & (s0 < 0.0) & (s1 >= 0.0) & near)

    def encode(
        self,
        position: Array,
        velocity: Array,
        rotation: Array,
        passed: NDArray[np.int64],
        rates_b: Array,
        prev_action: Array,
    ) -> NDArray[np.float32]:
        """`(n, STATE_OBS_DIM)` policy input. Gates only differ by their shape around the drone,
        so what is learned at one corner carries over to the others."""
        n = len(position)
        active = self.target_index(passed)
        following = np.where(active == self._pad, self._pad, self.target_index(passed + 1))
        c, s = self._direction[active].T
        zero, one = np.zeros(n), np.ones(n)
        to_gate = np.stack([c, s, zero, -s, c, zero, zero, zero, one], axis=1).reshape(n, 3, 3)
        relative = np.einsum("nij,nj->ni", to_gate, position - self._center[active])
        attitude = to_gate @ rotation
        ahead = np.einsum("nij,nj->ni", to_gate, self._center[following] - self._center[active])
        next_dir = np.einsum("nij,nj->ni", to_gate[:, :2, :2], self._direction[following])
        obs = np.concatenate(
            [
                relative,
                np.einsum("nij,nj->ni", to_gate, velocity),
                attitude[:, :, 0],
                attitude[:, :, 2],
                ahead,
                next_dir,
                rates_b / 10.0,
                prev_action,
                (active == self._pad)[:, None],
            ],
            axis=1,
        )
        return np.clip(obs, -STATE_OBS_LIMIT, STATE_OBS_LIMIT).astype(np.float32)


class StateObserver:
    """Filter, gate counter and policy input for `n` drones on one course."""

    HISTORY = 4  # policy steps of data kept while it is on its way through the links

    def __init__(
        self,
        n: int,
        course: CourseMap,
        camera: FPVCameraConfig,
        airframe: AirframeModel,
        *,
        dt_s: float = 0.05,
        config: EstimatorConfig | None = None,
        max_points: int = 40,
    ) -> None:
        self.n, self.course, self.dt_s = int(n), course, float(dt_s)
        self.max_points = int(max_points)
        self.filter = GateStateEstimator(n, course.gates, camera, airframe, config)
        self.gates_passed = np.zeros(n, dtype=np.int64)
        self.position = np.zeros((n, 3))
        self.velocity = np.zeros((n, 3))
        self.rotation = np.tile(np.eye(3), (n, 1, 1))
        self._throttle = np.zeros((n, self.HISTORY))
        self._telemetry = np.zeros((n, self.HISTORY, 6))
        self._detection = np.zeros((n, self.HISTORY, 14))
        self._points = np.full((n, self.HISTORY, self.max_points, 2), np.nan)
        self._age = np.zeros(n, dtype=np.int64)

    def pad_points(self, points: Sequence[NDArray[np.float32]]) -> Array:
        """Stack `corner_points` results of several frames into one NaN-padded array."""
        out = np.full((len(points), self.max_points, 2), np.nan)
        for row, found in zip(out, points):
            k = min(len(found), self.max_points)
            row[:k] = found[:k]
        return out

    def reset(
        self,
        rows: NDArray[np.int64],
        *,
        position_w: Array,
        telemetry: Array,
        detection: Array,
        points: Array,
        delay_steps: NDArray[np.int64],
        velocity_w: Array | None = None,
        gates_passed: NDArray[np.int64] | int = 0,
        thrust_n: Array | float = 0.0,
        position_std: Sequence[float] | None = None,
        velocity_std: float | None = None,
    ) -> None:
        """Begin an episode at a known place. Arguments are as in `update`, for `rows` only."""
        self.filter.reset(
            rows,
            position_w=position_w,
            euler=telemetry[:, :3],
            velocity_w=velocity_w,
            thrust_n=thrust_n,
            position_std=position_std,
            velocity_std=velocity_std,
        )
        self._throttle[rows] = 0.0
        self._telemetry[rows] = telemetry[:, None, :]
        self._detection[rows] = 0.0
        self._points[rows] = np.nan
        self._detection[rows, 0] = detection
        self._points[rows, 0] = points
        self._age[rows] = 0
        self.gates_passed[rows] = gates_passed
        fresh = np.zeros(self.n, dtype=bool)
        fresh[rows] = delay_steps == 0
        self._see(fresh, np.zeros(self.n, dtype=np.int64))
        self.position[rows] = self.filter.position[rows]
        self.velocity[rows] = self.filter.velocity[rows]
        self.rotation[rows] = self.filter.rotation_wb[rows]

    def update(
        self,
        throttle: Array,
        telemetry: Array,
        detection: Array,
        points: Array,
        delay_steps: NDArray[np.int64],
    ) -> None:
        """Process one policy step.

        Args:
            throttle: `(n,)` throttle in [0, 1] flown during the step.
            telemetry: `(n, 6)` roll, pitch, yaw and body rates measured at its end.
            detection: `(n, 14)` visible, confidence, center, size and corners of the main gate.
            points: `(n, k, 2)` corner points of all gates in pixels, padded with NaN.
            delay_steps: `(n,)` steps until telemetry and video have both arrived.
        """
        for history, value in (
            (self._throttle, throttle),
            (self._telemetry, telemetry),
            (self._detection, detection),
            (self._points, points),
        ):
            history[:, 1:] = history[:, :-1].copy()
            history[:, 0] = value
        self._age += 1
        rows = np.arange(self.n)
        delay = np.minimum(delay_steps, self.HISTORY - 1)
        flown = self._age - delay
        self.filter.predict(
            self._throttle[rows, delay], self._telemetry[rows, delay, :3], self.dt_s, active=flown > 0
        )
        self._see(flown >= 0, delay)

        before = self.position
        ahead = np.minimum(delay, self._age)
        sent = np.stack([self._throttle[rows, np.maximum(delay - 1 - k, 0)] for k in range(3)], axis=1)
        self.position, self.velocity, self.rotation = self.filter.forecast(
            sent, self._telemetry[rows, delay, 3:], self.dt_s, ahead
        )
        self.gates_passed = self.course.advance(self.gates_passed, before, self.position)

    def _see(self, active: NDArray[np.bool_], delay: NDArray[np.int64]) -> None:
        rows = np.arange(self.n)
        seen = self._detection[rows, delay]
        opening = active & (seen[:, 0] > 0.0) & (seen[:, 1] > 0.9)
        self.filter.correct(opening, seen[:, 6:14])
        points = np.where(active[:, None, None], self._points[rows, delay], np.nan)
        self.filter.correct_corners(points)

    def observe(self, rates_b: Array, prev_action: Array) -> NDArray[np.float32]:
        return self.course.encode(
            self.position, self.velocity, self.rotation, self.gates_passed, rates_b, prev_action
        )


@dataclass(frozen=True)
class EstimateErrorConfig:
    """Size of the filter's errors, measured against ground truth with the filter in flight."""

    position_m: float = 0.022
    velocity_m_s: float = 0.07
    attitude_rad: float = 0.015
    correlation_s: float = 0.4
    spread: float = 0.6  # each episode is this much better or worse (log-normal)


class SimulatedEstimate:
    """Ground truth plus slowly wandering errors, in place of camera and filter."""

    def __init__(
        self,
        n: int,
        course: CourseMap,
        *,
        dt_s: float = 0.05,
        seed: int = 0,
        config: EstimateErrorConfig | None = None,
    ) -> None:
        self.n, self.course = int(n), course
        self.config = cfg = config or EstimateErrorConfig()
        self._rng = np.random.default_rng(seed)
        self._keep = math.exp(-dt_s / cfg.correlation_s)
        self._sigma = np.repeat([cfg.position_m, cfg.velocity_m_s, cfg.attitude_rad], 3)
        self._error = np.zeros((n, 9))
        self._scale = np.ones(n)
        self.gates_passed = np.zeros(n, dtype=np.int64)
        self.position = np.zeros((n, 3))
        self.velocity = np.zeros((n, 3))
        self.rotation = np.tile(np.eye(3), (n, 1, 1))

    def reset(
        self,
        rows: NDArray[np.int64],
        *,
        position_w: Array,
        velocity_w: Array,
        euler: Array,
        gates_passed: NDArray[np.int64] | int = 0,
    ) -> None:
        k = len(rows)
        self._scale[rows] = np.exp(self.config.spread * self._rng.standard_normal(k))
        self._error[rows] = self._rng.standard_normal((k, 9)) * self._sigma * self._scale[rows, None]
        self.gates_passed[rows] = gates_passed
        self._place(rows, position_w, velocity_w, euler)

    def update(self, position_w: Array, velocity_w: Array, euler: Array) -> None:
        """Take the true state (`euler` from telemetry) at the end of a policy step."""
        kick = math.sqrt(1.0 - self._keep**2) * self._rng.standard_normal((self.n, 9))
        self._error = self._keep * self._error + kick * self._sigma * self._scale[:, None]
        before = self.position.copy()
        self._place(np.arange(self.n), position_w, velocity_w, euler)
        self.gates_passed = self.course.advance(self.gates_passed, before, self.position)

    def _place(self, rows: NDArray[np.int64], position: Array, velocity: Array, euler: Array) -> None:
        error = self._error[rows]
        self.position[rows] = position + error[:, :3]
        self.velocity[rows] = velocity + error[:, 3:6]
        rotation = rotation_from_euler(euler[:, 0], euler[:, 1], euler[:, 2])
        self.rotation[rows] = _exp(error[:, 6:]) @ rotation

    def observe(self, rates_b: Array, prev_action: Array) -> NDArray[np.float32]:
        return self.course.encode(
            self.position, self.velocity, self.rotation, self.gates_passed, rates_b, prev_action
        )
