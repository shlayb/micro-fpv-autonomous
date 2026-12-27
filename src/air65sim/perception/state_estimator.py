"""Laptop-side Kalman filter: gate corners + telemetry -> position, velocity and attitude.

The filter knows where the gates stand (they are measured once), how the camera is mounted, and
roughly how the airframe answers the throttle. It never sees simulator ground truth:

- predict: thrust along the reported attitude, gravity and drag move the drone between frames,
- correct: the four corners of the detected gate opening, matched to the gate map.

Besides position and velocity it estimates a slow attitude correction (the flight controller has
no heading reference, and its level drifts in long turns) and a thrust scale (battery, payload).
All arrays are batched over `n` drones, so the same code serves one real drone or a training batch.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from air65sim.perception.gate_detector import HSVGateDetectorConfig
from air65sim.physics.motor import DynamicMotorBank
from air65sim.physics.obstacles import GateObstacleSpec
from air65sim.sensors.camera import FPVCameraConfig

Array = NDArray[np.float64]

_POS, _VEL, _ATT, _THRUST = slice(0, 3), slice(3, 6), slice(6, 9), 9
_DIM = 10
#: Lateral and vertical side of the corners TL, TR, BR, BL as a pilot facing the gate sees them.
_CORNER_SIDE = np.array([[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])


@dataclass(frozen=True)
class AirframeModel:
    """What the laptop assumes about the drone; errors end up in the thrust scale and noise."""

    mass_kg: float
    throttle_knots: tuple[float, ...]  # throttle command [0, 1] ...
    thrust_knots_n: tuple[float, ...]  # ... and the total static thrust it gives
    motor_lag_s: float = 0.022
    drag_n_per_m_s: tuple[float, float, float] = (0.012, 0.012, 0.022)  # body axes, at hover
    gravity_m_s2: float = 9.80665

    @classmethod
    def from_motor_bank(
        cls,
        bank: DynamicMotorBank,
        *,
        mass_kg: float,
        drag_n_per_m_s: tuple[float, float, float],
        voltage_v: float = 4.05,
    ) -> AirframeModel:
        """Throttle curve from the vendor bench data, at a typical battery voltage in flight."""
        throttle = np.linspace(0.0, 1.0, 41)
        thrust = []
        for command in throttle.tolist():
            omega, _, bench_v, _ = bank._operating_point(command, True)
            thrust.append(4.0 * bank.thrust_from_omega(omega * voltage_v / bench_v))
        return cls(
            mass_kg=mass_kg,
            throttle_knots=tuple(throttle.tolist()),
            thrust_knots_n=tuple(thrust),
            drag_n_per_m_s=drag_n_per_m_s,
        )


@dataclass(frozen=True)
class EstimatorConfig:
    """Noise levels (one standard deviation) and gates of the filter."""

    corner_noise_px: float = 2.0
    outline_noise_px: float = 4.0  # outlines merge with gates behind them, so trust them less
    corner_inset_px: float = 0.35
    # Loose corner points of all gates, see `correct_corners`
    loose_corner_noise_px: float = 3.0
    corner_match_px: float = 12.0
    corner_lock_px: float = 6.0
    min_facing: float = 0.3  # cosine; gates seen edge-on have no clean corners
    accel_noise_m_s2: float = 1.0
    attitude_drift_rad_per_sqrt_s: float = 0.02
    thrust_drift_per_sqrt_s: float = 0.03
    outlier_sigma: float = 4.0  # single corner
    detection_chi2: float = 24.0  # all corners together, about 99.8 % of 8 degrees of freedom
    ambiguity: float = 0.6  # the best gate must miss the corners by less than this x the second
    min_gate_distance_m: float = 0.30  # closer, the opening fills the image and corners lie
    border_px: float = 3.0  # corners this close to the image edge are cut off, not real
    # Initial uncertainty on the launch pad
    init_position_m: tuple[float, float, float] = (0.12, 0.12, 0.01)
    init_velocity_m_s: float = 0.03
    init_tilt_rad: float = 0.02
    init_yaw_rad: float = 0.10
    init_thrust: float = 0.08


@dataclass
class EstimatorState:
    """Filter output, one row per drone."""

    position_w: Array
    velocity_w: Array
    rotation_wb: Array  # (n, 3, 3)
    covariance: Array = field(repr=False)

    @property
    def quaternion_wb(self) -> Array:
        return _quat_from_matrix(self.rotation_wb)


def _skew(v: Array) -> Array:
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    zero = np.zeros_like(x)
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(*v.shape[:-1], 3, 3)


def _exp(rotvec: Array) -> Array:
    """Rotation matrices of `(..., 3)` rotation vectors."""
    angle = np.linalg.norm(rotvec, axis=-1)[..., None, None]
    k = _skew(rotvec)
    small = angle < 1e-8
    safe = np.where(small, 1.0, angle)
    a = np.where(small, 1.0, np.sin(safe) / safe)
    b = np.where(small, 0.5, (1.0 - np.cos(safe)) / safe**2)
    return np.eye(3) + a * k + b * (k @ k)


def _log(rot: Array) -> Array:
    """Rotation vectors of `(..., 3, 3)` matrices, for angles well below 180 degrees."""
    axis = 0.5 * np.stack(
        [
            rot[..., 2, 1] - rot[..., 1, 2],
            rot[..., 0, 2] - rot[..., 2, 0],
            rot[..., 1, 0] - rot[..., 0, 1],
        ],
        axis=-1,
    )
    sin = np.linalg.norm(axis, axis=-1)
    cos = 0.5 * (np.trace(rot, axis1=-2, axis2=-1) - 1.0)
    scale = np.where(sin < 1e-8, 1.0, np.arctan2(sin, cos) / np.maximum(sin, 1e-8))
    return axis * scale[..., None]


def rotation_from_euler(roll: Array, pitch: Array, yaw: Array) -> Array:
    """`R_WB = R_z(yaw) R_y(pitch) R_x(roll)` for batched angles."""
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rows = [
        cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
        sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
        -sp, cp * sr, cp * cr,
    ]  # fmt: skip
    return np.stack(rows, axis=-1).reshape(*np.shape(roll), 3, 3)


def _quat_from_matrix(r: Array) -> Array:
    """Unit quaternions `[w, x, y, z]`, stable for every rotation."""
    diag = np.stack([r[:, 0, 0], r[:, 1, 1], r[:, 2, 2]], axis=1)
    signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
    q = np.sqrt(np.maximum(0.0, 1.0 + diag @ signs.T)) * 0.5
    off = np.stack(
        [r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], axis=1
    )
    q[:, 1:] = np.copysign(q[:, 1:], off)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


class GateStateEstimator:
    """Error-state Kalman filter for `n` drones on a course of known gates."""

    _SUBSTEPS = 5

    def __init__(
        self,
        n: int,
        gates: Sequence[GateObstacleSpec],
        camera: FPVCameraConfig,
        airframe: AirframeModel,
        config: EstimatorConfig | None = None,
        detector: HSVGateDetectorConfig | None = None,
    ) -> None:
        detector = detector or HSVGateDetectorConfig()
        self.n = int(n)
        self.config = config or EstimatorConfig()
        self.airframe = airframe
        self._size_px = np.array([camera.width, camera.height], dtype=np.float64)
        self._focal = 0.5 * camera.width / math.tan(0.5 * math.radians(camera.hfov_deg))
        tilt = math.radians(camera.tilt_deg)
        c, s = math.cos(tilt), math.sin(tilt)
        # Rows: image right, image up, optical axis, each expressed in Body FLU
        self._cam_from_body = np.array([[0.0, -1.0, 0.0], [-s, 0.0, c], [c, 0.0, s]])
        self._mount = np.array(camera.mount_position_body_m, dtype=np.float64)
        # Corners of the opening and of the outer frame, `(gate, corner, face, xyz)`
        self.openings = np.stack([self._frame_points(g, outer=False) for g in gates])
        self.outlines = np.stack([self._frame_points(g, outer=True) for g in gates])
        # The detector blanks both bottom image corners (the drone's own ducts)
        self._blank_x = np.round(camera.width * detector.duct_mask_side_frac)
        self._blank_y = np.round(camera.height * (1.0 - detector.duct_mask_bottom_frac))
        if not detector.mask_bottom_corner_ducts:
            self._blank_y = np.inf

        self.position = np.zeros((self.n, 3))
        self.velocity = np.zeros((self.n, 3))
        self.thrust_scale = np.ones(self.n)
        self._correction = np.tile(np.eye(3), (self.n, 1, 1))  # world-side attitude correction
        self._telemetry = np.tile(np.eye(3), (self.n, 1, 1))
        self._thrust_n = np.zeros(self.n)
        self.covariance = np.tile(np.eye(_DIM), (self.n, 1, 1))
        #: Gate used by the last correction of each drone, or -1.
        self.matched_gate = np.full(self.n, -1)

    @staticmethod
    def _frame_points(gate: GateObstacleSpec, *, outer: bool) -> Array:
        """Frame corners on its front and back face, `(corner, face, xyz)`."""
        cx, cy, cz = gate.opening_center_w
        half = 0.5 * gate.outer_size_m - (0.0 if outer else gate.frame_thickness_m)
        heading = math.radians(gate.heading_deg)
        across = np.array([math.cos(heading), math.sin(heading), 0.0])
        through = np.array([-math.sin(heading), math.cos(heading), 0.0])
        out = np.empty((4, 2, 3))
        for i, (side, level) in enumerate(_CORNER_SIDE):
            for j, face in enumerate((-0.5, 0.5)):
                out[i, j] = (
                    np.array([cx, cy, cz])
                    + side * half * across
                    + np.array([0.0, 0.0, level * half])
                    + face * gate.beam_depth_m * through
                )
        return out

    # ------------------------------------------------------------------ output

    @property
    def rotation_wb(self) -> Array:
        """Estimated attitude at the time of the last telemetry sample."""
        return self._correction @ self._telemetry

    def state(self) -> EstimatorState:
        return EstimatorState(
            self.position.copy(), self.velocity.copy(), self.rotation_wb, self.covariance.copy()
        )

    # ------------------------------------------------------------------ filter

    def reset(
        self,
        rows: NDArray[np.int64],
        *,
        position_w: Array,
        euler: Array,
        velocity_w: Array | None = None,
        thrust_n: Array | float = 0.0,
        position_std: Sequence[float] | None = None,
        velocity_std: float | None = None,
    ) -> None:
        """Start the filters `rows` from a known place, normally the launch pad."""
        cfg = self.config
        self.position[rows] = position_w
        self.velocity[rows] = 0.0 if velocity_w is None else velocity_w
        self.thrust_scale[rows] = 1.0
        self._thrust_n[rows] = thrust_n
        self._correction[rows] = np.eye(3)
        self._telemetry[rows] = rotation_from_euler(euler[:, 0], euler[:, 1], euler[:, 2])
        std = np.empty(_DIM)
        std[_POS] = cfg.init_position_m if position_std is None else position_std
        std[_VEL] = cfg.init_velocity_m_s if velocity_std is None else velocity_std
        std[_ATT] = cfg.init_tilt_rad, cfg.init_tilt_rad, cfg.init_yaw_rad
        std[_THRUST] = cfg.init_thrust
        self.covariance[rows] = np.diag(std**2)
        self.matched_gate[rows] = -1

    def predict(
        self,
        throttle: Array,
        euler: Array,
        dt_s: float,
        *,
        active: NDArray[np.bool_] | None = None,
    ) -> None:
        """Advance to the next telemetry sample.

        `throttle` `(n,)` in [0, 1] was held since the last call; `euler` `(n, 3)` is the
        attitude reported at the end of the interval. Rows that are not `active` stay as they are.
        """
        if active is not None and not active.all():
            idle = ~active
            names = ("position", "velocity", "_telemetry", "_thrust_n", "covariance")
            kept = [getattr(self, name)[idle].copy() for name in names]
            self.predict(throttle, euler, dt_s)
            for name, before in zip(names, kept):
                getattr(self, name)[idle] = before
            return
        air = self.airframe
        reported = rotation_from_euler(euler[:, 0], euler[:, 1], euler[:, 2])
        turn = _log(np.swapaxes(self._telemetry, 1, 2) @ reported)
        commanded = np.interp(throttle, air.throttle_knots, air.thrust_knots_n)
        h = dt_s / self._SUBSTEPS
        fade = math.exp(-h / air.motor_lag_s)
        drag = np.array(air.drag_n_per_m_s) / air.mass_kg
        hover = air.mass_kg * air.gravity_m_s2
        start = self.position.copy()
        mean_lift = np.zeros((self.n, 3))
        for i in range(self._SUBSTEPS):
            before = self._thrust_n
            self._thrust_n = commanded + (before - commanded) * fade
            thrust = 0.5 * (before + self._thrust_n) / air.mass_kg
            rot = self._correction @ self._telemetry @ _exp(turn * ((i + 0.5) / self._SUBSTEPS))
            lift = rot[:, :, 2] * thrust[:, None]
            air_speed = np.einsum("nji,nj->ni", rot, self.velocity)
            rotor = np.sqrt(np.maximum(thrust * air.mass_kg, 0.0) / hover)
            slow = np.einsum("nij,nj->ni", rot, -drag * air_speed * rotor[:, None])
            accel = lift * self.thrust_scale[:, None] + slow
            accel[:, 2] -= air.gravity_m_s2
            resting = (self.position[:, 2] <= 0.005) & (accel[:, 2] <= 0.0)  # still on the floor
            accel[resting] = 0.0
            self.velocity[resting] = 0.0
            self.position += h * self.velocity + 0.5 * h * h * accel
            self.velocity += h * accel
            mean_lift += np.where(resting[:, None], 0.0, lift) / self._SUBSTEPS
        self._telemetry = reported

        # Covariance: errors of attitude and thrust turn into acceleration errors
        cfg = self.config
        moving = np.any(self.position != start, axis=1)
        f = np.tile(np.eye(_DIM), (self.n, 1, 1))
        f[:, _POS, _VEL] = np.eye(3) * dt_s
        accel_by_att = -_skew(mean_lift * self.thrust_scale[:, None])
        f[:, _VEL, _ATT] = accel_by_att * dt_s
        f[:, _POS, _ATT] = accel_by_att * (0.5 * dt_s**2)
        f[:, _VEL, _THRUST] = mean_lift * dt_s
        f[:, _POS, _THRUST] = mean_lift * (0.5 * dt_s**2)
        self.covariance = f @ self.covariance @ np.swapaxes(f, 1, 2)
        q = np.zeros((_DIM, _DIM))
        noise = cfg.accel_noise_m_s2**2 * dt_s  # white acceleration noise, per 1 s bandwidth
        q[_POS, _POS] = np.eye(3) * noise * dt_s**2 / 3.0
        q[_VEL, _VEL] = np.eye(3) * noise
        q[_POS, _VEL] = q[_VEL, _POS] = np.eye(3) * noise * dt_s / 2.0
        q[_ATT, _ATT] = np.eye(3) * cfg.attitude_drift_rad_per_sqrt_s**2 * dt_s
        q[_THRUST, _THRUST] = cfg.thrust_drift_per_sqrt_s**2 * dt_s
        self.covariance += q * moving[:, None, None]

    def forecast(
        self, throttles: Array, rates_b: Array, dt_s: float, steps: NDArray[np.int64]
    ) -> tuple[Array, Array, Array]:
        """`(position, velocity, rotation)` some steps ahead, to make up for link latency.

        `throttles` `(n, k)` are the commands already sent for the coming steps, `rates_b` the
        last reported body rates. The filter itself is not advanced.
        """
        air = self.airframe
        pos, vel, rot = self.position.copy(), self.velocity.copy(), self.rotation_wb
        for k in range(int(steps.max(initial=0))):
            go = (k < steps)[:, None]
            thrust = np.interp(throttles[:, k], air.throttle_knots, air.thrust_knots_n)
            middle = rot @ _exp(0.5 * dt_s * rates_b)
            accel = middle[:, :, 2] * (thrust * self.thrust_scale / air.mass_kg)[:, None]
            accel[:, 2] -= air.gravity_m_s2
            accel = np.where(pos[:, 2:3] <= 0.005, np.maximum(accel, 0.0) * [0, 0, 1], accel)
            pos = np.where(go, pos + dt_s * vel + 0.5 * dt_s**2 * accel, pos)
            vel = np.where(go, vel + dt_s * accel, vel)
            rot = np.where(go[:, :, None], rot @ _exp(dt_s * rates_b), rot)
        return pos, vel, rot

    def _project(self, rows: NDArray[np.int64], points: Array) -> tuple[Array, Array, Array]:
        """Camera coordinates `(right, up, depth)`, and pixels, of world `points` `(n, k, 3)`."""
        rot = self.rotation_wb[rows]
        relative = points - self.position[rows][:, None, :]
        body = np.einsum("nji,nkj->nki", rot, relative) - self._mount
        cam = np.einsum("ij,nkj->nki", self._cam_from_body, body)
        depth = np.maximum(cam[..., 2], 1e-3)
        pixels = 0.5 * self._size_px + self._focal * np.stack(
            [cam[..., 0] / depth, -cam[..., 1] / depth], axis=-1
        )
        return cam, pixels, relative

    def _visible_corners(
        self, rows: NDArray[np.int64], gate: Array, opening: NDArray[np.bool_]
    ) -> tuple[Array, Array, Array]:
        """Predicted corners in image order, the world points that produce them, and which are
        in front of the camera.

        `gate` `(n, 4, 2, 3)` holds the opening or the outline of one gate per row. The frame is
        5 cm deep, so at an angle one face hides a part of the other. Each edge of the opening
        comes from the face that narrows it more, each edge of the outline from the one that
        widens it. The sill is lit from above and too bright for the detector's color range, so
        it counts as opening: that edge is the lower one of the two.
        """
        n = len(rows)
        cam, pixels, _ = self._project(rows, gate.reshape(n, 8, 3))
        pixels = pixels.reshape(n, 4, 2, 2)
        in_front = (cam[..., 2] > 0.05).reshape(n, 4, 2).all(axis=2)
        # Seen from the back, left and right swap
        through = (gate[:, :, 1] - gate[:, :, 0]).mean(axis=1)
        view = self.position[rows] - gate.mean(axis=(1, 2))
        swapped = np.einsum("ni,ni->n", view, through) > 0.0
        order = np.where(swapped[:, None], [[1, 0, 3, 2]], [[0, 1, 2, 3]])
        take = np.arange(n)[:, None]
        pixels, world, in_front = pixels[take, order], gate[take, order], in_front[take, order]
        # +1: the larger coordinate wins, -1: the smaller one
        narrow = np.array([[1, 1], [-1, 1], [-1, 1], [1, 1]])
        wide = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        wins = np.where(opening[:, None, None], narrow, wide)
        face = np.argmax(pixels * wins[:, :, None, :], axis=2)  # (n, 4, uv)
        corner = np.arange(4)[None, :, None]
        coord = np.arange(2)[None, None, :]
        seen = pixels[take[:, :, None], corner, face, coord]
        source = world[take[:, :, None], corner, face]  # (n, 4, uv, xyz)
        return seen, source, in_front

    def _is_real_corner(self, px: Array) -> NDArray[np.bool_]:
        """False where the image edge or a blanked area cut the contour."""
        margin = self.config.border_px
        inside = np.all((px > margin) & (px < self._size_px - margin), axis=2)
        side = np.minimum(px[..., 0], self._size_px[0] - px[..., 0])
        blanked = (side < self._blank_x + margin) & (px[..., 1] > self._blank_y - margin)
        return inside & ~blanked

    def correct(
        self,
        visible: NDArray[np.bool_],
        corners_norm: Array,
        opening: NDArray[np.bool_] | None = None,
    ) -> NDArray[np.bool_]:
        """Correct the filters with detected gates; return which ones used them.

        `corners_norm` `(n, 8)` are `GateDetection.corners_norm`, `visible` tells which rows
        hold a detection, and `opening` which of those are the gate opening (default: all)
        instead of the outline of a frame that is partly out of view.
        """
        cfg = self.config
        self.matched_gate[:] = -1
        used = np.zeros(self.n, dtype=bool)
        rows = np.flatnonzero(visible)
        if len(rows) == 0:
            return used
        hole = np.ones(len(rows), dtype=bool) if opening is None else opening[rows]
        # Contour points are pixel indices, so + 0.5 is the pixel center. The detector's polygon
        # approximation cuts the corners a little; `corner_inset_px` was measured in the simulator.
        px = 0.5 * (corners_norm[rows].reshape(-1, 4, 2) + 1.0) * self._size_px + 0.5
        px += cfg.corner_inset_px * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        real = self._is_real_corner(px)

        cost = np.empty((len(rows), len(self.openings)))
        for g in range(len(self.openings)):
            shape = np.where(hole[:, None, None, None], self.openings[g], self.outlines[g])
            seen, _, in_front = self._visible_corners(rows, shape, hole)
            miss = np.where(real, np.linalg.norm(seen - px, axis=2), 0.0)
            cost[:, g] = miss.sum(axis=1) / np.maximum(real.sum(axis=1), 1)
            center = self.openings[g].mean(axis=(0, 1))
            distance = np.linalg.norm(center - self.position[rows], axis=1)
            hidden = ~in_front.all(axis=1) | (distance < cfg.min_gate_distance_m)
            cost[hidden, g] = np.inf
        match = np.argmin(cost, axis=1)
        ranked = np.sort(cost, axis=1)
        clear = ranked[:, 0] < 1e9
        if cost.shape[1] > 1:
            clear &= ranked[:, 0] < cfg.ambiguity * ranked[:, 1]
        keep = clear & (real.sum(axis=1) >= 2)
        if not keep.any():
            return used
        rows, px, real, match, hole = rows[keep], px[keep], real[keep], match[keep], hole[keep]

        shape = np.where(hole[:, None, None, None], self.openings[match], self.outlines[match])
        seen, source, _ = self._visible_corners(rows, shape, hole)
        residual = (px - seen).reshape(len(rows), 8)
        jac = self._corner_jacobian(rows, source)
        cov = self.covariance[rows]
        cov_jt = cov @ np.swapaxes(jac, 1, 2)
        innovation = jac @ cov_jt
        # Drop single corners that do not fit, then the whole detection if too few remain
        pixel_var = np.where(hole, cfg.corner_noise_px, cfg.outline_noise_px)[:, None] ** 2
        sigma = np.sqrt(np.einsum("nii->ni", innovation) + pixel_var)
        fits = (np.abs(residual) < cfg.outlier_sigma * sigma).reshape(-1, 4, 2).all(axis=2)
        good = np.repeat(fits & real, 2, axis=1)
        accept = good.sum(axis=1) >= 4
        noise = np.where(good, pixel_var, 1e8)
        s = innovation + np.eye(8) * noise[:, None, :]
        solved = np.linalg.solve(
            s, np.concatenate([np.swapaxes(cov_jt, 1, 2), residual[:, :, None]], axis=2)
        )
        gain = np.swapaxes(solved[:, :, :_DIM], 1, 2)
        surprise = np.einsum("ni,ni->n", np.where(good, residual, 0.0), solved[:, :, _DIM])
        accept &= surprise < cfg.detection_chi2
        delta = np.where(accept[:, None], np.einsum("nij,nj->ni", gain, residual), 0.0)

        self._apply(rows, delta)
        shrink = np.eye(_DIM) - gain @ jac
        updated = shrink @ cov @ np.swapaxes(shrink, 1, 2)
        updated += (gain * noise[:, None, :]) @ np.swapaxes(gain, 1, 2)
        self.covariance[rows] = np.where(accept[:, None, None], updated, cov)
        self.matched_gate[rows] = np.where(accept, match, -1)
        used[rows] = accept
        return used

    def correct_corners(self, points_px: Array) -> NDArray[np.int64]:
        """Refine the filters with loose corner points; return how many each one used.

        `points_px` `(n, k, 2)` are pixel positions from `HSVContourGateDetector.corner_points`,
        padded with NaN. Every point is matched to the nearest predicted corner of any gate, so
        this needs a filter that is already roughly right: it skips rows whose predicted corners
        are uncertain by more than `corner_lock_px`.
        """
        cfg = self.config
        n, gates = self.n, len(self.openings)
        rows = np.arange(n)
        shapes = np.concatenate([self.openings, self.outlines])
        predicted, sources, usable = [], [], []
        for k, shape in enumerate(shapes):
            hole = np.full(n, k < gates)
            seen, source, in_front = self._visible_corners(
                rows, np.broadcast_to(shape, (n, 4, 2, 3)), hole
            )
            view = self.position - shape.mean(axis=(0, 1))
            distance = np.linalg.norm(view, axis=1)
            through = shape[0, 1] - shape[0, 0]
            facing = np.abs(view @ through) / (np.linalg.norm(through) * np.maximum(distance, 1e-6))
            clear = (distance > cfg.min_gate_distance_m) & (facing > cfg.min_facing)
            predicted.append(seen)
            sources.append(source)
            usable.append(in_front & clear[:, None])
        seen = np.concatenate(predicted, axis=1)  # (n, 8 * gates, uv)
        source = np.concatenate(sources, axis=1)
        valid = np.concatenate(usable, axis=1) & self._is_real_corner(seen)

        gap = np.linalg.norm(seen[:, :, None] - points_px[:, None], axis=3)
        gap = np.where(valid[:, :, None] & np.isfinite(gap), gap, np.inf)
        # Mutual nearest neighbors; the runner-up must be clearly farther away
        point = np.argmin(gap, axis=2)
        nearest = np.take_along_axis(gap, point[:, :, None], axis=2)[:, :, 0]
        back = np.take_along_axis(np.argmin(gap, axis=1), point, axis=1)
        ranked = np.sort(np.linalg.norm(seen[:, :, None] - seen[:, None], axis=3), axis=2)[:, :, 1]
        pairs = (back == np.arange(seen.shape[1])) & (nearest < cfg.corner_match_px)
        pairs &= nearest < 0.4 * ranked  # not halfway to a neighboring predicted corner

        jac = self._corner_jacobian(rows, source)
        spread = np.einsum("nki,nij,nkj->nk", jac, self.covariance, jac).reshape(n, -1, 2)
        sigma = np.sqrt(spread + cfg.loose_corner_noise_px**2)
        locked = np.sqrt(spread.max(axis=2)) < cfg.corner_lock_px
        residual = np.take_along_axis(points_px, point[:, :, None], axis=1) - seen
        pairs &= locked & np.all(np.abs(residual) < cfg.outlier_sigma * sigma, axis=2)
        count = pairs.sum(axis=1)

        # Information form: many independent measurements, few states
        weight = np.repeat(pairs, 2, axis=1) / cfg.loose_corner_noise_px**2
        residual = np.where(pairs[:, :, None], residual, 0.0).reshape(n, -1)
        jt_w = np.swapaxes(jac, 1, 2) * weight[:, None, :]
        updated = np.linalg.inv(np.linalg.inv(self.covariance) + jt_w @ jac)
        delta = np.einsum("nij,njk,nk->ni", updated, jt_w, residual)
        some = count > 0
        self._apply(rows[some], delta[some])
        self.covariance[some] = 0.5 * (updated + np.swapaxes(updated, 1, 2))[some]
        return count

    def _apply(self, rows: NDArray[np.int64], delta: Array) -> None:
        self.position[rows] += delta[:, _POS]
        self.velocity[rows] += delta[:, _VEL]
        self._correction[rows] = _exp(delta[:, _ATT]) @ self._correction[rows]
        self.thrust_scale[rows] = np.clip(self.thrust_scale[rows] + delta[:, _THRUST], 0.6, 1.5)

    def _corner_jacobian(self, rows: NDArray[np.int64], source: Array) -> Array:
        """Pixel derivatives `(n, 2 * corners, state)`; each coordinate has its own point."""
        n = len(rows)
        points = source.reshape(n, -1, 3)  # corner 0 u, corner 0 v, corner 1 u, ...
        k = points.shape[1]
        cam, _, relative = self._project(rows, points)
        depth = np.maximum(cam[..., 2], 1e-3)
        f = self._focal
        by_cam = np.zeros((n, k, 3))
        u, v = np.arange(0, k, 2), np.arange(1, k, 2)
        by_cam[:, u, 0] = f / depth[:, u]
        by_cam[:, u, 2] = -f * cam[:, u, 0] / depth[:, u] ** 2
        by_cam[:, v, 1] = -f / depth[:, v]
        by_cam[:, v, 2] = f * cam[:, v, 1] / depth[:, v] ** 2
        cam_from_world = self._cam_from_body @ np.swapaxes(self.rotation_wb[rows], 1, 2)
        by_world = np.einsum("npi,nij->npj", by_cam, cam_from_world)
        jac = np.zeros((n, k, _DIM))
        jac[..., _POS] = -by_world
        # A small world rotation `a` of the drone moves a point by `-a x (P - p)` in its frame
        jac[..., _ATT] = -np.cross(relative, by_world)
        return jac
