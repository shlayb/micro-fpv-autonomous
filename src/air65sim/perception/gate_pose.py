"""Find a square FPV gate of known size from its edges in one camera frame.

The gate is a flat frame: an outer and an inner square, eight straight edges in all. Close to a
gate most of its corners are off the frame or behind the drone's own ducts, so looking for the
corners themselves fails. The edges still show, and three of them fix where the gate is:

1. Split the outline of the gate-coloured area into straight segments. Straight lines look curved
   through the fisheye, so this works on view directions: a line and the camera span a plane, and
   each segment is stored as that plane's normal, pointing to the gate-coloured side.
2. Two segments that are parallel on the gate give one gate axis, a third one the other axis. The
   known distances between the edges then give the position. Try every combination.
3. Keep the candidates that explain most of the outline, fit them to it, and check the result
   against the image.

Coordinates are camera `(right, forward, up)` in metres; gate coordinates are `(right, up)` from
the centre of the opening, as seen in the image. Uses only pixels, the lens calibration and the
gate's dimensions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from air65sim.sensors.camera import FPVCameraConfig

FloatArray = NDArray[np.floating[Any]]


@dataclass(frozen=True)
class GateGeometry:
    """Dimensions of the racing gate."""

    outer_size_m: float = 1.2
    inner_size_m: float = 0.8
    depth_m: float = 0.05

    @property
    def corners(self) -> FloatArray:
        """The 8 gate points: outer then inner square, each TL, TR, BR, BL."""
        square = np.array([(-0.5, 0.5), (0.5, 0.5), (0.5, -0.5), (-0.5, -0.5)])
        return np.concatenate([square * self.outer_size_m, square * self.inner_size_m])


@dataclass(frozen=True)
class GatePose:
    """A gate found in the image."""

    axes: FloatArray  # (2, 3): the gate's right and up directions
    center: FloatArray  # (3,): centre of the opening
    edge_match: float  # share of the edge points in view that lie on a colour boundary, 0..1

    def points(self, gate_xy: FloatArray) -> FloatArray:
        return gate_xy @ self.axes + self.center


@dataclass(frozen=True)
class _Segments:
    normals: FloatArray  # (n, 3)
    ends: FloatArray  # (n, 2, 3)
    lengths: FloatArray  # (n,) in pixels
    rays: list[FloatArray]


_MAX_SEGMENTS = 10  # the search grows with its cube
_MIN_SEGMENT_PX = 9
_STRAIGHTNESS_PX = 1.3
_MIN_UPRIGHT = 0.6  # cosine of the largest roll/pitch at which a gate is still recognised
_EDGE_TOLERANCE_M = 0.055
_SAMPLES_PER_EDGE = 11
_FIT_REACH_PX = (8.0, 6.0, 4.0, 3.0)  # one entry per fitting step


def _cross(a: FloatArray, b: FloatArray) -> FloatArray:
    """`np.cross` for `(..., 3)` arrays without its overhead."""
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], axis=-1)


def _dot(a: FloatArray, b: FloatArray) -> FloatArray:
    return np.asarray((a * b).sum(axis=-1))


class GatePoseFinder:
    """Locates the nearest gate in a binary image of gate-coloured pixels."""

    def __init__(
        self,
        camera: FPVCameraConfig,
        drone_mask: NDArray[np.bool_],
        geometry: GateGeometry | None = None,
    ) -> None:
        self.camera = camera
        self.geometry = geometry or GateGeometry()
        self._drone = drone_mask
        # Outlines along the frame border or the drone's own parts are not gate edges
        near = cv2.dilate(drone_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        near[:2] = near[-2:] = True
        near[:, :2] = near[:, -2:] = True
        self._not_an_edge = near
        rows, cols = np.mgrid[0 : camera.height, 0 : camera.width]
        self._rays = camera.rays_from_pixels(np.stack([cols + 0.5, rows + 0.5], axis=-1))
        self._px = 1.0 / camera.focal_length_px  # one pixel as an angle at the image centre

        self._half = np.repeat([0.5 * self.geometry.outer_size_m, 0.5 * self.geometry.inner_size_m], 4)
        corners = self.geometry.corners
        following = [1, 2, 3, 0, 5, 6, 7, 4]
        half_depth = 0.5 * self.geometry.depth_m
        # The eight edges (top, right, bottom, left of each square) on the front and back faces
        self._edge_ends = np.stack(
            [
                np.stack([np.column_stack([xy, np.full(8, z)]) for z in (-half_depth, half_depth)])
                for xy in (corners, corners[following])
            ]
        )
        # Going round clockwise, the frame is on the centre's side of the outer edges only
        self._frame_side = np.repeat([1.0, -1.0], 4)
        self._along_axis = np.array([0, 1, 0, 1, 0, 1, 0, 1])  # gate axis each edge runs along

        steps = np.linspace(-1.0, 1.0, _SAMPLES_PER_EDGE + 2)[1:-1, None]
        middle, reach = 0.5 * (corners[following] + corners), 0.5 * (corners[following] - corners)
        self._samples = np.concatenate([m + steps * d for m, d in zip(middle, reach, strict=True)])
        to_frame = middle / np.linalg.norm(middle, axis=1, keepdims=True) * -self._frame_side[:, None]
        self._to_frame = np.repeat(to_frame, _SAMPLES_PER_EDGE, axis=0)

    def find(self, gate_pixels: NDArray[np.uint8]) -> GatePose | None:
        """Return the nearest gate, or None if the outline does not settle where one is."""
        segments = self._segments(gate_pixels)
        if segments is None or len(segments.normals) < 3:
            return None
        axes, centers = self._candidates(segments)
        if len(centers) == 0:
            return None
        explained = self._explained_outline(axes, centers, segments)
        best = np.argsort(-explained)[:60]
        axes, centers, explained = axes[best], centers[best], explained[best]
        in_view, filled, matched = self._compare_with_image(axes, centers, gate_pixels)
        score = explained * matched * np.clip((filled - 0.6) / 0.35, 0.0, 1.0)
        score *= (in_view >= 8) & (filled > 0.8) & (matched > 0.35) & (explained > 30.0)

        points = np.concatenate([r[::2] for r in segments.rays])
        normals = np.concatenate(
            [np.broadcast_to(n, r[::2].shape) for n, r in zip(segments.normals, segments.rays, strict=True)]
        )
        tried: list[FloatArray] = []
        fits = []
        for i in np.argsort(-score):
            if score[i] <= 0.0 or len(tried) == 5:
                break
            distance = float(np.linalg.norm(centers[i]))
            if any(np.linalg.norm(centers[i] - c) < 0.12 * distance + 0.03 for c in tried):
                continue
            tried.append(centers[i])
            fit = self._fit(axes[i], centers[i], points, normals)
            if fit is not None:
                fits.append(fit)
        if not fits:
            return None

        axes, centers = np.array([f[0] for f in fits]), np.array([f[1] for f in fits])
        in_view, filled, matched = self._compare_with_image(axes, centers, gate_pixels)
        distances = np.linalg.norm(centers, axis=1)
        score = np.array([f[2] for f in fits]) * matched * np.clip((filled - 0.6) / 0.35, 0.0, 1.0)
        score *= (in_view >= 8) & (filled > 0.85) & (matched > 0.45)
        score *= (distances > 0.1) & (distances < 6.0) & (axes[:, 1, 2] > _MIN_UPRIGHT - 0.1)
        top = int(score.argmax())
        if score[top] <= 0.0:
            return None
        nearer = np.flatnonzero((distances < 0.75 * distances[top]) & (score > 0.4 * score[top]))
        if len(nearer):
            top = int(nearer[score[nearer].argmax()])
        return GatePose(axes[top], centers[top], float(matched[top]))

    def corner_seen(self, pose: GatePose, gate_pixels: NDArray[np.uint8]) -> NDArray[np.bool_]:
        """Which of the 8 points are really visible, rather than worked out from the edges."""
        corners = self.geometry.corners
        diagonal = corners / np.linalg.norm(corners, axis=1, keepdims=True)
        step = max(4.0 * self._px * float(np.linalg.norm(pose.center)), 0.02) * diagonal
        step[:4] *= -1.0  # towards the frame: inwards from the outer square, outwards from the inner
        frame_ok, frame = self._look_up(pose.points(corners + step), gate_pixels)
        corner_ok, _ = self._look_up(pose.points(corners), gate_pixels)
        seen = corner_ok & frame_ok & frame
        depth = 0.5 * self.geometry.depth_m * _cross(pose.axes[0], pose.axes[1])
        beyond = np.ones(8, dtype=bool)
        for face in (-depth, depth):  # past the corner, one of the faces must end
            open_ok, coloured = self._look_up(pose.points(corners - step) + face, gate_pixels)
            seen &= open_ok
            beyond &= coloured
        return np.asarray(seen & ~beyond)

    def _segments(self, gate_pixels: NDArray[np.uint8]) -> _Segments | None:
        contours, _ = cv2.findContours(gate_pixels, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        pieces: list[FloatArray] = []
        for contour in contours:
            if len(contour) < 24:
                continue
            xy = contour[:, 0]
            usable = ~self._not_an_edge[xy[:, 1], xy[:, 0]]
            if int(usable.sum()) < _MIN_SEGMENT_PX:
                continue
            rays = self._rays[xy[:, 1], xy[:, 0]]
            if usable.all():  # closed outline: cut it at two opposite corners
                start = int(((xy - xy.mean(axis=0)) ** 2).sum(axis=1).argmax())
                rays, xy = np.roll(rays, -start, axis=0), np.roll(xy, -start, axis=0)
                cut = int(((xy - xy[0]) ** 2).sum(axis=1).argmax())
                runs = [rays[: cut + 1], rays[cut:]]
            else:
                start = int(usable.argmin())
                rays, usable = np.roll(rays, -start, axis=0), np.roll(usable, -start)
                flips = np.flatnonzero(np.diff(usable.astype(np.int8), prepend=0, append=0))
                runs = [rays[a:b] for a, b in zip(flips[::2], flips[1::2], strict=True)]
            for run in runs:
                pieces.extend(self._straight_pieces(run))
        if not pieces:
            return None
        pieces.sort(key=len, reverse=True)
        pieces = pieces[:_MAX_SEGMENTS]

        ends = np.array([[p[0], p[-1]] for p in pieces])
        normals = np.linalg.eigh(np.array([p.T @ p for p in pieces]))[1][:, :, 0]
        # OpenCV walks every outline with the filled side on the same hand
        normals *= -np.sign(_dot(normals, _cross(ends[:, 0], ends[:, 1])))[:, None]
        # Outline pixels are the last filled ones, half a pixel inside the true edge
        normals = normals + 0.5 * self._px * np.array([p[len(p) // 2] for p in pieces])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        ends = ends - (ends @ normals[:, :, None]) * normals[:, None, :]
        return _Segments(normals, ends, np.array([len(p) for p in pieces], dtype=np.float64), pieces)

    def _straight_pieces(self, run: FloatArray) -> list[FloatArray]:
        """Split a stretch of outline where it bends (Douglas-Peucker on view directions)."""
        pieces = []
        todo = [(0, len(run) - 1)]
        while todo:
            a, b = todo.pop()
            if b - a + 1 < _MIN_SEGMENT_PX:
                continue
            normal = _cross(run[a], run[b])
            offset = np.abs(run[a : b + 1] @ normal) / max(math.sqrt(float(normal @ normal)), 1e-12)
            worst = int(offset.argmax())
            if offset[worst] > _STRAIGHTNESS_PX * self._px:
                todo += [(a, a + worst), (a + worst, b)]
            else:
                pieces.append(run[a + 1 : b])
        return pieces

    def _candidates(self, segments: _Segments) -> tuple[FloatArray, FloatArray]:
        """Gate axes and centres for every pair of parallel edges plus one across them."""
        normals = segments.normals
        n = len(normals)
        first, second = np.triu_indices(n, 1)
        shared = _cross(normals[first], normals[second])
        size = np.linalg.norm(shared, axis=1)
        keep = size > 0.03
        first, second, shared = first[keep], second[keep], shared[keep] / size[keep, None]
        all_axes, all_planes, all_scales = [], [], []
        # The shared direction of the pair is the gate's up axis (1) or its right axis (0)
        for pair_axis, view_axis, least in ((1, 2, _MIN_UPRIGHT), (0, 0, 0.0)):
            along = shared * np.sign(shared[:, view_axis])[:, None]
            pairs = np.flatnonzero(along[:, view_axis] > least)
            pair, third = (g.ravel() for g in np.meshgrid(pairs, np.arange(n), indexing="ij"))
            across = _cross(normals[third], along[pair])
            size = np.linalg.norm(across, axis=1)
            other_view, other_least = (0, 0.0) if pair_axis == 1 else (2, _MIN_UPRIGHT)
            across *= (np.sign(across[:, other_view]) / np.maximum(size, 1e-9))[:, None]
            keep = (third != first[pair]) & (third != second[pair]) & (size > 0.25)
            keep &= across[:, other_view] > other_least
            pair, third, across = pair[keep], third[keep], across[keep]
            planes = normals[np.stack([first[pair], second[pair], third], axis=1)]
            along = along[pair]
            axes = np.stack([across, along] if pair_axis == 1 else [along, across], axis=1)
            all_axes.append(axes)
            all_planes.append(planes)
            # Moving off an edge within the gate plane changes the distance to its view plane by this
            scale = np.abs(planes @ np.stack([across, across, along], axis=1).transpose(0, 2, 1))
            all_scales.append(np.diagonal(scale, axis1=1, axis2=2))
        axes, planes = np.concatenate(all_axes), np.concatenate(all_planes)
        scales = np.concatenate(all_scales)
        keep = np.abs(_dot(planes[:, 0], _cross(planes[:, 1], planes[:, 2]))) > 2e-3
        axes, planes, scales = axes[keep], planes[keep], scales[keep]

        # Each edge is outer (frame lies inwards) or inner (frame lies outwards): 8 combinations
        levels = np.array([self._half[0], -self._half[-1]])
        labels = np.stack(np.meshgrid(levels, levels, levels), axis=-1).reshape(-1, 3)
        centers = np.linalg.solve(planes, scales[:, :, None] * labels.T[None]).transpose(0, 2, 1)
        axes, centers = np.repeat(axes, len(labels), axis=0), centers.reshape(-1, 3)
        distance = np.linalg.norm(centers, axis=1)
        keep = (distance > 0.15) & (distance < 5.0) & (centers[:, 1] > -0.2)
        axes, centers = axes[keep], centers[keep]
        # The gate looks the same from both sides; make "right" the side that is right in the image
        mirrored = _dot(centers, _cross(axes[:, 0], axes[:, 1])) > 0.0
        axes[mirrored, 0] *= -1.0
        return axes, centers

    def _explained_outline(
        self, axes: FloatArray, centers: FloatArray, segments: _Segments
    ) -> FloatArray:
        """Pixels of outline that lie on an edge of each candidate gate, on the right side."""
        axes32, centers32 = axes.astype(np.float32), centers.astype(np.float32)
        ends = segments.ends.reshape(-1, 3).astype(np.float32).T
        facing = _cross(axes32[:, 0], axes32[:, 1])
        slope = facing @ ends
        slope = np.where(np.abs(slope) < 1e-4, np.float32(1e-4), slope)
        reach = _dot(centers32, facing)[:, None] / slope  # distance along each view direction
        shape = (len(axes), -1, 2)
        in_front = (reach > 0.0).reshape(shape).all(axis=-1)
        on_gate = [
            (reach * (axes32[:, k] @ ends) - _dot(centers32, axes32[:, k])[:, None]).reshape(shape)
            for k in (0, 1)
        ]
        found = np.zeros(in_front.shape, dtype=bool)
        for k in (0, 1):
            side = np.sign(axes32[:, k] @ segments.normals.T.astype(np.float32))[..., None]
            level, along = on_gate[k] * side, on_gate[1 - k]
            low, high = along.min(axis=-1), along.max(axis=-1)
            for edge, half in ((-self._half[0], self._half[0]), (self._half[-1], self._half[-1])):
                aligned = (np.abs(level - edge) < _EDGE_TOLERANCE_M).all(axis=-1) & in_front
                overlap = np.minimum(high, half + 0.03) - np.maximum(low, -half - 0.03)
                found |= aligned & (overlap > 0.8 * (high - low))
        return np.asarray(found @ segments.lengths)

    def _look_up(
        self, points: FloatArray, gate_pixels: NDArray[np.uint8]
    ) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
        """For camera-frame points: is it in view past the drone, and is it gate-coloured?"""
        cam = self.camera
        xy = self.camera.pixels_from_rays(points)
        x, y = (np.clip(np.nan_to_num(xy[..., k], posinf=-9.0), -9.0, 9999.0).astype(int) for k in (0, 1))
        inside = (x >= 1) & (x < cam.width - 1) & (y >= 1) & (y < cam.height - 1)
        x, y = np.clip(x, 0, cam.width - 1), np.clip(y, 0, cam.height - 1)
        return inside & ~self._drone[y, x], gate_pixels[y, x] > 0

    def _compare_with_image(
        self, axes: FloatArray, centers: FloatArray, gate_pixels: NDArray[np.uint8]
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Edge samples in view, the share with frame inside, and the share that are real edges."""
        step = np.clip(3.0 * self._px * np.linalg.norm(centers, axis=1), 0.008, 0.06)[:, None, None]
        inward = step * (self._to_frame @ axes)
        edge = self._samples @ axes + centers[:, None]
        depth = 0.5 * self.geometry.depth_m * _cross(axes[:, 0], axes[:, 1])[:, None]
        in_view, frame = self._look_up(edge + inward, gate_pixels)
        beyond = np.ones_like(frame)
        for face in (-depth, depth):  # the outline follows whichever face sticks out further
            seen, coloured = self._look_up(edge - inward + face, gate_pixels)
            in_view = in_view & seen
            beyond &= coloured
        count = in_view.sum(axis=1).astype(np.float64)
        total = np.maximum(count, 1)
        filled = (frame & in_view).sum(axis=1) / total
        matched = (frame & ~beyond & in_view).sum(axis=1) / total
        return count, filled, matched

    def _fit(
        self, axes: FloatArray, center: FloatArray, points: FloatArray, normals: FloatArray
    ) -> tuple[FloatArray, FloatArray, float] | None:
        """Move the gate until its outline runs through the outline points (Gauss-Newton)."""
        rotation = np.column_stack([axes[0], axes[1], _cross(axes[0], axes[1])])
        used = 0
        for reach_px in _FIT_REACH_PX:
            # View plane of every edge, on whichever face sticks out further
            start, end = self._edge_ends @ rotation.T + center
            planes = _cross(start, end)
            lengths = np.maximum(np.linalg.norm(planes, axis=-1), 1e-9) * self._frame_side
            planes = planes / lengths[..., None]
            face = (planes @ center).argmax(axis=0)
            edges = np.arange(8)
            planes = planes[face, edges]
            direction = ((end - start) / lengths[..., None])[face, edges]

            slope = points @ rotation[:, 2]
            slope = np.where(np.abs(slope) < 1e-4, 1e-4, slope)
            reach = float(center @ rotation[:, 2]) / slope
            along = ((points * reach[:, None] - center) @ rotation[:, :2])[:, self._along_axis]
            offset = np.abs(points @ planes.T)
            offset[(np.abs(along) > self._half - 0.02) | (normals @ planes.T < 0.8)] = np.inf
            offset[reach <= 0.0] = np.inf
            edge = offset.argmin(axis=1)
            near = offset[np.arange(len(points)), edge] < reach_px * self._px
            used = int(near.sum())
            if used < 10:
                return None
            p, edge = points[near], edge[near]
            residual = _dot(p, planes[edge])
            # Turning about the camera, then shifting
            jacobian = np.concatenate([_cross(planes[edge], p), _cross(direction[edge], p)], axis=1)
            damping = 1e-5 * used * np.eye(6)
            try:
                step = np.linalg.solve(jacobian.T @ jacobian + damping, -jacobian.T @ residual)
            except np.linalg.LinAlgError:  # the camera ended up on an edge of a bad candidate
                return None
            step = np.clip(step, -0.25, 0.25)
            turn = cv2.Rodrigues(step[:3])[0]
            rotation, center = turn @ rotation, turn @ center + step[3:]
        if len(np.unique(edge)) < 3:
            return None
        return rotation[:, :2].T, center, float(used)
