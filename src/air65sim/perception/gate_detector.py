"""Pluggable 240p FPV gate perception module (Opsi B: Perception -> RL Control).

STRICT ZERO-GROUND-TRUTH BOUNDARY:
- Consumes ONLY `(H, W, 3)` uint8 RGB camera frames received through `VirtualVideoReceiver`
  (default 240p = `320 x 240`).
- NEVER imports `SimulationCore`, `PhysicsEngine`, `RigidBodyState`, or simulator gate coords.
- Provides a unified `GateDetector` protocol with two interchangeable backends:
  1. `HSVContourGateDetector`: deterministic colour and edge detector for training in simulation.
  2. `YOLOGateDetector`: drop-in Ultralytics YOLO `.pt` adapter producing the exact same
     `GateDetection` struct for real-world Air65 II FPV video deployment.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from air65sim.perception.gate_pose import GateGeometry, GatePoseFinder
from air65sim.sensors.camera import FPVCameraConfig

GATE_POINT_NAMES: tuple[str, ...] = tuple(
    f"{square}_{corner}" for square in ("outer", "inner") for corner in ("tl", "tr", "br", "bl")
)
# Points off the frame are reported up to this far out, in half-widths/half-heights from its centre
GATE_POINT_LIMIT = 2.0

GatePoints = tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class GateDetection:
    """One gate as 8 points: the corners of its outer and its inner square.

    Image positions are normalized: -1/+1 are the left/right and top/bottom frame edges. Values
    beyond that belong to parts of the gate that are off the frame.
    """

    visible: bool
    confidence: float  # [0, 1]; at most 0.5 when the 8 points are only guessed from a box
    cx_norm: float  # centre of the opening
    cy_norm: float
    width_norm: float  # opening width / image width
    height_norm: float  # opening height / image height
    points_norm: GatePoints  # 8 (x, y), in the order of GATE_POINT_NAMES
    points_seen: tuple[bool, ...]  # False: hidden or off the frame, worked out from the rest

    @classmethod
    def empty(cls) -> GateDetection:
        return cls(False, 0.0, 0.0, 0.0, 0.0, 0.0, ((0.0, 0.0),) * 8, (False,) * 8)

    @classmethod
    def from_points(
        cls,
        points_px: NDArray[np.float64],
        seen: NDArray[np.bool_],
        center_px: NDArray[np.float64],
        *,
        confidence: float,
        width: int,
        height: int,
    ) -> GateDetection:
        def normalize(xy: NDArray[np.float64]) -> NDArray[np.float64]:
            norm = 2.0 * np.asarray(xy, dtype=np.float64) / (width, height) - 1.0
            return np.clip(norm, -GATE_POINT_LIMIT, GATE_POINT_LIMIT)

        points, center = normalize(points_px), normalize(center_px)
        size = 0.5 * (points[4:].max(axis=0) - points[4:].min(axis=0))
        return cls(
            visible=True,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            cx_norm=float(center[0]),
            cy_norm=float(center[1]),
            width_norm=float(size[0]),
            height_norm=float(size[1]),
            points_norm=tuple((float(x), float(y)) for x, y in points),
            points_seen=tuple(bool(v) for v in seen),
        )

    @classmethod
    def from_box(
        cls, box_px: tuple[float, float, float, float], *, confidence: float, width: int, height: int
    ) -> GateDetection:
        """Rough detection from the box `(x1, y1, x2, y2)` around a gate, as if seen head-on."""
        x1, y1, x2, y2 = box_px
        center = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)])
        outer = np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], dtype=np.float64)
        geometry = GateGeometry()
        inner = center + (outer - center) * (geometry.inner_size_m / geometry.outer_size_m)
        return cls.from_points(
            np.concatenate([outer, inner]),
            np.zeros(8, dtype=bool),
            center,
            confidence=0.5 * confidence,
            width=width,
            height=height,
        )


class GateDetector(Protocol):
    """Unified detector interface shared by OpenCV simulation detector and YOLO real detector."""

    def detect(self, rgb_frame: NDArray[np.uint8]) -> GateDetection: ...


@dataclass(frozen=True)
class HSVGateDetectorConfig:
    """Colour range of the cyan-blue gate and the parts of the drone the camera always sees."""

    # OpenCV HSV ranges (H in [0,179], S in [0,255], V in [0,255]). Saturation separates the gate,
    # including its shaded sides, from the pale sky (S < 95) and the blue-grey floor (S < 120).
    hsv_lower: tuple[int, int, int] = (92, 140, 60)
    hsv_upper: tuple[int, int, int] = (118, 255, 255)
    # Outline of the front-left duct as fractions of the frame, mirrored for the right one. The
    # ducts are as blue as the gate but never move in the picture. Traced for the C03 lens at
    # 15 deg tilt; trace it again after changing the lens or the camera mount.
    drone_outline: tuple[tuple[float, float], ...] = (
        (0.0, 0.685),
        (0.085, 0.715),
        (0.155, 0.745),
        (0.215, 0.795),
        (0.235, 0.835),
        (0.228, 1.0),
        (0.0, 1.0),
    )
    min_box_area_px: float = 120.0  # smallest patch worth reporting when no gate shape fits
    gate: GateGeometry = field(default_factory=GateGeometry)

    def drone_mask(self, width: int, height: int) -> NDArray[np.bool_]:
        left = np.array(self.drone_outline) * (width, height)
        mask = np.zeros((height, width), dtype=np.uint8)
        for outline in (left, left * (-1.0, 1.0) + (width - 1.0, 0.0)):
            cv2.fillPoly(mask, [np.round(outline).astype(np.int32)], 1)
        return mask > 0


class HSVContourGateDetector:
    """Finds the 8 points of the nearest gate from its colour and straight edges.

    `GatePoseFinder` works out where the gate is, which also gives the points that are off the
    frame or hidden behind the drone. If too little of the gate shows for that, the detection
    falls back to a box around the largest gate-coloured patch, with a confidence of 0.15.
    """

    def __init__(
        self, config: HSVGateDetectorConfig | None = None, camera: FPVCameraConfig | None = None
    ) -> None:
        self.config = config or HSVGateDetectorConfig()
        self.camera = camera or FPVCameraConfig(width=320, height=240)
        self._finder: GatePoseFinder | None = None
        self._drone = np.zeros((0, 0), dtype=bool)
        self._lo = np.array(self.config.hsv_lower, dtype=np.uint8)
        self._hi = np.array(self.config.hsv_upper, dtype=np.uint8)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    def detect(self, rgb_frame: NDArray[np.uint8]) -> GateDetection:
        if rgb_frame is None or rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
            return GateDetection.empty()
        h, w = int(rgb_frame.shape[0]), int(rgb_frame.shape[1])
        if h < 16 or w < 16:
            return GateDetection.empty()
        if self._finder is None or self._drone.shape != (h, w):
            self._drone = self.config.drone_mask(w, h)
            self._finder = GatePoseFinder(
                replace(self.camera, width=w, height=h), self._drone, self.config.gate
            )
        finder = self._finder

        hsv = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2HSV)
        gate_pixels = np.asarray(cv2.inRange(hsv, self._lo, self._hi), dtype=np.uint8)
        gate_pixels[self._drone] = 0
        # Close noise holes, then drop thin floor lines of the same colour
        for operation in (cv2.MORPH_CLOSE, cv2.MORPH_OPEN):
            gate_pixels = np.asarray(
                cv2.morphologyEx(gate_pixels, operation, self._kernel), dtype=np.uint8
            )

        pose = finder.find(gate_pixels)
        if pose is not None:
            corners = pose.points(self.config.gate.corners)
            return GateDetection.from_points(
                finder.camera.pixels_from_rays(corners),
                finder.corner_seen(pose, gate_pixels),
                finder.camera.pixels_from_rays(pose.center),
                confidence=0.5 + 0.5 * pose.edge_match,
                width=w,
                height=h,
            )

        _, _, stats, _ = cv2.connectedComponentsWithStats(gate_pixels)
        if len(stats) < 2:  # row 0 is the background
            return GateDetection.empty()
        x, y, bw, bh, area = (int(v) for v in stats[1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())])
        if area < self.config.min_box_area_px:
            return GateDetection.empty()
        return GateDetection.from_box((x, y, x + bw, y + bh), confidence=0.3, width=w, height=h)


class YOLOGateDetector:
    """Drop-in Ultralytics YOLO gate detector (`*.pt`) producing the exact same `GateDetection`.

    Use a YOLO *pose* model trained on real gate footage with 8 keypoints in the order of
    `GATE_POINT_NAMES`. A plain box model also runs, but its 8 points are only guessed from the box.
    """

    def __init__(
        self,
        weights_path: str | Path,
        *,
        conf_threshold: float = 0.25,
        target_class_id: int | None = None,
        device: str = "auto",
    ) -> None:
        from ultralytics import YOLO

        self.weights_path = Path(weights_path)
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"YOLO gate detector weights not found: {self.weights_path}")
        self.model = YOLO(str(self.weights_path))
        self.conf_threshold = float(conf_threshold)
        self.target_class_id = target_class_id
        self.device = None if device == "auto" else device

    def detect(self, rgb_frame: NDArray[np.uint8]) -> GateDetection:
        if rgb_frame is None or rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
            return GateDetection.empty()
        h, w = int(rgb_frame.shape[0]), int(rgb_frame.shape[1])
        bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        results = self.model.predict(
            bgr,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return GateDetection.empty()

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy()

        best_i = -1
        best_score = -1.0
        for i in range(len(confs)):
            if self.target_class_id is not None and int(clss[i]) != self.target_class_id:
                continue
            x1, y1, x2, y2 = xyxy[i]
            area = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
            # Prefer nearest (largest) confident gate
            score = float(confs[i]) * (area ** 0.5)
            if score > best_score:
                best_score = score
                best_i = i

        if best_i < 0:
            return GateDetection.empty()

        x1, y1, x2, y2 = (float(v) for v in xyxy[best_i])
        confidence = float(confs[best_i])
        keypoints = getattr(results[0], "keypoints", None)
        if keypoints is None or keypoints.xy.shape[1] != len(GATE_POINT_NAMES):
            return GateDetection.from_box((x1, y1, x2, y2), confidence=confidence, width=w, height=h)
        points = keypoints.xy[best_i].cpu().numpy().astype(np.float64)
        seen = (
            keypoints.conf[best_i].cpu().numpy() > 0.5
            if keypoints.conf is not None
            else (points > 0.0).all(axis=1)
        )
        return GateDetection.from_points(
            points,
            seen,
            _diagonal_crossing(points[4:]),
            confidence=confidence,
            width=w,
            height=h,
        )


def _diagonal_crossing(square: NDArray[np.float64]) -> NDArray[np.float64]:
    """Where the diagonals of a square seen in perspective cross: the image of its centre."""
    tl, tr, br, bl = square
    down, up = br - tl, tr - bl
    det = float(down[0] * up[1] - down[1] * up[0])
    if abs(det) < 1e-6:
        return np.asarray(square.mean(axis=0))
    along = float((bl[0] - tl[0]) * up[1] - (bl[1] - tl[1]) * up[0]) / det
    return np.asarray(tl + along * down)


def draw_detection_overlay(
    rgb_frame: NDArray[np.uint8],
    det: GateDetection,
) -> NDArray[np.uint8]:
    """Draw the two gate squares and their 8 points: filled if seen, hollow if worked out."""
    vis = rgb_frame.copy()
    h, w = int(vis.shape[0]), int(vis.shape[1])

    # Subtle camera center reticle
    cv2.line(vis, (w // 2 - 8, h // 2), (w // 2 + 8, h // 2), (160, 180, 200), 1)
    cv2.line(vis, (w // 2, h // 2 - 8), (w // 2, h // 2 + 8), (160, 180, 200), 1)

    if det.visible:
        pts = np.round((np.array(det.points_norm) + 1.0) * 0.5 * (w, h)).astype(np.int32)
        for square, color in ((pts[:4], (255, 170, 40)), (pts[4:], (34, 230, 118))):
            cv2.polylines(vis, [square.reshape(-1, 1, 2)], isClosed=True, color=color, thickness=1)
        for (px, py), seen in zip(pts.tolist(), det.points_seen, strict=True):
            cv2.circle(vis, (px, py), 3, (255, 80, 80), -1 if seen else 1)
        gx = int(round((det.cx_norm + 1.0) * 0.5 * w))
        gy = int(round((det.cy_norm + 1.0) * 0.5 * h))
        cv2.circle(vis, (gx, gy), 4, (255, 220, 40), -1)
        cv2.line(vis, (w // 2, h // 2), (gx, gy), (255, 220, 40), 1)
        label = (
            f"GATE {det.confidence*100:.0f}% {sum(det.points_seen)}/8 "
            f"({det.cx_norm:+.2f},{det.cy_norm:+.2f})"
        )
        cv2.putText(vis, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (34, 230, 118), 1, cv2.LINE_AA)
    else:
        cv2.putText(vis, "GATE LOST", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 90, 90), 1, cv2.LINE_AA)

    return vis
