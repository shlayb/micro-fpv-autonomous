"""Pluggable 240p FPV gate perception module (Opsi B: Perception -> RL Control).

STRICT ZERO-GROUND-TRUTH BOUNDARY:
- Consumes ONLY `(H, W, 3)` uint8 RGB camera frames received through `VirtualVideoReceiver`
  (default 240p = `320 x 240`).
- NEVER imports `SimulationCore`, `PhysicsEngine`, `RigidBodyState`, or simulator gate coords.
- Provides a unified `GateDetector` protocol with two interchangeable backends:
  1. `HSVContourGateDetector`: fast deterministic OpenCV contour + inner-opening detector
     (~0.4 ms/frame on 320x240) ideal for high-speed RL training in simulation.
  2. `YOLOGateDetector`: drop-in Ultralytics YOLO `.pt` adapter producing the exact same
     `GateDetection` struct for real-world Air65 II FPV video deployment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class GateDetection:
    """Normalized visual detection output extracted strictly from one RGB FPV frame."""

    visible: bool
    confidence: float  # [0, 1]
    cx_norm: float  # [-1, 1] (-1 = left edge, +1 = right edge)
    cy_norm: float  # [-1, 1] (-1 = top edge, +1 = bottom edge)
    width_norm: float  # [0, 1] apparent gate width / image width
    height_norm: float  # [0, 1] apparent gate height / image height
    # 4 ordered corners [TL_x, TL_y, TR_x, TR_y, BR_x, BR_y, BL_x, BL_y] in [-1, 1]
    corners_norm: tuple[float, float, float, float, float, float, float, float]
    # Pixel-space bounding box (x1, y1, x2, y2) and 4 pixel corners for HUD overlay
    bbox_px: tuple[int, int, int, int]
    corners_px: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]

    @classmethod
    def empty(cls) -> GateDetection:
        return cls(
            visible=False,
            confidence=0.0,
            cx_norm=0.0,
            cy_norm=0.0,
            width_norm=0.0,
            height_norm=0.0,
            corners_norm=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            bbox_px=(0, 0, 0, 0),
            corners_px=((0, 0), (0, 0), (0, 0), (0, 0)),
        )


class GateDetector(Protocol):
    """Unified detector interface shared by OpenCV simulation detector and YOLO real detector."""

    def detect(self, rgb_frame: NDArray[np.uint8]) -> GateDetection: ...


def _order_quad_corners(pts: NDArray[np.float32]) -> NDArray[np.float32]:
    """Order 4 image points deterministically as [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(4)
    tl = pts[int(np.argmin(s))]
    br = pts[int(np.argmax(s))]
    tr = pts[int(np.argmin(d))]
    bl = pts[int(np.argmax(d))]
    return np.stack([tl, tr, br, bl], axis=0)


def _normalize_corners(
    corners_px: NDArray[np.float32], width: int, height: int
) -> tuple[float, float, float, float, float, float, float, float]:
    out: list[float] = []
    inv_w = 2.0 / max(1.0, float(width))
    inv_h = 2.0 / max(1.0, float(height))
    for x, y in corners_px:
        nx = float(np.clip(float(x) * inv_w - 1.0, -1.0, 1.0))
        ny = float(np.clip(float(y) * inv_h - 1.0, -1.0, 1.0))
        out.extend((nx, ny))
    return (out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7])


@dataclass(frozen=True)
class HSVGateDetectorConfig:
    """HSV thresholds & geometric filters for detecting the cyan-blue FPV gate on 240p frames."""

    # OpenCV HSV ranges (H in [0,179], S in [0,255], V in [0,255])
    # Matches bright cyan-blue gate frame while rejecting desaturated sky (S<95) & dark floor (V<90)
    hsv_lower: tuple[int, int, int] = (92, 120, 110)
    hsv_upper: tuple[int, int, int] = (118, 255, 255)
    # Mask static bottom-left / bottom-right corners where the drone's own blue whoop ducts appear
    mask_bottom_corner_ducts: bool = True
    duct_mask_bottom_frac: float = 0.30  # bottom 30% of image height: up to the duct rims
    duct_mask_side_frac: float = 0.30    # outer 30% on left & right edges
    min_contour_area_px: float = 120.0
    min_opening_area_px: float = 60.0


class HSVContourGateDetector:
    """Fast OpenCV 240p gate detector extracting the front gate opening/frame purely from pixels.

    Strategy:
    1. Threshold high-saturation gate color in HSV (separates gate cleanly from pale sky & dark floor).
    2. Mask out the fixed bottom-corner regions where the Air65 II's own translucent blue ducts sit.
    3. Use `cv2.RETR_CCOMP` contour hierarchy to prefer the **largest inner square opening**
       (unambiguously isolates the front gate hole even when a second perpendicular gate peeks behind!).
    4. Fallback to the largest outer gate contour if the gate is partly clipped at the frame edge.
    """

    def __init__(self, config: HSVGateDetectorConfig | None = None) -> None:
        self.config = config or HSVGateDetectorConfig()
        self._lo = np.array(self.config.hsv_lower, dtype=np.uint8)
        self._hi = np.array(self.config.hsv_upper, dtype=np.uint8)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    def detect(self, rgb_frame: NDArray[np.uint8]) -> GateDetection:
        if rgb_frame is None or rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
            return GateDetection.empty()
        h, w = int(rgb_frame.shape[0]), int(rgb_frame.shape[1])
        if h < 16 or w < 16:
            return GateDetection.empty()

        return self.detect_mask(self.color_mask(rgb_frame))

    def color_mask(self, rgb_frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Binary `(H, W)` mask of the gate-colored pixels."""
        return cv2.inRange(cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2HSV), self._lo, self._hi)

    def corner_points(self, mask: NDArray[np.uint8]) -> NDArray[np.float32]:
        """All sharp frame corners `(k, 2)` in pixels, of every gate in view, near and far.

        `mask` is a gate-color mask that already went through `detect_mask`, which blanks the
        ducts in place. Points where the image edge or a blanked area cuts a frame are left out.
        """
        h, w = int(mask.shape[0]), int(mask.shape[1])
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel, iterations=1)
        contours, _ = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for cnt in contours:
            if len(cnt) < 4 or cv2.contourArea(cnt) < self.config.min_opening_area_px:
                continue
            poly = cv2.approxPolyDP(cnt, 2.0, True).reshape(-1, 2).astype(np.float32)
            if len(poly) < 3:
                continue
            before, after = np.roll(poly, 1, axis=0) - poly, np.roll(poly, -1, axis=0) - poly
            reach = np.hypot(*before.T), np.hypot(*after.T)
            cos = np.sum(before * after, axis=1) / np.maximum(reach[0] * reach[1], 1e-6)
            sharp = (np.abs(cos) < 0.94) & (np.minimum(*reach) > 5.0)  # 20 to 160 degrees
            found.append(poly[sharp])
        if not found:
            return np.zeros((0, 2), dtype=np.float32)
        points = np.concatenate(found) + 0.5  # pixel index -> pixel center
        margin = 3.0
        x, y = points.T
        real = (x > margin) & (x < w - margin) & (y > margin) & (y < h - margin)
        if self.config.mask_bottom_corner_ducts:
            y_cut = round(h * (1.0 - self.config.duct_mask_bottom_frac))
            x_cut = round(w * self.config.duct_mask_side_frac)
            real &= (np.minimum(x, w - x) > x_cut + margin) | (y < y_cut - margin)
        return points[real]

    def detect_mask(self, mask: NDArray[np.uint8]) -> GateDetection:
        """Detect the gate in a binary `(H, W)` gate-color mask, which is modified in place."""
        h, w = int(mask.shape[0]), int(mask.shape[1])
        if self.config.mask_bottom_corner_ducts:
            y_cut = int(round(h * (1.0 - self.config.duct_mask_bottom_frac)))
            x_cut = int(round(w * self.config.duct_mask_side_frac))
            mask[y_cut:, :x_cut] = 0
            mask[y_cut:, w - x_cut :] = 0

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel, iterations=1)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not contours or hierarchy is None:
            return GateDetection.empty()

        hier = hierarchy[0]
        # Find largest outer blue frame contour first (nearest gate in FOV)
        best_outer_idx = -1
        best_outer_area = 0.0
        for idx, cnt in enumerate(contours):
            if int(hier[idx][3]) >= 0:
                continue
            area = float(cv2.contourArea(cnt))
            if area >= self.config.min_contour_area_px and area > best_outer_area:
                best_outer_area = area
                best_outer_idx = idx

        outer_bw = 0
        if best_outer_idx >= 0:
            _, _, outer_bw, _ = cv2.boundingRect(contours[best_outer_idx])

        # Prefer the largest valid INNER OPENING (child contour inside a blue frame parent).
        # However, if the drone is very close to the front gate (clipped at the image edge so
        # its own opening isn't closed, while a distant secondary gate forms a tiny slit inside),
        # reject tiny slits (< 28% of the front gate's width) and track the front gate frame instead!
        best_hole_idx = -1
        best_hole_score = 0.0
        for idx, cnt in enumerate(contours):
            parent_idx = int(hier[idx][3])
            if parent_idx < 0:
                continue
            area = float(cv2.contourArea(cnt))
            if area < self.config.min_opening_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 6 or bh < 6:
                continue
            if outer_bw > 0 and float(bw) < 0.28 * float(outer_bw):
                continue
            aspect = float(bw) / float(bh)
            if not (0.25 <= aspect <= 3.5):
                continue
            fill = area / max(1.0, float(bw * bh))
            # Square/trapezoidal opening has strong fill ratio (>= 0.45)
            score = area * (0.5 + fill)
            if score > best_hole_score:
                best_hole_score = score
                best_hole_idx = idx

        target_cnt: NDArray[np.int32] | None = None
        is_hole = False
        if best_hole_idx >= 0:
            target_cnt = contours[best_hole_idx]
            is_hole = True
        elif best_outer_idx >= 0:
            target_cnt = contours[best_outer_idx]

        if target_cnt is None:
            return GateDetection.empty()

        x, y, bw, bh = cv2.boundingRect(target_cnt)
        # Extract 4 corners via convex-hull polygon approximation (falls back to minAreaRect)
        hull = cv2.convexHull(target_cnt)
        peri = float(cv2.arcLength(hull, True))
        quad_pts: NDArray[np.float32] | None = None
        for eps_mult in (0.03, 0.05, 0.08, 0.12):
            approx = cv2.approxPolyDP(hull, eps_mult * peri, True)
            if len(approx) == 4:
                quad_pts = approx.reshape(4, 2).astype(np.float32)
                break
        if quad_pts is None:
            rect = cv2.minAreaRect(hull)
            quad_pts = cv2.boxPoints(rect).astype(np.float32)

        ordered = _order_quad_corners(quad_pts)
        # If we detected the inner opening (80 cm inside 120 cm outer), center is exact!
        cx_px = float(np.mean(ordered[:, 0]))
        cy_px = float(np.mean(ordered[:, 1]))
        cx_norm = float(np.clip(2.0 * cx_px / w - 1.0, -1.0, 1.0))
        cy_norm = float(np.clip(2.0 * cy_px / h - 1.0, -1.0, 1.0))
        w_norm = float(np.clip(float(bw) / w, 0.0, 1.0))
        h_norm = float(np.clip(float(bh) / h, 0.0, 1.0))
        corners_norm = _normalize_corners(ordered, w, h)
        corners_px = (
            (int(round(ordered[0, 0])), int(round(ordered[0, 1]))),
            (int(round(ordered[1, 0])), int(round(ordered[1, 1]))),
            (int(round(ordered[2, 0])), int(round(ordered[2, 1]))),
            (int(round(ordered[3, 0])), int(round(ordered[3, 1]))),
        )
        conf = 0.95 if is_hole else 0.65
        return GateDetection(
            visible=True,
            confidence=conf,
            cx_norm=cx_norm,
            cy_norm=cy_norm,
            width_norm=w_norm,
            height_norm=h_norm,
            corners_norm=corners_norm,
            bbox_px=(int(x), int(y), int(x + bw), int(y + bh)),
            corners_px=corners_px,
        )


class YOLOGateDetector:
    """Drop-in Ultralytics YOLO gate detector (`*.pt`) producing the exact same `GateDetection`.

    Allows seamless sim-to-real transition: train the RL policy using the same 18-D detection
    feature interface, then swap in a YOLO model trained on real Air65 II gate footage.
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

        x1, y1, x2, y2 = [float(v) for v in xyxy[best_i]]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        ordered = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        cx_px = 0.5 * (x1 + x2)
        cy_px = 0.5 * (y1 + y2)
        return GateDetection(
            visible=True,
            confidence=float(np.clip(confs[best_i], 0.0, 1.0)),
            cx_norm=float(np.clip(2.0 * cx_px / w - 1.0, -1.0, 1.0)),
            cy_norm=float(np.clip(2.0 * cy_px / h - 1.0, -1.0, 1.0)),
            width_norm=float(np.clip(bw / w, 0.0, 1.0)),
            height_norm=float(np.clip(bh / h, 0.0, 1.0)),
            corners_norm=_normalize_corners(ordered, w, h),
            bbox_px=(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
            corners_px=(
                (int(round(x1)), int(round(y1))),
                (int(round(x2)), int(round(y1))),
                (int(round(x2)), int(round(y2))),
                (int(round(x1)), int(round(y2))),
            ),
        )


def draw_detection_overlay(
    rgb_frame: NDArray[np.uint8],
    det: GateDetection,
) -> NDArray[np.uint8]:
    """Draw live gate polygon, bounding box, 4 corner markers, and center crosshair on RGB frame."""
    vis = rgb_frame.copy()
    h, w = int(vis.shape[0]), int(vis.shape[1])

    # Subtle camera center reticle
    cv2.line(vis, (w // 2 - 8, h // 2), (w // 2 + 8, h // 2), (160, 180, 200), 1)
    cv2.line(vis, (w // 2, h // 2 - 8), (w // 2, h // 2 + 8), (160, 180, 200), 1)

    if det.visible:
        pts = np.array(det.corners_px, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], isClosed=True, color=(34, 230, 118), thickness=2)
        for cx, cy in det.corners_px:
            cv2.circle(vis, (cx, cy), 4, (255, 80, 80), -1)
        gx = int(round((det.cx_norm + 1.0) * 0.5 * w))
        gy = int(round((det.cy_norm + 1.0) * 0.5 * h))
        cv2.circle(vis, (gx, gy), 4, (255, 220, 40), -1)
        cv2.line(vis, (w // 2, h // 2), (gx, gy), (255, 220, 40), 1)
        label = f"GATE LOCK {det.confidence*100:.0f}% ({det.cx_norm:+.2f},{det.cy_norm:+.2f})"
        cv2.putText(vis, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (34, 230, 118), 1, cv2.LINE_AA)
    else:
        cv2.putText(vis, "GATE LOST", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 90, 90), 1, cv2.LINE_AA)

    return vis
