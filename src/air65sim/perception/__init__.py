"""FPV 240p perception & gate detection modules (Opsi B: Vision Detector -> RL Control)."""

from air65sim.perception.gate_detector import (
    GATE_POINT_LIMIT,
    GATE_POINT_NAMES,
    GateDetection,
    GateDetector,
    HSVContourGateDetector,
    HSVGateDetectorConfig,
    YOLOGateDetector,
    draw_detection_overlay,
)

__all__ = [
    "GATE_POINT_LIMIT",
    "GATE_POINT_NAMES",
    "GateDetection",
    "GateDetector",
    "HSVContourGateDetector",
    "HSVGateDetectorConfig",
    "YOLOGateDetector",
    "draw_detection_overlay",
]
