"""FPV 240p perception & gate detection modules (Opsi B: Vision Detector -> RL Control)."""

from air65sim.perception.gate_detector import (
    GateDetection,
    GateDetector,
    HSVContourGateDetector,
    HSVGateDetectorConfig,
    YOLOGateDetector,
    draw_detection_overlay,
)

__all__ = [
    "GateDetection",
    "GateDetector",
    "HSVContourGateDetector",
    "HSVGateDetectorConfig",
    "YOLOGateDetector",
    "draw_detection_overlay",
]
