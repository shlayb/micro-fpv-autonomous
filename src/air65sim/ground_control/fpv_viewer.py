"""GCS FPV Viewer panel model consuming strictly VirtualVideoReceiver frames (Addendum V7, §14)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from air65sim.communication.video.receiver import ReceivedVideoFrame, VirtualVideoReceiver


@dataclass(frozen=True)
class FPVViewerSnapshot:
    """Read-only snapshot of the latest FPV frame received on the virtual laptop."""

    frame_image: NDArray[np.uint8] | None
    width: int
    height: int
    frame_index: int
    capture_time_s: float
    receive_time_s: float
    age_ms: float
    transit_latency_ms: float
    valid: bool
    stale: bool


class FPVViewerPanel:
    """Read-only FPV viewer state holder (never bypasses VirtualVideoReceiver)."""

    def __init__(self) -> None:
        self._latest = FPVViewerSnapshot(
            frame_image=None,
            width=0,
            height=0,
            frame_index=-1,
            capture_time_s=-1.0,
            receive_time_s=-1.0,
            age_ms=float("inf"),
            transit_latency_ms=0.0,
            valid=False,
            stale=True,
        )

    @property
    def latest(self) -> FPVViewerSnapshot:
        return self._latest

    def update(self, video_rx: VirtualVideoReceiver | None, sim_time_s: float) -> FPVViewerSnapshot:
        if video_rx is None:
            return self._latest
        vf: ReceivedVideoFrame = video_rx.get_latest_frame(sim_time_s)
        self._latest = FPVViewerSnapshot(
            frame_image=vf.image,
            width=vf.width,
            height=vf.height,
            frame_index=vf.frame_index,
            capture_time_s=vf.capture_time_s,
            receive_time_s=vf.receive_time_s,
            age_ms=vf.age_ms,
            transit_latency_ms=vf.transit_latency_ms,
            valid=vf.valid,
            stale=vf.stale,
        )
        return self._latest
