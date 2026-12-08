"""Laptop-side Virtual Video Receiver feeding FPV Viewer and visual RL policies (Addendum V6, §7.2)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from air65sim.communication.video.frame_queue import BoundedVideoFrameQueue
from air65sim.communication.video.virtual_link import VirtualVideoLink, VirtualVideoPacket
from air65sim.sensors.camera import ColorOrder


@dataclass(frozen=True)
class ReceivedVideoFrame:
    """Immutable FPV frame received on the virtual laptop with capture/receive timestamps & age."""

    image: NDArray[np.uint8] | None
    capture_time_s: float
    receive_time_s: float
    frame_index: int
    width: int
    height: int
    color_order: ColorOrder
    age_ms: float
    transit_latency_ms: float
    valid: bool
    stale: bool


@dataclass(frozen=True)
class VideoReceiverStats:
    """Read-only video reception diagnostics exposed to GCS Link Monitor."""

    frames_received: int
    queue_dropped_old: int
    link_dropped_frames: int
    measured_fps: float
    last_latency_ms: float
    last_frame_age_ms: float


class VirtualVideoReceiver:
    """Receives frames from `VirtualVideoLink` into a bounded real-time queue (no raw renderer bypass)."""

    def __init__(
        self,
        link: VirtualVideoLink,
        *,
        max_queue_frames: int = 2,
        drop_old_frames: bool = True,
        stale_timeout_ms: float = 100.0,
        fps_window: int = 30,
    ) -> None:
        if stale_timeout_ms <= 0.0:
            raise ValueError(f"stale_timeout_ms must be positive, got {stale_timeout_ms!r}.")
        self.link = link
        self.stale_timeout_ms = float(stale_timeout_ms)
        self._queue: BoundedVideoFrameQueue[tuple[VirtualVideoPacket, float, float]] = (
            BoundedVideoFrameQueue(max_frames=max_queue_frames, drop_old_frames=drop_old_frames)
        )
        self._frames_received: int = 0
        self._recv_times: deque[float] = deque(maxlen=max(2, int(fps_window)))
        self._last_latency_ms: float = 0.0

    def reset(self) -> None:
        self._queue.clear()
        self._frames_received = 0
        self._recv_times.clear()
        self._last_latency_ms = 0.0

    def poll(self, sim_time_s: float) -> int:
        """Drain due video frames from `VirtualVideoLink` into the bounded queue; return count arrived."""
        ready = self.link.receive_due(sim_time_s)
        for pkt in ready:
            recv_t = float(sim_time_s if pkt.receive_time_s is None else pkt.receive_time_s)
            self._queue.push((pkt.payload, recv_t, pkt.transit_latency_ms))
            self._frames_received += 1
            self._recv_times.append(recv_t)
            self._last_latency_ms = pkt.transit_latency_ms
        return len(ready)

    def get_latest_frame(self, current_sim_time_s: float) -> ReceivedVideoFrame:
        """Return latest received video frame with exact `age_ms`, `valid`, and `stale` flags."""
        latest = self._queue.peek_latest()
        if latest is None:
            return ReceivedVideoFrame(
                image=None,
                capture_time_s=-1.0,
                receive_time_s=-1.0,
                frame_index=-1,
                width=0,
                height=0,
                color_order="RGB",
                age_ms=float("inf"),
                transit_latency_ms=0.0,
                valid=False,
                stale=True,
            )

        v_pkt, recv_t, lat_ms = latest
        age_ms = max(0.0, (float(current_sim_time_s) - v_pkt.capture_time_s) * 1000.0)
        is_stale = age_ms > self.stale_timeout_ms
        return ReceivedVideoFrame(
            image=v_pkt.image,
            capture_time_s=v_pkt.capture_time_s,
            receive_time_s=recv_t,
            frame_index=v_pkt.frame_index,
            width=v_pkt.width,
            height=v_pkt.height,
            color_order=v_pkt.color_order,
            age_ms=age_ms,
            transit_latency_ms=lat_ms,
            valid=not is_stale,
            stale=is_stale,
        )

    def statistics(self, current_sim_time_s: float) -> VideoReceiverStats:
        if len(self._recv_times) >= 2:
            span = self._recv_times[-1] - self._recv_times[0]
            fps = (len(self._recv_times) - 1) / span if span > 1e-9 else 0.0
        else:
            fps = 0.0
        l_stats = self.link.statistics()
        latest = self.get_latest_frame(current_sim_time_s)
        return VideoReceiverStats(
            frames_received=self._frames_received,
            queue_dropped_old=self._queue.dropped_count,
            link_dropped_frames=l_stats.dropped_loss_count + l_stats.dropped_disconnected_count + l_stats.dropped_queue_count,
            measured_fps=float(fps),
            last_latency_ms=self._last_latency_ms,
            last_frame_age_ms=latest.age_ms,
        )
