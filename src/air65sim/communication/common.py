"""Shared deterministic virtual transport layer & data contracts (Addendum v0.3, V0).

Design principles (Addendum Sections 0.3, 19, Appendix B):
- Bounded non-blocking queues so telemetry/video/RC links NEVER stall physics.
- Strictly isolated deterministic RNG stream (`np.random.Generator`) per link,
  completely independent from physics and sensor RNGs.
- All scheduling and delivery timestamps use simulation time [s], NEVER wall-clock sleeps.
- Every non-vendor transport parameter carries explicit `status = design_choice`.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np

from air65sim.data.provenance import ProvenanceStatus

T = TypeVar("T")


@dataclass(frozen=True)
class LinkImpairmentConfig:
    """Configurable virtual communication link impairment profile (simulation-time based)."""

    latency_ms: float = 0.0
    jitter_ms: float = 0.0
    packet_loss_probability: float = 0.0
    reorder_probability: float = 0.0
    bandwidth_bytes_per_s: float = 0.0  # <= 0 disables bandwidth serialization delay
    max_queue_size: int = 256
    drop_old_on_full: bool = True
    seed: int = 101
    status: ProvenanceStatus = ProvenanceStatus.DESIGN_CHOICE
    notes: str = (
        "Virtual transport impairment profile (status='design_choice'). Zero impairments "
        "represent an ideal test baseline, not measured real-world link performance."
    )

    def __post_init__(self) -> None:
        if self.latency_ms < 0.0:
            raise ValueError(f"latency_ms must be non-negative, got {self.latency_ms!r}.")
        if self.jitter_ms < 0.0:
            raise ValueError(f"jitter_ms must be non-negative, got {self.jitter_ms!r}.")
        if not (0.0 <= self.packet_loss_probability <= 1.0):
            raise ValueError(
                f"packet_loss_probability must be in [0, 1], got {self.packet_loss_probability!r}."
            )
        if not (0.0 <= self.reorder_probability <= 1.0):
            raise ValueError(
                f"reorder_probability must be in [0, 1], got {self.reorder_probability!r}."
            )
        if self.bandwidth_bytes_per_s < 0.0:
            raise ValueError("bandwidth_bytes_per_s must be non-negative.")
        if self.max_queue_size <= 0:
            raise ValueError(f"max_queue_size must be positive, got {self.max_queue_size!r}.")


@dataclass(frozen=True)
class TimestampedPacket(Generic[T]):
    """Immutable packet wrapper carrying simulation send/delivery/receive timestamps."""

    payload: T
    sequence_id: int
    send_time_s: float
    deliver_time_s: float
    receive_time_s: float | None = None
    size_bytes: int = 0

    @property
    def transit_latency_ms(self) -> float:
        ref_t = self.deliver_time_s if self.receive_time_s is None else self.receive_time_s
        return max(0.0, (ref_t - self.send_time_s) * 1000.0)


@dataclass(frozen=True)
class LinkStatistics:
    """Read-only telemetry counters exposed to Link Monitor and unit tests."""

    sent_count: int
    delivered_count: int
    dropped_loss_count: int
    dropped_disconnected_count: int
    dropped_queue_count: int
    reordered_count: int
    in_flight_count: int
    connected: bool
    total_bytes_sent: int
    total_bytes_delivered: int
    last_latency_ms: float
    mean_latency_ms: float

    @property
    def packet_loss_ratio(self) -> float:
        if self.sent_count <= 0:
            return 0.0
        lost = (
            self.dropped_loss_count
            + self.dropped_disconnected_count
            + self.dropped_queue_count
        )
        return float(lost / self.sent_count)


class VirtualTransportChannel(Generic[T]):
    """Deterministic simulation-time in-process transport modeling latency, jitter, loss, & queues."""

    def __init__(self, config: LinkImpairmentConfig | None = None) -> None:
        self.config = config or LinkImpairmentConfig()
        self._rng = np.random.default_rng(self.config.seed)
        self._connected: bool = True
        self._seq: int = 0
        # Min-heap of (deliver_time_s, heap_tiebreaker, TimestampedPacket[T])
        self._queue: list[tuple[float, int, TimestampedPacket[T]]] = []
        self._next_tx_free_s: float = 0.0
        self._last_scheduled_deliver_s: float = 0.0

        # Statistics
        self._sent_count: int = 0
        self._delivered_count: int = 0
        self._dropped_loss_count: int = 0
        self._dropped_disconnected_count: int = 0
        self._dropped_queue_count: int = 0
        self._reordered_count: int = 0
        self._total_bytes_sent: int = 0
        self._total_bytes_delivered: int = 0
        self._last_latency_ms: float = 0.0
        self._latency_sum_ms: float = 0.0

    @property
    def connected(self) -> bool:
        return self._connected

    def disconnect(self) -> None:
        """Simulate complete link disconnection (subsequent sends are dropped until `reconnect()`)."""
        self._connected = False

    def reconnect(self) -> None:
        """Restore virtual link connectivity."""
        self._connected = True

    def reset(self, *, seed: int | None = None) -> None:
        """Deterministically reset queue, counters, and isolated RNG stream."""
        self._rng = np.random.default_rng(self.config.seed if seed is None else int(seed))
        self._connected = True
        self._seq = 0
        self._queue.clear()
        self._next_tx_free_s = 0.0
        self._last_scheduled_deliver_s = 0.0
        self._sent_count = 0
        self._delivered_count = 0
        self._dropped_loss_count = 0
        self._dropped_disconnected_count = 0
        self._dropped_queue_count = 0
        self._reordered_count = 0
        self._total_bytes_sent = 0
        self._total_bytes_delivered = 0
        self._last_latency_ms = 0.0
        self._latency_sum_ms = 0.0

    def send(self, payload: T, *, sim_time_s: float, size_bytes: int = 0) -> bool:
        """Enqueue a payload onto the virtual link at `sim_time_s` (non-blocking).

        Returns True if accepted into transit, False if dropped by disconnect/loss/queue policy.
        """
        t_send = float(sim_time_s)
        n_bytes = max(0, int(size_bytes))
        self._sent_count += 1
        self._total_bytes_sent += n_bytes
        seq_id = self._seq
        self._seq += 1

        if not self._connected:
            self._dropped_disconnected_count += 1
            return False

        if self.config.packet_loss_probability > 0.0:
            if float(self._rng.random()) < self.config.packet_loss_probability:
                self._dropped_loss_count += 1
                return False

        # Base latency + symmetric jitter clamped >= 0
        delay_s = self.config.latency_ms * 1e-3
        if self.config.jitter_ms > 0.0:
            jitter_s = float(self._rng.uniform(-self.config.jitter_ms, self.config.jitter_ms)) * 1e-3
            delay_s = max(0.0, delay_s + jitter_s)

        # Optional bandwidth serialization pacing
        tx_start = t_send
        if self.config.bandwidth_bytes_per_s > 0.0 and n_bytes > 0:
            tx_start = max(t_send, self._next_tx_free_s)
            tx_dur = n_bytes / self.config.bandwidth_bytes_per_s
            self._next_tx_free_s = tx_start + tx_dur
            deliver_s = tx_start + tx_dur + delay_s
        else:
            deliver_s = t_send + delay_s

        # Preserve in-order delivery unless reorder_probability permits out-of-order arrival
        if deliver_s < self._last_scheduled_deliver_s:
            if self.config.reorder_probability > 0.0 and float(self._rng.random()) < self.config.reorder_probability:
                self._reordered_count += 1
            else:
                deliver_s = self._last_scheduled_deliver_s
        elif (
            self.config.reorder_probability > 0.0
            and self.config.jitter_ms > 0.0
            and len(self._queue) > 0
            and float(self._rng.random()) < self.config.reorder_probability
        ):
            # Explicitly inject slight extra delay so a subsequent packet can overtake
            deliver_s += max(0.001, self.config.jitter_ms * 1e-3)
            self._reordered_count += 1

        self._last_scheduled_deliver_s = max(self._last_scheduled_deliver_s, deliver_s)

        # Enforce bounded queue size (never blocks physics!)
        if len(self._queue) >= self.config.max_queue_size:
            self._dropped_queue_count += 1
            if self.config.drop_old_on_full:
                heapq.heappop(self._queue)
            else:
                return False

        pkt = TimestampedPacket(
            payload=payload,
            sequence_id=seq_id,
            send_time_s=t_send,
            deliver_time_s=deliver_s,
            receive_time_s=None,
            size_bytes=n_bytes,
        )
        heapq.heappush(self._queue, (deliver_s, seq_id, pkt))
        return True

    def receive_due(self, sim_time_s: float) -> list[TimestampedPacket[T]]:
        """Pop and return all packets whose `deliver_time_s <= sim_time_s` in delivery order."""
        t_now = float(sim_time_s)
        ready: list[TimestampedPacket[T]] = []
        while self._queue and self._queue[0][0] <= t_now + 1e-12:
            _, _, pkt = heapq.heappop(self._queue)
            delivered = TimestampedPacket(
                payload=pkt.payload,
                sequence_id=pkt.sequence_id,
                send_time_s=pkt.send_time_s,
                deliver_time_s=pkt.deliver_time_s,
                receive_time_s=t_now,
                size_bytes=pkt.size_bytes,
            )
            ready.append(delivered)
            self._delivered_count += 1
            self._total_bytes_delivered += delivered.size_bytes
            lat = delivered.transit_latency_ms
            self._last_latency_ms = lat
            self._latency_sum_ms += lat
        return ready

    def statistics(self) -> LinkStatistics:
        mean_lat = (
            self._latency_sum_ms / self._delivered_count if self._delivered_count > 0 else 0.0
        )
        return LinkStatistics(
            sent_count=self._sent_count,
            delivered_count=self._delivered_count,
            dropped_loss_count=self._dropped_loss_count,
            dropped_disconnected_count=self._dropped_disconnected_count,
            dropped_queue_count=self._dropped_queue_count,
            reordered_count=self._reordered_count,
            in_flight_count=len(self._queue),
            connected=self._connected,
            total_bytes_sent=self._total_bytes_sent,
            total_bytes_delivered=self._total_bytes_delivered,
            last_latency_ms=self._last_latency_ms,
            mean_latency_ms=mean_lat,
        )
