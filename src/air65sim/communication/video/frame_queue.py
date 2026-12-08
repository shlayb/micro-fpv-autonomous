"""Bounded real-time video frame queue discarding stale backlog frames (Addendum V6, §7.1)."""

from __future__ import annotations

from collections import deque
from typing import Generic, TypeVar

T = TypeVar("T")


class BoundedVideoFrameQueue(Generic[T]):
    """Fixed-capacity FIFO frame buffer with `drop_old_frames=True` real-time policy."""

    def __init__(self, *, max_frames: int = 2, drop_old_frames: bool = True) -> None:
        if max_frames <= 0:
            raise ValueError(f"max_frames must be positive, got {max_frames!r}.")
        self.max_frames = int(max_frames)
        self.drop_old_frames = bool(drop_old_frames)
        self._buf: deque[T] = deque()
        self._dropped_count: int = 0

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def __len__(self) -> int:
        return len(self._buf)

    def clear(self) -> None:
        self._buf.clear()
        self._dropped_count = 0

    def push(self, frame: T) -> bool:
        """Push a newly arrived frame; discards oldest frame if full and `drop_old_frames=True`."""
        if len(self._buf) >= self.max_frames:
            self._dropped_count += 1
            if self.drop_old_frames:
                self._buf.popleft()
            else:
                return False
        self._buf.append(frame)
        return True

    def peek_latest(self) -> T | None:
        return self._buf[-1] if self._buf else None

    def pop_oldest(self) -> T | None:
        return self._buf.popleft() if self._buf else None
