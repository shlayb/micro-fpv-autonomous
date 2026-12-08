"""GCS RL Monitor panel tracking episode, reward, action, and inference timing (Addendum §14)."""

from __future__ import annotations

from dataclasses import dataclass

from numpy.typing import ArrayLike


@dataclass(frozen=True)
class RLMonitorSnapshot:
    """Read-only RL agent runtime monitor snapshot."""

    mode_label: str
    episode_index: int
    step_index: int
    last_reward: float
    cumulative_reward: float
    last_action: tuple[float, float, float, float]
    inference_time_ms: float


class RLMonitorPanel:
    """Read-only observer of RL episode progress and inference latency."""

    def __init__(self) -> None:
        self._latest = RLMonitorSnapshot(
            mode_label="idle",
            episode_index=0,
            step_index=0,
            last_reward=0.0,
            cumulative_reward=0.0,
            last_action=(0.0, 0.0, 0.0, -1.0),
            inference_time_ms=0.0,
        )

    @property
    def latest(self) -> RLMonitorSnapshot:
        return self._latest

    def update(
        self,
        *,
        mode_label: str,
        episode_index: int,
        step_index: int,
        last_reward: float,
        cumulative_reward: float,
        last_action: ArrayLike,
        inference_time_ms: float = 0.0,
    ) -> RLMonitorSnapshot:
        act = tuple(float(x) for x in last_action)
        if len(act) != 4:
            raise ValueError(f"last_action must have length 4, got {len(act)}.")
        self._latest = RLMonitorSnapshot(
            mode_label=str(mode_label),
            episode_index=int(episode_index),
            step_index=int(step_index),
            last_reward=float(last_reward),
            cumulative_reward=float(cumulative_reward),
            last_action=act,  # type: ignore[arg-type]
            inference_time_ms=max(0.0, float(inference_time_ms)),
        )
        return self._latest
