"""Uniform Box[-1, 1] 4-channel RL action space specification (Phase 6).

Implements PROMPT_AND_PRD.md (v0.2-draft), Section 20.2 validated decision:
- All four channels `[roll, pitch, yaw, throttle]` share a uniform `Box[-1, 1]`
  action space (`dtype = np.float32`).
- At the `air65sim.controller.rc_input` boundary, every channel maps via the
  standard RC pulse-width convention `1500 + 500 * a` into `[1000, 2000]` us:
  * `roll, pitch, yaw`: `1500 us` center -> signed `[-1, 1]` rate stick commands.
  * `throttle`: `1000 us` = zero throttle (`0.0`), `2000 us` = full (`1.0`).
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from numpy.typing import ArrayLike, NDArray

ACTION_CHANNEL_NAMES: tuple[str, str, str, str] = ("roll", "pitch", "yaw", "throttle")
RC_MAPPING_CONVENTION: str = "rc_standard_1000_2000_us"


def build_action_space() -> spaces.Box:
    """Return the canonical uniform 4-channel `Box[-1, 1]` Gymnasium action space."""
    return spaces.Box(
        low=np.full(4, -1.0, dtype=np.float32),
        high=np.full(4, 1.0, dtype=np.float32),
        shape=(4,),
        dtype=np.float32,
    )


def sanitize_action(action: ArrayLike) -> NDArray[np.float64]:
    """Validate shape/finiteness and clip a policy action into `[-1, 1]`."""
    arr = np.asarray(action, dtype=np.float64)
    if arr.shape != (4,):
        raise ValueError(
            f"Expected 4-channel action [roll, pitch, yaw, throttle], got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Action contains non-finite values: {arr!r}.")
    return np.clip(arr, -1.0, 1.0)
