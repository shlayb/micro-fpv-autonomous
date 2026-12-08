"""RL Action Adapter routing pilot-level Box[-1, 1] actions through Virtual RC Link (Addendum V5, §11).

Enforces the mandatory pilot-level control path:
  Policy action Box[-1, 1] -> RLActionAdapter -> VirtualRCTransmitter -> VirtualRCLink -> FC RC input.
Never writes motor RPM, motor thrust, or motor mixer outputs directly.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from numpy.typing import ArrayLike, NDArray

from air65sim.communication.rc.transmitter import VirtualRCTransmitter
from air65sim.controller.rc_input import RCPulseWidths
from air65sim.rl.action import build_action_space, sanitize_action


class RLActionAdapter:
    """Routes RL policy actions exclusively into `VirtualRCTransmitter` (zero motor-output bypass)."""

    def __init__(self, transmitter: VirtualRCTransmitter) -> None:
        self._tx = transmitter
        self.action_space: spaces.Box = build_action_space()
        self._last_action: NDArray[np.float64] = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float64)

    @property
    def last_action(self) -> NDArray[np.float64]:
        return self._last_action.copy()

    def reset(self, *, initial_action: ArrayLike = (0.0, 0.0, 0.0, -1.0)) -> None:
        self._last_action = sanitize_action(initial_action)
        self._tx.reset()

    def apply_policy_action(
        self,
        action: ArrayLike,
        *,
        armed: bool = True,
    ) -> RCPulseWidths:
        """Sanitize policy `Box[-1, 1]` action and latch quantized RC channels into Virtual RC TX."""
        clean = sanitize_action(action)
        self._last_action = clean
        return self._tx.set_action_box(clean, armed=armed)
