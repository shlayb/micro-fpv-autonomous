"""Environment external forces and torques interface (Phase 2).

Per PRD Section 17.5: airframe drag, ground effect, duct aerodynamics, and wind
are NOT fabricated into the baseline 6-DOF core. They plug in only as explicit,
provenance-tagged submodels implementing `EnvironmentForceModel`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from air65sim.core.state import RigidBodyState


@dataclass(frozen=True)
class EnvironmentWrench:
    """External environment force in World ENU [N] and torque in Body FLU [N*m]."""

    force_w_n: NDArray[np.float64]
    torque_b_n_m: NDArray[np.float64]


_ZERO_WRENCH = EnvironmentWrench(
    force_w_n=np.zeros(3, dtype=np.float64),
    torque_b_n_m=np.zeros(3, dtype=np.float64),
)


class EnvironmentForceModel(Protocol):
    """Protocol for optional external aerodynamic / disturbance force submodels."""

    def compute_wrench(self, state: RigidBodyState) -> EnvironmentWrench:
        """Return world-frame force [N] and body-frame torque [N*m] at `state`."""
        ...


class ZeroEnvironmentForces:
    """Baseline zero-disturbance environment model (pure gravity + propulsion only)."""

    def compute_wrench(self, state: RigidBodyState) -> EnvironmentWrench:
        return _ZERO_WRENCH
