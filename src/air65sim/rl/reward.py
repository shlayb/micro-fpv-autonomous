"""Decomposed Stage 1 hover/attitude-rate reward calculator (Phase 6).

Implements PRD Section 20.4 & Section 31:
- Every reward term is exposed independently in `RewardBreakdown.components` so
  training diagnostics can inspect reward hacking, oscillation, or crash dominance.
- `sum(components.values()) == total` strictly holds on every step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from air65sim.core.state import RigidBodyState
from air65sim.physics.quaternion import quat_to_rotation_matrix


@dataclass(frozen=True)
class HoverRewardConfig:
    """Weights for Stage 1 stabilized hover reward components.

    Calibrated so:
    - Cutting throttle / crashing is strictly negative (~ -48).
    - Hovering at the exact target earns strong positive reward (~ +900 / 250 steps).
    - Combined L2 + L1 `action_smoothness` (with 1.5x throttle-chatter weighting)
      eliminates 50 Hz bang-bang throttle oscillation without hurting fast recovery.
    """

    pos_weight: float = 2.5
    pos_decay_rate: float = 2.0  # exp(-k * ||pos_err||) -> crisp pull to exact target
    vel_penalty_weight: float = 0.12
    upright_weight: float = 0.70
    rate_penalty_weight: float = 0.012
    action_smoothness_weight: float = 0.45  # L2 penalty on ||da||^2
    action_smoothness_l1_weight: float = 0.25  # L1 penalty on weighted |da| (kills small chatter)
    throttle_smoothness_multiplier: float = 1.5  # extra emphasis on steady throttle stick
    alive_bonus: float = 0.65
    crash_penalty: float = -100.0


@dataclass(frozen=True)
class RewardBreakdown:
    """Scalar step reward plus per-component telemetry dictionary."""

    total: float
    components: dict[str, float]


class HoverRewardCalculator:
    """Computes decomposed rewards for Stage 1 ACRO hover stabilization."""

    def __init__(self, config: HoverRewardConfig | None = None) -> None:
        self.config = config or HoverRewardConfig()

    def compute(
        self,
        *,
        state: RigidBodyState,
        target_position_w: ArrayLike,
        action: ArrayLike,
        prev_action: ArrayLike,
        crashed: bool,
    ) -> RewardBreakdown:
        cfg = self.config
        target = np.asarray(target_position_w, dtype=np.float64)
        act = np.asarray(action, dtype=np.float64)
        prev = np.asarray(prev_action, dtype=np.float64)

        pos_err_norm = float(np.linalg.norm(target - state.position_w))
        vel_sq = float(np.dot(state.velocity_w, state.velocity_w))
        omega_sq = float(np.dot(state.omega_b, state.omega_b))
        da = act - prev
        ch_weights = np.array([1.0, 1.0, 1.0, cfg.throttle_smoothness_multiplier], dtype=np.float64)
        jerk_sq = float(np.dot(ch_weights * da, da))
        jerk_l1 = float(np.sum(ch_weights * np.abs(da)))

        # Body +Z dotted with World +Z: +1.0 upright, 0.0 horizontal, -1.0 inverted
        rot_wb = quat_to_rotation_matrix(state.quaternion_wb)
        upright_cos = float(rot_wb[2, 2])

        pos_tracking = cfg.pos_weight * math.exp(-cfg.pos_decay_rate * pos_err_norm)
        vel_damping = -cfg.vel_penalty_weight * min(vel_sq, 25.0)
        upright_attitude = cfg.upright_weight * max(0.0, upright_cos)
        rate_penalty = -cfg.rate_penalty_weight * min(omega_sq, 400.0)
        action_smoothness = -(
            cfg.action_smoothness_weight * jerk_sq + cfg.action_smoothness_l1_weight * jerk_l1
        )
        alive_bonus = 0.0 if crashed else cfg.alive_bonus
        crash_penalty = cfg.crash_penalty if crashed else 0.0

        components = {
            "pos_tracking": float(pos_tracking),
            "vel_damping": float(vel_damping),
            "upright_attitude": float(upright_attitude),
            "rate_penalty": float(rate_penalty),
            "action_smoothness": float(action_smoothness),
            "alive_bonus": float(alive_bonus),
            "crash_penalty": float(crash_penalty),
        }
        total = float(sum(components.values()))
        return RewardBreakdown(total=total, components=components)
