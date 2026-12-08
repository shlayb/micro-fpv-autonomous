"""Gymnasium environment and Stable-Baselines3 PPO pipeline (Phase 6)."""

from __future__ import annotations

from typing import Any

from air65sim.rl.action import (
    ACTION_CHANNEL_NAMES,
    RC_MAPPING_CONVENTION,
    build_action_space,
    sanitize_action,
)
from air65sim.rl.action_adapter import RLActionAdapter
from air65sim.rl.callbacks import BestPolicyEvalCallback, RewardComponentsCallback
from air65sim.rl.env import Air65EnvConfig, Air65GymEnv
from air65sim.rl.observation import STAGE1_FEATURE_NAMES, Stage1HoverObservationBuilder
from air65sim.rl.observation_adapter import (
    GroundTruthLeakError,
    ObservationAdapterConfig,
    ObservationMode,
    RLObservationAdapter,
)
from air65sim.rl.reward import HoverRewardCalculator, HoverRewardConfig, RewardBreakdown

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BestVisualPolicyEvalCallback": ("air65sim.rl.train_visual", "BestVisualPolicyEvalCallback"),
    "EvaluationMetrics": ("air65sim.rl.evaluate", "EvaluationMetrics"),
    "evaluate_policy_deterministic": ("air65sim.rl.evaluate", "evaluate_policy_deterministic"),
    "PPOTrainResult": ("air65sim.rl.train", "PPOTrainResult"),
    "VisualPPOTrainResult": ("air65sim.rl.train_visual", "VisualPPOTrainResult"),
    "VisualTelemetryExtractor": ("air65sim.rl.train_visual", "VisualTelemetryExtractor"),
    "VirtualEcosystemEnvConfig": ("air65sim.rl.visual_env", "VirtualEcosystemEnvConfig"),
    "VirtualEcosystemGymEnv": ("air65sim.rl.visual_env", "VirtualEcosystemGymEnv"),
    "make_headless_env": ("air65sim.rl.train", "make_headless_env"),
    "train_ppo": ("air65sim.rl.train", "train_ppo"),
    "train_visual_ppo": ("air65sim.rl.train_visual", "train_visual_ppo"),
}


def __getattr__(name: str) -> Any:
    """Lazy-load CLI entry-point modules (`train`, `evaluate`) to avoid `python -m` RuntimeWarning."""
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ACTION_CHANNEL_NAMES",
    "Air65EnvConfig",
    "Air65GymEnv",
    "BestPolicyEvalCallback",
    "BestVisualPolicyEvalCallback",
    "EvaluationMetrics",
    "GroundTruthLeakError",
    "HoverRewardCalculator",
    "HoverRewardConfig",
    "ObservationAdapterConfig",
    "ObservationMode",
    "PPOTrainResult",
    "RC_MAPPING_CONVENTION",
    "RLActionAdapter",
    "RLObservationAdapter",
    "RewardBreakdown",
    "RewardComponentsCallback",
    "STAGE1_FEATURE_NAMES",
    "Stage1HoverObservationBuilder",
    "VirtualEcosystemEnvConfig",
    "VirtualEcosystemGymEnv",
    "VisualPPOTrainResult",
    "VisualTelemetryExtractor",
    "build_action_space",
    "evaluate_policy_deterministic",
    "make_headless_env",
    "sanitize_action",
    "train_ppo",
    "train_visual_ppo",
]
