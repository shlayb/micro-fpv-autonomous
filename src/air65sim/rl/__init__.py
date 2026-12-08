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
from air65sim.rl.domain_randomization import (
    DomainRandomizationConfig,
    DomainRandomizationSample,
    DomainRandomizer,
    RandomizationRangeSpec,
)
from air65sim.rl.env import Air65EnvConfig, Air65GymEnv
from air65sim.rl.observation import STAGE1_FEATURE_NAMES, Stage1HoverObservationBuilder
from air65sim.rl.observation_adapter import (
    GroundTruthLeakError,
    ObservationAdapterConfig,
    ObservationMode,
    RLObservationAdapter,
)
from air65sim.rl.reward import HoverRewardCalculator, HoverRewardConfig, RewardBreakdown
from air65sim.rl.stage2_gate_env import (
    STAGE2_FEATURE_NAMES,
    Stage2GateEnvConfig,
    Stage2GateRacingEnv,
    Stage2PrivilegedGateObservationBuilder,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BestVisualPolicyEvalCallback": ("air65sim.rl.train_visual", "BestVisualPolicyEvalCallback"),
    "CURRICULUM_STAGES": ("air65sim.rl.curriculum", "CURRICULUM_STAGES"),
    "CurriculumStageSpec": ("air65sim.rl.curriculum", "CurriculumStageSpec"),
    "EvaluationMetrics": ("air65sim.rl.evaluate", "EvaluationMetrics"),
    "Phase7EvaluationMetrics": ("air65sim.rl.evaluate_phase7", "Phase7EvaluationMetrics"),
    "evaluate_phase7_policy": ("air65sim.rl.evaluate_phase7", "evaluate_phase7_policy"),
    "evaluate_policy_deterministic": ("air65sim.rl.evaluate", "evaluate_policy_deterministic"),
    "make_curriculum_env": ("air65sim.rl.curriculum", "make_curriculum_env"),
    "make_headless_env": ("air65sim.rl.train", "make_headless_env"),
    "PPOTrainResult": ("air65sim.rl.train", "PPOTrainResult"),
    "Stage2PPOTrainResult": ("air65sim.rl.curriculum", "Stage2PPOTrainResult"),
    "train_ppo": ("air65sim.rl.train", "train_ppo"),
    "train_stage2_gate_ppo": ("air65sim.rl.curriculum", "train_stage2_gate_ppo"),
    "train_visual_ppo": ("air65sim.rl.train_visual", "train_visual_ppo"),
    "VirtualEcosystemEnvConfig": ("air65sim.rl.visual_env", "VirtualEcosystemEnvConfig"),
    "VirtualEcosystemGymEnv": ("air65sim.rl.visual_env", "VirtualEcosystemGymEnv"),
    "VisualPPOTrainResult": ("air65sim.rl.train_visual", "VisualPPOTrainResult"),
    "VisualTelemetryExtractor": ("air65sim.rl.train_visual", "VisualTelemetryExtractor"),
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
    "CURRICULUM_STAGES",
    "CurriculumStageSpec",
    "DomainRandomizationConfig",
    "DomainRandomizationSample",
    "DomainRandomizer",
    "EvaluationMetrics",
    "GroundTruthLeakError",
    "HoverRewardCalculator",
    "HoverRewardConfig",
    "ObservationAdapterConfig",
    "ObservationMode",
    "PPOTrainResult",
    "Phase7EvaluationMetrics",
    "RC_MAPPING_CONVENTION",
    "RLActionAdapter",
    "RLObservationAdapter",
    "RandomizationRangeSpec",
    "RewardBreakdown",
    "RewardComponentsCallback",
    "STAGE1_FEATURE_NAMES",
    "STAGE2_FEATURE_NAMES",
    "Stage1HoverObservationBuilder",
    "Stage2GateEnvConfig",
    "Stage2GateRacingEnv",
    "Stage2PPOTrainResult",
    "Stage2PrivilegedGateObservationBuilder",
    "VirtualEcosystemEnvConfig",
    "VirtualEcosystemGymEnv",
    "VisualPPOTrainResult",
    "VisualTelemetryExtractor",
    "build_action_space",
    "evaluate_phase7_policy",
    "evaluate_policy_deterministic",
    "make_curriculum_env",
    "make_headless_env",
    "sanitize_action",
    "train_ppo",
    "train_stage2_gate_ppo",
    "train_visual_ppo",
]
