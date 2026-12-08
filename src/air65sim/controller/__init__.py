"""Betaflight-inspired Python ACRO/rate flight controller package (Phase 3).

Explicitly NOT original Betaflight firmware and NOT bit-exact emulation.
"""

from air65sim.controller.anti_windup import AntiWindupConfig, RateAntiWindupIntegrator
from air65sim.controller.feedforward import FeedforwardConfig, FeedforwardTerm
from air65sim.controller.filters import (
    BiquadLowpassFilter,
    BiquadNotchFilter,
    PT1Filter,
    ScalarFilter,
    ThreeAxisFilterChain,
)
from air65sim.controller.motor_mixer import MixerConfig, MixerOutput, QuadXMotorMixer
from air65sim.controller.pid import (
    ArmingState,
    BetaflightInspiredController,
    BetaflightInspiredControllerConfig,
    ControllerFilterConfig,
    ControllerOutput,
    RatePIDGains,
    TPAConfig,
)
from air65sim.controller.rates import (
    ActualAxisRates,
    BetaflightLegacyAxisRates,
    RateProfile,
)
from air65sim.controller.rc_input import (
    NormalizedRCCommand,
    RCInputConfig,
    RCPulseWidths,
    action_box_to_rc_command,
    action_box_to_rc_us,
    rc_us_to_command,
)

__all__ = [
    "ActualAxisRates",
    "AntiWindupConfig",
    "ArmingState",
    "BetaflightInspiredController",
    "BetaflightInspiredControllerConfig",
    "BetaflightLegacyAxisRates",
    "ControllerFilterConfig",
    "ControllerOutput",
    "TPAConfig",
    "FeedforwardConfig",
    "FeedforwardTerm",
    "MixerConfig",
    "MixerOutput",
    "NormalizedRCCommand",
    "PT1Filter",
    "QuadXMotorMixer",
    "RateAntiWindupIntegrator",
    "RatePIDGains",
    "RateProfile",
    "RCInputConfig",
    "RCPulseWidths",
    "ScalarFilter",
    "ThreeAxisFilterChain",
    "BiquadLowpassFilter",
    "BiquadNotchFilter",
    "action_box_to_rc_command",
    "action_box_to_rc_us",
    "rc_us_to_command",
]
