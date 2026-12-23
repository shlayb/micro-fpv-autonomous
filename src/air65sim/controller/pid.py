"""Betaflight-inspired Python ACRO/rate PID flight controller (Phase 3).

FIDELITY STATEMENT (PRD Section 18.3 & 29):
This controller is an in-project Python implementation **inspired by** public
Betaflight documentation and BETAFPV CLI structure. It is **NOT** Betaflight
firmware compiled or executed in Python, and MUST NEVER be described as a
bit-exact Betaflight emulation.

Implemented features:
- RC-standard 1000-2000 us input mapping (`rc_input.py`)
- Betaflight-inspired Actual / Legacy rate curves outputting SI rad/s (`rates.py`)
- Configurable gyro low-pass / notch filters and dedicated D-term LPF (`filters.py`)
- Rate P/I/D with derivative-on-measurement (`-kd * d(filtered_gyro)/dt`)
- Saturation-aware anti-windup (`anti_windup.py`)
- Optional smoothed setpoint feedforward (`feedforward.py`)
- Quad-X mixer with airmode-style desaturation synchronized with `QuadXMotorLayout` (`motor_mixer.py`)
- Per-vehicle configurable `controller_loop_hz` (default 4,000 Hz, status `derived+assumed`).

Approximated / omitted Betaflight semantics:
- No dynamic RPM/FFT notch tracking, TPA, anti-gravity, or D-min dynamic scaling in Phase 3.
- Python PID gains are in SI-scaled controller units (`motor_cmd / (rad/s)`, etc.)
  and are stored separately from published Betaflight CLI integers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.controller.anti_windup import AntiWindupConfig, RateAntiWindupIntegrator
from air65sim.controller.feedforward import FeedforwardConfig, FeedforwardTerm
from air65sim.controller.filters import ThreeAxisFilterChain
from air65sim.controller.motor_mixer import MixerConfig, MixerOutput, QuadXMotorMixer
from air65sim.controller.rates import ActualAxisRates, RateProfile
from air65sim.controller.rc_input import (
    NormalizedRCCommand,
    RCInputConfig,
    action_box_to_rc_command,
)
from air65sim.data.provenance import ProvenanceStatus
from air65sim.physics.propeller import QuadXMotorLayout
from air65sim.utils.config import ControllerConfig, VehicleConfig


@dataclass(frozen=True)
class RatePIDGains:
    """SI-scaled Python rate PID gains (strictly separate from Betaflight CLI integers)."""

    kp: tuple[float, float, float]  # motor_cmd / (rad/s)
    ki: tuple[float, float, float]  # motor_cmd / rad
    kd: tuple[float, float, float]  # motor_cmd / (rad/s^2)
    kf: tuple[float, float, float] = (0.0, 0.0, 0.0)  # motor_cmd / (rad/s^2)
    status: ProvenanceStatus = ProvenanceStatus.ESTIMATED
    notes: str = (
        "Provisional SI-scaled Python controller gains; separate from published "
        "Betaflight CLI values (PRD Section 18.3 & 29)."
    )

    def __post_init__(self) -> None:
        for name, vals in (("kp", self.kp), ("ki", self.ki), ("kd", self.kd), ("kf", self.kf)):
            if any(v < 0.0 for v in vals):
                raise ValueError(f"{name} gains must be non-negative, got {vals!r}.")

    @classmethod
    def from_controller_config(cls, ctrl_cfg: ControllerConfig) -> RatePIDGains:
        """Load validated Python PID gains from `configs/controller/*.yaml`."""
        t = ctrl_cfg.python_tuning
        params = (
            t.roll_kp,
            t.pitch_kp,
            t.yaw_kp,
            t.roll_ki,
            t.pitch_ki,
            t.yaw_ki,
            t.roll_kd,
            t.pitch_kd,
            t.yaw_kd,
        )
        if any(p.value is None for p in params):
            raise ValueError(
                f"Controller config for '{ctrl_cfg.vehicle_id}' has unknown Python PID gains; "
                "provide explicit estimated or measured Python tuning before running controller."
            )
        return cls(
            kp=(float(t.roll_kp.value), float(t.pitch_kp.value), float(t.yaw_kp.value)),  # type: ignore[arg-type]
            ki=(float(t.roll_ki.value), float(t.pitch_ki.value), float(t.yaw_ki.value)),  # type: ignore[arg-type]
            kd=(float(t.roll_kd.value), float(t.pitch_kd.value), float(t.yaw_kd.value)),  # type: ignore[arg-type]
            status=t.roll_kp.status,
            notes=t.roll_kp.notes or "Loaded from controller YAML.",
        )


@dataclass(frozen=True)
class ControllerFilterConfig:
    """Configurable gyro and D-term filter cutoffs [Hz] (`<= 0` disables a stage)."""

    gyro_pt1_cutoff_hz: float = 0.0
    gyro_biquad_cutoff_hz: float = 550.0
    gyro_notch_center_hz: float = 0.0
    gyro_notch_q: float = 4.0
    dterm_pt1_cutoff_hz: float = 120.0
    dterm_biquad_cutoff_hz: float = 0.0


class ArmingState(StrEnum):
    """Explicit flight-controller arming and failsafe state machine."""

    DISARMED = "disarmed"
    ARMED = "armed"
    FAILSAFE = "failsafe"


@dataclass(frozen=True)
class TPAConfig:
    """Betaflight-inspired Throttle PID Attenuation (TPA) above `breakpoint` throttle."""

    rate: float = 0.0  # 0.0 disables TPA; e.g. 0.25 attenuates up to 25% at full throttle
    breakpoint: float = 0.65  # normalized throttle [0, 1] above which attenuation begins
    mode: Literal["D", "PD"] = "D"

    def __post_init__(self) -> None:
        if not (0.0 <= self.rate <= 0.95):
            raise ValueError(f"TPA rate must be in [0.0, 0.95], got {self.rate!r}.")
        if not (0.0 <= self.breakpoint < 1.0):
            raise ValueError(f"TPA breakpoint must be in [0.0, 1.0), got {self.breakpoint!r}.")

    def attenuation_factor(self, throttle: float) -> float:
        """Return multiplier in `[1 - rate, 1.0]` applied at normalized `throttle` in `[0, 1]`."""
        if self.rate <= 0.0:
            return 1.0
        thr = max(0.0, min(1.0, float(throttle)))
        if thr <= self.breakpoint:
            return 1.0
        frac = (thr - self.breakpoint) / (1.0 - self.breakpoint)
        return max(0.05, 1.0 - self.rate * frac)


@dataclass(frozen=True)
class ControllerOutput:
    """Full per-tick controller command and diagnostic telemetry."""

    motor_commands: NDArray[np.float64]  # shape (4,) in [0, 1]
    rc_command: NormalizedRCCommand
    rate_setpoint_rad_s: NDArray[np.float64]
    filtered_gyro_rad_s: NDArray[np.float64]
    rate_error_rad_s: NDArray[np.float64]
    p_term: NDArray[np.float64]
    i_term: NDArray[np.float64]
    d_term: NDArray[np.float64]
    f_term: NDArray[np.float64]
    axis_command: NDArray[np.float64]
    mixer: MixerOutput
    arming_state: ArmingState = ArmingState.ARMED
    tpa_factor: float = 1.0


@dataclass(frozen=True)
class BetaflightInspiredControllerConfig:
    """Complete parameter bundle for `BetaflightInspiredController`."""

    controller_loop_hz: float = 4000.0
    controller_loop_status: ProvenanceStatus = ProvenanceStatus.DERIVED_ASSUMED
    gains: RatePIDGains = field(
        default_factory=lambda: RatePIDGains(
            kp=(0.015, 0.020, 0.080),
            ki=(0.025, 0.030, 0.200),
            kd=(0.00020, 0.00025, 0.0),
            kf=(0.0, 0.0, 0.0),
        )
    )
    rc_input: RCInputConfig = field(default_factory=RCInputConfig)
    rates: RateProfile = field(default_factory=RateProfile)
    filters: ControllerFilterConfig = field(default_factory=ControllerFilterConfig)
    anti_windup: AntiWindupConfig = field(default_factory=AntiWindupConfig)
    feedforward: FeedforwardConfig = field(default_factory=FeedforwardConfig)
    mixer: MixerConfig = field(default_factory=MixerConfig)
    tpa: TPAConfig = field(default_factory=TPAConfig)
    axis_output_limit: tuple[float, float, float] = (0.8, 0.8, 0.6)

    @classmethod
    def from_configs(
        cls,
        vehicle_cfg: VehicleConfig,
        ctrl_cfg: ControllerConfig,
        *,
        rates: RateProfile | None = None,
        filters: ControllerFilterConfig | None = None,
        mixer: MixerConfig | None = None,
    ) -> BetaflightInspiredControllerConfig:
        """Construct controller config using per-vehicle `controller_loop_hz` and YAML tuning."""
        loop_param = vehicle_cfg.flight_controller.controller_loop_hz
        assert loop_param.value is not None
        gains = RatePIDGains.from_controller_config(ctrl_cfg)
        rc_cfg = RCInputConfig(
            min_us=ctrl_cfg.rc_input.min_us,
            center_us=ctrl_cfg.rc_input.center_us,
            max_us=ctrl_cfg.rc_input.max_us,
        )
        yaml_rates = RateProfile(
            roll=ActualAxisRates(
                ctrl_cfg.rates.roll_center_deg_s,
                ctrl_cfg.rates.roll_max_deg_s,
                ctrl_cfg.rates.roll_expo,
            ),
            pitch=ActualAxisRates(
                ctrl_cfg.rates.pitch_center_deg_s,
                ctrl_cfg.rates.pitch_max_deg_s,
                ctrl_cfg.rates.pitch_expo,
            ),
            yaw=ActualAxisRates(
                ctrl_cfg.rates.yaw_center_deg_s,
                ctrl_cfg.rates.yaw_max_deg_s,
                ctrl_cfg.rates.yaw_expo,
            ),
        )
        yaml_filters = ControllerFilterConfig(
            gyro_pt1_cutoff_hz=ctrl_cfg.filters.gyro_pt1_cutoff_hz,
            gyro_biquad_cutoff_hz=ctrl_cfg.filters.gyro_biquad_cutoff_hz,
            gyro_notch_center_hz=ctrl_cfg.filters.gyro_notch_center_hz,
            gyro_notch_q=ctrl_cfg.filters.gyro_notch_q,
            dterm_pt1_cutoff_hz=ctrl_cfg.filters.dterm_pt1_cutoff_hz,
            dterm_biquad_cutoff_hz=ctrl_cfg.filters.dterm_biquad_cutoff_hz,
        )
        yaml_mixer = MixerConfig(
            idle_command=ctrl_cfg.mixer.idle_command,
            max_command=ctrl_cfg.mixer.max_command,
            airmode=ctrl_cfg.mixer.airmode,
        )
        return cls(
            controller_loop_hz=float(loop_param.value),
            controller_loop_status=loop_param.status,
            gains=gains,
            rc_input=rc_cfg,
            rates=rates or yaml_rates,
            filters=filters or yaml_filters,
            mixer=mixer or yaml_mixer,
        )


class BetaflightInspiredController:
    """In-project Python ACRO/rate flight controller inspired by Betaflight.

    Explicitly NOT original Betaflight firmware (`is_bit_exact_betaflight = False`).
    """

    implementation_label: Literal["betaflight-inspired"] = "betaflight-inspired"
    is_bit_exact_betaflight: Literal[False] = False

    def __init__(
        self,
        layout: QuadXMotorLayout,
        config: BetaflightInspiredControllerConfig | None = None,
    ) -> None:
        self.layout = layout
        self.config = config or BetaflightInspiredControllerConfig()
        if self.config.controller_loop_hz <= 0.0:
            raise ValueError("controller_loop_hz must be positive.")

        self.dt_s: float = 1.0 / self.config.controller_loop_hz
        self._kp = np.array(self.config.gains.kp, dtype=np.float64)
        self._ki = np.array(self.config.gains.ki, dtype=np.float64)
        self._kd = np.array(self.config.gains.kd, dtype=np.float64)
        self._axis_limit = np.array(self.config.axis_output_limit, dtype=np.float64)

        self._gyro_filter = ThreeAxisFilterChain.from_cutoff_spec(
            sample_rate_hz=self.config.controller_loop_hz,
            pt1_cutoff_hz=self.config.filters.gyro_pt1_cutoff_hz,
            biquad_cutoff_hz=self.config.filters.gyro_biquad_cutoff_hz,
            notch_center_hz=self.config.filters.gyro_notch_center_hz,
            notch_q=self.config.filters.gyro_notch_q,
        )
        self._dterm_filter = ThreeAxisFilterChain.from_cutoff_spec(
            sample_rate_hz=self.config.controller_loop_hz,
            pt1_cutoff_hz=self.config.filters.dterm_pt1_cutoff_hz,
            biquad_cutoff_hz=self.config.filters.dterm_biquad_cutoff_hz,
        )
        self._integrator = RateAntiWindupIntegrator(self.config.anti_windup)
        ff_cfg = FeedforwardConfig(
            kf=self.config.gains.kf if any(self.config.gains.kf) else self.config.feedforward.kf,
            smoothing_cutoff_hz=self.config.feedforward.smoothing_cutoff_hz,
            output_limit=self.config.feedforward.output_limit,
        )
        self._feedforward = FeedforwardTerm(ff_cfg, sample_rate_hz=self.config.controller_loop_hz)
        self._mixer = QuadXMotorMixer(layout, config=self.config.mixer)

        self._kp_t = tuple(self._kp.tolist())
        self._ki_t = tuple(self._ki.tolist())
        self._kd_t = tuple(self._kd.tolist())
        self._axis_limit_t = tuple(self._axis_limit.tolist())
        self._has_feedforward = any(ff_cfg.kf)

        # A command is normally held across dozens of controller ticks: memoize its mapping.
        self._memo_action: tuple[float, ...] | None = None
        self._memo_action_cmd: NormalizedRCCommand | None = None
        self._memo_cmd: NormalizedRCCommand | None = None
        self._memo_setpoint: tuple[float, ...] = (0.0, 0.0, 0.0)

        self._prev_filtered_gyro: list[float] | None = None
        self._prev_saturated: bool = False
        self._arming_state: ArmingState = ArmingState.DISARMED

    @property
    def arming_state(self) -> ArmingState:
        """Current FC arming/failsafe state (`DISARMED`, `ARMED`, or `FAILSAFE`)."""
        return self._arming_state

    def reset(self, initial_gyro_rad_s: ArrayLike = (0.0, 0.0, 0.0)) -> None:
        """Reset all filters, integrator, derivative memory, and saturation flags."""
        g0 = np.asarray(initial_gyro_rad_s, dtype=np.float64)
        self._gyro_filter.reset(g0)
        self._dterm_filter.reset((0.0, 0.0, 0.0))
        self._integrator.reset()
        self._feedforward.reset(None)
        self._prev_filtered_gyro = None
        self._prev_saturated = False
        self._arming_state = ArmingState.DISARMED

    def step_rc_command(
        self,
        rc_cmd: NormalizedRCCommand,
        gyro_b_rad_s: ArrayLike,
        *,
        armed: bool = True,
        failsafe_active: bool = False,
        dt_s: float | None = None,
    ) -> ControllerOutput:
        """Run one rate-controller update tick from a `NormalizedRCCommand` and gyro reading."""
        step_dt = self.dt_s if dt_s is None else float(dt_s)
        if step_dt <= 0.0:
            raise ValueError(f"dt_s must be positive, got {step_dt!r}.")

        gyro_raw = np.asarray(gyro_b_rad_s, dtype=np.float64)
        if gyro_raw.shape != (3,):
            raise ValueError(f"gyro_b_rad_s must have shape (3,), got {gyro_raw.shape}.")

        if rc_cmd is not self._memo_cmd:
            self._memo_setpoint = tuple(self.config.rates.map_command_rad_s(rc_cmd).tolist())
            self._memo_cmd = rc_cmd
        sp = self._memo_setpoint
        gyro = self._gyro_filter.apply_scalars(gyro_raw.tolist())
        err = (sp[0] - gyro[0], sp[1] - gyro[1], sp[2] - gyro[2])
        setpoint = np.array(sp, dtype=np.float64)
        filtered_gyro = np.array(gyro, dtype=np.float64)
        error = np.array(err, dtype=np.float64)

        if failsafe_active or (not armed):
            self._arming_state = ArmingState.FAILSAFE if failsafe_active else ArmingState.DISARMED
            self._integrator.reset()
            self._feedforward.reset(setpoint)
            self._prev_filtered_gyro = gyro
            self._prev_saturated = False
            zeros3 = np.zeros(3, dtype=np.float64)
            # Safe drop failsafe: motors cut to zero (Addendum Section 9.2 — no fake position hold)
            mixer_out = self._mixer.mix(0.0, zeros3, armed=False)
            return ControllerOutput(
                motor_commands=mixer_out.motor_commands,
                rc_command=rc_cmd,
                rate_setpoint_rad_s=setpoint,
                filtered_gyro_rad_s=filtered_gyro,
                rate_error_rad_s=error,
                p_term=zeros3,
                i_term=zeros3.copy(),
                d_term=zeros3.copy(),
                f_term=zeros3.copy(),
                axis_command=zeros3.copy(),
                mixer=mixer_out,
                arming_state=self._arming_state,
                tpa_factor=1.0,
            )

        self._arming_state = ArmingState.ARMED
        tpa_factor = self.config.tpa.attenuation_factor(rc_cmd.throttle)
        p_scale = tpa_factor if self.config.tpa.mode == "PD" else 1.0

        kp, kd, lim = self._kp_t, self._kd_t, self._axis_limit_t
        p_out = [kp[i] * p_scale * err[i] for i in range(3)]
        i_term = self._integrator.update(
            err,
            self._ki_t,
            step_dt,
            throttle=rc_cmd.throttle,
            armed=armed,
            airmode=self.config.mixer.airmode,
            mixer_saturated=self._prev_saturated,
        )

        # Derivative-on-measurement: -kd * d(filtered_gyro)/dt (no derivative kick on setpoint step)
        prev = self._prev_filtered_gyro
        if prev is None:
            raw_d_meas = [0.0, 0.0, 0.0]
        else:
            raw_d_meas = [(g - g0) / step_dt for g, g0 in zip(gyro, prev)]
        self._prev_filtered_gyro = gyro

        d_meas = self._dterm_filter.apply_scalars(raw_d_meas)
        d_out = [-(kd[i] * tpa_factor) * d_meas[i] for i in range(3)]

        if self._has_feedforward:
            f_term = self._feedforward.update(setpoint, step_dt)
        else:
            f_term = np.zeros(3, dtype=np.float64)

        axis_out = [
            min(max(p + i + d + f, -m), m)
            for p, i, d, f, m in zip(p_out, i_term.tolist(), d_out, f_term.tolist(), lim)
        ]
        p_term = np.array(p_out, dtype=np.float64)
        d_term = np.array(d_out, dtype=np.float64)
        axis_cmd = np.array(axis_out, dtype=np.float64)
        mixer_out = self._mixer.mix(rc_cmd.throttle, axis_out, armed=armed)
        self._prev_saturated = mixer_out.is_saturated

        return ControllerOutput(
            motor_commands=mixer_out.motor_commands,
            rc_command=rc_cmd,
            rate_setpoint_rad_s=setpoint,
            filtered_gyro_rad_s=filtered_gyro,
            rate_error_rad_s=error,
            p_term=p_term,
            i_term=i_term,
            d_term=d_term,
            f_term=f_term,
            axis_command=axis_cmd,
            mixer=mixer_out,
            arming_state=self._arming_state,
            tpa_factor=tpa_factor,
        )

    def step_action_box(
        self,
        action: ArrayLike,
        gyro_b_rad_s: ArrayLike,
        *,
        armed: bool = True,
        failsafe_active: bool = False,
        dt_s: float | None = None,
    ) -> ControllerOutput:
        """Run one controller tick directly from a uniform `Box[-1, 1]` 4-channel action."""
        key = tuple(np.asarray(action, dtype=np.float64).tolist())
        if key != self._memo_action or self._memo_action_cmd is None:
            self._memo_action_cmd = action_box_to_rc_command(key, config=self.config.rc_input)
            self._memo_action = key
        rc_cmd = self._memo_action_cmd
        return self.step_rc_command(
            rc_cmd,
            gyro_b_rad_s,
            armed=armed,
            failsafe_active=failsafe_active,
            dt_s=dt_s,
        )
