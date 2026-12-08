"""Phase 3 tests for the Betaflight-inspired Python ACRO/rate flight controller.

Verifies every acceptance criterion in PROMPT_AND_PRD.md (v0.2-draft), Section 29:
- RC-standard 1000-2000 us mapping on uniform Box[-1, 1] action space.
- Rate curve mapping to SI rad/s setpoints with odd symmetry and documented units.
- Configurable PT1, Biquad LPF, and Biquad Notch filters verified in DC & frequency domains.
- Integrator anti-windup clamping, saturation freeze/unwind, and disarmed reset.
- Separate, testable feedforward module.
- Quad-X motor order, torque sign agreement with Phase 2 physics (both props_in & props_out),
  and airmode saturation/desaturation.
- Explicit `betaflight-inspired` / `is_bit_exact_betaflight=False` labeling and separation
  from published Betaflight CLI values.
- End-to-end closed-loop rate step tracking check with Phase 1 propulsion + Phase 2 6-DOF plant.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from air65sim.controller import (
    ActualAxisRates,
    AntiWindupConfig,
    BetaflightInspiredController,
    BetaflightInspiredControllerConfig,
    BetaflightLegacyAxisRates,
    BiquadLowpassFilter,
    BiquadNotchFilter,
    FeedforwardConfig,
    FeedforwardTerm,
    MixerConfig,
    PT1Filter,
    QuadXMotorMixer,
    RateAntiWindupIntegrator,
    RatePIDGains,
    RateProfile,
    RCInputConfig,
    RCPulseWidths,
    action_box_to_rc_command,
    action_box_to_rc_us,
    rc_us_to_command,
)
from air65sim.core.state import RigidBodyState
from air65sim.data.provenance import ProvenanceStatus, TrackedParameter
from air65sim.data.units import deg_to_rad
from air65sim.physics import (
    PhysicsEngine,
    QuadXMotorLayout,
    StaticMotorLookup,
    aggregate_motor_wrench,
    estimate_air65_component_inertia,
)
from air65sim.utils.config import load_controller_config, load_vehicle_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_rc_standard_1000_2000_us_action_mapping() -> None:
    # Uniform Box[-1, 1]: throttle = -1 -> 1000 us -> 0.0 non-negative throttle
    cmd_zero = action_box_to_rc_command([0.0, 0.0, 0.0, -1.0])
    assert cmd_zero.raw_us == RCPulseWidths(1500.0, 1500.0, 1500.0, 1000.0)
    assert cmd_zero.roll == pytest.approx(0.0)
    assert cmd_zero.pitch == pytest.approx(0.0)
    assert cmd_zero.yaw == pytest.approx(0.0)
    assert cmd_zero.throttle == pytest.approx(0.0)

    # Mid-stick throttle = 0 -> 1500 us -> 0.5 throttle
    cmd_mid = action_box_to_rc_command([0.5, -0.5, 1.0, 0.0])
    assert cmd_mid.raw_us == RCPulseWidths(1750.0, 1250.0, 2000.0, 1500.0)
    assert cmd_mid.roll == pytest.approx(0.5)
    assert cmd_mid.pitch == pytest.approx(-0.5)
    assert cmd_mid.yaw == pytest.approx(1.0)
    assert cmd_mid.throttle == pytest.approx(0.5)

    # Full throttle = +1 -> 2000 us -> 1.0 throttle; out-of-range actions clip safely
    pulses_clip = action_box_to_rc_us([2.0, -3.0, 0.0, 1.5])
    assert pulses_clip == RCPulseWidths(2000.0, 1000.0, 1500.0, 2000.0)
    cmd_full = rc_us_to_command(pulses_clip)
    assert cmd_full.roll == 1.0
    assert cmd_full.pitch == -1.0
    assert cmd_full.throttle == 1.0

    # Deadband zeroes tiny center stick noise while preserving full-deflection reach
    cfg_db = RCInputConfig(deadband_us=10.0)
    cmd_db = rc_us_to_command(RCPulseWidths(1508.0, 1495.0, 2000.0, 1000.0), config=cfg_db)
    assert cmd_db.roll == 0.0
    assert cmd_db.pitch == 0.0
    assert cmd_db.yaw == pytest.approx(1.0)


def test_rate_curves_symmetry_endpoints_and_si_units() -> None:
    actual = ActualAxisRates(center_sensitivity_deg_s=80.0, max_rate_deg_s=720.0, expo=0.4)
    assert actual.evaluate_deg_s(0.0) == 0.0
    assert actual.evaluate_deg_s(1.0) == pytest.approx(720.0, rel=1e-12)
    assert actual.evaluate_deg_s(-1.0) == pytest.approx(-720.0, rel=1e-12)
    assert actual.evaluate_rad_s(1.0) == pytest.approx(deg_to_rad(720.0), rel=1e-12)
    assert actual.evaluate_deg_s(-0.45) == pytest.approx(-actual.evaluate_deg_s(0.45), rel=1e-12)

    # Center slope matches center_sensitivity_deg_s
    eps = 1e-5
    slope_center = actual.evaluate_deg_s(eps) / eps
    assert slope_center == pytest.approx(80.0, rel=1e-3)

    legacy = BetaflightLegacyAxisRates(rc_rate=1.0, super_rate=0.58, rc_expo=0.1)
    assert legacy.evaluate_deg_s(0.0) == 0.0
    assert legacy.evaluate_deg_s(-0.6) == pytest.approx(-legacy.evaluate_deg_s(0.6), rel=1e-12)
    assert legacy.evaluate_rad_s(1.0) == pytest.approx(deg_to_rad(200.0 / (1.0 - 0.58)), rel=1e-12)


def _measure_steady_state_gain(flt, freq_hz: float, sample_rate_hz: float) -> float:
    """Measure steady-state sinusoidal amplitude gain of a scalar filter."""
    flt.reset(0.0)
    n_samples = int(sample_rate_hz * 0.5)
    t = np.arange(n_samples, dtype=np.float64) / sample_rate_hz
    x = np.sin(2.0 * math.pi * freq_hz * t)
    y = np.array([flt.apply(float(v)) for v in x], dtype=np.float64)
    # Measure RMS ratio on second half after transient decays
    half = n_samples // 2
    return float(np.sqrt(np.mean(y[half:] ** 2)) / np.sqrt(np.mean(x[half:] ** 2)))


def test_digital_filters_dc_bypass_and_frequency_response() -> None:
    fs = 4000.0

    # Bypass when cutoff <= 0
    assert PT1Filter(0.0, fs).apply(3.14) == 3.14
    assert BiquadLowpassFilter(0.0, fs).apply(3.14) == 3.14
    assert BiquadNotchFilter(0.0, fs).apply(3.14) == 3.14

    # PT1: unity DC, ~-3 dB (0.707) at fc=200 Hz, strong attenuation at 1200 Hz
    pt1 = PT1Filter(200.0, fs)
    pt1.reset(2.5)
    assert pt1.apply(2.5) == pytest.approx(2.5, abs=1e-12)
    pt1_gain_fc = _measure_steady_state_gain(pt1, 200.0, fs)
    pt1_gain_hi = _measure_steady_state_gain(pt1, 1200.0, fs)
    assert 0.65 <= pt1_gain_fc <= 0.76
    assert pt1_gain_hi < 0.25

    # Butterworth Biquad LPF: unity DC, -3 dB at fc=200 Hz, much steeper roll-off at 800 Hz
    bq = BiquadLowpassFilter(200.0, fs)
    bq.reset(2.5)
    assert bq.apply(2.5) == pytest.approx(2.5, abs=1e-12)
    bq_gain_fc = _measure_steady_state_gain(bq, 200.0, fs)
    bq_gain_hi = _measure_steady_state_gain(bq, 800.0, fs)
    assert 0.68 <= bq_gain_fc <= 0.74
    assert bq_gain_hi < 0.08

    # Biquad Notch at 300 Hz, Q=4: passes 40 Hz, deeply attenuates 300 Hz
    notch = BiquadNotchFilter(300.0, fs, q=4.0)
    notch.reset(1.5)
    assert notch.apply(1.5) == pytest.approx(1.5, abs=1e-12)
    assert _measure_steady_state_gain(notch, 40.0, fs) > 0.95
    assert _measure_steady_state_gain(notch, 300.0, fs) < 0.03


def test_anti_windup_clamping_saturation_freeze_and_unwind() -> None:
    integrator = RateAntiWindupIntegrator(
        AntiWindupConfig(i_limit=(0.2, 0.2, 0.15), min_throttle_for_i=0.05, freeze_on_saturation=True)
    )
    ki = np.array([1.0, 1.0, 1.0])

    # Accumulates up to exact clamp
    for _ in range(100):
        i_out = integrator.update([10.0, 0.0, 0.0], ki, 0.01, throttle=0.5, armed=True)
    assert i_out[0] == pytest.approx(0.2, abs=1e-12)

    # Reset and verify saturation freezes further windup but permits unwinding
    integrator.reset()
    i1 = integrator.update([1.0, 0.0, 0.0], ki, 0.05, throttle=0.5, mixer_saturated=False)
    assert i1[0] == pytest.approx(0.05)

    # Same-sign error while saturated -> frozen
    i2 = integrator.update([1.0, 0.0, 0.0], ki, 0.05, throttle=0.5, mixer_saturated=True)
    assert i2[0] == pytest.approx(0.05)

    # Opposite-sign error while saturated -> unwinds
    i3 = integrator.update([-1.0, 0.0, 0.0], ki, 0.02, throttle=0.5, mixer_saturated=True)
    assert i3[0] == pytest.approx(0.03)

    # Disarm resets to zero
    i4 = integrator.update([5.0, 5.0, 5.0], ki, 0.05, throttle=0.5, armed=False)
    assert np.allclose(i4, [0.0, 0.0, 0.0])


def test_feedforward_module_behavior() -> None:
    ff = FeedforwardTerm(
        FeedforwardConfig(kf=(0.01, 0.01, 0.0), smoothing_cutoff_hz=0.0, output_limit=(0.2, 0.2, 0.2)),
        sample_rate_hz=1000.0,
    )
    # First tick after reset produces zero (no startup spike)
    assert np.allclose(ff.update([5.0, 0.0, 0.0], dt_s=0.001), [0.0, 0.0, 0.0])

    # Constant ramp of +10 rad/s^2 on roll -> kf * 10 = 0.10
    out = ff.update([5.01, 0.0, 0.0], dt_s=0.001)
    assert out[0] == pytest.approx(0.10, rel=1e-9)
    assert out[2] == 0.0

    # Large jump clamps cleanly to output_limit
    out_clamped = ff.update([100.0, 0.0, 0.0], dt_s=0.001)
    assert out_clamped[0] == pytest.approx(0.2)


@pytest.mark.parametrize("spin_layout", ["props_in", "props_out"])
def test_quad_x_mixer_signs_match_phase2_physics_and_desaturate(spin_layout: str) -> None:
    layout = QuadXMotorLayout.from_wheelbase_mm(65.0, spin_layout=spin_layout)  # type: ignore[arg-type]
    mixer = QuadXMotorMixer(layout, config=MixerConfig(idle_command=0.05, max_command=1.0, airmode=True))
    kq_est = TrackedParameter[float](
        value=1.0e-10,
        unit="N*m/(rad/s)^2",
        status=ProvenanceStatus.ESTIMATED,
        notes="Mixer-to-physics sign verification.",
    )

    # Convert motor commands linearly to positive thrusts & omegas for torque sign verification
    def eval_torque(axis_u: tuple[float, float, float]) -> np.ndarray:
        out = mixer.mix(0.5, axis_u, armed=True)
        assert not out.is_saturated
        thrusts = 0.2 * out.motor_commands
        omegas = 4000.0 * out.motor_commands
        return aggregate_motor_wrench(
            layout, thrusts, motor_omega_rad_s=omegas, kq_param=kq_est
        ).torque_b_n_m

    # +u_roll -> strictly +tau_x (zero pitch/yaw torque)
    t_roll = eval_torque((0.1, 0.0, 0.0))
    assert t_roll[0] > 0.0
    assert t_roll[1] == pytest.approx(0.0, abs=1e-15)
    assert t_roll[2] == pytest.approx(0.0, abs=1e-15)

    # +u_pitch -> strictly +tau_y (zero roll/yaw torque)
    t_pitch = eval_torque((0.0, 0.1, 0.0))
    assert t_pitch[0] == pytest.approx(0.0, abs=1e-15)
    assert t_pitch[1] > 0.0
    assert t_pitch[2] == pytest.approx(0.0, abs=1e-15)

    # +u_yaw -> strictly +tau_z (zero roll/pitch torque) for BOTH props_in and props_out!
    t_yaw = eval_torque((0.0, 0.0, 0.1))
    assert t_yaw[0] == pytest.approx(0.0, abs=1e-15)
    assert t_yaw[1] == pytest.approx(0.0, abs=1e-15)
    assert t_yaw[2] > 0.0

    # Upper saturation desaturates by shifting down while preserving full differential authority
    sat_hi = mixer.mix(0.95, (0.15, 0.0, 0.0), armed=True)
    assert sat_hi.is_saturated is True
    assert sat_hi.was_rescaled is False
    assert np.max(sat_hi.motor_commands) == pytest.approx(1.0)
    assert (sat_hi.motor_commands[2] - sat_hi.motor_commands[0]) == pytest.approx(0.30, abs=1e-12)

    # Lower saturation with airmode shifts up while preserving differential authority
    sat_lo = mixer.mix(0.05, (0.15, 0.0, 0.0), armed=True)
    assert sat_lo.is_saturated is True
    assert np.min(sat_lo.motor_commands) == pytest.approx(0.05)
    assert (sat_lo.motor_commands[2] - sat_lo.motor_commands[0]) == pytest.approx(0.30, abs=1e-12)

    # Extreme differential request exceeding entire span rescales proportionally into [idle, 1.0]
    sat_span = mixer.mix(0.5, (0.8, 0.8, 0.0), armed=True)
    assert sat_span.is_saturated is True
    assert sat_span.was_rescaled is True
    assert np.all(sat_span.motor_commands >= 0.05 - 1e-12)
    assert np.all(sat_span.motor_commands <= 1.0 + 1e-12)

    # Disarmed always yields zero on all 4 motors
    disarmed = mixer.mix(0.8, (0.3, -0.2, 0.1), armed=False)
    assert np.allclose(disarmed.motor_commands, [0.0, 0.0, 0.0, 0.0])


def test_controller_labels_config_loading_and_d_on_measurement() -> None:
    veh_cfg = load_vehicle_config(PROJECT_ROOT / "configs" / "vehicles" / "air65_champion.yaml")
    ctrl_cfg = load_controller_config(PROJECT_ROOT / "configs" / "controller" / "air65_champion.yaml")
    layout = QuadXMotorLayout.from_wheelbase_mm(65.0, spin_layout="props_in")

    bf_cfg = BetaflightInspiredControllerConfig.from_configs(veh_cfg, ctrl_cfg)
    assert bf_cfg.controller_loop_hz == 4000.0
    assert bf_cfg.controller_loop_status == ProvenanceStatus.DERIVED_ASSUMED

    controller = BetaflightInspiredController(layout, bf_cfg)
    assert controller.implementation_label == "betaflight-inspired"
    assert controller.is_bit_exact_betaflight is False

    # Derivative-on-measurement: sudden setpoint step with zero gyro has zero D-term spike
    out1 = controller.step_action_box([0.5, 0.0, 0.0, 0.0], gyro_b_rad_s=[0.0, 0.0, 0.0])
    assert out1.p_term[0] > 0.0
    assert out1.d_term[0] == pytest.approx(0.0, abs=1e-15)

    # Rising gyro rate produces negative (damping) D-term
    out2 = controller.step_action_box([0.5, 0.0, 0.0, 0.0], gyro_b_rad_s=[2.0, 0.0, 0.0])
    assert out2.d_term[0] < 0.0


def test_closed_loop_rate_step_tracking_with_phase1_propulsion_and_phase2_physics() -> None:
    """Verify nested-loop (4 kHz controller over 10 kHz physics) tracks a roll rate step cleanly."""
    veh_cfg = load_vehicle_config(PROJECT_ROOT / "configs" / "vehicles" / "air65_champion.yaml")
    ctrl_cfg = load_controller_config(PROJECT_ROOT / "configs" / "controller" / "air65_champion.yaml")
    props = estimate_air65_component_inertia(veh_cfg)
    layout = QuadXMotorLayout.from_wheelbase_mm(65.0, spin_layout="props_in")
    lookup = StaticMotorLookup.from_vehicle_config(veh_cfg, project_root=PROJECT_ROOT)
    kq_est = TrackedParameter[float](
        value=1.0e-10,
        unit="N*m/(rad/s)^2",
        status=ProvenanceStatus.ESTIMATED,
        notes="Closed-loop rate step check.",
    )

    bf_cfg = BetaflightInspiredControllerConfig.from_configs(
        veh_cfg,
        ctrl_cfg,
        rates=RateProfile(
            roll=ActualAxisRates(200.0, 500.0, 0.0),
            pitch=ActualAxisRates(200.0, 500.0, 0.0),
            yaw=ActualAxisRates(200.0, 400.0, 0.0),
        ),
        mixer=MixerConfig(idle_command=0.05, max_command=1.0, airmode=True),
    )
    controller = BetaflightInspiredController(layout, bf_cfg)
    engine = PhysicsEngine(props, motor_layout=layout, kq_param=kq_est)

    # Nested loop: physics at 10,000 Hz, controller at 4,000 Hz (2.5 physics steps per controller tick
    # -> exact 20,000 Hz GCD = 2 ticks ctrl : 5 ticks phys over every 0.5 ms; here run 0.15 s at 10 kHz
    # with controller firing whenever elapsed >= next_ctrl_t)
    dt_phys = 1e-4
    dt_ctrl = 1.0 / bf_cfg.controller_loop_hz
    duration_s = 0.15
    n_steps = int(round(duration_s / dt_phys))

    # Command moderate roll stick (+0.5 -> ~350 deg/s = 6.109 rad/s) at hover-ish throttle (a_thr=-0.35 -> 0.325)
    action = np.array([0.5, 0.0, 0.0, -0.35], dtype=np.float64)
    target_p_rad_s = bf_cfg.rates.roll.evaluate_rad_s(0.5)

    state = RigidBodyState.zeros(position_w=(0.0, 0.0, 2.0))
    next_ctrl_t = 0.0
    motor_cmds = np.full(4, 0.325, dtype=np.float64)

    for step_idx in range(n_steps):
        t = step_idx * dt_phys
        if t + 1e-12 >= next_ctrl_t:
            ctrl_out = controller.step_action_box(action, state.omega_b, armed=True, dt_s=dt_ctrl)
            motor_cmds = ctrl_out.motor_commands
            next_ctrl_t += dt_ctrl

        # Level-1 static lookup via isolated interim adapter (opt-in <20% ramp if low)
        thrusts = np.empty(4, dtype=np.float64)
        omegas = np.empty(4, dtype=np.float64)
        for m in range(4):
            ev = lookup.evaluate_at_motor_command(
                float(motor_cmds[m]), allow_low_throttle_extrapolation=True
            ).bench
            thrusts[m] = ev.thrust_n
            omegas[m] = ev.omega_rad_s

        state = engine.step_with_motor_thrusts(
            state, motor_thrusts_n=thrusts, motor_omega_rad_s=omegas, dt_s=dt_phys
        )

    # After 0.15 s, body roll rate should track target closely and pitch/yaw stay near zero
    assert state.omega_b[0] == pytest.approx(target_p_rad_s, rel=0.05)
    assert abs(state.omega_b[1]) < 0.2
    assert abs(state.omega_b[2]) < 0.2
