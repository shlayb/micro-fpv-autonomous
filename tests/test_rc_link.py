"""Tests for Virtual RC/ELRS link, 11-bit quantization, rate separation, and failsafe (Addendum V5, §23)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from air65sim.communication.common import LinkImpairmentConfig
from air65sim.communication.rc import (
    RCChannelMappingConfig,
    RCFailsafeConfig,
    VirtualRCLink,
    VirtualRCLinkConfig,
    VirtualRCReceiver,
    VirtualRCReceiverConfig,
    VirtualRCTransmitter,
    VirtualRCTransmitterConfig,
    action_box_to_quantized_rc_us,
    rc_pulses_to_fc_command,
)
from air65sim.controller.pid import ArmingState
from air65sim.core import RigidBodyState, SimEventType, SimulationCore
from air65sim.rl.action_adapter import RLActionAdapter

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_rc_channel_mapping_min_mid_max_non_negative_throttle_and_11bit_quantization() -> None:
    cfg = RCChannelMappingConfig(channel_resolution_bits=11)

    pw_min = action_box_to_quantized_rc_us([-1.0, -1.0, -1.0, -1.0], cfg)
    pw_mid = action_box_to_quantized_rc_us([0.0, 0.0, 0.0, 0.0], cfg)
    pw_max = action_box_to_quantized_rc_us([1.0, 1.0, 1.0, 1.0], cfg)

    assert pw_min.roll_us == pytest.approx(1000.0)
    assert pw_min.throttle_us == pytest.approx(1000.0)
    assert pw_max.roll_us == pytest.approx(2000.0)
    assert pw_max.throttle_us == pytest.approx(2000.0)
    # 11-bit quantization step on 1000 us span is 1000 / 2047 ~= 0.4885 us -> center within 0.25 us
    assert abs(pw_mid.roll_us - 1500.0) <= 0.30

    cmd_min = rc_pulses_to_fc_command(pw_min, cfg)
    cmd_mid = rc_pulses_to_fc_command(pw_mid, cfg)
    cmd_max = rc_pulses_to_fc_command(pw_max, cfg)
    assert cmd_min.throttle == pytest.approx(0.0)
    assert cmd_mid.throttle == pytest.approx(0.5, abs=1e-3)
    assert cmd_max.throttle == pytest.approx(1.0)
    assert cmd_min.roll == pytest.approx(-1.0)
    assert cmd_max.roll == pytest.approx(1.0)


def test_rc_link_rate_independent_from_policy_rate_with_zoh_and_impairments() -> None:
    link = VirtualRCLink(
        VirtualRCLinkConfig(
            impairment=LinkImpairmentConfig(
                latency_ms=10.0,
                jitter_ms=2.0,
                packet_loss_probability=0.10,
                seed=555,
            )
        )
    )
    tx = VirtualRCTransmitter(link, VirtualRCTransmitterConfig(update_rate_hz=100.0))
    rx = VirtualRCReceiver(link, VirtualRCReceiverConfig(failsafe=RCFailsafeConfig(timeout_ms=100.0)))
    adapter = RLActionAdapter(tx)

    # Policy updates at 20 Hz (every 50 ms), while TX transmits ZOH packets at 100 Hz (every 10 ms)
    for k in range(101):  # 0.00 s .. 1.00 s in 10 ms steps
        t = k * 0.010
        if k % 5 == 0:  # 20 Hz policy update
            adapter.apply_policy_action([0.1, -0.1, 0.0, -0.35], armed=True)
        tx.step(t)
        out = rx.poll(t)

    # 101 packets transmitted at 100 Hz over [0.0, 1.0] s despite only 21 policy updates!
    assert tx.packets_transmitted == 101
    stats = link.statistics()
    assert stats.sent_count == 101
    assert stats.dropped_loss_count > 0
    assert stats.delivered_count > 80
    assert out.armed is True
    assert out.failsafe_active is False


def test_rc_timeout_triggers_fc_drop_motors_failsafe_and_clean_reconnect() -> None:
    link = VirtualRCLink()
    tx = VirtualRCTransmitter(link, VirtualRCTransmitterConfig(update_rate_hz=100.0))
    rx = VirtualRCReceiver(
        link,
        VirtualRCReceiverConfig(
            failsafe=RCFailsafeConfig(timeout_ms=100.0, require_valid_packets_to_clear=2)
        ),
    )
    adapter = RLActionAdapter(tx)
    sim = SimulationCore.from_project_configs(
        PROJECT_ROOT, high_fidelity=True, seed=12, record_flight_log=False
    )
    sim.reset(initial_state=RigidBodyState.zeros(position_w=(0.0, 0.0, 1.2)), seed=12)

    # Active flying for 0.05 s
    adapter.apply_policy_action([0.0, 0.0, 0.0, -0.30], armed=True)
    for k in range(5):
        t = k * 0.01
        tx.step(t)
        rx_out = rx.poll(t)
        res = sim.step_rc_command(
            rx_out.rc_command, duration_s=0.01, armed=rx_out.armed, failsafe_active=rx_out.failsafe_active
        )
    assert res.controller_output is not None
    assert res.controller_output.arming_state is ArmingState.ARMED
    assert float(np.mean(res.controller_output.motor_commands)) > 0.25

    # Cut RC link for 0.15 s (> 100 ms timeout) -> MUST enter FAILSAFE & drop motors to 0.0!
    link.disconnect()
    entered_event = False
    for k in range(5, 21):
        t = k * 0.01
        tx.step(t)
        rx_out = rx.poll(t)
        res = sim.step_rc_command(
            rx_out.rc_command, duration_s=0.01, armed=rx_out.armed, failsafe_active=rx_out.failsafe_active
        )
        if any(e.event_type is SimEventType.RC_FAILSAFE_ENTERED for e in res.events):
            entered_event = True

    assert rx_out.failsafe_active is True
    assert rx_out.rc_command.throttle == pytest.approx(0.0)
    assert entered_event is True
    assert res.controller_output is not None
    assert res.controller_output.arming_state is ArmingState.FAILSAFE
    assert np.allclose(res.controller_output.motor_commands, 0.0)

    # Reconnect link -> 2 valid packets clear failsafe cleanly
    link.reconnect()
    for k in range(21, 25):
        t = k * 0.01
        tx.step(t)
        rx_out = rx.poll(t)
    assert rx_out.failsafe_active is False
    assert rx_out.armed is True
