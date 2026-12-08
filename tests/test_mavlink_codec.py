"""Unit tests for MAVLink 2 byte-level serialization, parsing, and identity (Addendum V1, §20)."""

from __future__ import annotations

import numpy as np
import pytest
from pymavlink.dialects.v20 import common as mavlink2

from air65sim.communication.mavlink import (
    FCTelemetrySnapshot,
    MAVLinkCodec,
    build_attitude_message,
    build_battery_status_message,
    build_heartbeat_message,
    build_rc_channels_raw_message,
    build_sys_status_message,
)
from air65sim.controller.pid import ArmingState
from air65sim.controller.rc_input import RCPulseWidths
from air65sim.physics.quaternion import quat_from_euler_xyz


def test_mavlink2_attitude_and_heartbeat_byte_roundtrip() -> None:
    tx = MAVLinkCodec(system_id=1, component_id=1, protocol_version=2)
    rx = MAVLinkCodec()

    q_est = quat_from_euler_xyz(0.15, -0.22, 0.85)
    fc = FCTelemetrySnapshot(
        sim_time_s=1.250,
        estimated_quaternion_wb=q_est,
        estimated_angular_rate_b_rad_s=np.array([1.2, -0.8, 0.35], dtype=np.float64),
        arming_state=ArmingState.ARMED,
        battery_voltage_v=4.12,
        battery_current_a=5.40,
        battery_soc=0.88,
        rc_pulse_widths=RCPulseWidths(roll_us=1520.0, pitch_us=1480.0, yaw_us=1500.0, throttle_us=1310.0),
        rc_rssi_u8=210,
    )

    # Encode ATTITUDE -> real MAVLink 2 wire bytes (0xFD magic)
    att_bytes = tx.pack_message(build_attitude_message(tx.encoder, fc))
    assert isinstance(att_bytes, bytes)
    assert att_bytes[0] == 0xFD

    decoded_att = rx.parse_bytes(att_bytes)
    assert len(decoded_att) == 1
    m = decoded_att[0]
    assert m.msg_type == "ATTITUDE"
    assert m.msg_id == 30
    assert m.protocol_version == 2
    assert m.fields["time_boot_ms"] == 1250
    assert m.fields["roll"] == pytest.approx(0.15, abs=1e-5)
    assert m.fields["pitch"] == pytest.approx(-0.22, abs=1e-5)
    assert m.fields["yaw"] == pytest.approx(0.85, abs=1e-5)
    assert m.fields["rollspeed"] == pytest.approx(1.2, abs=1e-5)
    assert m.fields["pitchspeed"] == pytest.approx(-0.8, abs=1e-5)
    assert m.fields["yawspeed"] == pytest.approx(0.35, abs=1e-5)

    # Honest HEARTBEAT identity (MAV_TYPE_QUADROTOR + MAV_AUTOPILOT_GENERIC, never PX4/ArduPilot)
    hb_bytes = tx.pack_message(build_heartbeat_message(tx.encoder, fc))
    hb = rx.parse_bytes(hb_bytes)[0]
    assert hb.msg_type == "HEARTBEAT"
    assert hb.fields["type"] == mavlink2.MAV_TYPE_QUADROTOR
    assert hb.fields["autopilot"] == mavlink2.MAV_AUTOPILOT_GENERIC
    assert bool(hb.fields["base_mode"] & mavlink2.MAV_MODE_FLAG_SAFETY_ARMED) is True
    assert hb.fields["system_status"] == mavlink2.MAV_STATE_ACTIVE

    # RC_CHANNELS_RAW carries RC input pulse widths, NOT motor outputs
    rc_bytes = tx.pack_message(build_rc_channels_raw_message(tx.encoder, fc))
    rc_m = rx.parse_bytes(rc_bytes)[0]
    assert rc_m.msg_type == "RC_CHANNELS_RAW"
    assert rc_m.fields["chan1_raw"] == 1520
    assert rc_m.fields["chan2_raw"] == 1480
    assert rc_m.fields["chan3_raw"] == 1310
    assert rc_m.fields["chan4_raw"] == 1500
    assert rc_m.fields["chan5_raw"] == 65535

    # BATTERY_STATUS & SYS_STATUS encode voltage [mV] and current [cA]
    batt_m = rx.parse_bytes(tx.pack_message(build_battery_status_message(tx.encoder, fc)))[0]
    assert batt_m.fields["voltages"][0] == 4120
    assert batt_m.fields["voltages"][1] == 65535
    assert batt_m.fields["current_battery"] == 540
    assert batt_m.fields["battery_remaining"] == 88

    sys_m = rx.parse_bytes(tx.pack_message(build_sys_status_message(tx.encoder, fc)))[0]
    assert sys_m.fields["voltage_battery"] == 4120


def test_mavlink_parser_rejects_corrupted_crc_bytes() -> None:
    tx = MAVLinkCodec()
    rx = MAVLinkCodec()
    fc = FCTelemetrySnapshot(
        sim_time_s=0.1,
        estimated_quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
        estimated_angular_rate_b_rad_s=np.zeros(3),
        arming_state=ArmingState.DISARMED,
    )
    valid = bytearray(tx.pack_message(build_attitude_message(tx.encoder, fc)))
    valid[-1] ^= 0xFF  # corrupt CRC byte
    parsed = rx.parse_bytes(bytes(valid))
    assert parsed == []
    assert rx.parse_error_count >= 1
