"""FC-to-MAVLink message builders enforcing strict provenance & zero ground-truth leakage (V1-V2).

Rules enforced (Addendum v0.3, Section 5):
- `ATTITUDE` (ID 30): built strictly from FC estimator quaternion (`estimated_quaternion_wb`
  converted to Euler XYZ radians at the boundary) and FC angular rates in `rad/s`.
- `HEARTBEAT` (ID 0): honest `MAV_TYPE_QUADROTOR` + `MAV_AUTOPILOT_GENERIC` (never pretends
  to be ArduPilot, PX4, or real Betaflight).
- `RC_CHANNELS_RAW` (ID 35): strictly RC input pulse widths [1000..2000 us], NEVER motor outputs.
- `BATTERY_STATUS` (ID 147) & `SYS_STATUS` (ID 1): from FC battery monitor snapshot only.
- NEVER fabricates GPS (`GLOBAL_POSITION_INT`) or ground-truth local position.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pymavlink.dialects.v20 import common as mavlink2

from air65sim.controller.pid import ArmingState
from air65sim.controller.rc_input import RCPulseWidths
from air65sim.physics.quaternion import quat_to_euler_xyz

_UINT16_MAX = 65535
_INT16_MAX = 32767


@dataclass(frozen=True)
class FCTelemetrySnapshot:
    """Strict FC-internal telemetry data contract permitted to leave the vehicle over MAVLink.

    Explicitly excludes ground-truth position, ground-truth velocity, ground-truth
    quaternion, and internal motor RPM/thrust.
    """

    sim_time_s: float
    estimated_quaternion_wb: NDArray[np.float64]  # scalar-first [w, x, y, z] from FC estimator
    estimated_angular_rate_b_rad_s: NDArray[np.float64]  # [p, q, r] rad/s from virtual gyro / FC
    arming_state: ArmingState
    battery_voltage_v: float | None = None
    battery_current_a: float | None = None
    battery_soc: float | None = None  # [0, 1]
    battery_temperature_c: float | None = None
    rc_pulse_widths: RCPulseWidths | None = None
    rc_rssi_u8: int = 255  # 255 = unknown / invalid per MAVLink spec; 0..254 = signal strength
    imu_healthy: bool = True

    @property
    def time_boot_ms(self) -> int:
        return max(0, int(round(self.sim_time_s * 1000.0)))


def build_heartbeat_message(encoder: mavlink2.MAVLink, fc: FCTelemetrySnapshot) -> object:
    """Build honest `HEARTBEAT` (ID 0): `MAV_TYPE_QUADROTOR` + `MAV_AUTOPILOT_GENERIC`."""
    base_mode = mavlink2.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | mavlink2.MAV_MODE_FLAG_STABILIZE_ENABLED
    if fc.arming_state is ArmingState.ARMED:
        base_mode |= mavlink2.MAV_MODE_FLAG_SAFETY_ARMED
        sys_status = mavlink2.MAV_STATE_ACTIVE
    elif fc.arming_state is ArmingState.FAILSAFE:
        sys_status = mavlink2.MAV_STATE_EMERGENCY
    else:
        sys_status = mavlink2.MAV_STATE_STANDBY

    return encoder.heartbeat_encode(
        type=mavlink2.MAV_TYPE_QUADROTOR,
        autopilot=mavlink2.MAV_AUTOPILOT_GENERIC,
        base_mode=base_mode,
        custom_mode=0,
        system_status=sys_status,
    )


def build_attitude_message(encoder: mavlink2.MAVLink, fc: FCTelemetrySnapshot) -> object:
    """Build `ATTITUDE` (ID 30) strictly from FC estimator Euler [rad] and angular rates [rad/s]."""
    roll_rad, pitch_rad, yaw_rad = quat_to_euler_xyz(fc.estimated_quaternion_wb)
    omega = fc.estimated_angular_rate_b_rad_s
    return encoder.attitude_encode(
        time_boot_ms=fc.time_boot_ms,
        roll=float(roll_rad),
        pitch=float(pitch_rad),
        yaw=float(yaw_rad),
        rollspeed=float(omega[0]),
        pitchspeed=float(omega[1]),
        yawspeed=float(omega[2]),
    )


def build_sys_status_message(encoder: mavlink2.MAVLink, fc: FCTelemetrySnapshot) -> object:
    """Build `SYS_STATUS` (ID 1) reporting only sensors actually simulated on Air65 II (IMU + RC)."""
    sensor_mask = (
        mavlink2.MAV_SYS_STATUS_SENSOR_3D_GYRO
        | mavlink2.MAV_SYS_STATUS_SENSOR_3D_ACCEL
        | mavlink2.MAV_SYS_STATUS_SENSOR_RC_RECEIVER
        | mavlink2.MAV_SYS_STATUS_SENSOR_ANGULAR_RATE_CONTROL
        | mavlink2.MAV_SYS_STATUS_SENSOR_ATTITUDE_STABILIZATION
        | mavlink2.MAV_SYS_STATUS_SENSOR_BATTERY
    )
    health_mask = sensor_mask if fc.imu_healthy else (sensor_mask & ~mavlink2.MAV_SYS_STATUS_SENSOR_3D_GYRO)

    v_mv = (
        _UINT16_MAX
        if fc.battery_voltage_v is None
        else max(0, min(65000, int(round(fc.battery_voltage_v * 1000.0))))
    )
    i_ca = (
        -1
        if fc.battery_current_a is None
        else max(-1, min(32767, int(round(fc.battery_current_a * 100.0))))
    )
    rem_pct = (
        -1
        if fc.battery_soc is None
        else max(0, min(100, int(round(fc.battery_soc * 100.0))))
    )
    return encoder.sys_status_encode(
        onboard_control_sensors_present=sensor_mask,
        onboard_control_sensors_enabled=sensor_mask,
        onboard_control_sensors_health=health_mask,
        load=0,
        voltage_battery=v_mv,
        current_battery=i_ca,
        battery_remaining=rem_pct,
        drop_rate_comm=0,
        errors_comm=0,
        errors_count1=0,
        errors_count2=0,
        errors_count3=0,
        errors_count4=0,
    )


def build_battery_status_message(encoder: mavlink2.MAVLink, fc: FCTelemetrySnapshot) -> object:
    """Build `BATTERY_STATUS` (ID 147) for 1S LiHV battery monitor (unavailable fields -> MAVLink sentinel)."""
    v_mv = (
        _UINT16_MAX
        if fc.battery_voltage_v is None
        else max(0, min(65000, int(round(fc.battery_voltage_v * 1000.0))))
    )
    voltages = [v_mv] + [_UINT16_MAX] * 9  # 1S battery -> cell 1 populated, cells 2..10 UINT16_MAX
    i_ca = (
        -1
        if fc.battery_current_a is None
        else max(-1, min(32767, int(round(fc.battery_current_a * 100.0))))
    )
    rem_pct = (
        -1
        if fc.battery_soc is None
        else max(0, min(100, int(round(fc.battery_soc * 100.0))))
    )
    temp_cdeg = (
        _INT16_MAX
        if fc.battery_temperature_c is None
        else max(-32768, min(32766, int(round(fc.battery_temperature_c * 100.0))))
    )
    return encoder.battery_status_encode(
        id=0,
        battery_function=mavlink2.MAV_BATTERY_FUNCTION_ALL,
        type=mavlink2.MAV_BATTERY_TYPE_LIPO,
        temperature=temp_cdeg,
        voltages=voltages,
        current_battery=i_ca,
        current_consumed=-1,
        energy_consumed=-1,
        battery_remaining=rem_pct,
    )


def build_rc_channels_raw_message(encoder: mavlink2.MAVLink, fc: FCTelemetrySnapshot) -> object | None:
    """Build `RC_CHANNELS_RAW` (ID 35) from RC input pulse widths (NEVER motor outputs)."""
    if fc.rc_pulse_widths is None:
        return None
    pw = fc.rc_pulse_widths
    c1 = max(0, min(65534, int(round(pw.roll_us))))
    c2 = max(0, min(65534, int(round(pw.pitch_us))))
    c3 = max(0, min(65534, int(round(pw.throttle_us))))
    c4 = max(0, min(65534, int(round(pw.yaw_us))))
    return encoder.rc_channels_raw_encode(
        time_boot_ms=fc.time_boot_ms,
        port=0,
        chan1_raw=c1,
        chan2_raw=c2,
        chan3_raw=c3,
        chan4_raw=c4,
        chan5_raw=_UINT16_MAX,
        chan6_raw=_UINT16_MAX,
        chan7_raw=_UINT16_MAX,
        chan8_raw=_UINT16_MAX,
        rssi=max(0, min(255, int(fc.rc_rssi_u8))),
    )


def build_vfr_hud_message(encoder: mavlink2.MAVLink, fc: FCTelemetrySnapshot) -> object:
    """Build optional `VFR_HUD` (ID 74) using ONLY estimated heading & RC throttle (no fake alt/airspeed)."""
    _, _, yaw_rad = quat_to_euler_xyz(fc.estimated_quaternion_wb)
    heading_deg = int(round(math.degrees(yaw_rad))) % 360
    thr_pct = 0
    if fc.rc_pulse_widths is not None:
        thr_pct = max(0, min(100, int(round((fc.rc_pulse_widths.throttle_us - 1000.0) / 10.0))))
    return encoder.vfr_hud_encode(
        airspeed=0.0,
        groundspeed=0.0,
        heading=heading_deg,
        throttle=thr_pct,
        alt=0.0,
        climb=0.0,
    )
