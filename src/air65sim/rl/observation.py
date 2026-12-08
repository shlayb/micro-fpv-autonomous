"""Stage 1 RL observation builder for hover / attitude-rate stabilization (Phase 6, audited).

Implements PRD Section 20.3 Stage 1 ("controller familiarization / attitude and
rate tasks"):
- Virtual IMU gyro XYZ [rad/s] (clipped to +-40 rad/s)
- Virtual IMU accelerometer specific force XYZ [m/s^2] (clipped to +-60 m/s^2)
- Continuous 6D attitude representation derived from `sensor_obs.estimated_quaternion_wb`
  (first two columns of `R_WB`: Body +X Forward and Body +Y Left in World ENU).
  Avoids the `q / -q` quaternion sign-flip discontinuity at `yaw = +-pi` (Zhou et al., 2019).
- Hover target position error `target_pos_w - pos_w` [m] (explicit Stage 1 hover task signal)
- World linear velocity `v_w` [m/s] (explicit Stage 1 vertical/drift stabilization signal)
- Previous normalized action `[roll, pitch, yaw, throttle]` in `[-1, 1]`
- Onboard battery terminal voltage [V] (normalized `(V - 3.85) / 0.5`)

Strict boundary: never exposes future gate coordinates or raw ground-truth gyro/accel.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from numpy.typing import ArrayLike, NDArray

from air65sim.core.state import RigidBodyState
from air65sim.physics.quaternion import quat_to_rotation_matrix
from air65sim.sensors.imu import SensorObservation

STAGE1_FEATURE_NAMES: tuple[str, ...] = (
    "gyro_x_rad_s",
    "gyro_y_rad_s",
    "gyro_z_rad_s",
    "accel_x_m_s2",
    "accel_y_m_s2",
    "accel_z_m_s2",
    "est_rot_r00",
    "est_rot_r10",
    "est_rot_r20",
    "est_rot_r01",
    "est_rot_r11",
    "est_rot_r21",
    "pos_err_x_m",
    "pos_err_y_m",
    "pos_err_z_m",
    "vel_x_m_s",
    "vel_y_m_s",
    "vel_z_m_s",
    "prev_action_roll",
    "prev_action_pitch",
    "prev_action_yaw",
    "prev_action_throttle",
    "battery_v_norm",
)

_OBS_LOW = np.array(
    [
        -40.0, -40.0, -40.0,  # gyro [rad/s]
        -60.0, -60.0, -60.0,  # accel [m/s^2]
        -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,  # smooth 6D attitude (R_WB cols 0 & 1)
        -20.0, -20.0, -20.0,  # position error [m]
        -25.0, -25.0, -25.0,  # velocity [m/s]
        -1.0, -1.0, -1.0, -1.0,  # prev action
        -3.0,  # normalized battery voltage
    ],
    dtype=np.float32,
)
_OBS_HIGH = -_OBS_LOW


class Stage1HoverObservationBuilder:
    """Builds finite bounded `float32` observations for Stage 1 hover/attitude RL."""

    def __init__(self) -> None:
        self.feature_names: tuple[str, ...] = STAGE1_FEATURE_NAMES
        self.space: spaces.Box = spaces.Box(
            low=_OBS_LOW.copy(),
            high=_OBS_HIGH.copy(),
            shape=(len(STAGE1_FEATURE_NAMES),),
            dtype=np.float32,
        )

    def build(
        self,
        *,
        sensor_obs: SensorObservation,
        state: RigidBodyState,
        target_position_w: ArrayLike,
        prev_action: ArrayLike,
    ) -> NDArray[np.float32]:
        """Construct a clipped `float32` observation guaranteed to lie inside `self.space`."""
        target = np.asarray(target_position_w, dtype=np.float64)
        pos_err = target - state.position_w
        prev_act = np.asarray(prev_action, dtype=np.float64)
        batt_norm = (sensor_obs.battery_voltage_v - 3.85) / 0.50

        # Smooth 6D SO(3) attitude representation (first two columns of estimated R_WB)
        rot_est = quat_to_rotation_matrix(sensor_obs.estimated_quaternion_wb)
        rot6d = np.array(
            [
                rot_est[0, 0], rot_est[1, 0], rot_est[2, 0],
                rot_est[0, 1], rot_est[1, 1], rot_est[2, 1],
            ],
            dtype=np.float64,
        )

        raw = np.concatenate(
            (
                sensor_obs.gyro_rad_s,
                sensor_obs.accel_m_s2,
                rot6d,
                pos_err,
                state.velocity_w,
                prev_act,
                np.array([batt_norm], dtype=np.float64),
            )
        ).astype(np.float32)

        return np.clip(raw, _OBS_LOW, _OBS_HIGH)
