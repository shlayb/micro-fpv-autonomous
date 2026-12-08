"""Flight telemetry recording and deterministic replay serialization (Phase 4).

Implements FR-016 and PRD Section 13 ("Physics state harus dapat direkam dan
diputar ulang"): captures timestamped ground-truth rigid-body state, virtual
sensor observations, RC/RL actions, and motor commands, and supports lossless
JSONL save/load for offline replay and calibration analysis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from air65sim.core.state import BatteryState, RigidBodyState

if TYPE_CHECKING:
    from air65sim.controller.pid import ControllerOutput
    from air65sim.sensors.imu import SensorObservation


@dataclass(frozen=True)
class FlightLogFrame:
    """Single telemetry snapshot suitable for logging, replay, and plotting."""

    time_s: float
    position_w: tuple[float, float, float]
    velocity_w: tuple[float, float, float]
    quaternion_wb: tuple[float, float, float, float]
    omega_b: tuple[float, float, float]
    motor_commands: tuple[float, float, float, float]
    motor_thrust_n: tuple[float, float, float, float]
    motor_omega_rad_s: tuple[float, float, float, float]
    gyro_meas_rad_s: tuple[float, float, float]
    accel_meas_m_s2: tuple[float, float, float]
    est_quaternion_wb: tuple[float, float, float, float]
    action_box: tuple[float, float, float, float]
    battery_soc: float
    battery_voltage_v: float
    battery_current_a: float
    mixer_saturated: bool

    @classmethod
    def from_step(
        cls,
        *,
        state: RigidBodyState,
        sensor_obs: SensorObservation,
        action_box: np.ndarray,
        ctrl_out: ControllerOutput | None,
    ) -> FlightLogFrame:
        motor_cmds = (
            tuple(float(v) for v in ctrl_out.motor_commands)
            if ctrl_out is not None
            else (0.0, 0.0, 0.0, 0.0)
        )
        saturated = bool(ctrl_out.mixer.is_saturated) if ctrl_out is not None else False
        return cls(
            time_s=state.time_s,
            position_w=(float(state.position_w[0]), float(state.position_w[1]), float(state.position_w[2])),
            velocity_w=(float(state.velocity_w[0]), float(state.velocity_w[1]), float(state.velocity_w[2])),
            quaternion_wb=(
                float(state.quaternion_wb[0]),
                float(state.quaternion_wb[1]),
                float(state.quaternion_wb[2]),
                float(state.quaternion_wb[3]),
            ),
            omega_b=(float(state.omega_b[0]), float(state.omega_b[1]), float(state.omega_b[2])),
            motor_commands=motor_cmds,  # type: ignore[arg-type]
            motor_thrust_n=(
                float(state.motor_thrust_n[0]),
                float(state.motor_thrust_n[1]),
                float(state.motor_thrust_n[2]),
                float(state.motor_thrust_n[3]),
            ),
            motor_omega_rad_s=(
                float(state.motor_omega_rad_s[0]),
                float(state.motor_omega_rad_s[1]),
                float(state.motor_omega_rad_s[2]),
                float(state.motor_omega_rad_s[3]),
            ),
            gyro_meas_rad_s=(
                float(sensor_obs.gyro_rad_s[0]),
                float(sensor_obs.gyro_rad_s[1]),
                float(sensor_obs.gyro_rad_s[2]),
            ),
            accel_meas_m_s2=(
                float(sensor_obs.accel_m_s2[0]),
                float(sensor_obs.accel_m_s2[1]),
                float(sensor_obs.accel_m_s2[2]),
            ),
            est_quaternion_wb=(
                float(sensor_obs.estimated_quaternion_wb[0]),
                float(sensor_obs.estimated_quaternion_wb[1]),
                float(sensor_obs.estimated_quaternion_wb[2]),
                float(sensor_obs.estimated_quaternion_wb[3]),
            ),
            action_box=(
                float(action_box[0]),
                float(action_box[1]),
                float(action_box[2]),
                float(action_box[3]),
            ),
            battery_soc=state.battery.soc,
            battery_voltage_v=state.battery.terminal_voltage_v,
            battery_current_a=state.battery.current_a,
            mixer_saturated=saturated,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_s": self.time_s,
            "position_w": list(self.position_w),
            "velocity_w": list(self.velocity_w),
            "quaternion_wb": list(self.quaternion_wb),
            "omega_b": list(self.omega_b),
            "motor_commands": list(self.motor_commands),
            "motor_thrust_n": list(self.motor_thrust_n),
            "motor_omega_rad_s": list(self.motor_omega_rad_s),
            "gyro_meas_rad_s": list(self.gyro_meas_rad_s),
            "accel_meas_m_s2": list(self.accel_meas_m_s2),
            "est_quaternion_wb": list(self.est_quaternion_wb),
            "action_box": list(self.action_box),
            "battery_soc": self.battery_soc,
            "battery_voltage_v": self.battery_voltage_v,
            "battery_current_a": self.battery_current_a,
            "mixer_saturated": self.mixer_saturated,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlightLogFrame:
        return cls(
            time_s=float(data["time_s"]),
            position_w=tuple(float(v) for v in data["position_w"]),  # type: ignore[arg-type]
            velocity_w=tuple(float(v) for v in data["velocity_w"]),  # type: ignore[arg-type]
            quaternion_wb=tuple(float(v) for v in data["quaternion_wb"]),  # type: ignore[arg-type]
            omega_b=tuple(float(v) for v in data["omega_b"]),  # type: ignore[arg-type]
            motor_commands=tuple(float(v) for v in data["motor_commands"]),  # type: ignore[arg-type]
            motor_thrust_n=tuple(float(v) for v in data["motor_thrust_n"]),  # type: ignore[arg-type]
            motor_omega_rad_s=tuple(float(v) for v in data["motor_omega_rad_s"]),  # type: ignore[arg-type]
            gyro_meas_rad_s=tuple(float(v) for v in data["gyro_meas_rad_s"]),  # type: ignore[arg-type]
            accel_meas_m_s2=tuple(float(v) for v in data["accel_meas_m_s2"]),  # type: ignore[arg-type]
            est_quaternion_wb=tuple(float(v) for v in data["est_quaternion_wb"]),  # type: ignore[arg-type]
            action_box=tuple(float(v) for v in data["action_box"]),  # type: ignore[arg-type]
            battery_soc=float(data["battery_soc"]),
            battery_voltage_v=float(data["battery_voltage_v"]),
            battery_current_a=float(data["battery_current_a"]),
            mixer_saturated=bool(data["mixer_saturated"]),
        )

    def to_rigid_body_state(self) -> RigidBodyState:
        """Reconstruct an immutable `RigidBodyState` snapshot for deterministic playback."""
        return RigidBodyState(
            position_w=np.array(self.position_w, dtype=np.float64),
            velocity_w=np.array(self.velocity_w, dtype=np.float64),
            quaternion_wb=np.array(self.quaternion_wb, dtype=np.float64),
            omega_b=np.array(self.omega_b, dtype=np.float64),
            time_s=self.time_s,
            motor_omega_rad_s=np.array(self.motor_omega_rad_s, dtype=np.float64),
            motor_thrust_n=np.array(self.motor_thrust_n, dtype=np.float64),
            battery=BatteryState(
                soc=self.battery_soc,
                terminal_voltage_v=self.battery_voltage_v,
                current_a=self.battery_current_a,
            ),
        )


class FlightLogRecorder:
    """In-memory telemetry buffer with JSONL export and replay loading."""

    def __init__(self) -> None:
        self._frames: list[FlightLogFrame] = []

    @property
    def frames(self) -> tuple[FlightLogFrame, ...]:
        return tuple(self._frames)

    def __len__(self) -> int:
        return len(self._frames)

    def clear(self) -> None:
        self._frames.clear()

    def record(self, frame: FlightLogFrame) -> None:
        self._frames.append(frame)

    def save_jsonl(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for frame in self._frames:
                fh.write(json.dumps(frame.to_dict()) + "\n")
        return out_path

    @classmethod
    def load_jsonl(cls, path: str | Path) -> list[FlightLogFrame]:
        in_path = Path(path)
        frames: list[FlightLogFrame] = []
        with in_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    frames.append(FlightLogFrame.from_dict(json.loads(stripped)))
        return frames
