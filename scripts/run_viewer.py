"""Interactive Panda3D 3D Engineering Cockpit Viewer for BETAFPV Air65 II (Phase 5 & 6).

Runs the full headless-decoupled closed-loop simulation (`SimulationCore`:
10,000 Hz 6-DOF RK4 physics with exact event sub-stepping, 4,000 Hz
Betaflight-inspired rate PID, 8,000 Hz virtual gyro, Level-1 0702 Champion
bench propulsion, Thevenin 1S battery) while Panda3D renders read-only state
snapshots with a modern dark-glass cockpit HUD, live Mode-2 RC gimbals,
1000-2000 us pulse-width bars, and 4-motor Quad-X telemetry.

Supports live playback of trained Stable-Baselines3 PPO policies via `--policy`:
  python scripts/run_viewer.py --policy experiments/checkpoints/ppo_rate_control_champion_seed42.zip

Controls:
  [C]          Cycle camera: CHASE -> FPV_ONBOARD (115 deg + Horizon) -> GROUND_SPOTTER
  [Space]      Cycle Pilot: RL-POLICY (if loaded) / AUTO-DEMO / MANUAL Keyboard / USB REMOTE
  [W / S]      Manual Throttle Up / Down
  [A / D]      Manual Yaw Left / Right
  [Up / Down]  Manual Pitch Forward / Back
  [Left/Right] Manual Roll Left / Right
  [U]          USB remote (RC transmitter) settings and calibration
  [+ / -]      Zoom Chase camera In / Out (or Mouse Scroll)
  [H]          Toggle Cockpit HUD visibility
  [R]          Reset flight & battery
  [Esc / Q]    Quit viewer
"""

from __future__ import annotations

import argparse
import math
import pickle
import sys
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np

# Ensure src/ is importable when launched directly via `python scripts/run_viewer.py`
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from air65sim.communication.rc import action_box_to_quantized_rc_us, rc_pulses_to_fc_command
from air65sim.core import RigidBodyState, SimulationCore
from air65sim.physics.arena import DEFAULT_ARENA
from air65sim.physics.obstacles import DEFAULT_ARENA_GATES, GateCollisionChecker, GateProgressTracker
from air65sim.physics.quaternion import quat_from_euler_xyz, quat_to_euler_xyz, quat_to_rotation_matrix
from air65sim.utils.config import load_vehicle_config
from air65sim.visualization.cad_air65 import (
    AirframeModel,
    build_air65_airframe,
    split_policy_view,
)
from air65sim.visualization.hud import EngineeringCockpitHUD
from air65sim.visualization.procedural_air65 import _build_cylinder_geom
from air65sim.visualization.scene import build_engineering_arena
from air65sim.visualization.usb_remote_panel import UsbRemote, UsbRemotePanel

_USB_REMOTE_SETTINGS = _PROJECT_ROOT / "configs" / "usb_remote.local.yaml"
#: A frame never simulates more than this, so a slow computer shows slow motion.
_MAX_USB_FRAME_S = 0.04


def _auto_demo_pilot_action(state: RigidBodyState, hover_throttle_unit: float) -> np.ndarray:
    """Demo pilot issuing smooth Box[-1, 1] RC stick commands into the ACRO rate controller."""
    t = state.time_s
    roll_rad, pitch_rad, yaw_rad = quat_to_euler_xyz(state.quaternion_wb)

    # Gentle 0.9 m figure-8 flight path around the launch pad at z ~ 1.0 m
    target_x = 0.9 * math.sin(0.55 * t) if t > 0.8 else 0.0
    target_y = 0.65 * math.sin(1.10 * t) if t > 0.8 else 0.0
    target_z = 1.0 + 0.14 * math.sin(0.85 * t)

    z_err = target_z - float(state.position_w[2])
    vz = float(state.velocity_w[2])

    throttle_unit = hover_throttle_unit + 0.35 * z_err - 0.18 * vz
    throttle_unit = max(0.15, min(0.75, throttle_unit))
    a_throttle = 2.0 * throttle_unit - 1.0

    # Rotate world XY error & velocity into yaw-aligned body frame
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    ex_w = target_x - float(state.position_w[0])
    ey_w = target_y - float(state.position_w[1])
    vx_w, vy_w = float(state.velocity_w[0]), float(state.velocity_w[1])
    ex_b = cy * ex_w + sy * ey_w
    ey_b = -sy * ex_w + cy * ey_w
    vx_b = cy * vx_w + sy * vy_w
    vy_b = -sy * vx_w + cy * vy_w

    target_pitch = max(-0.24, min(0.24, 0.30 * ex_b - 0.22 * vx_b))
    target_roll = max(-0.24, min(0.24, -(0.30 * ey_b - 0.22 * vy_b)))

    a_roll = max(-0.45, min(0.45, 0.58 * (target_roll - roll_rad)))
    a_pitch = max(-0.45, min(0.45, 0.58 * (target_pitch - pitch_rad)))
    a_yaw = 0.10 if t > 1.2 else 0.0

    return np.array([a_roll, a_pitch, a_yaw, a_throttle], dtype=np.float64)


class _RLPolicyDriver:
    """Loads a saved SB3 PPO checkpoint (Stage 1 or Jalur-2 Visual+MAVLink) for live 3D playback."""

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        deterministic: bool = True,
        target_position_w: tuple[float, float, float] = (0.0, 0.0, 1.0),
        yolo_weights_path: Path | None = None,
    ) -> None:
        from collections import deque

        from gymnasium import spaces
        from stable_baselines3 import PPO

        from air65sim.communication.common import LinkImpairmentConfig
        from air65sim.communication.mavlink import (
            FCTelemetrySnapshot,
            MAVLinkCodec,
            MAVLinkPublisher,
            MAVLinkReceiver,
            MAVLinkScheduleConfig,
            VirtualMAVLinkLink,
            VirtualMAVLinkLinkConfig,
        )
        from air65sim.communication.rc import (
            RCChannelMappingConfig,
            RCFailsafeConfig,
            VirtualRCLink,
            VirtualRCLinkConfig,
            VirtualRCReceiver,
            VirtualRCReceiverConfig,
            VirtualRCTransmitter,
            VirtualRCTransmitterConfig,
        )
        from air65sim.communication.video import (
            AnalogFPVEffectsConfig,
            VirtualVideoLink,
            VirtualVideoLinkConfig,
            VirtualVideoReceiver,
            VirtualVideoTransmitter,
            VirtualVideoTransmitterConfig,
        )
        from air65sim.perception.gate_detector import (
            GateDetection,
            HSVContourGateDetector,
            YOLOGateDetector,
            draw_detection_overlay,
        )
        from air65sim.rl.action_adapter import RLActionAdapter
        from air65sim.rl.observation import Stage1HoverObservationBuilder
        from air65sim.rl.observation_adapter import ObservationAdapterConfig, RLObservationAdapter
        from air65sim.rl.visual_env import (
            TELEMETRY_FEATURE_NAMES,
            encode_gate_detection_vector,
            encode_mavlink_telemetry_vector,
            gate_detector_obs_history,
            stack_obs_history,
        )
        from air65sim.perception.state_observer import STATE_OBS_DIM

        self.checkpoint_path = checkpoint_path
        self.model = PPO.load(str(checkpoint_path), device="cpu")
        self.deterministic = bool(deterministic)
        self._encode_telem = encode_mavlink_telemetry_vector
        self._encode_det = encode_gate_detection_vector
        self._draw_overlay = draw_detection_overlay
        self._GateDetection = GateDetection
        self._FCTelemetrySnapshot = FCTelemetrySnapshot

        telem_dim = len(TELEMETRY_FEATURE_NAMES)
        obs_space = self.model.observation_space
        det_history = gate_detector_obs_history(obs_space)
        self._stack_history = stack_obs_history
        self._obs_history: Any = deque(maxlen=det_history or 1)
        if isinstance(obs_space, spaces.Dict) and "image" in obs_space.spaces:
            self.policy_kind = "visual_ecosystem"
            img_shape = obs_space.spaces["image"].shape
            assert img_shape is not None
            self.frame_stack = max(1, int(img_shape[0]) // 3)
            self.img_h = int(img_shape[1])
            self.img_w = int(img_shape[2])
            self.target_pos = np.array([0.0, 0.0, 0.60], dtype=np.float64)
            self.target_yaw_rad: float | None = math.pi / 2.0
            self.policy_dt_s = 0.05
            self.hud_label = "VISUAL-RL"
        elif det_history is not None:
            self.policy_kind = "gate_detector_240p"
            self.frame_stack = 1
            self.img_h = 240
            self.img_w = 320
            self.target_pos = np.array([0.0, 0.0, 0.60], dtype=np.float64)
            self.target_yaw_rad = math.pi / 2.0
            self.policy_dt_s = 0.05
            self.hud_label = "GATE-DET 240P"
        elif isinstance(obs_space, spaces.Box) and obs_space.shape == (STATE_OBS_DIM,):
            self.policy_kind = "state_estimate"
            self.frame_stack = 1
            self.img_h = 240
            self.img_w = 320
            self.target_pos = np.array([0.0, 0.0, 0.60], dtype=np.float64)
            self.target_yaw_rad = math.pi / 2.0
            self.policy_dt_s = 0.05
            self.hud_label = "KALMAN 240P"
        elif isinstance(obs_space, spaces.Box) and obs_space.shape == (telem_dim,):
            self.policy_kind = "telemetry_only"
            self.frame_stack = 1
            self.img_h = 240
            self.img_w = 320
            self.target_pos = np.array([0.0, 0.0, 0.60], dtype=np.float64)
            self.target_yaw_rad = math.pi / 2.0
            self.policy_dt_s = 0.05
            self.hud_label = "MAVLINK-RL"
        else:
            self.policy_kind = "stage1_privileged"
            self.frame_stack = 1
            self.img_h = 240
            self.img_w = 320
            self.target_pos = np.array(target_position_w, dtype=np.float64)
            self.target_yaw_rad = None
            self.policy_dt_s = 0.02
            self.hud_label = "RL-POLICY"

        self.gate_detector: Any = None
        self._prev_detection: Any = None
        self._earlier_detection: Any = None
        self.last_annotated_rgb: NDArray[np.uint8] | None = None
        if self.policy_kind == "gate_detector_240p":
            if yolo_weights_path is not None:
                self.gate_detector = YOLOGateDetector(yolo_weights_path)
            else:
                self.gate_detector = HSVContourGateDetector()
        #: Kalman filter of a state_estimate policy, see `attach_state_filter`.
        self._state_observer: Any = None
        self._start_xy = np.zeros(2)
        if self.policy_kind == "state_estimate":
            self.gate_detector = HSVContourGateDetector()

        self.obs_builder = Stage1HoverObservationBuilder()

        # Optional sibling VecNormalize stats file (Stage 1 or telemetry_only)
        self.obs_rms: Any = None
        self.clip_obs: float = 10.0
        vecnorm_candidate = checkpoint_path.with_name(f"{checkpoint_path.stem}_vecnormalize.pkl")
        if self.policy_kind != "visual_ecosystem" and vecnorm_candidate.is_file():
            with vecnorm_candidate.open("rb") as fh:
                vn = pickle.load(fh)
            self.obs_rms = getattr(vn, "obs_rms", None)
            self.clip_obs = float(getattr(vn, "clip_obs", 10.0))

        # Jalur-2 hardware-equivalent virtual comms (MAVLink 20 Hz + RC 100 Hz + Video)
        self._frame_buffer: Any = deque(maxlen=self.frame_stack)
        self._last_obs: Any = None
        self._last_eco_obs: dict[str, Any] | None = None
        self.land_mode: bool = False
        self.rc_link: Any = None
        self.rc_tx: Any = None
        self.rc_rx: Any = None
        self.action_adapter: Any = None
        self.mavlink_link: Any = None
        self.mavlink_pub: Any = None
        self.mavlink_rx: Any = None
        self.video_link: Any = None
        self.video_tx: Any = None
        self.video_rx: Any = None
        self.obs_adapter: Any = None
        if self.uses_ecosystem_links:
            self.rc_link = VirtualRCLink(
                VirtualRCLinkConfig(impairment=LinkImpairmentConfig(max_queue_size=64, seed=303))
            )
            self.rc_tx = VirtualRCTransmitter(
                self.rc_link,
                VirtualRCTransmitterConfig(
                    update_rate_hz=100.0, channel_mapping=RCChannelMappingConfig()
                ),
            )
            self.rc_rx = VirtualRCReceiver(
                self.rc_link,
                VirtualRCReceiverConfig(
                    channel_mapping=RCChannelMappingConfig(), failsafe=RCFailsafeConfig()
                ),
            )
            self.action_adapter = RLActionAdapter(self.rc_tx)
            self.mavlink_link = VirtualMAVLinkLink(
                VirtualMAVLinkLinkConfig(impairment=LinkImpairmentConfig(seed=101))
            )
            self.mavlink_pub = MAVLinkPublisher(
                self.mavlink_link,
                codec=MAVLinkCodec(system_id=1, component_id=1, protocol_version=2),
                schedule_config=MAVLinkScheduleConfig(),
            )
            self.mavlink_rx = MAVLinkReceiver(self.mavlink_link, stale_timeout_ms=150.0)
            uses_cam = self.uses_fpv_camera
            if uses_cam:
                self.video_link = VirtualVideoLink(
                    VirtualVideoLinkConfig(
                        impairment=LinkImpairmentConfig(
                            max_queue_size=4, drop_old_on_full=True, seed=202
                        ),
                        analog_effects=AnalogFPVEffectsConfig(enabled=False),
                    )
                )
                self.video_tx = VirtualVideoTransmitter(
                    self.video_link, VirtualVideoTransmitterConfig(capture_rate_hz=20.0)
                )
                self.video_rx = VirtualVideoReceiver(
                    self.video_link, max_queue_frames=2, drop_old_frames=True, stale_timeout_ms=100.0
                )
            self.obs_adapter = RLObservationAdapter(
                self.mavlink_rx,
                video_receiver=self.video_rx,
                config=ObservationAdapterConfig(
                    mode=("telemetry_plus_video" if uses_cam else "telemetry_only"),
                    video_shape=(self.img_h, self.img_w, 3),
                ),
            )

    @property
    def uses_ecosystem_links(self) -> bool:
        return self.uses_fpv_camera or self.policy_kind == "telemetry_only"

    @property
    def uses_fpv_camera(self) -> bool:
        return self.policy_kind in ("gate_detector_240p", "state_estimate", "visual_ecosystem")

    def attach_state_filter(self, sim: SimulationCore, camera: Any, target_laps: int) -> None:
        """Give a `state_estimate` policy the Kalman filter for this drone, camera and course."""
        if self.policy_kind != "state_estimate":
            return
        from air65sim.perception.state_estimator import AirframeModel
        from air65sim.perception.state_observer import CourseMap, StateObserver

        assert sim.motor_bank is not None
        self._state_observer = StateObserver(
            1,
            CourseMap(DEFAULT_ARENA_GATES, target_laps=target_laps),
            camera,
            AirframeModel.from_motor_bank(
                sim.motor_bank,
                mass_kg=sim.props.mass_kg,
                drag_n_per_m_s=sim.config.aerodynamics.linear_drag_b_n_per_m_s,
            ),
            dt_s=self.policy_dt_s,
        )

    def _pack_state_obs(self, eco_obs: dict[str, Any], *, reset: bool) -> np.ndarray:
        """Run the filter on what the receivers delivered and encode its state."""
        from air65sim.rl.visual_env import detection_row

        hwc = np.asarray(eco_obs["fpv_frame"], dtype=np.uint8)
        mask = self.gate_detector.color_mask(hwc)
        det = self.gate_detector.detect_mask(mask)
        self.last_annotated_rgb = self._draw_overlay(hwc, det)
        observer = self._state_observer
        telemetry = np.concatenate([eco_obs["attitude"], eco_obs["angular_rate"]])[None].astype(float)
        frame = {
            "telemetry": telemetry,
            "detection": detection_row(det)[None],
            "points": observer.pad_points([self.gate_detector.corner_points(mask)]),
            "delay_steps": np.zeros(1, dtype=np.int64),
        }
        if reset:
            # The laptop is told where the drone was put down, as with a marked launch pad
            start = np.array([[*self._start_xy, 0.0]])
            observer.reset(np.zeros(1, dtype=np.int64), position_w=start, **frame)
        else:
            pulses = self.rc_tx.held_pulses_us
            observer.update(np.array([(pulses.throttle_us - 1000.0) / 1000.0]), **frame)
        obs = observer.observe(telemetry[:, 3:], self.action_adapter.last_action[None])[0]
        if self.obs_rms is not None:
            obs = np.clip(
                (obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + 1e-8),
                -self.clip_obs,
                self.clip_obs,
            ).astype(np.float32)
        return obs

    def try_hot_reload(self, candidate_path: Path) -> bool:
        """Reload PPO weights (and optional VecNormalize) in-place if checkpoint updated on disk."""
        from stable_baselines3 import PPO

        if not candidate_path.is_file():
            return False
        try:
            stat = candidate_path.stat()
        except OSError:
            return False
        sig = (str(candidate_path.resolve()), stat.st_mtime_ns, stat.st_size)
        if getattr(self, "_loaded_sig", None) == sig:
            return False
        try:
            new_model = PPO.load(str(candidate_path), device="cpu")
        except Exception:
            # File may still be mid-write by training process; retry on next poll
            return False
        if new_model.observation_space != self.model.observation_space:
            return False
        self.model = new_model
        self.checkpoint_path = candidate_path
        self._loaded_sig = sig
        self.reload_count = getattr(self, "reload_count", 1) + 1
        if self.policy_kind != "visual_ecosystem":
            vn_cand = candidate_path.with_name(f"{candidate_path.stem}_vecnormalize.pkl")
            if vn_cand.is_file():
                try:
                    with vn_cand.open("rb") as fh:
                        vn = pickle.load(fh)
                    self.obs_rms = getattr(vn, "obs_rms", None)
                    self.clip_obs = float(getattr(vn, "clip_obs", 10.0))
                except Exception:
                    pass
        return True

    def _publish_fc_telemetry(self, sim: SimulationCore, sim_time_s: float, rc_out: Any) -> None:
        s_obs = sim.sensor_observation
        snap = self._FCTelemetrySnapshot(
            sim_time_s=sim_time_s,
            estimated_quaternion_wb=s_obs.estimated_quaternion_wb,
            estimated_angular_rate_b_rad_s=s_obs.gyro_rad_s,
            arming_state=sim.controller.arming_state,
            battery_voltage_v=s_obs.battery_voltage_v,
            battery_current_a=sim.state.battery.current_a,
            battery_soc=sim.state.battery.soc,
            rc_pulse_widths=rc_out.rc_command.raw_us if rc_out is not None else None,
            rc_rssi_u8=rc_out.rssi_u8 if rc_out is not None else 255,
            imu_healthy=True,
        )
        self.mavlink_pub.publish_due(snap)

    def reset_ecosystem(
        self,
        sim: SimulationCore,
        *,
        initial_action: np.ndarray,
        fpv_sensor: Any = None,
        seed: int = 1000,
    ) -> None:
        if not self.uses_ecosystem_links:
            return
        self.rc_link.reset(seed=303 + (seed % 10000))
        self.rc_tx.reset()
        self.rc_rx.reset()
        self.action_adapter.reset(initial_action=initial_action)
        self.mavlink_link.reset(seed=101 + (seed % 10000))
        self.mavlink_pub.reset()
        self.mavlink_rx.reset()
        if self.video_link is not None:
            self.video_link.reset(seed=202 + (seed % 10000))
            self.video_tx.reset()
            self.video_rx.reset()

        self._publish_fc_telemetry(sim, 0.0, None)
        self.mavlink_rx.poll(0.0)
        if fpv_sensor is not None and self.video_tx is not None and self.video_rx is not None:
            cam_frame = fpv_sensor.capture(sim.state.time_s)
            self.video_tx.transmit_frame(cam_frame, sim_time_s=0.0)
            self.video_rx.poll(0.0)

        self.land_mode = False
        self._start_xy = np.array(sim.state.position_w[:2], dtype=np.float64)
        eco_obs = self.obs_adapter.build_dict(sim_time_s=0.0, prev_action=initial_action)
        self._last_eco_obs = eco_obs
        self._last_obs = self._pack_ecosystem_obs(eco_obs, reset=True)

    def set_land_mode(self, enabled: bool) -> None:
        """Toggle 1-bit RACE/LAND mission command cleanly with zero 1-step lag."""
        new_val = bool(enabled)
        if new_val != self.land_mode:
            self.land_mode = new_val
            # A state_estimate policy counts its own gates and needs no command
            if self._last_eco_obs is not None and self.policy_kind != "state_estimate":
                self._last_obs = self._pack_ecosystem_obs(
                    self._last_eco_obs, reset=False, repack=True
                )

    def _pack_ecosystem_obs(
        self, eco_obs: dict[str, Any], *, reset: bool, repack: bool = False
    ) -> Any:
        """Build the policy input; `repack` rebuilds the current tick instead of adding one."""
        self._last_eco_obs = eco_obs
        if self.policy_kind == "state_estimate":
            return self._pack_state_obs(eco_obs, reset=reset)
        telem = self._encode_telem(
            eco_obs,
            target_yaw_rad=(self.target_yaw_rad if self.target_yaw_rad is not None else math.pi / 2.0),
            yaw_invariant=(self.policy_kind == "gate_detector_240p"),
            land_mode=self.land_mode,
        )
        if self.policy_kind == "telemetry_only":
            if self.obs_rms is not None:
                telem = np.clip(
                    (telem - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + 1e-8),
                    -self.clip_obs,
                    self.clip_obs,
                ).astype(np.float32)
            return telem

        hwc = np.asarray(eco_obs["fpv_frame"], dtype=np.uint8)
        if self.policy_kind == "gate_detector_240p" and self.gate_detector is not None:
            video_ok = float(eco_obs["video_valid"][0]) > 0.5
            det = self.gate_detector.detect(hwc) if video_ok else self._GateDetection.empty()
            if not repack:
                self._earlier_detection = None if reset else self._prev_detection
            prev_det = self._earlier_detection
            det_vec = self._encode_det(det, prev_det=prev_det)
            self._prev_detection = det
            self.last_annotated_rgb = self._draw_overlay(hwc, det)
            obs_vec = np.concatenate([det_vec, telem]).astype(np.float32)
            if repack and len(self._obs_history) > 0:
                self._obs_history.popleft()
            obs_vec = self._stack_history(self._obs_history, obs_vec, reset=reset)
            if self.obs_rms is not None:
                obs_vec = np.clip(
                    (obs_vec - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + 1e-8),
                    -self.clip_obs,
                    self.clip_obs,
                ).astype(np.float32)
            return obs_vec

        chw = np.transpose(hwc, (2, 0, 1)).copy()
        if reset:
            self._frame_buffer.clear()
            for _ in range(self.frame_stack):
                self._frame_buffer.append(chw)
        else:
            self._frame_buffer.append(chw)
        return {"image": np.concatenate(list(self._frame_buffer), axis=0), "telemetry": telem}

    def step_ecosystem(
        self,
        sim: SimulationCore,
        *,
        rig: Any,
        fpv_sensor: Any = None,
        max_throttle_slew_per_s: float = 1.6,
        max_roll_pitch_slew_per_s: float = 3.2,
        max_yaw_slew_per_s: float = 4.0,
    ) -> tuple[np.ndarray, Any]:
        """One 50 ms policy step at once (see `ecosystem_steps`)."""
        steps = self.ecosystem_steps(
            sim,
            rig=rig,
            fpv_sensor=fpv_sensor,
            max_throttle_slew_per_s=max_throttle_slew_per_s,
            max_roll_pitch_slew_per_s=max_roll_pitch_slew_per_s,
            max_yaw_slew_per_s=max_yaw_slew_per_s,
        )
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def ecosystem_steps(
        self,
        sim: SimulationCore,
        *,
        rig: Any,
        fpv_sensor: Any = None,
        max_throttle_slew_per_s: float = 1.6,
        max_roll_pitch_slew_per_s: float = 3.2,
        max_yaw_slew_per_s: float = 4.0,
    ) -> Generator[RigidBodyState, None, tuple[np.ndarray, Any]]:
        """Predict from MAVLink+FPV receivers and step sim strictly through Virtual RC 100 Hz.

        Yields the drone's state after each 10 ms of flight, so that the viewer can show the
        motion between two policy steps; returns `(action, last step result)` after 50 ms.
        """
        action_raw, _ = self.model.predict(self._last_obs, deterministic=self.deterministic)
        action = np.clip(np.asarray(action_raw, dtype=np.float64), -1.0, 1.0)
        # Apply identical physical RC stick slew-rate limits as VirtualEcosystemGymEnv
        prev_act = self.action_adapter.last_action
        if max_roll_pitch_slew_per_s > 0.0:
            max_drp = max_roll_pitch_slew_per_s * self.policy_dt_s
            for ch in (0, 1):
                p_ch = float(prev_act[ch])
                action[ch] = float(
                    np.clip(p_ch + np.clip(action[ch] - p_ch, -max_drp, max_drp), -1.0, 1.0)
                )
        if max_yaw_slew_per_s > 0.0:
            p_yaw = float(prev_act[2])
            max_dyaw = max_yaw_slew_per_s * self.policy_dt_s
            action[2] = float(
                np.clip(p_yaw + np.clip(action[2] - p_yaw, -max_dyaw, max_dyaw), -1.0, 1.0)
            )
        if max_throttle_slew_per_s > 0.0:
            prev_thr = float(prev_act[3])
            max_dthr = max_throttle_slew_per_s * self.policy_dt_s
            action[3] = float(
                np.clip(prev_thr + np.clip(action[3] - prev_thr, -max_dthr, max_dthr), -1.0, 1.0)
            )
        self.action_adapter.apply_policy_action(action, armed=True)

        n_sub = 5  # 5 x 10 ms = 50 ms (20 Hz policy, 100 Hz RC TX)
        sub_dt = self.policy_dt_s / n_sub
        last_step_res: Any = None
        for k in range(n_sub):
            t_before = sim.clock.time_s
            self.rc_tx.step(t_before)
            rc_out = self.rc_rx.poll(t_before)
            last_step_res = sim.step_rc_command(
                rc_out.rc_command,
                duration_s=sub_dt,
                armed=rc_out.armed,
                failsafe_active=rc_out.failsafe_active,
            )
            t_now = last_step_res.state.time_s
            self._publish_fc_telemetry(sim, t_now, rc_out)
            self.mavlink_rx.poll(t_now)
            rig.update_from_state(last_step_res.state, dt_render_s=sub_dt)
            if k < n_sub - 1:
                yield last_step_res.state

        # The 3D drone rig is up to date: capture the new FPV frame at t_end
        t_end = sim.clock.time_s
        if fpv_sensor is not None and self.video_tx is not None and self.video_rx is not None:
            cam_frame = fpv_sensor.capture(t_end)
            self.video_tx.transmit_frame(cam_frame, sim_time_s=t_end)
            self.video_rx.poll(t_end)

        eco_obs = self.obs_adapter.build_dict(
            sim_time_s=t_end, prev_action=self.action_adapter.last_action
        )
        self._last_obs = self._pack_ecosystem_obs(eco_obs, reset=False)
        return action, last_step_res

    def predict(
        self,
        *,
        state: RigidBodyState,
        sensor_obs: Any,
        prev_action: np.ndarray,
    ) -> np.ndarray:
        obs = self.obs_builder.build(
            state=state,
            sensor_obs=sensor_obs,
            target_position_w=self.target_pos,
            prev_action=prev_action,
        )
        if self.obs_rms is not None:
            obs = np.clip(
                (obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + 1e-8),
                -self.clip_obs,
                self.clip_obs,
            ).astype(np.float32)
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)


def _find_latest_checkpoint(ckpt_dir: Path) -> Path | None:
    """Return the most recently modified `.zip` checkpoint in `ckpt_dir`."""
    if not ckpt_dir.is_dir():
        return None
    zips = [
        p
        for p in ckpt_dir.glob("*.zip")
        if p.is_file() and not p.name.endswith("_tmp.zip") and not p.name.endswith(".tmp.zip")
    ]
    if not zips:
        return None
    return max(zips, key=lambda p: p.stat().st_mtime_ns)


def launch_viewer(
    *,
    vehicle: str = "air65_champion",
    width: int = 1280,
    height: int = 720,
    sim_dt_per_frame_s: float = 0.012,
    start_camera: str = "CHASE",
    policy_path: Path | None = None,
    yolo_weights_path: Path | None = None,
    watch_live: bool = False,
    deterministic: bool = True,
    episode_seconds: float = 0.0,
    target_laps: int = 1,
    high_fidelity: bool | None = None,
    seed: int = 1000,
    max_frames: int | None = None,
    screenshot_path: Path | None = None,
    offscreen: bool = False,
    airframe: AirframeModel = "cad",
    fpv_hfov_deg: float = 125.0,
    camera_tilt_override_deg: float | None = None,
    spawn_area_m: tuple[float, float, float, float] | None = None,
    realistic: bool = True,
    usb_remote: bool = False,
) -> int:
    """Launch the interactive Panda3D Engineering Cockpit window."""
    ckpt_watch_dir = _PROJECT_ROOT / "experiments" / "checkpoints"
    explicit_policy = policy_path is not None
    if policy_path is None and watch_live:
        policy_path = _find_latest_checkpoint(ckpt_watch_dir)
        if policy_path is None:
            raise FileNotFoundError(
                f"No .zip checkpoints found in {ckpt_watch_dir} to --watch yet."
            )

    # IMPORTANT (Windows CUDA): load PyTorch/SB3 BEFORE importing Panda3D to avoid
    # OpenGL/OpenMP DLL initialization conflicts with torch\lib\c10.dll (WinError 1114).
    rl_driver: _RLPolicyDriver | None = None
    if policy_path is not None:
        if not policy_path.is_file():
            raise FileNotFoundError(f"RL policy checkpoint not found: {policy_path}")
        rl_driver = _RLPolicyDriver(
            policy_path,
            deterministic=deterministic,
            yolo_weights_path=yolo_weights_path,
        )
        st = policy_path.stat()
        rl_driver._loaded_sig = (str(policy_path.resolve()), st.st_mtime_ns, st.st_size)  # type: ignore[attr-defined]
        rl_driver.reload_count = 1  # type: ignore[attr-defined]

    from direct.showbase.ShowBase import ShowBase
    from panda3d.core import (
        BitMask32,
        CardMaker,
        LPoint3f,
        PandaNode,
        SamplerState,
        Texture,
        TransparencyAttrib,
        loadPrcFileData,
    )

    effective_hf = (
        (rl_driver.uses_ecosystem_links if rl_driver is not None else False)
        if high_fidelity is None
        else bool(high_fidelity)
    )
    effective_rl_hz = (
        (1.0 / rl_driver.policy_dt_s) if rl_driver is not None else 50.0
    )

    title_suffix = f" [RL: {policy_path.name}]" if policy_path is not None else ""
    prc_lines = [
        f"win-size {width} {height}",
        f"window-title AIR65 II Champion — Python FPV Engineering Simulator{title_suffix}",
        "audio-library-name null",
        "framebuffer-multisample 1",
        "multisamples 4",
        "sync-video #t",
    ]
    if offscreen:
        prc_lines.append("window-type offscreen")
    loadPrcFileData("air65_viewer", "\n".join(prc_lines))

    veh_cfg = load_vehicle_config(_PROJECT_ROOT / "configs" / "vehicles" / f"{vehicle}.yaml")
    sim = SimulationCore.from_project_configs(
        _PROJECT_ROOT,
        vehicle_name=vehicle,
        seed=seed,
        rl_action_hz=effective_rl_hz,
        enable_ground_plane=True,
        record_flight_log=False,
        high_fidelity=effective_hf,
    )
    hover_cmd = sim.motor_lookup.estimate_hover_motor_command(
        sim.props.mass_kg, gravity_m_s2=sim.config.gravity_m_s2
    )
    hover_action_thr = float(np.clip(2.0 * hover_cmd - 1.0, -1.0, 1.0))

    # Match exact training control cadence (50 Hz for Stage 1, 20 Hz for Jalur-2 MAVLink/Visual)
    effective_sim_dt = rl_driver.policy_dt_s if rl_driver is not None else float(sim_dt_per_frame_s)
    demo_init_state = RigidBodyState.zeros(position_w=(0.0, 0.0, 0.55))

    class Air65ViewerApp(ShowBase):
        def __init__(self) -> None:
            super().__init__()
            self.disableMouse()
            self.setBackgroundColor(0.11, 0.15, 0.22, 1.0)

            self.sim = sim
            self.rl_driver = rl_driver
            self.sim_dt = effective_sim_dt
            self.hover_cmd = hover_cmd
            self.max_frames = max_frames
            self.screenshot_path = screenshot_path
            self.frame_count = 0
            self._last_wall_t = time.perf_counter()
            self._fps_ema = 60.0
            self._ep_index = 0
            self._ep_seed_base = int(seed)
            self._rl_prev_action = np.array([0.0, 0.0, 0.0, hover_action_thr], dtype=np.float64)
            self._rl_last_sensor: Any = None
            self._last_ctrl_out: Any = None
            self._rl_pause_until: float = 0.0
            self._rl_status_banner: str | None = None
            self._rl_has_lifted_off: bool = True
            self._gate_collider = GateCollisionChecker(DEFAULT_ARENA_GATES)
            self._gate_tracker = GateProgressTracker(
                DEFAULT_ARENA_GATES, loop=True, target_laps=target_laps
            )
            self._gate_flash_until: float = 0.0
            self._gate_flash_text: str = ""
            self._prev_pos_w = np.zeros(3, dtype=np.float64)
            self._prev_vel_w = np.zeros(3, dtype=np.float64)
            self._policy_step: Any = None  # policy step in progress, see `_advance_policy_step`
            self._flight_debt_s: float = 0.0
            self._watch_live: bool = bool(watch_live)
            self._watch_last_check_t: float = time.perf_counter()
            self._watch_flash_until: float = 0.0

            # Build sleek ENU test-lab arena & high-detail Air65 II rig
            # (uses scene.py's default room & gate geometry)
            self.arena_np = build_engineering_arena(self.render, enable_fog=True)
            self.rig = build_air65_airframe(
                self.render, self.sim.motor_layout, veh_cfg, airframe=airframe
            )
            policy_view_rig = self.rig
            if airframe != "procedural" and rl_driver is not None and rl_driver.uses_fpv_camera:
                # The policy keeps seeing the airframe that it was trained with
                policy_view_rig = build_air65_airframe(
                    self.render, self.sim.motor_layout, veh_cfg, airframe="procedural"
                )
                self.rig = split_policy_view(
                    self.rig,
                    policy_view_rig,
                    people_camera=self.cam.node(),
                    policy_mask=BitMask32.bit(1),
                )

            # People see the ray-traced room; the AI camera keeps the plain one it was trained in
            self.room: Any = None
            self._drone_light: Any = None
            if realistic:
                from air65sim.visualization.realistic_room import DroneLight, RealisticRoom

                policy_mask = BitMask32.bit(1)
                people_mask = PandaNode.getAllCameraMask() & ~policy_mask
                self.cam.node().setCameraMask(people_mask)
                self.arena_np.hide(people_mask)
                self.room = RealisticRoom(self.render)
                self.room.root_np.hide(policy_mask)
                self.setBackgroundColor(0.16, 0.17, 0.18, 1.0)
                shared_rig = policy_view_rig is self.rig and (
                    rl_driver is not None and rl_driver.uses_fpv_camera
                )
                if not shared_rig:
                    self._drone_light = DroneLight(self.render, self.rig.root_np)

            # Visual translucent cyan target hover ring (visible to human viewer, hidden from AI FPV camera!)
            self._target_ring_np: Any = None
            if self.rl_driver is not None:
                ring = _build_cylinder_geom(
                    "rl_hover_target_ring",
                    radius=0.14,
                    height=0.008,
                    color=(0.22, 0.85, 0.98, 0.45),
                    segments=32,
                    hollow_inner_radius=0.125,
                )
                ring_np = self.render.attachNewNode(ring)
                ring_np.setPos(
                    float(self.rl_driver.target_pos[0]),
                    float(self.rl_driver.target_pos[1]),
                    float(self.rl_driver.target_pos[2]),
                )
                ring_np.setTransparency(TransparencyAttrib.MAlpha)
                ring_np.hide(BitMask32.bit(1))
                self._target_ring_np = ring_np

            # FPV camera mount aligned to FLU +X forward, at the modeled lens if there is one
            self.fpv_mount = self.rig.root_np.attachNewNode("fpv_camera_mount")
            self.fpv_mount.setPos(*(self.rig.camera_position_m or (0.020, 0.0, 0.010)))
            mount_tilt_deg = camera_tilt_override_deg
            if mount_tilt_deg is None:
                mount_tilt_deg = self.rig.camera_tilt_deg
            if mount_tilt_deg is None:
                mount_tilt_deg = 18.0
            self.fpv_mount.setHpr(-90.0, mount_tilt_deg, 0.0)

            # Live offscreen FPV camera + Picture-in-Picture HUD preview for Jalur-2 visual/detector policies
            self._rl_fpv_backend: Any = None
            self._rl_fpv_sensor: Any = None
            self._pip_overlay_tex: Any = None
            if self.rl_driver is not None and self.rl_driver.uses_fpv_camera:
                from air65sim.sensors.camera import FPVCameraConfig, VirtualFPVCamera
                from air65sim.visualization.fpv_camera import Panda3DFPVCamera

                cam_cfg = FPVCameraConfig(
                    width=self.rl_driver.img_w,
                    height=self.rl_driver.img_h,
                    hfov_deg=fpv_hfov_deg,
                    tilt_deg=(camera_tilt_override_deg if camera_tilt_override_deg is not None else 15.0),
                    color_order="RGB",
                )
                self.rl_driver.attach_state_filter(self.sim, cam_cfg, target_laps)
                self._rl_fpv_backend = Panda3DFPVCamera(
                    graphics_engine=self.graphicsEngine,
                    graphics_pipe=self.pipe,
                    drone_root_np=policy_view_rig.root_np,
                    config=cam_cfg,
                    name="rl_eye_fpv",
                    alone=True,
                )
                # Ensure AI FPV camera never sees human debug overlays (e.g. target hover ring)
                self._rl_fpv_backend.camera_np.node().setCameraMask(BitMask32.bit(1))
                self._rl_fpv_sensor = VirtualFPVCamera(
                    self._rl_fpv_backend, noise_std_u8=0.0, seed=seed
                )
                if self.rl_driver.policy_kind in ("gate_detector_240p", "state_estimate"):
                    # Writable RGB texture displaying live green gate polygon & corner markers!
                    tex = Texture("ai_fpv_pip_overlay")
                    tex.setup2dTexture(
                        self.rl_driver.img_w,
                        self.rl_driver.img_h,
                        Texture.T_unsigned_byte,
                        Texture.F_rgb,
                    )
                    self._pip_overlay_tex = tex
                else:
                    tex = self._rl_fpv_backend._texture
                filt = SamplerState.FT_linear if self.rl_driver.img_w >= 160 else SamplerState.FT_nearest
                tex.setMagfilter(filt)
                tex.setMinfilter(filt)
                cm_bg = CardMaker("ai_fpv_pip_bg")
                cm_bg.setFrame(-0.28, 0.28, 0.54, 0.96)
                pip_bg = self.aspect2d.attachNewNode(cm_bg.generate())
                pip_bg.setColor(0.05, 0.08, 0.13, 0.90)
                pip_bg.setTransparency(TransparencyAttrib.MAlpha)
                cm_img = CardMaker("ai_fpv_pip_img")
                cm_img.setFrame(-0.265, 0.265, 0.555, 0.945)
                pip_img = self.aspect2d.attachNewNode(cm_img.generate())
                pip_img.setTexture(tex)

            # Camera state (smooth damped chase camera)
            self.camera_modes = ("CHASE", "FPV_ONBOARD", "GROUND_SPOTTER")
            self.cam_mode_idx = (
                self.camera_modes.index(start_camera) if start_camera in self.camera_modes else 0
            )
            self.chase_dist = 0.34 if self.rl_driver is not None else 0.28
            self.chase_height = 0.14 if self.rl_driver is not None else 0.13
            self._cam_pos_smooth = np.array([-self.chase_dist, -0.16, 1.14 if self.rl_driver else 0.68], dtype=np.float64)

            # Pilot modes
            self.pilot_modes = (
                ("RL-POLICY", "MANUAL PILOT", "USB REMOTE", "AUTO-DEMO")
                if self.rl_driver is not None
                else ("AUTO-DEMO", "MANUAL PILOT", "USB REMOTE")
            )
            self.pilot_mode_idx = self.pilot_modes.index("USB REMOTE") if usb_remote else 0
            self.usb = UsbRemote(self.devices, _USB_REMOTE_SETTINGS)

            # Modern aerospace cockpit HUD with live Mode-2 RC gimbals & clickable pills
            self.hud = EngineeringCockpitHUD(
                self,
                vehicle_title=veh_cfg.vehicle.name.upper(),
                physics_hz=self.sim.config.physics_hz,
                controller_hz=self.sim.config.controller_hz,
                gyro_hz=self.sim.config.imu.gyro.sample_rate_hz,
                fpv_tilt_deg=mount_tilt_deg,
                on_cycle_camera=self._cycle_camera,
                on_toggle_mode=self._toggle_mode,
                on_reset=self._reset_sim,
                on_quit=self.userExit,
                on_usb_remote=lambda: self.usb_panel.toggle(),
            )
            plain, bold = self.hud.fonts
            self.usb_panel = UsbRemotePanel(self, self.usb, plain=plain, bold=bold)
            self._apply_camera_mode()

            # Control state
            self.manual_throttle_action = hover_action_thr
            self.keys: dict[str, bool] = {
                "w": False,
                "s": False,
                "a": False,
                "d": False,
                "arrow_up": False,
                "arrow_down": False,
                "arrow_left": False,
                "arrow_right": False,
            }
            self._key_labels = {
                "w": "W",
                "s": "S",
                "a": "A",
                "d": "D",
                "arrow_up": "UP",
                "arrow_down": "DN",
                "arrow_left": "LT",
                "arrow_right": "RT",
            }

            for key in list(self.keys):
                self.accept(key, self._set_key, [key, True])
                self.accept(f"{key}-up", self._set_key, [key, False])

            self.accept("c", self._cycle_camera)
            self.accept("space", self._toggle_mode)
            self.accept("h", self.hud.toggle_visible)
            self.accept("r", self._reset_sim)
            self.accept("=", self._zoom_in)
            self.accept("+", self._zoom_in)
            self.accept("-", self._zoom_out)
            self.accept("wheel_up", self._zoom_in)
            self.accept("wheel_down", self._zoom_out)
            self.accept("u", self.usb_panel.toggle)
            self.accept("enter", self.usb_panel.next_step)
            self.accept("escape", self._escape)
            self.accept("q", self.userExit)

            gsg = self.win.getGsg()
            print(f"Graphics card in use: {gsg.getDriverRenderer()} ({gsg.getDriverVendor()})")

            self._reset_sim()
            self.usb.poll()
            if usb_remote and not self.usb.settings.calibrated:
                self.usb_panel.open()
            self.taskMgr.add(self._sim_render_task, "air65_sim_render_task")

        @property
        def current_pilot_mode(self) -> str:
            return self.pilot_modes[self.pilot_mode_idx]

        def _set_key(self, key: str, pressed: bool) -> None:
            self.keys[key] = pressed

        def _zoom_in(self) -> None:
            self.chase_dist = max(0.18, self.chase_dist - 0.05)

        def _zoom_out(self) -> None:
            self.chase_dist = min(1.80, self.chase_dist + 0.05)

        def _cycle_camera(self) -> None:
            self.cam_mode_idx = (self.cam_mode_idx + 1) % len(self.camera_modes)
            self._apply_camera_mode()

        def _apply_camera_mode(self) -> None:
            mode = self.camera_modes[self.cam_mode_idx]
            self.hud.set_camera_mode(mode)
            if mode == "FPV_ONBOARD":
                self.camera.reparentTo(self.fpv_mount)
                self.camera.setPos(0.0, 0.0, 0.0)
                self.camera.setHpr(0.0, 0.0, 0.0)
                self.camLens.setFov(115.0)
                self.camLens.setNearFar(0.015, 100.0)
            else:
                self.camera.reparentTo(self.render)
                self.camLens.setFov(62.0)
                self.camLens.setNearFar(0.02, 100.0)

        def userExit(self) -> None:
            if self.usb_panel.is_open:
                self.usb_panel.close()  # saves the settings
            super().userExit()

        def _escape(self) -> None:
            if self.usb_panel.is_open:
                self.usb_panel.close()
            else:
                self.userExit()

        def _toggle_mode(self) -> None:
            before = self.current_pilot_mode
            self.pilot_mode_idx = (self.pilot_mode_idx + 1) % len(self.pilot_modes)
            if "USB REMOTE" in (before, self.current_pilot_mode):
                self._reset_sim()  # the USB remote starts on the floor, the others in the air
                if self.current_pilot_mode == "USB REMOTE":
                    self.usb.pilot.disarm()
                    if not self.usb.settings.calibrated:
                        self.usb_panel.open()
            self._rl_pause_until = 0.0
            self._rl_status_banner = None
            self._frozen_impact_state = None
            self._policy_step = None

        def _sync_target_ring_visual(self) -> None:
            if self._target_ring_np is None or self.rl_driver is None:
                return
            if self.rl_driver.uses_ecosystem_links:
                tgt = self._gate_tracker.active_target_w()
            else:
                tgt = self.rl_driver.target_pos
            self._target_ring_np.setPos(float(tgt[0]), float(tgt[1]), float(tgt[2]))

        def _reset_sim(self) -> None:
            self._ep_index += 1
            ep_seed = self._ep_seed_base + self._ep_index - 1
            self._rl_pause_until = 0.0
            self._rl_status_banner = None
            self._frozen_impact_state = None
            self._policy_step = None
            self._flight_debt_s = 0.0
            self._gate_tracker.reset()
            self._gate_flash_until = 0.0
            self._gate_flash_text = ""
            self._sync_target_ring_visual()
            self.manual_throttle_action = hover_action_thr
            self._rl_prev_action = np.array([0.0, 0.0, 0.0, hover_action_thr], dtype=np.float64)

            if self.current_pilot_mode == "RL-POLICY" and self.rl_driver is not None:
                rng = np.random.default_rng(ep_seed)
                if self.rl_driver.uses_ecosystem_links:
                    # Jalur-2: real ground takeoff from launch pad (z=0.0, 0 RPM) facing Gate 1 (+Y)
                    pos = np.array(
                        [
                            float(self.rl_driver.target_pos[0] + rng.uniform(-0.10, 0.10)),
                            float(self.rl_driver.target_pos[1] + rng.uniform(-0.10, 0.10)),
                            0.0,
                        ],
                        dtype=np.float64,
                    )
                    vel = np.zeros(3, dtype=np.float64)
                    yaw = float(
                        (self.rl_driver.target_yaw_rad or math.pi / 2.0) + rng.uniform(-0.12, 0.12)
                    )
                    q = quat_from_euler_xyz(0.0, 0.0, yaw)
                    self._rl_has_lifted_off = False
                    self._rl_prev_action = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float64)
                else:
                    pos = self.rl_driver.target_pos + rng.uniform(-0.15, 0.15, size=3)
                    pos[2] = max(0.30, float(pos[2]))
                    vel = rng.uniform(-0.12, 0.12, size=3)
                    roll, pitch = rng.uniform(-0.10, 0.10, size=2)
                    yaw = float(rng.uniform(-math.pi, math.pi))
                    q = quat_from_euler_xyz(float(roll), float(pitch), yaw)
                    self._rl_has_lifted_off = True
                if spawn_area_m is not None and self.rl_driver.uses_ecosystem_links:
                    # Random spot on the floor inside the user's area; takeoff starts from there as usual
                    x0, x1, y0, y1 = spawn_area_m
                    pos = np.array(
                        [rng.uniform(x0, x1), rng.uniform(y0, y1), 0.0],
                        dtype=np.float64,
                    )
                    vel = np.zeros(3, dtype=np.float64)
                    yaw = float(
                        (self.rl_driver.target_yaw_rad or math.pi / 2.0) + rng.uniform(-0.12, 0.12)
                    )
                    q = quat_from_euler_xyz(0.0, 0.0, yaw)
                    self._rl_has_lifted_off = False
                    self._rl_prev_action = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float64)
                init_st = RigidBodyState(
                    position_w=pos,
                    velocity_w=vel,
                    quaternion_wb=q,
                    omega_b=np.zeros(3, dtype=np.float64),
                    time_s=0.0,
                )
                self._rl_last_sensor = self.sim.reset(initial_state=init_st, seed=ep_seed)
                if self.sim.motor_bank is not None:
                    if float(init_st.position_w[2]) > 0.15:
                        _t, w_h, _i = self.sim.motor_lookup.evaluate_fast_si(self.hover_cmd)
                        self.sim.motor_bank.reset((w_h, w_h, w_h, w_h))
                    else:
                        self.sim.motor_bank.reset((0.0, 0.0, 0.0, 0.0))
                self.rig.update_from_state(self.sim.state, dt_render_s=0.0)
                if self.rl_driver.uses_ecosystem_links:
                    self.rl_driver.reset_ecosystem(
                        self.sim,
                        initial_action=self._rl_prev_action,
                        fpv_sensor=self._rl_fpv_sensor,
                        seed=ep_seed,
                    )
                    self._refresh_pip_overlay()
                self._last_ctrl_out = None
                self._prev_pos_w = self.sim.state.position_w.copy()
                self._prev_vel_w = self.sim.state.velocity_w.copy()
                self._cam_pos_smooth = np.array(
                    [float(pos[0]) - self.chase_dist, float(pos[1]) - 0.18, float(pos[2]) + self.chase_height],
                    dtype=np.float64,
                )
            elif self.current_pilot_mode == "USB REMOTE":
                # On the launch pad with the motors off, facing the first gate like the policies
                self.usb.pilot.disarm(need_switch=False)
                init_st = RigidBodyState.zeros(
                    position_w=(0.0, 0.0, 0.0),
                    quaternion_wb=quat_from_euler_xyz(0.0, 0.0, math.pi / 2.0),
                )
                self._rl_last_sensor = self.sim.reset(initial_state=init_st, seed=ep_seed)
                if self.sim.motor_bank is not None:
                    self.sim.motor_bank.reset((0.0, 0.0, 0.0, 0.0))
                self._last_ctrl_out = None
                self._prev_pos_w = self.sim.state.position_w.copy()
                self._prev_vel_w = self.sim.state.velocity_w.copy()
                self._cam_pos_smooth = np.array(
                    [0.0, -self.chase_dist, self.chase_height], dtype=np.float64
                )
            else:
                self._rl_last_sensor = self.sim.reset(initial_state=demo_init_state, seed=42)
                self._last_ctrl_out = None
                self._prev_pos_w = self.sim.state.position_w.copy()
                self._prev_vel_w = self.sim.state.velocity_w.copy()
                self._cam_pos_smooth = np.array(
                    [-self.chase_dist, -0.16, 0.55 + self.chase_height], dtype=np.float64
                )

        def _refresh_pip_overlay(self) -> None:
            if (
                self._pip_overlay_tex is not None
                and self.rl_driver is not None
                and self.rl_driver.last_annotated_rgb is not None
            ):
                # Panda3D textures expect bottom-up BGR/RGB row order matching F_rgb
                flipped = np.ascontiguousarray(self.rl_driver.last_annotated_rgb[::-1])
                self._pip_overlay_tex.setRamImageAs(flipped.tobytes(), "RGB")

        def _manual_action(self) -> np.ndarray:
            if self.keys["w"]:
                self.manual_throttle_action = min(1.0, self.manual_throttle_action + 0.018)
            if self.keys["s"]:
                self.manual_throttle_action = max(-1.0, self.manual_throttle_action - 0.018)

            roll = (0.35 if self.keys["arrow_right"] else 0.0) - (0.35 if self.keys["arrow_left"] else 0.0)
            pitch = (0.35 if self.keys["arrow_up"] else 0.0) - (0.35 if self.keys["arrow_down"] else 0.0)
            yaw = (0.35 if self.keys["a"] else 0.0) - (0.35 if self.keys["d"] else 0.0)
            return np.array([roll, pitch, yaw, self.manual_throttle_action], dtype=np.float64)

        def _apply_gate_impact_stop(self, impact_pos: tuple[float, float, float] | None) -> None:
            """Snap visual rig onto solid gate impact point without mutating read-only sim state."""
            if impact_pos is None:
                return
            st = self.sim.state
            self._frozen_impact_state = RigidBodyState(
                position_w=np.array(impact_pos, dtype=np.float64),
                velocity_w=np.zeros(3, dtype=np.float64),
                quaternion_wb=st.quaternion_wb.copy(),
                omega_b=np.zeros(3, dtype=np.float64),
                time_s=st.time_s,
                battery=st.battery,
            )
            self._prev_pos_w = self._frozen_impact_state.position_w.copy()
            self.rig.update_from_state(self._frozen_impact_state, dt_render_s=0.0)

        def _check_rl_non_ground_crash(
            self,
            state: RigidBodyState,
            *,
            prev_position_w: np.ndarray | None = None,
        ) -> tuple[str | None, tuple[float, float, float] | None]:
            p = state.position_w
            if (not self._rl_has_lifted_off) and float(p[2]) >= 0.20:
                self._rl_has_lifted_off = True
            rot = quat_to_rotation_matrix(state.quaternion_wb)
            if float(rot[2, 2]) < 0.25:
                return "excessive_tilt", None
            if not DEFAULT_ARENA.contains(p):
                return "out_of_bounds", None
            hit = (
                self._gate_collider.check_segment(prev_position_w, p)
                if prev_position_w is not None
                else self._gate_collider.check_point(p)
            )
            if hit.collided:
                return f"gate_collision ({hit.gate_name}/{hit.part_name})", hit.impact_position_w
            return None, None

        def _check_rl_ground_outcome(
            self,
            state: RigidBodyState,
            *,
            prev_position_w: np.ndarray,
            prev_velocity_w: np.ndarray,
        ) -> tuple[str | None, bool, float]:
            if not self._rl_has_lifted_off:
                return None, False, 0.0
            p = state.position_w
            v = state.velocity_w
            dt_s = max(1e-3, self.sim_dt)
            impact_vz = max(
                abs(float(v[2])),
                abs(float(prev_velocity_w[2])),
                max(0.0, float(prev_position_w[2] - p[2])) / dt_s,
            )
            if self._gate_tracker.ready_to_land:
                if float(p[2]) <= 0.08:
                    rot = quat_to_rotation_matrix(state.quaternion_wb)
                    v_xy = max(
                        math.hypot(float(v[0]), float(v[1])),
                        math.hypot(float(prev_velocity_w[0]), float(prev_velocity_w[1])),
                    )
                    if impact_vz <= 1.50 and v_xy <= 1.80 and float(rot[2, 2]) >= 0.75:
                        return None, True, impact_vz
                    return f"hard_landing (vz={impact_vz:.2f}m/s)", False, impact_vz
                return None, False, impact_vz
            if float(p[2]) < 0.05:
                return "ground_crash", False, impact_vz
            return None, False, impact_vz

        def _sim_render_task(self, task):
            now = time.perf_counter()
            wall_dt = max(1e-4, now - self._last_wall_t)
            self._last_wall_t = now
            self._fps_ema = 0.85 * self._fps_ema + 0.15 * min(120.0, 1.0 / wall_dt)

            self.usb.poll()
            self.usb_panel.update()

            pilot_mode = self.current_pilot_mode
            status_note: str | None = None
            armed = True
            frame_dt = self.sim_dt

            # Live hot-reload polling when --watch is active (zero slowdown on training terminal!)
            if (
                self._watch_live
                and self.rl_driver is not None
                and (now - self._watch_last_check_t) >= 2.0
            ):
                self._watch_last_check_t = now
                cand = (
                    self.rl_driver.checkpoint_path
                    if explicit_policy
                    else (_find_latest_checkpoint(ckpt_watch_dir) or self.rl_driver.checkpoint_path)
                )
                if self.rl_driver.try_hot_reload(cand):
                    self._watch_flash_until = now + 3.5
                    self._reset_sim()

            # Brief visual hold after crash/episode end before auto-resetting (all modes!)
            if self._rl_pause_until > 0.0:
                if now >= self._rl_pause_until:
                    self._reset_sim()
                else:
                    status_note = self._rl_status_banner
                    hud_pilot = (
                        self.rl_driver.hud_label
                        if (pilot_mode == "RL-POLICY" and self.rl_driver is not None)
                        else pilot_mode
                    )
                    self.hud.update(
                        state=self._frozen_impact_state or self.sim.state,
                        sensor_obs=self._rl_last_sensor,
                        action_box=self._rl_prev_action,
                        ctrl_out=self._last_ctrl_out,
                        auto_mode=(pilot_mode == "AUTO-DEMO"),
                        armed=False,
                        fps=self._fps_ema,
                        pilot_label=hud_pilot,
                        status_note=status_note,
                    )
                    return task.cont

            prev_pos = self._prev_pos_w.copy()
            prev_vel = self._prev_vel_w.copy()
            if pilot_mode == "RL-POLICY" and self.rl_driver is not None:
                if self.rl_driver.uses_ecosystem_links:
                    finished = self._advance_policy_step(wall_dt)
                    if finished is None:  # still between two policy steps: only show the motion
                        self._update_view(self.sim.state)
                        return task.cont
                    action, step_res = finished
                    self._refresh_pip_overlay()
                else:
                    action = self.rl_driver.predict(
                        state=self.sim.state,
                        sensor_obs=self._rl_last_sensor,
                        prev_action=self._rl_prev_action,
                    )
                    step_res = self.sim.step_action(action, duration_s=self.sim_dt, armed=True)
                self._rl_prev_action = action.copy()
                self._rl_last_sensor = step_res.sensor_observation
                self._prev_pos_w = step_res.state.position_w.copy()
                self._prev_vel_w = step_res.state.velocity_w.copy()
                term_reason, impact_pos = self._check_rl_non_ground_crash(
                    step_res.state, prev_position_w=prev_pos
                )
                if term_reason is None:
                    pass_ev = self._gate_tracker.update(prev_pos, step_res.state.position_w)
                    if pass_ev.passed and pass_ev.gate_index is not None:
                        self._sync_target_ring_visual()
                        if self._gate_tracker.ready_to_land:
                            self.rl_driver.set_land_mode(True)
                            self._gate_flash_text = (
                                f"ALL {pass_ev.total_gates_passed} GATES CLEAR — LANDING ON PAD!"
                            )
                        else:
                            n_gates = len(self._gate_tracker.gates)
                            if pass_ev.total_gates_passed % n_gates == 0:
                                self._gate_flash_text = (
                                    f"LAP {pass_ev.laps_completed} COMPLETE ({pass_ev.total_gates_passed} GATES)!"
                                )
                            else:
                                self._gate_flash_text = (
                                    f"PASSED GATE {pass_ev.gate_index + 1} (TOTAL {pass_ev.total_gates_passed})!"
                                )
                        self._gate_flash_until = now + 2.4
                landed_safely = False
                impact_vz = 0.0
                if term_reason is None:
                    term_reason, landed_safely, impact_vz = self._check_rl_ground_outcome(
                        step_res.state,
                        prev_position_w=prev_pos,
                        prev_velocity_w=prev_vel,
                    )
                active_tgt = (
                    self._gate_tracker.active_target_w()
                    if self.rl_driver.uses_ecosystem_links
                    else self.rl_driver.target_pos
                )
                err_m = float(np.linalg.norm(active_tgt - step_res.state.position_w))
                gates_str = (
                    f"LANDING  GATES {self._gate_tracker.gates_passed}"
                    if self._gate_tracker.ready_to_land
                    else f"LAP {self._gate_tracker.laps_completed + 1}  GATES {self._gate_tracker.gates_passed}"
                )
                if landed_safely:
                    pad_err = float(
                        math.hypot(step_res.state.position_w[0], step_res.state.position_w[1])
                    )
                    self._apply_gate_impact_stop(
                        (
                            float(step_res.state.position_w[0]),
                            float(step_res.state.position_w[1]),
                            0.0,
                        )
                    )
                    self._rl_prev_action = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float64)
                    self._rl_status_banner = (
                        f"MISSION COMPLETE! {self._gate_tracker.gates_passed} GATES + SOFT LANDING "
                        f"(pad={pad_err:.2f}m, vz={impact_vz:.2f}m/s) — next run in 3s..."
                    )
                    status_note = self._rl_status_banner
                    self._rl_pause_until = now + 3.5
                elif term_reason is not None:
                    self._apply_gate_impact_stop(impact_pos)
                    self._rl_status_banner = (
                        f"RL EP #{self._ep_index}: CRASH ({term_reason}) | {gates_str} at t={step_res.state.time_s:.2f}s — resetting..."
                    )
                    status_note = self._rl_status_banner
                    self._rl_pause_until = now + 1.0
                elif episode_seconds > 0.0 and step_res.state.time_s >= episode_seconds:
                    self._rl_status_banner = (
                        f"RL EP #{self._ep_index}: FINISHED {episode_seconds:.1f}s ({gates_str}, err={err_m:.2f}m) — next ep..."
                    )
                    status_note = self._rl_status_banner
                    self._rl_pause_until = now + 1.0
                else:
                    if episode_seconds > 0.0:
                        status_note = (
                            f"RL EP #{self._ep_index}  |  {gates_str}  |  t={step_res.state.time_s:.2f}/{episode_seconds:.1f}s  |  err={err_m:.2f}m"
                        )
                    else:
                        if self._gate_tracker.ready_to_land:
                            tag = "LANDING ON PAD"
                        else:
                            tag = (
                                (
                                    ("GATE-RACE TAKEOFF" if not self._rl_has_lifted_off else "GATE-RACE 240P")
                                    if self.rl_driver.policy_kind in ("gate_detector_240p", "state_estimate")
                                    else ("VISUAL-RL TAKEOFF" if not self._rl_has_lifted_off else "VISUAL-RL CONT")
                                )
                                if self.rl_driver.uses_fpv_camera
                                else "RL CONTINUOUS"
                            )
                        if self._watch_live:
                            ver = getattr(self.rl_driver, "reload_count", 1)
                            if now < self._watch_flash_until:
                                tag = f"LIVE RELOADED v{ver}!"
                            else:
                                tag = f"LIVE v{ver} {tag}"
                        if now < self._gate_flash_until and self._gate_flash_text:
                            tag = self._gate_flash_text
                        status_note = (
                            f"{tag}  |  {gates_str}  |  t={step_res.state.time_s:5.1f}s  |  dist={err_m:.2f}m  |  [R] Reset"
                        )
            elif pilot_mode == "AUTO-DEMO":
                action = _auto_demo_pilot_action(self.sim.state, self.hover_cmd)
                step_res = self.sim.step_action(action, duration_s=self.sim_dt, armed=True)
                self._rl_last_sensor = step_res.sensor_observation
                self._prev_pos_w = step_res.state.position_w.copy()
                hit = self._gate_collider.check_segment(prev_pos, step_res.state.position_w)
                if hit.collided:
                    self._apply_gate_impact_stop(hit.impact_position_w)
                    self._rl_status_banner = (
                        f"CRASH (gate_collision: {hit.gate_name}/{hit.part_name}) — resetting..."
                    )
                    status_note = self._rl_status_banner
                    self._rl_pause_until = now + 1.0
                else:
                    pass_ev = self._gate_tracker.update(prev_pos, step_res.state.position_w)
                    if pass_ev.passed and pass_ev.gate_index is not None:
                        self._sync_target_ring_visual()
                        self._gate_flash_text = (
                            f"PASSED GATE {pass_ev.gate_index + 1}/{len(self._gate_tracker.gates)}!"
                        )
                        self._gate_flash_until = now + 2.5
                    if now < self._gate_flash_until and self._gate_flash_text:
                        status_note = self._gate_flash_text
                    elif self._gate_tracker.gates_passed > 0:
                        status_note = (
                            f"{pilot_mode}  |  GATES {self._gate_tracker.gates_passed}/{len(self._gate_tracker.gates)}"
                        )
            else:
                if pilot_mode == "USB REMOTE":
                    remote = self.usb.read()
                    if remote.reset_pressed:
                        self._reset_sim()
                        return task.cont
                    if self.usb_panel.is_open:
                        self.usb.pilot.disarm(need_switch=False)
                    armed = remote.armed and not self.usb_panel.is_open
                    action = remote.action
                    # A pilot's hands need real time, whatever the frame rate is
                    frame_dt = self.sim_dt if offscreen else min(wall_dt, _MAX_USB_FRAME_S)
                    step_res = self.sim.step_rc_command(
                        rc_pulses_to_fc_command(action_box_to_quantized_rc_us(action)),
                        duration_s=frame_dt,
                        armed=armed,
                        failsafe_active=remote.failsafe,
                    )
                    status_note = remote.note
                else:
                    action = self._manual_action()
                    step_res = self.sim.step_action(action, duration_s=self.sim_dt, armed=True)
                self._rl_last_sensor = step_res.sensor_observation
                self._prev_pos_w = step_res.state.position_w.copy()
                hit = self._gate_collider.check_segment(prev_pos, step_res.state.position_w)
                if pilot_mode == "USB REMOTE" and not DEFAULT_ARENA.contains(
                    step_res.state.position_w
                ):
                    self._rl_status_banner = "CRASH (wall, net or pipes) — resetting..."
                    status_note = self._rl_status_banner
                    self._rl_pause_until = now + 1.0
                elif hit.collided:
                    self._apply_gate_impact_stop(hit.impact_position_w)
                    self._rl_status_banner = (
                        f"CRASH (gate_collision: {hit.gate_name}/{hit.part_name}) — resetting..."
                    )
                    status_note = self._rl_status_banner
                    self._rl_pause_until = now + 1.0
                else:
                    pass_ev = self._gate_tracker.update(prev_pos, step_res.state.position_w)
                    if pass_ev.passed and pass_ev.gate_index is not None:
                        self._sync_target_ring_visual()
                        self._gate_flash_text = (
                            f"PASSED GATE {pass_ev.gate_index + 1}/{len(self._gate_tracker.gates)}!"
                        )
                        self._gate_flash_until = now + 2.5
                    if now < self._gate_flash_until and self._gate_flash_text:
                        status_note = self._gate_flash_text
                    elif self._gate_tracker.gates_passed > 0 and armed:
                        status_note = (
                            f"{pilot_mode}  |  GATES {self._gate_tracker.gates_passed}/{len(self._gate_tracker.gates)}"
                        )

            # Strictly read-only visual & cockpit HUD update
            state = self._frozen_impact_state or step_res.state
            self._last_ctrl_out = step_res.controller_output
            if self._frozen_impact_state is None and not (
                pilot_mode == "RL-POLICY" and self.rl_driver is not None and self.rl_driver.uses_ecosystem_links
            ):
                self.rig.update_from_state(state, dt_render_s=frame_dt)
            pressed = [self._key_labels[k] for k, v in self.keys.items() if v]
            hud_pilot = (
                self.rl_driver.hud_label
                if (pilot_mode == "RL-POLICY" and self.rl_driver is not None)
                else pilot_mode
            )
            self.hud.update(
                state=state,
                sensor_obs=step_res.sensor_observation,
                action_box=action,
                ctrl_out=step_res.controller_output,
                auto_mode=(pilot_mode == "AUTO-DEMO"),
                armed=armed,
                fps=self._fps_ema,
                active_keys=pressed,
                pilot_label=hud_pilot,
                status_note=status_note,
            )

            self._update_view(state)

            self.frame_count += 1
            if self.max_frames is not None and self.frame_count >= self.max_frames:
                if self.screenshot_path is not None:
                    from panda3d.core import Filename

                    self.graphicsEngine.renderFrame()
                    self.screenshot_path.parent.mkdir(parents=True, exist_ok=True)
                    self.win.saveScreenshot(Filename.fromOsSpecific(str(self.screenshot_path)))
                self.userExit()
                return task.done
            return task.cont

        def _advance_policy_step(self, wall_dt: float) -> tuple[np.ndarray, Any] | None:
            """Fly on in 10 ms pieces, in step with the clock; the result once 50 ms are complete."""
            if self._policy_step is None:
                self._policy_step = self.rl_driver.ecosystem_steps(
                    self.sim, rig=self.rig, fpv_sensor=self._rl_fpv_sensor
                )
            # A slow computer shows slow motion instead of skipping ahead
            self._flight_debt_s = min(self._flight_debt_s + wall_dt, 0.05)
            while offscreen or self._flight_debt_s >= 0.01:
                self._flight_debt_s -= 0.01
                try:
                    next(self._policy_step)
                except StopIteration as done:
                    self._policy_step = None
                    return done.value
            return None

        def _update_view(self, state: RigidBodyState) -> None:
            """Move the people camera and the room light along with the drone."""
            mode = self.camera_modes[self.cam_mode_idx]
            p = state.position_w
            if mode == "CHASE":
                _, _, yaw_r = quat_to_euler_xyz(state.quaternion_wb)
                cam_angle = yaw_r - 0.35
                desired_cam = np.array(
                    [
                        float(p[0]) - self.chase_dist * math.cos(cam_angle),
                        float(p[1]) - self.chase_dist * math.sin(cam_angle),
                        max(0.12, float(p[2]) + self.chase_height),
                    ],
                    dtype=np.float64,
                )
                self._cam_pos_smooth = 0.86 * self._cam_pos_smooth + 0.14 * desired_cam
                self.camera.setPos(
                    float(self._cam_pos_smooth[0]),
                    float(self._cam_pos_smooth[1]),
                    float(self._cam_pos_smooth[2]),
                )
                self.camera.lookAt(LPoint3f(float(p[0]), float(p[1]), float(p[2]) + 0.01))
            elif mode == "GROUND_SPOTTER":
                self.camera.setPos(-2.30, -1.05, 1.75)  # inside the room, next to the net
                self.camera.lookAt(
                    LPoint3f(
                        0.45 * float(p[0]) + 0.55 * 1.0,
                        0.45 * float(p[1]) + 0.55 * 1.0,
                        0.45 * float(p[2]) + 0.55 * 0.85,
                    )
                )

            if self.room is not None:
                self.room.update(self.camera.getPos(self.render), p)
                if self._drone_light is not None:
                    self._drone_light.update(self.room.light_at(p))

    app = Air65ViewerApp()
    app.run()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive Panda3D 3D Cockpit Viewer for Air65 II.")
    parser.add_argument(
        "--vehicle",
        choices=("air65_champion", "air65_racing"),
        default="air65_champion",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help="Path to a trained Stable-Baselines3 PPO .zip checkpoint to watch live in 3D.",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Auto-load the latest checkpoint and live hot-reload weights whenever training updates on disk.",
    )
    parser.add_argument(
        "--yolo-weights",
        type=Path,
        default=None,
        help="Optional Ultralytics YOLO .pt weights for gate_detector_240p checkpoints.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample stochastic actions from the RL policy instead of deterministic mean.",
    )
    parser.add_argument(
        "--episode-seconds",
        type=float,
        default=0.0,
        help="Auto-reset RL episode after N seconds (default 0.0 = continuous unlimited flight).",
    )
    parser.add_argument(
        "--target-laps",
        type=int,
        default=1,
        help="Laps before soft landing on launch pad (default 1 = 4 gates then land with 0 crash; 0 = endless loop).",
    )
    parser.add_argument(
        "--high-fidelity",
        dest="high_fidelity",
        action="store_true",
        default=None,
        help="Enable Level-3 dynamic motor lag, 1S voltage sag scaling, whoop aerodynamics, and TPA.",
    )
    parser.add_argument(
        "--no-high-fidelity",
        dest="high_fidelity",
        action="store_false",
        help="Force Level-1 static motor physics (even for Jalur-2 visual policies).",
    )
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--sim-dt",
        type=float,
        default=0.012,
        help="Simulated seconds per frame in demo/manual mode (RL mode uses trained 0.02 s = 50 Hz).",
    )
    parser.add_argument(
        "--camera",
        choices=("CHASE", "FPV_ONBOARD", "GROUND_SPOTTER"),
        default="CHASE",
    )
    parser.add_argument(
        "--airframe",
        choices=("cad", "procedural"),
        default="cad",
        help="Drone model to show. RL policies always see the procedural one they trained with.",
    )
    parser.add_argument(
        "--plain-light",
        action="store_true",
        help="Show the simple scene that the AI camera sees instead of the ray-traced room.",
    )
    parser.add_argument(
        "--usb-remote",
        action="store_true",
        help=(
            "Start in USB REMOTE mode: fly with an RC transmitter plugged in as USB Joystick (HID). "
            "Press U in the viewer for calibration and settings."
        ),
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--screenshot", type=Path, default=None)
    parser.add_argument("--offscreen", action="store_true")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Training YAML, e.g. configs/rl/racing_pretrain.yaml. Sets the vehicle and the FPV camera "
            "tilt/FOV to the values used in training, so the policy sees the same view it was trained on."
        ),
    )
    parser.add_argument(
        "--spawn-area",
        type=float,
        nargs=4,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
        default=None,
        help=(
            "RL policy only: each episode starts on the floor at a random spot inside this area (meters, "
            "world frame), then takes off. Example: --spawn-area -1.5 0.5 -1 0.5"
        ),
    )
    args = parser.parse_args(argv)
    if args.spawn_area is not None:
        x0, x1, y0, y1 = args.spawn_area
        if x0 > x1 or y0 > y1:
            parser.error("--spawn-area needs XMIN<=XMAX and YMIN<=YMAX")
        fx0, fx1, fy0, fy1 = DEFAULT_ARENA.flight_bounds()
        if x0 < fx0 or x1 > fx1 or y0 < fy0 or y1 > fy1:
            parser.error(
                f"--spawn-area must lie inside the room: x {fx0:.2f}..{fx1:.2f}, y {fy0:.2f}..{fy1:.2f}"
            )
        args.spawn_area = tuple(args.spawn_area)

    fpv_hfov_deg = 125.0
    camera_tilt_override_deg: float | None = None
    if args.config is not None:
        import yaml

        cfg_path = args.config if args.config.is_absolute() else _PROJECT_ROOT / args.config
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        vehicle_cfg_rel = cfg.get("vehicle_config")
        if vehicle_cfg_rel:
            args.vehicle = Path(vehicle_cfg_rel).stem
        env_over = cfg.get("env_overrides") or {}
        fpv_hfov_deg = float(env_over.get("hfov_deg", fpv_hfov_deg))
        if "camera_tilt_deg" in env_over:
            camera_tilt_override_deg = float(env_over["camera_tilt_deg"])
        print(
            f"[config] {cfg_path.name}: vehicle={args.vehicle} "
            f"hfov={fpv_hfov_deg} tilt={camera_tilt_override_deg}"
        )

    return launch_viewer(
        vehicle=args.vehicle,
        width=args.width,
        height=args.height,
        sim_dt_per_frame_s=args.sim_dt,
        start_camera=args.camera,
        policy_path=args.policy,
        yolo_weights_path=args.yolo_weights,
        watch_live=args.watch,
        deterministic=not args.stochastic,
        episode_seconds=args.episode_seconds,
        target_laps=args.target_laps,
        high_fidelity=args.high_fidelity,
        seed=args.seed,
        max_frames=args.max_frames,
        screenshot_path=args.screenshot,
        offscreen=args.offscreen,
        airframe=args.airframe,
        realistic=not args.plain_light,
        fpv_hfov_deg=fpv_hfov_deg,
        camera_tilt_override_deg=camera_tilt_override_deg,
        spawn_area_m=args.spawn_area,
        usb_remote=args.usb_remote,
    )


if __name__ == "__main__":
    raise SystemExit(main())
