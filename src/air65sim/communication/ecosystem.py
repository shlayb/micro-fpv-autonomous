"""End-to-end Virtual FPV Ecosystem orchestrator (Addendum v0.3, Milestones V0-V8).

Connects all three strictly separated virtual communication links around `SimulationCore`:
1. Laptop RL/Manual -> `RLActionAdapter` -> `VirtualRCTransmitter` -> `VirtualRCLink`
   -> `VirtualRCReceiver` -> Python FC RC input boundary (100 Hz ZOH + 11-bit + failsafe).
2. Vehicle FC estimator/battery/RC -> `MAVLinkPublisher` -> `MAVLinkCodec` (MAVLink 2 bytes)
   -> `VirtualMAVLinkLink` -> laptop `MAVLinkReceiver` (20 Hz ATTITUDE) -> `RLObservationAdapter` & GCS.
3. Vehicle `Panda3DRenderer` (optional/offscreen) -> `VirtualVideoTransmitter` -> `VirtualVideoLink`
   -> laptop `VirtualVideoReceiver` -> `RLObservationAdapter` (visual mode) & GCS FPV Viewer.

Supports all 4 official runtime modes (Addendum Section 17):
- `headless_state_rl`   : Physics + FC + internal MAVLink + RC link (Video OFF, GCS OFF)
- `headless_visual_rl`  : Physics + FC + internal MAVLink + RC link + offscreen Video (GCS OFF)
- `interactive_sim`     : Physics + FC + internal MAVLink + RC link + Video + read-only GCS
- `evaluation`          : Physics + FC + internal MAVLink + RC link + configurable Video/GCS
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.communication.common import LinkImpairmentConfig
from air65sim.communication.mavlink import (
    FCTelemetrySnapshot,
    MAVLinkCodec,
    MAVLinkPublisher,
    MAVLinkReceiver,
    MAVLinkScheduleConfig,
    UDPMirrorConfig,
    VirtualMAVLinkLink,
    VirtualMAVLinkLinkConfig,
)
from air65sim.communication.rc import (
    RCChannelMappingConfig,
    RCFailsafeConfig,
    RCReceiverOutput,
    VirtualRCLink,
    VirtualRCLinkConfig,
    VirtualRCReceiver,
    VirtualRCReceiverConfig,
    VirtualRCTransmitter,
    VirtualRCTransmitterConfig,
)
from air65sim.communication.video import (
    AnalogFPVEffectsConfig,
    ReceivedVideoFrame,
    VirtualVideoLink,
    VirtualVideoLinkConfig,
    VirtualVideoReceiver,
    VirtualVideoTransmitter,
    VirtualVideoTransmitterConfig,
)
from air65sim.controller.pid import ArmingState
from air65sim.core.events import SimEvent
from air65sim.core.simulator import SimulationCore
from air65sim.core.state import RigidBodyState
from air65sim.data.telemetry_log import TelemetryLogRecorder
from air65sim.ground_control import GCSSnapshot, PythonGroundControlStation
from air65sim.rl.action_adapter import RLActionAdapter
from air65sim.rl.observation_adapter import (
    ObservationAdapterConfig,
    ObservationMode,
    RLObservationAdapter,
)
from air65sim.sensors.camera import NTSC_FIELD_RATE_HZ, FPVCameraConfig
from air65sim.utils.config import load_vehicle_config

RuntimeMode = Literal[
    "headless_state_rl",
    "headless_visual_rl",
    "interactive_sim",
    "evaluation",
]


@dataclass(frozen=True)
class EcosystemConfig:
    """Complete configuration for `VirtualFPVEcosystem`."""

    vehicle_name: str = "air65_champion"
    runtime_mode: RuntimeMode = "headless_state_rl"
    observation_mode: ObservationMode = "telemetry_only"
    high_fidelity_physics: bool = True
    seed: int = 42
    policy_rate_hz: float = 20.0
    # MAVLink telemetry config
    mavlink_schedule: MAVLinkScheduleConfig = field(default_factory=MAVLinkScheduleConfig)
    mavlink_impairment: LinkImpairmentConfig = field(
        default_factory=lambda: LinkImpairmentConfig(seed=101)
    )
    mavlink_stale_timeout_ms: float = 150.0
    mavlink_udp_mirror: UDPMirrorConfig = field(default_factory=UDPMirrorConfig)
    # Virtual RC / ELRS link config
    rc_update_rate_hz: float = 100.0
    rc_channel_mapping: RCChannelMappingConfig = field(default_factory=RCChannelMappingConfig)
    rc_impairment: LinkImpairmentConfig = field(
        default_factory=lambda: LinkImpairmentConfig(max_queue_size=64, seed=303)
    )
    rc_failsafe: RCFailsafeConfig = field(default_factory=RCFailsafeConfig)
    # Virtual Video link config (used when video is active)
    video_capture_rate_hz: float = NTSC_FIELD_RATE_HZ
    video_camera: FPVCameraConfig = field(
        default_factory=lambda: FPVCameraConfig(width=96, height=72, color_order="RGB")
    )
    video_impairment: LinkImpairmentConfig = field(
        default_factory=lambda: LinkImpairmentConfig(max_queue_size=4, drop_old_on_full=True, seed=202)
    )
    video_analog_effects: AnalogFPVEffectsConfig = field(default_factory=AnalogFPVEffectsConfig)
    video_stale_timeout_ms: float = 100.0
    # Optional flags for `evaluation` mode overrides
    enable_video: bool | None = None
    enable_gcs: bool | None = None
    record_telemetry_log: bool = True

    @property
    def video_enabled(self) -> bool:
        if self.enable_video is not None:
            return bool(self.enable_video)
        return self.runtime_mode in ("headless_visual_rl", "interactive_sim") or (
            self.observation_mode == "telemetry_plus_video"
        )

    @property
    def gcs_enabled(self) -> bool:
        if self.enable_gcs is not None:
            return bool(self.enable_gcs)
        return self.runtime_mode == "interactive_sim"


@dataclass(frozen=True)
class EcosystemStepResult:
    """Outputs from advancing `VirtualFPVEcosystem` by one policy/interaction step."""

    sim_time_s: float
    policy_observation: dict[str, NDArray[Any]]
    rc_output: RCReceiverOutput
    video_frame: ReceivedVideoFrame | None
    gcs_snapshot: GCSSnapshot | None
    # Ground truth explicitly segregated for training reward/evaluation ONLY
    ground_truth_state: RigidBodyState
    events: tuple[SimEvent, ...]


class VirtualFPVEcosystem:
    """Single-folder Python Virtual FPV Ecosystem enforcing hardware-equivalent boundaries."""

    def __init__(
        self,
        project_root: str | Path,
        config: EcosystemConfig | None = None,
    ) -> None:
        self.project_root = Path(project_root)
        self.config = config or EcosystemConfig()
        cfg = self.config

        # 1. Authoritative Physics + Virtual IMU + Estimator + Python FC
        self.sim = SimulationCore.from_project_configs(
            self.project_root,
            vehicle_name=cfg.vehicle_name,
            seed=cfg.seed,
            rl_action_hz=cfg.policy_rate_hz,
            record_flight_log=False,
            high_fidelity=cfg.high_fidelity_physics,
        )

        # 2. Virtual RC / ELRS Link (Laptop -> Drone)
        self.rc_link = VirtualRCLink(VirtualRCLinkConfig(impairment=cfg.rc_impairment))
        self.rc_tx = VirtualRCTransmitter(
            self.rc_link,
            VirtualRCTransmitterConfig(
                update_rate_hz=cfg.rc_update_rate_hz,
                channel_mapping=cfg.rc_channel_mapping,
            ),
        )
        self.rc_rx = VirtualRCReceiver(
            self.rc_link,
            VirtualRCReceiverConfig(
                channel_mapping=cfg.rc_channel_mapping,
                failsafe=cfg.rc_failsafe,
            ),
        )
        self.action_adapter = RLActionAdapter(self.rc_tx)

        # 3. Virtual MAVLink 2 Telemetry Link (Drone FC -> Laptop)
        self.mavlink_link = VirtualMAVLinkLink(
            VirtualMAVLinkLinkConfig(
                impairment=cfg.mavlink_impairment,
                udp_mirror=cfg.mavlink_udp_mirror,
            )
        )
        self.mavlink_pub = MAVLinkPublisher(
            self.mavlink_link,
            codec=MAVLinkCodec(system_id=1, component_id=1, protocol_version=2),
            schedule_config=cfg.mavlink_schedule,
        )
        self.mavlink_rx = MAVLinkReceiver(
            self.mavlink_link,
            stale_timeout_ms=cfg.mavlink_stale_timeout_ms,
        )

        # 4. Optional Virtual FPV Camera & Video Link (Drone -> Laptop)
        self._renderer: Any = None
        self.video_link: VirtualVideoLink | None = None
        self.video_tx: VirtualVideoTransmitter | None = None
        self.video_rx: VirtualVideoReceiver | None = None
        if cfg.video_enabled:
            from air65sim.visualization.renderer import Panda3DRenderer, RendererConfig

            veh_cfg = load_vehicle_config(
                self.project_root / "configs" / "vehicles" / f"{cfg.vehicle_name}.yaml"
            )
            self._renderer = Panda3DRenderer(
                self.sim.motor_layout,
                vehicle_cfg=veh_cfg,
                config=RendererConfig(
                    mode="offscreen",
                    enable_fpv_camera=True,
                    fpv_camera=cfg.video_camera,
                    enable_chase_camera=False,
                    camera_seed=cfg.seed,
                ),
            )
            self.video_link = VirtualVideoLink(
                VirtualVideoLinkConfig(
                    impairment=cfg.video_impairment,
                    analog_effects=cfg.video_analog_effects,
                )
            )
            self.video_tx = VirtualVideoTransmitter(
                self.video_link,
                VirtualVideoTransmitterConfig(capture_rate_hz=cfg.video_capture_rate_hz),
            )
            self.video_rx = VirtualVideoReceiver(
                self.video_link,
                max_queue_frames=2,
                drop_old_frames=True,
                stale_timeout_ms=cfg.video_stale_timeout_ms,
            )

        # 5. Laptop-side RL Observation Adapter (strictly from MAVLink + Video receivers!)
        self.observation_adapter = RLObservationAdapter(
            self.mavlink_rx,
            video_receiver=self.video_rx,
            config=ObservationAdapterConfig(
                mode=cfg.observation_mode,
                video_shape=cfg.video_camera.frame_shape,
            ),
        )

        # 6. Optional Read-Only Internal Python GCS & Telemetry Recorder
        self.gcs: PythonGroundControlStation | None = (
            PythonGroundControlStation() if cfg.gcs_enabled else None
        )
        self.telemetry_log = TelemetryLogRecorder()
        self._last_rc_out: RCReceiverOutput | None = None
        self._step_count: int = 0

    def update_gate_poses(self, gates: tuple[Any, ...]) -> None:
        """Synchronize offscreen 3D FPV scene gate nodes with randomized solid gate specs."""
        if self._renderer is not None:
            self._renderer.update_gate_poses(gates)

    def reset(
        self,
        *,
        initial_state: RigidBodyState | None = None,
        initial_soc: float = 1.0,
        seed: int | None = None,
        link_seed_offset: int = 0,
    ) -> dict[str, NDArray[Any]]:
        """Deterministically reset physics, all 3 virtual links, receivers, and adapters."""
        active_seed = self.config.seed if seed is None else int(seed)
        init_st = initial_state if initial_state is not None else RigidBodyState.zeros(position_w=(0.0, 0.0, 1.0))

        self.sim.reset(initial_state=init_st, initial_soc=float(initial_soc), seed=active_seed)
        self.rc_link.reset(seed=self.config.rc_impairment.seed + link_seed_offset)
        self.rc_tx.reset()
        self.rc_rx.reset()
        self.action_adapter.reset()

        self.mavlink_link.reset(seed=self.config.mavlink_impairment.seed + link_seed_offset)
        self.mavlink_pub.reset()
        self.mavlink_rx.reset()

        if self.video_link is not None and self.video_tx is not None and self.video_rx is not None:
            self.video_link.reset(seed=self.config.video_impairment.seed + link_seed_offset)
            self.video_tx.reset()
            self.video_rx.reset()
        if self._renderer is not None and self._renderer.fpv_camera is not None:
            self._renderer.fpv_camera.reset(seed=active_seed + link_seed_offset)

        self.telemetry_log.clear()
        self._step_count = 0

        # Publish initial t=0.0 FC telemetry & optional initial FPV frame through the real virtual links
        self._publish_fc_telemetry(sim_time_s=0.0, rc_out=None)
        self.mavlink_rx.poll(0.0)
        if self._renderer is not None and self.video_tx is not None and self.video_rx is not None:
            cam_frame = self._renderer.capture_fpv(self.sim.state)
            if cam_frame is not None:
                self.video_tx.transmit_frame(cam_frame, sim_time_s=0.0)
            self.video_rx.poll(0.0)

        return self.observation_adapter.build_dict(
            sim_time_s=0.0,
            prev_action=self.action_adapter.last_action,
        )

    def _publish_fc_telemetry(
        self,
        *,
        sim_time_s: float,
        rc_out: RCReceiverOutput | None,
    ) -> None:
        """Build strict FC-only telemetry snapshot (NEVER ground truth) and publish via MAVLink."""
        s_obs = self.sim.sensor_observation
        ctrl = self.sim.controller
        fc_snap = FCTelemetrySnapshot(
            sim_time_s=sim_time_s,
            estimated_quaternion_wb=s_obs.estimated_quaternion_wb,
            estimated_angular_rate_b_rad_s=s_obs.gyro_rad_s,
            arming_state=ctrl.arming_state,
            battery_voltage_v=s_obs.battery_voltage_v,
            battery_current_a=self.sim.state.battery.current_a,
            battery_soc=self.sim.state.battery.soc,
            rc_pulse_widths=rc_out.rc_command.raw_us if rc_out is not None else None,
            rc_rssi_u8=rc_out.rssi_u8 if rc_out is not None else 255,
            imu_healthy=True,
        )
        self.mavlink_pub.publish_due(fc_snap)

    def step_policy_action(
        self,
        action: ArrayLike,
        *,
        armed: bool = True,
        duration_s: float | None = None,
        reward_components: dict[str, float] | None = None,
        rl_episode: int = 0,
        rl_last_reward: float = 0.0,
        rl_cum_reward: float = 0.0,
        rl_inference_ms: float = 0.0,
    ) -> EcosystemStepResult:
        """Execute one pilot/RL step routing strictly through Virtual RC, MAVLink, and Video links."""
        self.action_adapter.apply_policy_action(action, armed=armed)
        step_dur = (1.0 / self.config.policy_rate_hz) if duration_s is None else float(duration_s)

        # Sub-step at communication tick cadence (max of RC rate and video rate, >= 100 Hz)
        comm_hz = max(self.config.rc_update_rate_hz, 100.0)
        if self.config.video_enabled:
            comm_hz = max(comm_hz, self.config.video_capture_rate_hz)
        n_sub = max(1, int(round(step_dur * comm_hz)))
        sub_dt = step_dur / n_sub

        all_events: list[SimEvent] = []
        rc_out: RCReceiverOutput | None = None

        for _ in range(n_sub):
            t_before = self.sim.clock.time_s
            self.rc_tx.step(t_before)
            rc_out = self.rc_rx.poll(t_before)

            res = self.sim.step_rc_command(
                rc_out.rc_command,
                duration_s=sub_dt,
                armed=rc_out.armed,
                failsafe_active=rc_out.failsafe_active,
            )
            all_events.extend(res.events)
            t_now = res.state.time_s

            # Publish FC telemetry via MAVLink bytes -> VirtualMAVLinkLink -> Laptop MAVLinkReceiver
            self._publish_fc_telemetry(sim_time_s=t_now, rc_out=rc_out)
            self.mavlink_rx.poll(t_now)

            # Optional read-only FPV capture -> VirtualVideoLink -> Laptop VirtualVideoReceiver
            if (
                self._renderer is not None
                and self.video_tx is not None
                and self.video_rx is not None
            ):
                if self.video_tx.is_capture_due(t_now):
                    cam_frame = self._renderer.capture_fpv(res.state)
                    if cam_frame is not None:
                        self.video_tx.transmit_frame(cam_frame, sim_time_s=t_now)
                self.video_rx.poll(t_now)

        assert rc_out is not None
        self._last_rc_out = rc_out
        self._step_count += 1
        t_end = self.sim.clock.time_s

        # Build RL observation strictly from laptop receivers (zero ground truth in sim-to-real modes)
        obs_dict = self.observation_adapter.build_dict(
            sim_time_s=t_end,
            prev_action=self.action_adapter.last_action,
        )

        if self.config.record_telemetry_log:
            self.telemetry_log.record(
                sim_time_s=t_end,
                attitude=self.mavlink_rx.get_attitude(t_end),
                rc_output=rc_out,
            )

        v_frame = self.video_rx.get_latest_frame(t_end) if self.video_rx is not None else None

        gcs_snap: GCSSnapshot | None = None
        if self.gcs is not None:
            gcs_snap = self.gcs.update(
                sim_time_s=t_end,
                mavlink_rx=self.mavlink_rx,
                video_rx=self.video_rx,
                rc_rx=self.rc_rx,
                rc_output=rc_out,
                debug_ground_truth_state=self.sim.state,
                debug_reward_components=reward_components,
                rl_mode=self.config.observation_mode,
                rl_episode=rl_episode,
                rl_step=self._step_count,
                rl_last_reward=rl_last_reward,
                rl_cum_reward=rl_cum_reward,
                rl_action=self.action_adapter.last_action,
                rl_inference_ms=rl_inference_ms,
            )

        return EcosystemStepResult(
            sim_time_s=t_end,
            policy_observation=obs_dict,
            rc_output=rc_out,
            video_frame=v_frame,
            gcs_snapshot=gcs_snap,
            ground_truth_state=self.sim.state,
            events=tuple(all_events),
        )

    def close(self) -> None:
        self.mavlink_link.close()
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self) -> VirtualFPVEcosystem:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
