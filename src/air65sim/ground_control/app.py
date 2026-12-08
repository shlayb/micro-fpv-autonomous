"""Read-only Internal Python Ground Control Station (Addendum v0.3, V7, §§14 & 24).

Strict V1 invariants:
- Pure read-only observer: NEVER writes to physics, flight controller, or RC commands.
- Clearly segregates `FC MAVLINK TELEMETRY (ESTIMATED)` from `SIMULATED/GROUND_TRUTH (DEBUG ONLY)`.
- Exposes FPV viewer, telemetry, link monitor, simulation debug, and RL monitor snapshots.
"""

from __future__ import annotations

from dataclasses import dataclass

from numpy.typing import ArrayLike

from air65sim.communication.mavlink.receiver import MAVLinkReceiver
from air65sim.communication.rc.receiver import RCReceiverOutput, VirtualRCReceiver
from air65sim.communication.video.receiver import VirtualVideoReceiver
from air65sim.core.state import RigidBodyState
from air65sim.ground_control.fpv_viewer import FPVViewerPanel, FPVViewerSnapshot
from air65sim.ground_control.link_monitor import LinkMonitorPanel, LinkMonitorSnapshot
from air65sim.ground_control.rl_monitor import RLMonitorPanel, RLMonitorSnapshot
from air65sim.ground_control.simulation_debug import (
    SimulationDebugPanel,
    SimulationDebugSnapshot,
)
from air65sim.ground_control.telemetry_panel import TelemetryPanel, TelemetryPanelSnapshot


@dataclass(frozen=True)
class GCSSnapshot:
    """Immutable full-station snapshot combining all read-only GCS panels."""

    application_name: str
    is_read_only: bool
    sim_time_s: float
    fpv: FPVViewerSnapshot
    telemetry: TelemetryPanelSnapshot
    links: LinkMonitorSnapshot
    debug_ground_truth: SimulationDebugSnapshot | None
    rl: RLMonitorSnapshot


class PythonGroundControlStation:
    """Internal read-only Python GCS (`AIR65 Python Simulator`)."""

    APPLICATION_NAME = "AIR65 Python Simulator"
    IS_READ_ONLY = True

    def __init__(self) -> None:
        self.fpv_panel = FPVViewerPanel()
        self.telemetry_panel = TelemetryPanel()
        self.link_monitor = LinkMonitorPanel()
        self.debug_panel = SimulationDebugPanel()
        self.rl_panel = RLMonitorPanel()
        self._last_snapshot: GCSSnapshot | None = None

    @property
    def last_snapshot(self) -> GCSSnapshot | None:
        return self._last_snapshot

    def update(
        self,
        *,
        sim_time_s: float,
        mavlink_rx: MAVLinkReceiver,
        video_rx: VirtualVideoReceiver | None = None,
        rc_rx: VirtualRCReceiver | None = None,
        rc_output: RCReceiverOutput | None = None,
        debug_ground_truth_state: RigidBodyState | None = None,
        debug_reward_components: dict[str, float] | None = None,
        rl_mode: str = "idle",
        rl_episode: int = 0,
        rl_step: int = 0,
        rl_last_reward: float = 0.0,
        rl_cum_reward: float = 0.0,
        rl_action: ArrayLike = (0.0, 0.0, 0.0, -1.0),
        rl_inference_ms: float = 0.0,
    ) -> GCSSnapshot:
        """Refresh all read-only GCS panels from laptop receivers & optional debug ground truth."""
        fpv_snap = self.fpv_panel.update(video_rx, sim_time_s)
        telem_snap = self.telemetry_panel.update(mavlink_rx, sim_time_s)
        link_snap = self.link_monitor.update(
            sim_time_s=sim_time_s,
            mavlink_rx=mavlink_rx,
            video_rx=video_rx,
            rc_rx=rc_rx,
            rc_output=rc_output,
        )
        dbg_snap = self.debug_panel.update(
            debug_ground_truth_state,
            reward_components=debug_reward_components,
        )
        rl_snap = self.rl_panel.update(
            mode_label=rl_mode,
            episode_index=rl_episode,
            step_index=rl_step,
            last_reward=rl_last_reward,
            cumulative_reward=rl_cum_reward,
            last_action=rl_action,
            inference_time_ms=rl_inference_ms,
        )
        snap = GCSSnapshot(
            application_name=self.APPLICATION_NAME,
            is_read_only=self.IS_READ_ONLY,
            sim_time_s=float(sim_time_s),
            fpv=fpv_snap,
            telemetry=telem_snap,
            links=link_snap,
            debug_ground_truth=dbg_snap,
            rl=rl_snap,
        )
        self._last_snapshot = snap
        return snap

    def format_status_report(self) -> str:
        """Format a compact multi-panel engineering status report clearly separating FC vs GT."""
        s = self._last_snapshot
        if s is None:
            return f"{self.APPLICATION_NAME} GCS (no telemetry received yet)"
        lines = [
            f"=== {s.application_name} GCS [READ-ONLY] @ t={s.sim_time_s:.3f}s ===",
            f"[{s.telemetry.source_label}] "
            f"ATT R={s.telemetry.roll_deg:+5.1f} P={s.telemetry.pitch_deg:+5.1f} Y={s.telemetry.yaw_deg:+6.1f} deg | "
            f"age={s.telemetry.attitude_age_ms:.1f}ms valid={s.telemetry.attitude_valid} | "
            f"Vbat={s.telemetry.battery_voltage_v:.2f}V | armed={s.telemetry.armed}",
            f"[LINKS] MAV={s.links.mavlink_attitude_hz:.1f}Hz loss={s.links.mavlink_packet_loss_ratio*100:.1f}% "
            f"lat={s.links.mavlink_latency_ms:.1f}ms | "
            f"VID={s.links.video_fps:.1f}fps drop={s.links.video_dropped_frames} | "
            f"RC loss={s.links.rc_packet_loss_ratio*100:.1f}% failsafe={s.links.rc_failsafe_active}",
            f"[RL MONITOR] mode={s.rl.mode_label} ep={s.rl.episode_index} step={s.rl.step_index} "
            f"rew={s.rl.cumulative_reward:+.2f} infer={s.rl.inference_time_ms:.2f}ms",
        ]
        if s.debug_ground_truth is not None:
            d = s.debug_ground_truth
            lines.append(
                f"[{d.source_label}] POS_ENU=({d.position_enu_m[0]:+.2f}, {d.position_enu_m[1]:+.2f}, {d.position_enu_m[2]:+.2f}) m "
                f"RPM={[int(r) for r in d.motor_rpm]}"
            )
        return "\n".join(lines)
