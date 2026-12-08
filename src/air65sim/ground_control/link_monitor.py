"""GCS Link Monitor tracking MAVLink, Video, and RC link health metrics (Addendum V7, §14 & §24)."""

from __future__ import annotations

from dataclasses import dataclass

from air65sim.communication.mavlink.receiver import MAVLinkReceiver
from air65sim.communication.rc.receiver import RCReceiverOutput, VirtualRCReceiver
from air65sim.communication.video.receiver import VirtualVideoReceiver


@dataclass(frozen=True)
class LinkMonitorSnapshot:
    """Unified read-only health snapshot across MAVLink, FPV Video, and RC/ELRS links."""

    mavlink_connected: bool
    mavlink_attitude_hz: float
    mavlink_packet_loss_ratio: float
    mavlink_latency_ms: float
    mavlink_seq_drops: int
    mavlink_attitude_age_ms: float
    video_enabled: bool
    video_connected: bool
    video_fps: float
    video_dropped_frames: int
    video_latency_ms: float
    video_frame_age_ms: float
    rc_connected: bool
    rc_packet_loss_ratio: float
    rc_latency_ms: float
    rc_failsafe_active: bool
    rc_rssi_u8: int
    rc_last_packet_age_ms: float


class LinkMonitorPanel:
    """Read-only link quality & loss monitor."""

    def __init__(self) -> None:
        self._latest = LinkMonitorSnapshot(
            mavlink_connected=False,
            mavlink_attitude_hz=0.0,
            mavlink_packet_loss_ratio=0.0,
            mavlink_latency_ms=0.0,
            mavlink_seq_drops=0,
            mavlink_attitude_age_ms=float("inf"),
            video_enabled=False,
            video_connected=False,
            video_fps=0.0,
            video_dropped_frames=0,
            video_latency_ms=0.0,
            video_frame_age_ms=float("inf"),
            rc_connected=False,
            rc_packet_loss_ratio=0.0,
            rc_latency_ms=0.0,
            rc_failsafe_active=False,
            rc_rssi_u8=0,
            rc_last_packet_age_ms=float("inf"),
        )

    @property
    def latest(self) -> LinkMonitorSnapshot:
        return self._latest

    def update(
        self,
        *,
        sim_time_s: float,
        mavlink_rx: MAVLinkReceiver,
        video_rx: VirtualVideoReceiver | None = None,
        rc_rx: VirtualRCReceiver | None = None,
        rc_output: RCReceiverOutput | None = None,
    ) -> LinkMonitorSnapshot:
        m_link = mavlink_rx.link.statistics()
        m_rx = mavlink_rx.statistics(sim_time_s)

        if video_rx is not None:
            v_link = video_rx.link.statistics()
            v_rx = video_rx.statistics(sim_time_s)
            v_enabled = True
            v_conn = v_link.connected
            v_fps = v_rx.measured_fps
            v_drop = v_rx.link_dropped_frames + v_rx.queue_dropped_old
            v_lat = v_rx.last_latency_ms
            v_age = v_rx.last_frame_age_ms
        else:
            v_enabled = False
            v_conn = False
            v_fps = 0.0
            v_drop = 0
            v_lat = 0.0
            v_age = float("inf")

        if rc_rx is not None:
            r_link = rc_rx.link.statistics()
            r_conn = r_link.connected
            r_loss = r_link.packet_loss_ratio
            r_lat = r_link.last_latency_ms
        else:
            r_conn = False
            r_loss = 0.0
            r_lat = 0.0

        r_fs = bool(rc_output.failsafe_active) if rc_output is not None else False
        r_rssi = int(rc_output.rssi_u8) if rc_output is not None else 0
        r_age = float(rc_output.last_packet_age_ms) if rc_output is not None else float("inf")

        self._latest = LinkMonitorSnapshot(
            mavlink_connected=m_link.connected,
            mavlink_attitude_hz=m_rx.measured_attitude_hz,
            mavlink_packet_loss_ratio=m_link.packet_loss_ratio,
            mavlink_latency_ms=m_link.last_latency_ms,
            mavlink_seq_drops=m_rx.sequence_gap_drops,
            mavlink_attitude_age_ms=m_rx.last_attitude_age_ms,
            video_enabled=v_enabled,
            video_connected=v_conn,
            video_fps=v_fps,
            video_dropped_frames=v_drop,
            video_latency_ms=v_lat,
            video_frame_age_ms=v_age,
            rc_connected=r_conn,
            rc_packet_loss_ratio=r_loss,
            rc_latency_ms=r_lat,
            rc_failsafe_active=r_fs,
            rc_rssi_u8=r_rssi,
            rc_last_packet_age_ms=r_age,
        )
        return self._latest
