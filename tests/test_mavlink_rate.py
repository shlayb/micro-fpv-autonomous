"""Unit tests for MAVLink 20 Hz ATTITUDE scheduling, latency, jitter, and packet loss (V2-V3)."""

from __future__ import annotations

import numpy as np
import pytest

from air65sim.communication.common import LinkImpairmentConfig
from air65sim.communication.mavlink import (
    FCTelemetrySnapshot,
    MAVLinkPublisher,
    MAVLinkReceiver,
    MAVLinkScheduleConfig,
    VirtualMAVLinkLink,
    VirtualMAVLinkLinkConfig,
)
from air65sim.controller.pid import ArmingState


def _make_fc(t_s: float) -> FCTelemetrySnapshot:
    return FCTelemetrySnapshot(
        sim_time_s=t_s,
        estimated_quaternion_wb=np.array([1.0, 0.0, 0.0, 0.0]),
        estimated_angular_rate_b_rad_s=np.array([0.1, -0.2, 0.05]),
        arming_state=ArmingState.ARMED,
        battery_voltage_v=4.15,
        battery_current_a=4.0,
        battery_soc=0.90,
    )


def test_attitude_publishes_at_exact_20hz_50ms_simulation_intervals() -> None:
    link = VirtualMAVLinkLink()
    pub = MAVLinkPublisher(link, schedule_config=MAVLinkScheduleConfig(attitude_hz=20.0))
    rx = MAVLinkReceiver(link, stale_timeout_ms=150.0)

    att_times_ms: list[int] = []
    # Step 2.0 s in 5 ms simulation ticks (400 ticks)
    for k in range(401):
        t = k * 0.005
        pub.publish_due(_make_fc(t))
        for entry in rx.poll(t):
            if entry.message.msg_type == "ATTITUDE":
                att_times_ms.append(int(entry.message.fields["time_boot_ms"]))

    # Over [0.0, 2.0] s inclusive at 20 Hz -> exactly 41 ATTITUDE packets (t = 0, 50, ..., 2000 ms)
    assert len(att_times_ms) == 41
    intervals = np.diff(att_times_ms)
    assert np.all(intervals == 50)
    assert np.mean(intervals) == pytest.approx(50.0, abs=1e-9)
    stats = rx.statistics(2.0)
    assert stats.measured_attitude_hz == pytest.approx(20.0, rel=1e-3)
    assert stats.sequence_gap_drops == 0


def test_virtual_mavlink_link_latency_jitter_and_packet_loss_are_deterministic() -> None:
    def _run_once(seed: int) -> tuple[list[float], int, int]:
        cfg = VirtualMAVLinkLinkConfig(
            impairment=LinkImpairmentConfig(
                latency_ms=18.0,
                jitter_ms=5.0,
                packet_loss_probability=0.25,
                seed=seed,
            )
        )
        link = VirtualMAVLinkLink(cfg)
        pub = MAVLinkPublisher(
            link,
            schedule_config=MAVLinkScheduleConfig(
                heartbeat_hz=0.0,
                attitude_hz=20.0,
                sys_status_hz=0.0,
                battery_status_hz=0.0,
                rc_channels_raw_hz=0.0,
            ),
        )
        rx = MAVLinkReceiver(link, stale_timeout_ms=150.0)
        latencies: list[float] = []
        for k in range(400):
            t = k * 0.005
            pub.publish_due(_make_fc(t))
            for entry in rx.poll(t):
                latencies.append(entry.transit_latency_ms)
        st = link.statistics()
        return latencies, st.dropped_loss_count, rx.statistics(2.0).sequence_gap_drops

    lat_a, drop_a, gap_a = _run_once(777)
    lat_b, drop_b, gap_b = _run_once(777)

    # Same link impairment seed reproduces bit-for-bit identical drops & transit latencies
    assert lat_a == lat_b
    assert drop_a == drop_b and drop_a > 0
    assert gap_a == gap_b and gap_a > 0
    assert np.mean(lat_a) == pytest.approx(18.0, abs=5.0)
