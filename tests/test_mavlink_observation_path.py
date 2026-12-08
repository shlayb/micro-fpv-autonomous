"""Tests proving RL observation consumes parsed MAVLink bytes and handles link cuts/stale data (V4)."""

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
from air65sim.physics.quaternion import quat_from_euler_xyz
from air65sim.rl.observation_adapter import ObservationAdapterConfig, RLObservationAdapter


def test_rl_observation_adapter_reads_parsed_mavlink_and_marks_disconnect_stale() -> None:
    link = VirtualMAVLinkLink(
        VirtualMAVLinkLinkConfig(impairment=LinkImpairmentConfig(latency_ms=10.0))
    )
    pub = MAVLinkPublisher(link, schedule_config=MAVLinkScheduleConfig(attitude_hz=20.0))
    rx = MAVLinkReceiver(link, stale_timeout_ms=120.0)
    adapter = RLObservationAdapter(rx, config=ObservationAdapterConfig(mode="telemetry_only"))

    # Before any telemetry arrives -> invalid & zero-masked
    obs0 = adapter.build_dict(sim_time_s=0.0)
    assert obs0["telemetry_valid"][0] == 0.0
    assert np.allclose(obs0["attitude"], 0.0)
    assert adapter.space.contains(obs0)

    # Publish FC estimated attitude at t = 0.00 s; arrives after 10 ms latency at t = 0.01 s
    q_est = quat_from_euler_xyz(0.25, -0.18, 0.60)
    fc = FCTelemetrySnapshot(
        sim_time_s=0.0,
        estimated_quaternion_wb=q_est,
        estimated_angular_rate_b_rad_s=np.array([0.8, -0.4, 0.2]),
        arming_state=ArmingState.ARMED,
        battery_voltage_v=4.05,
        battery_current_a=3.8,
        battery_soc=0.85,
    )
    pub.publish_due(fc)

    # At t = 0.005 s (before 10 ms latency) -> still not received!
    rx.poll(0.005)
    assert adapter.build_dict(sim_time_s=0.005)["telemetry_valid"][0] == 0.0

    # At t = 0.010 s -> byte frame arrives, parsed, valid with exact FC estimator angles!
    rx.poll(0.010)
    obs1 = adapter.build_dict(sim_time_s=0.010)
    assert obs1["telemetry_valid"][0] == 1.0
    assert obs1["telemetry_age_ms"][0] == pytest.approx(0.0, abs=1e-4)
    assert obs1["attitude"][0] == pytest.approx(0.25, abs=1e-4)
    assert obs1["attitude"][1] == pytest.approx(-0.18, abs=1e-4)
    assert obs1["attitude"][2] == pytest.approx(0.60, abs=1e-4)
    assert obs1["angular_rate"][0] == pytest.approx(0.8, abs=1e-4)
    assert obs1["battery_v"][0] == pytest.approx(4.05, abs=1e-2)
    assert adapter.space.contains(obs1)

    # Cut MAVLink link -> after >120 ms without packets, observation MUST become stale & zero-masked!
    link.disconnect()
    pub.publish_due(
        FCTelemetrySnapshot(
            sim_time_s=0.050,
            estimated_quaternion_wb=quat_from_euler_xyz(0.9, 0.5, -0.3),
            estimated_angular_rate_b_rad_s=np.array([3.0, 2.0, 1.0]),
            arming_state=ArmingState.ARMED,
        )
    )
    rx.poll(0.200)
    obs_stale = adapter.build_dict(sim_time_s=0.200)
    assert obs_stale["telemetry_valid"][0] == 0.0
    assert obs_stale["telemetry_age_ms"][0] == pytest.approx(190.0, abs=1e-3)
    assert np.allclose(obs_stale["attitude"], 0.0)
    assert np.allclose(obs_stale["angular_rate"], 0.0)
