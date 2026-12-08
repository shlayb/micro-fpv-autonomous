"""Tests verifying Python GCS is strictly read-only and segregates FC telemetry vs Ground Truth (§24)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from air65sim.communication.mavlink import (
    FCTelemetrySnapshot,
    MAVLinkPublisher,
    MAVLinkReceiver,
    MAVLinkScheduleConfig,
    VirtualMAVLinkLink,
)
from air65sim.controller.pid import ArmingState
from air65sim.core import RigidBodyState, SimulationCore
from air65sim.ground_control import PythonGroundControlStation

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_gcs_enabled_vs_disabled_produces_bit_identical_physics_trajectory() -> None:
    def _run(*, enable_gcs: bool) -> tuple[np.ndarray, np.ndarray]:
        sim = SimulationCore.from_project_configs(
            PROJECT_ROOT, high_fidelity=True, seed=99, record_flight_log=False
        )
        sim.reset(initial_state=RigidBodyState.zeros(position_w=(0.0, 0.0, 1.0)), seed=99)
        m_link = VirtualMAVLinkLink()
        m_pub = MAVLinkPublisher(m_link, schedule_config=MAVLinkScheduleConfig(attitude_hz=20.0))
        m_rx = MAVLinkReceiver(m_link)
        gcs = PythonGroundControlStation() if enable_gcs else None

        action = np.array([0.05, -0.04, 0.02, -0.36], dtype=np.float64)
        for _ in range(10):  # 0.20 s
            res = sim.step_action(action, duration_s=0.02, armed=True)
            obs = res.sensor_observation
            ctrl = res.controller_output
            fc_snap = FCTelemetrySnapshot(
                sim_time_s=res.state.time_s,
                estimated_quaternion_wb=obs.estimated_quaternion_wb,
                estimated_angular_rate_b_rad_s=obs.gyro_rad_s,
                arming_state=ctrl.arming_state if ctrl is not None else ArmingState.DISARMED,
                battery_voltage_v=obs.battery_voltage_v,
                battery_current_a=res.state.battery.current_a,
                battery_soc=res.state.battery.soc,
                rc_pulse_widths=ctrl.rc_command.raw_us if ctrl is not None else None,
            )
            m_pub.publish_due(fc_snap)
            m_rx.poll(res.state.time_s)
            if gcs is not None:
                snap = gcs.update(
                    sim_time_s=res.state.time_s,
                    mavlink_rx=m_rx,
                    debug_ground_truth_state=res.state,
                    rl_mode="telemetry_only",
                    rl_action=action,
                )
                assert snap.is_read_only is True
                assert snap.telemetry.source_label == "FC MAVLINK TELEMETRY (ESTIMATED)"
                assert snap.debug_ground_truth is not None
                assert snap.debug_ground_truth.source_label == "SIMULATED/GROUND_TRUTH (DEBUG ONLY)"

        if gcs is not None:
            report = gcs.format_status_report()
            assert "FC MAVLINK TELEMETRY" in report
            assert "SIMULATED/GROUND_TRUTH" in report
        return sim.state.position_w.copy(), sim.state.quaternion_wb.copy()

    pos_no_gcs, q_no_gcs = _run(enable_gcs=False)
    pos_with_gcs, q_with_gcs = _run(enable_gcs=True)

    assert np.array_equal(pos_no_gcs, pos_with_gcs)
    assert np.array_equal(q_no_gcs, q_with_gcs)
