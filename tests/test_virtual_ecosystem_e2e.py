"""End-to-end 11-scenario acceptance test for the Virtual FPV Ecosystem (Addendum v0.3, §25).

Verifies:
1-9.  `interactive_sim` Air65 Champion (high-fidelity Level-3 motor lag + aero + FC):
      RC input via VirtualRCTransmitter/VirtualRCLink -> 4 motors & 6-DOF physics ->
      Panda3D FPV camera -> VirtualVideoLink -> VirtualVideoReceiver ->
      FC estimator ATTITUDE @ 20 Hz -> MAVLink 2 bytes -> VirtualMAVLinkLink ->
      MAVLinkReceiver -> RLObservationAdapter (`telemetry_plus_video`, zero GT) &
      read-only Python GCS sharing the exact same received telemetry & video.
10.   Repeat under realistic link impairments (delay, jitter, packet loss, video drop,
      analog degradation, and RC timeout failsafe) with deterministic reproducibility.
11.   Repeat in `headless_state_rl` mode (zero Panda3D, zero GCS) proving internal MAVLink
      remains active and enabling GCS or UDP mirror produces bit-identical physics trajectories.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from air65sim.communication import (
    EcosystemConfig,
    LinkImpairmentConfig,
    VirtualFPVEcosystem,
)
from air65sim.communication.mavlink import UDPMirrorConfig
from air65sim.communication.rc import RCFailsafeConfig
from air65sim.communication.video import AnalogFPVEffectsConfig
from air65sim.controller.pid import ArmingState
from air65sim.core.events import SimEventType
from air65sim.core.state import RigidBodyState

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_e2e_scenarios_1_to_9_interactive_sim_full_virtual_fpv_ecosystem() -> None:
    cfg = EcosystemConfig(
        vehicle_name="air65_champion",
        runtime_mode="interactive_sim",
        observation_mode="telemetry_plus_video",
        high_fidelity_physics=True,
        seed=42,
        policy_rate_hz=20.0,
        rc_update_rate_hz=100.0,
        video_capture_rate_hz=60.0,
    )
    with VirtualFPVEcosystem(PROJECT_ROOT, cfg) as eco:
        obs0 = eco.reset(initial_state=RigidBodyState.zeros(position_w=(0.0, 0.0, 1.0)), seed=42)
        assert obs0["telemetry_valid"][0] == 1.0
        assert obs0["video_valid"][0] == 1.0
        assert obs0["fpv_frame"].shape == cfg.video_camera.frame_shape

        # Run 0.50 s (10 policy steps @ 20 Hz) sending gentle hover + roll command via Virtual RC
        action = np.array([0.08, -0.05, 0.02, -0.35], dtype=np.float64)
        for step_i in range(10):
            res = eco.step_policy_action(action, armed=True, rl_episode=1)

        # Verify 4 motors spun up & physics updated pose
        assert float(np.mean(res.ground_truth_state.motor_omega_rad_s)) > 1500.0
        assert not np.allclose(res.ground_truth_state.position_w, [0.0, 0.0, 1.0])

        # Verify MAVLink ATTITUDE ran at exact 20 Hz simulation time (11 msgs over [0.0, 0.5] s)
        m_stats = eco.mavlink_rx.statistics(res.sim_time_s)
        assert m_stats.attitude_messages_received == 11
        assert m_stats.measured_attitude_hz == pytest.approx(20.0, rel=1e-2)
        assert m_stats.parse_errors == 0

        # Verify RL observation came strictly from parsed MAVLink + VirtualVideoReceiver (no GT!)
        assert res.policy_observation["telemetry_valid"][0] == 1.0
        assert res.policy_observation["video_valid"][0] == 1.0
        assert "privileged_pos_err_w" not in res.policy_observation
        assert float(np.std(res.policy_observation["fpv_frame"])) > 3.0

        # Verify GCS received the exact same telemetry & video frame as laptop RL adapter
        assert res.gcs_snapshot is not None
        assert res.gcs_snapshot.is_read_only is True
        assert res.gcs_snapshot.telemetry.attitude_valid is True
        assert res.gcs_snapshot.fpv.valid is True
        assert res.gcs_snapshot.fpv.frame_image is not None
        assert np.array_equal(res.gcs_snapshot.fpv.frame_image, res.policy_observation["fpv_frame"])
        assert len(eco.telemetry_log) == 10


def test_e2e_scenario_10_impaired_links_failsafe_and_reproducibility() -> None:
    def _run_impaired() -> tuple[np.ndarray, int, int, bool]:
        cfg = EcosystemConfig(
            vehicle_name="air65_champion",
            runtime_mode="headless_visual_rl",
            observation_mode="telemetry_plus_video",
            high_fidelity_physics=True,
            seed=123,
            policy_rate_hz=20.0,
            mavlink_impairment=LinkImpairmentConfig(
                latency_ms=15.0, jitter_ms=4.0, packet_loss_probability=0.15, seed=101
            ),
            rc_impairment=LinkImpairmentConfig(
                latency_ms=8.0, jitter_ms=2.0, packet_loss_probability=0.10, seed=303
            ),
            rc_failsafe=RCFailsafeConfig(timeout_ms=100.0),
            video_impairment=LinkImpairmentConfig(
                latency_ms=20.0, jitter_ms=4.0, packet_loss_probability=0.20, max_queue_size=4, seed=202
            ),
            video_analog_effects=AnalogFPVEffectsConfig(
                enabled=True, noise_level=0.25, interference_level=0.30, seed=203
            ),
        )
        with VirtualFPVEcosystem(PROJECT_ROOT, cfg) as eco:
            eco.reset(initial_state=RigidBodyState.zeros(position_w=(0.0, 0.0, 1.2)), seed=123)
            action = np.array([0.04, -0.03, 0.0, -0.32], dtype=np.float64)
            # Active flight for 0.25 s (5 steps)
            for _ in range(5):
                eco.step_policy_action(action, armed=True)

            # Disconnect RC link for 0.20 s (4 steps > 100 ms timeout) -> MUST enter FC FAILSAFE
            eco.rc_link.disconnect()
            failsafe_seen = False
            for _ in range(4):
                res = eco.step_policy_action(action, armed=True)
                if res.rc_output.failsafe_active or any(
                    e.event_type is SimEventType.RC_FAILSAFE_ENTERED for e in res.events
                ):
                    failsafe_seen = True

            assert eco.sim.controller.arming_state is ArmingState.FAILSAFE
            assert eco.video_rx is not None
            v_drops = eco.video_rx.statistics(res.sim_time_s).link_dropped_frames
            m_drops = eco.mavlink_link.statistics().dropped_loss_count
            return res.ground_truth_state.position_w.copy(), m_drops, v_drops, failsafe_seen

    pos_a, md_a, vd_a, fs_a = _run_impaired()
    pos_b, md_b, vd_b, fs_b = _run_impaired()

    # Exact deterministic reproducibility across isolated physics + 3 independent link RNG streams
    assert fs_a is True and fs_b is True
    assert np.array_equal(pos_a, pos_b)
    assert md_a == md_b
    assert vd_a == vd_b


def test_e2e_scenario_11_headless_state_rl_and_gcs_udp_zero_trajectory_impact() -> None:
    def _run_headless(*, enable_gcs: bool, enable_udp: bool) -> tuple[np.ndarray, np.ndarray, int]:
        cfg = EcosystemConfig(
            vehicle_name="air65_champion",
            runtime_mode="headless_state_rl",
            observation_mode="telemetry_only",
            high_fidelity_physics=True,
            seed=77,
            policy_rate_hz=20.0,
            enable_video=False,
            enable_gcs=enable_gcs,
            mavlink_udp_mirror=UDPMirrorConfig(enabled=enable_udp, host="127.0.0.1", port=14559),
        )
        with VirtualFPVEcosystem(PROJECT_ROOT, cfg) as eco:
            assert eco._renderer is None  # strictly headless: zero Panda3D instantiated
            eco.reset(initial_state=RigidBodyState.zeros(position_w=(0.0, 0.0, 1.0)), seed=77)
            action = np.array([-0.05, 0.06, -0.02, -0.35], dtype=np.float64)
            for _ in range(10):  # 0.50 s
                res = eco.step_policy_action(action, armed=True)
            assert res.policy_observation["telemetry_valid"][0] == 1.0
            att_count = eco.mavlink_rx.statistics(res.sim_time_s).attitude_messages_received
            return (
                res.ground_truth_state.position_w.copy(),
                res.ground_truth_state.quaternion_wb.copy(),
                att_count,
            )

    pos_base, q_base, att_base = _run_headless(enable_gcs=False, enable_udp=False)
    pos_gcs, q_gcs, att_gcs = _run_headless(enable_gcs=True, enable_udp=False)
    pos_udp, q_udp, att_udp = _run_headless(enable_gcs=True, enable_udp=True)

    # Internal MAVLink stays active at 20 Hz in headless_state_rl
    assert att_base == 11 and att_gcs == 11 and att_udp == 11
    # Enabling GCS or UDP mirror NEVER alters physics trajectory (bit-for-bit identical!)
    assert np.array_equal(pos_base, pos_gcs)
    assert np.array_equal(q_base, q_gcs)
    assert np.array_equal(pos_base, pos_udp)
    assert np.array_equal(q_base, q_udp)
