"""Architectural boundary tests proving ZERO ground-truth leakage into sim-to-real RL (Addendum §21)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from air65sim.communication.mavlink import (
    FCTelemetrySnapshot,
    MAVLinkPublisher,
    MAVLinkReceiver,
    MAVLinkScheduleConfig,
    VirtualMAVLinkLink,
)
from air65sim.controller.pid import ArmingState
from air65sim.physics.quaternion import quat_from_euler_xyz
from air65sim.rl.observation_adapter import (
    GroundTruthLeakError,
    ObservationAdapterConfig,
    RLObservationAdapter,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_observation_adapter_has_no_direct_physics_or_fc_imports() -> None:
    """Static AST guard: `observation_adapter.py` MUST NEVER import physics/FC/simulator internals."""
    adapter_path = PROJECT_ROOT / "src" / "air65sim" / "rl" / "observation_adapter.py"
    tree = ast.parse(adapter_path.read_text(encoding="utf-8"))
    forbidden_substrings = (
        "air65sim.core",
        "air65sim.physics",
        "air65sim.controller",
        "SimulationCore",
        "PhysicsEngine",
        "RigidBodyState",
        "BetaflightInspiredController",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden_substrings:
                    assert bad not in alias.name, f"Forbidden import {alias.name} in observation_adapter.py"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for bad in forbidden_substrings:
                assert bad not in mod, f"Forbidden import-from {mod} in observation_adapter.py"
                for alias in node.names:
                    assert bad not in alias.name, f"Forbidden symbol {alias.name} in observation_adapter.py"


def test_sim_to_real_observation_rejects_privileged_ground_truth_and_never_publishes_gps() -> None:
    link = VirtualMAVLinkLink()
    pub = MAVLinkPublisher(link, schedule_config=MAVLinkScheduleConfig(attitude_hz=20.0))
    rx = MAVLinkReceiver(link)
    adapter = RLObservationAdapter(rx, config=ObservationAdapterConfig(mode="telemetry_only"))

    # Trying to pass ground-truth position/velocity into telemetry_only raises GroundTruthLeakError
    with pytest.raises(GroundTruthLeakError):
        adapter.build_dict(sim_time_s=0.0, privileged_pos_err_w=[1.0, 2.0, 3.0])

    with pytest.raises(GroundTruthLeakError):
        adapter.build_dict(sim_time_s=0.0, privileged_vel_w=[0.5, 0.0, 0.0])

    # Estimator attitude differs intentionally from a hypothetical ground truth:
    # verify MAVLink ATTITUDE reflects estimator output (0.30 rad), NEVER ground truth (0.0 rad)
    fc_est = FCTelemetrySnapshot(
        sim_time_s=0.0,
        estimated_quaternion_wb=quat_from_euler_xyz(0.30, -0.10, 0.40),
        estimated_angular_rate_b_rad_s=np.array([0.5, 0.0, 0.0]),
        arming_state=ArmingState.ARMED,
    )
    records = pub.publish_due(fc_est)
    published_types = {r.msg_type for r in records}
    assert "GLOBAL_POSITION_INT" not in published_types
    assert "LOCAL_POSITION_NED" not in published_types
    assert "GPS_RAW_INT" not in published_types

    rx.poll(0.0)
    obs = adapter.build_dict(sim_time_s=0.0)
    assert obs["attitude"][0] == pytest.approx(0.30, abs=1e-4)
    assert "privileged_pos_err_w" not in obs
    assert "privileged_vel_w" not in obs
