"""The racing autopilot: lands, banks at most 30 deg, and aims at the gate centers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("stable_baselines3")

from air65sim.gpu.race_env import WarpGateRaceVecEnv
from air65sim.rl import racing_pretrain
from air65sim.rl.pretrain import TeacherConfig, pretrain_gate_race
from air65sim.rl.racing_pretrain import RacingTeacherConfig
from air65sim.rl.visual_env import VirtualEcosystemEnvConfig
from air65sim.utils.config import load_rl_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "rl" / "racing_pretrain.yaml"
N = 12


def fly(teacher) -> dict[str, np.ndarray]:
    """One lap per environment with the autopilot; the camera is not needed for that."""
    env = WarpGateRaceVecEnv(
        N, VirtualEcosystemEnvConfig(vehicle_name="air65_racing"), project_root=ROOT, device="cpu"
    )
    env.camera.render = lambda pos, *_, **__: np.zeros((len(pos), 240, 320), np.uint8)  # type: ignore[method-assign]
    env.reset()
    pilot = teacher.build_autopilot(env.reference, env._hover_throttle_action)
    landed, steps, tilt, off_center = np.zeros(N, bool), np.zeros(N), [], []
    flying = np.ones(N, bool)
    while flying.any():
        states = zip(env.position_w, env.velocity_w, env.quaternion_wb)
        sticks = [pilot.sticks(*state, env.tracker(i)) for i, state in enumerate(states)]
        _, _, dones, infos = env.step(np.stack(sticks))
        for i in np.flatnonzero(flying):
            bonus = infos[i]["reward_components"]["gate_pass_bonus"]
            if bonus > 0.0:  # bonus = 100 * (0.7 + 0.3 * exp(-4 * error^2))
                off_center.append(np.sqrt(-np.log((bonus / 100.0 - 0.7) / 0.3) / 4.0))
            if dones[i]:
                landed[i], steps[i] = infos[i]["landed_safely"], infos[i]["step_count"]
        flying &= ~dones
        q = env.quaternion_wb[flying]
        tilt.extend(np.degrees(np.arccos(1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2))))
    return {
        "landed": landed,
        "lap_s": steps / 20.0,
        "tilt": np.array(tilt),
        "error": np.array(off_center),
    }


def test_racing_autopilot_is_faster_and_closer_to_the_gate_centers():
    racing, careful = fly(RacingTeacherConfig()), fly(TeacherConfig())
    assert racing["landed"].all() and careful["landed"].all()
    assert racing["tilt"].max() < 31.0
    assert len(racing["error"]) == 4 * N
    # The careful pilot aims better at these low gates (7 cm) than at the old high ones (10 cm)
    assert racing["error"].mean() < min(0.08, careful["error"].mean())
    assert np.quantile(racing["error"], 0.95) < 0.13
    assert racing["lap_s"].mean() < careful["lap_s"].mean() - 1.0


def test_config_limits_bank_and_uses_the_racing_camera():
    overrides = load_rl_config(CONFIG).env_overrides
    env = VirtualEcosystemEnvConfig(**overrides)
    assert np.degrees(np.arccos(env.tilt_comfort_cos)) == pytest.approx(30.0, abs=0.1)
    assert (env.camera_tilt_deg, env.hfov_deg) == (30.0, 128.0)


def test_near_plane_hides_the_ducts_from_a_tilted_camera():
    from air65sim.gpu.camera import duct_silhouette
    from air65sim.sensors.camera import FPVCameraConfig
    from tests.test_warp_flight import make_core

    layout = make_core().motor_layout
    rim = {
        tilt: duct_silhouette(
            FPVCameraConfig(width=320, height=240, hfov_deg=125.0, tilt_deg=tilt), layout
        )
        for tilt in (15.0, 30.0)
    }
    assert np.count_nonzero(rim[15.0][:173]) == 370  # measured in Panda3D frames
    assert not rim[30.0].any()


def test_racing_pretrain_command_writes_a_checkpoint(tmp_path: Path, monkeypatch):
    seen = {}

    def short_run(**kwargs):
        seen["teacher"] = kwargs["teacher"]
        kwargs |= {"rounds": 2, "steps_per_round": 80, "epochs_per_round": 1, "net_arch": (16,)}
        seen["path"] = pretrain_gate_race(**kwargs)

    monkeypatch.setattr(racing_pretrain.pretrain, "pretrain_gate_race", short_run)
    racing_pretrain.main(
        ["--backend", "warp", "--sim-device", "cpu", "--n-envs", "4", "--output-dir", str(tmp_path)]
    )
    assert isinstance(seen["teacher"], RacingTeacherConfig)
    assert seen["path"].name.startswith("racing_pretrained_seed42_")
