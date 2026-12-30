"""The real 7 m x 4.5 m room: bounds shared by all simulators, and looks that the detector ignores."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from air65sim.core.state import RigidBodyState
from air65sim.perception.gate_detector import HSVContourGateDetector
from air65sim.physics.arena import DEFAULT_ARENA, ArenaSpec
from air65sim.physics.obstacles import DEFAULT_ARENA_GATES
from air65sim.rl.visual_env import VirtualEcosystemEnvConfig, VirtualEcosystemGymEnv
from tests.test_warp_flight import make_core

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTSIDE = {
    "west": (-2.48, 1.0, 0.6),
    "east": (4.48, 1.0, 0.6),
    "south": (-1.0, -1.23, 0.6),
    "north": (-1.0, 3.23, 0.6),
    "pipes": (-1.0, 1.0, 2.65),
}


def test_room_is_7_by_4_5_m_and_holds_every_gate_and_the_start() -> None:
    room = DEFAULT_ARENA
    assert room.x_max_m - room.x_min_m == pytest.approx(7.0)
    assert room.y_max_m - room.y_min_m == pytest.approx(4.5)
    assert room.contains((0.0, 0.0, 0.0))
    for gate in DEFAULT_ARENA_GATES:
        assert gate.gate_bottom_height_m + gate.outer_size_m < room.max_altitude_m
        for side in (-0.5, 0.5):  # half a meter behind and in front of the opening
            x, y, z = gate.opening_center_w
            nx, ny = gate.resolved_pass_dir_xy
            along = side * gate.outer_size_m
            assert room.contains((x + side * nx - along * ny, y + side * ny + along * nx, z))


@pytest.mark.parametrize("where", OUTSIDE)
def test_touching_a_wall_the_net_or_the_pipes_ends_the_flight(where: str) -> None:
    assert not DEFAULT_ARENA.contains(OUTSIDE[where])
    env = VirtualEcosystemGymEnv(
        project_root=PROJECT_ROOT,
        config=VirtualEcosystemEnvConfig(
            observation_mode="telemetry_only", takeoff_from_ground=False, randomize_init=False
        ),
    )
    try:
        env.reset(
            seed=1, options={"initial_state": RigidBodyState.zeros(position_w=OUTSIDE[where])}
        )
        _obs, _rew, terminated, _trunc, info = env.step(np.zeros(4, dtype=np.float32))
        assert terminated and info["termination_reason"] == "out_of_bounds"
    finally:
        env.close()


def test_warp_environment_uses_the_same_room() -> None:
    from air65sim.gpu.race_env import WarpGateRaceVecEnv

    starts = [*OUTSIDE.values(), (0.0, 0.0, 0.6)]
    env = WarpGateRaceVecEnv(
        len(starts),
        VirtualEcosystemEnvConfig(
            observation_mode="gate_detector_240p", takeoff_from_ground=False, randomize_init=False
        ),
        project_root=PROJECT_ROOT,
        device="cpu",
    )
    try:
        env.reset()
        env.flight.state["pos"][:] = starts
        _obs, _rew, dones, infos = env.step(np.zeros((len(starts), 4), dtype=np.float32))
        assert [i["termination_reason"] for i in infos] == ["out_of_bounds"] * 5 + [None]
        assert dones.tolist() == [True] * 5 + [False]
    finally:
        env.close()


def test_invalid_rooms_are_rejected() -> None:
    with pytest.raises(ValueError):
        ArenaSpec(x_min_m=1.0, x_max_m=0.0)
    with pytest.raises(ValueError):
        ArenaSpec(max_altitude_m=5.0)


def test_nothing_in_the_room_itself_is_gate_colored() -> None:
    """Render the room without gates from its corners: the HSV detector must see nothing."""
    pytest.importorskip("panda3d.core")
    from air65sim.visualization.renderer import Panda3DRenderer, RendererConfig

    layout = make_core().motor_layout
    renderer = Panda3DRenderer(layout, config=RendererConfig(mode="offscreen"))
    try:
        for gate in DEFAULT_ARENA_GATES:
            renderer._arena_np.find(f"**/{gate.name}").removeNode()
        drone = renderer._rig.root_np
        for part in drone.findAllMatches("**/+GeomNode"):
            part.hide()  # its ducts are gate colored
        detector = HSVContourGateDetector()
        for x, y in ((-2.3, -1.0), (-2.3, 3.0), (4.3, -1.0), (4.3, 3.0)):
            for z in (0.3, 2.4):
                for heading in range(0, 360, 60):
                    drone.setPosHpr(x, y, z, heading, 0, 0)
                    frame = renderer._fpv_backend.capture()
                    assert frame.std() > 5.0  # the room is really in the picture
                    assert cv2.countNonZero(detector.color_mask(frame)) == 0
    finally:
        renderer.close()


def test_realistic_room_is_invisible_to_the_policy_camera() -> None:
    """The viewer's ray-traced room must not change a single pixel of what the policy sees."""
    core = pytest.importorskip("panda3d.core")
    from air65sim.visualization.realistic_room import DroneLight, RealisticRoom
    from air65sim.visualization.renderer import Panda3DRenderer, RendererConfig

    layout = make_core().motor_layout
    renderer = Panda3DRenderer(layout, config=RendererConfig(mode="offscreen"))
    try:
        policy = core.BitMask32.bit(1)
        people = core.PandaNode.getAllCameraMask() & ~policy
        camera = renderer._fpv_backend.camera_np.node()
        camera.setCameraMask(policy)
        renderer._rig.root_np.setPos(0.0, 0.0, 0.6)
        before = renderer._fpv_backend.capture()
        room = RealisticRoom(renderer._render_np)
        room.root_np.hide(policy)
        renderer._arena_np.hide(people)
        people_only = renderer._render_np.attachNewNode("people_rig")
        DroneLight(renderer._render_np, people_only).update(room.light_at((0.0, 0.0, 0.6)))
        room.update((0.0, 0.0, 0.6), (0.0, 0.0, 0.6))
        np.testing.assert_array_equal(renderer._fpv_backend.capture(), before)
        camera.setCameraMask(people)
        assert np.abs(renderer._fpv_backend.capture().astype(int) - before).mean() > 5.0
    finally:
        renderer.close()


def test_baked_light_belongs_to_the_current_gates() -> None:
    """Fails when gates moved without running `scripts/bake_room_light.py` again."""
    from air65sim.visualization.realistic_room import MATERIALS, MODEL_PATH

    with np.load(MODEL_PATH) as saved:
        points = saved["position"][saved["material"] == MATERIALS.index("gate")]
    assert points[:, 2].min() == pytest.approx(DEFAULT_ARENA_GATES[0].gate_bottom_height_m, abs=1e-3)
    for gate in DEFAULT_ARENA_GATES:
        near = np.hypot(*(points[:, :2] - gate.center_xy).T) < 0.51
        assert near.any()
        span = np.ptp(points[near], axis=0)
        assert max(span[0], span[1]) == pytest.approx(gate.outer_size_m, abs=0.06)


@pytest.mark.parametrize("course", ["basic_plus", "8_turn"])
def test_viewer_flies_a_state_estimate_policy_on_every_course(course: str, tmp_path: Path) -> None:
    """`--maps` together with `--policy`: the policy's filter must get the chosen course."""
    pytest.importorskip("panda3d.core")
    import subprocess
    import sys

    import gymnasium as gym
    from stable_baselines3 import PPO

    from air65sim.perception.state_observer import STATE_OBS_DIM, STATE_OBS_LIMIT
    from air65sim.rl.action import build_action_space

    class Spaces(gym.Env):  # an untrained policy with the right input and output is enough
        observation_space = gym.spaces.Box(
            -STATE_OBS_LIMIT, STATE_OBS_LIMIT, (STATE_OBS_DIM,), np.float32
        )
        action_space = build_action_space()

    policy = tmp_path / "policy.zip"
    PPO("MlpPolicy", Spaces(), device="cpu").save(policy)
    command = [
        sys.executable, "scripts/run_viewer.py", "--offscreen", "--plain-light",
        "--width", "160", "--height", "90", "--max-frames", "3",
        "--config", "configs/rl/racing_state.yaml", "--policy", str(policy), "--maps", course,
    ]  # fmt: skip
    done = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and "Traceback" not in done.stderr, done.stderr[-2000:]
