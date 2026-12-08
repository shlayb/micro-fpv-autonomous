"""Gymnasium RL environment for BETAFPV Air65 II (Phase 6, Stage 1 Hover/Rate Task).

Implements PROMPT_AND_PRD.md (v0.2-draft), Sections 16, 20, and 31:
- Conforms strictly to Gymnasium `reset(seed=None, options=None)` and
  `step(action) -> (obs, reward, terminated, truncated, info)` API.
- Runs 100% **headless** by default (`render_mode=None`), never importing Panda3D
  unless rendering is explicitly requested.
- Uniform `Box[-1, 1]` 4-channel action space mapped through RC-standard
  1000-2000 us pulse widths into the 4,000 Hz Betaflight-inspired controller
  and 10,000 Hz 6-DOF RK4 physics core.
- Zero shared mutable state across environment instances (safe for VecEnv).
- Deterministic seeding reproduces identical trajectories, observations, and rewards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from air65sim.core.events import SimEventType
from air65sim.core.simulator import SimulationCore
from air65sim.core.state import RigidBodyState
from air65sim.physics.obstacles import (
    DEFAULT_ARENA_GATES,
    GateCollisionChecker,
    GateObstacleSpec,
)
from air65sim.physics.quaternion import quat_from_euler_xyz, quat_to_rotation_matrix
from air65sim.rl.action import build_action_space, sanitize_action
from air65sim.rl.observation import Stage1HoverObservationBuilder
from air65sim.rl.reward import HoverRewardCalculator, HoverRewardConfig
from air65sim.utils.config import load_vehicle_config


@dataclass(frozen=True)
class Air65EnvConfig:
    """Configuration for `Air65GymEnv` Stage 1 hover/attitude-rate task."""

    vehicle_name: str = "air65_champion"
    rl_action_hz: float = 50.0
    max_episode_steps: int = 250  # 5.0 s at 50 Hz
    high_fidelity: bool = False  # Level-3 motor lag + voltage sag + whoop aerodynamics + TPA
    target_position_w: tuple[float, float, float] = (0.0, 0.0, 1.0)
    # Initial spawn & perturbation ranges (Stage 1 stabilization recovery)
    randomize_init: bool = True
    init_pos_noise_m: float = 0.15
    init_tilt_noise_rad: float = 0.12  # ~7 deg
    init_vel_noise_m_s: float = 0.15
    # Safety & termination bounds
    arena_half_extent_xy_m: float = 4.0
    arena_max_z_m: float = 4.0
    crash_z_m: float = 0.05
    min_upright_cos: float = 0.25  # ~75.5 deg tilt triggers flip termination
    enable_gate_collision: bool = True
    gates: tuple[GateObstacleSpec, ...] = DEFAULT_ARENA_GATES
    hover_success_radius_m: float = 0.50
    reward: HoverRewardConfig = field(default_factory=HoverRewardConfig)


class Air65GymEnv(gym.Env[NDArray[np.float32], NDArray[np.float32]]):
    """Gymnasium environment wrapping headless `SimulationCore` for Stage 1 RL."""

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 60}

    def __init__(
        self,
        *,
        project_root: str | Path | None = None,
        config: Air65EnvConfig | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode={render_mode!r}; expected None, 'rgb_array', or 'human'."
            )

        self.project_root = (
            Path(__file__).resolve().parents[3]
            if project_root is None
            else Path(project_root)
        )
        self.config = config or Air65EnvConfig()
        self.render_mode = render_mode

        self._obs_builder = Stage1HoverObservationBuilder()
        self._reward_calc = HoverRewardCalculator(self.config.reward)

        self.action_space = build_action_space()
        self.observation_space = self._obs_builder.space

        self.sim = SimulationCore.from_project_configs(
            self.project_root,
            vehicle_name=self.config.vehicle_name,
            seed=0,
            rl_action_hz=self.config.rl_action_hz,
            enable_ground_plane=True,
            record_flight_log=False,
            high_fidelity=self.config.high_fidelity,
        )
        hover_cmd = self.sim.motor_lookup.estimate_hover_motor_command(
            self.sim.props.mass_kg,
            gravity_m_s2=self.sim.config.gravity_m_s2,
        )
        self._hover_throttle_action: float = float(np.clip(2.0 * hover_cmd - 1.0, -1.0, 1.0))
        self._target_pos = np.array(self.config.target_position_w, dtype=np.float64)
        self._prev_action = np.array([0.0, 0.0, 0.0, self._hover_throttle_action], dtype=np.float64)
        self._step_count: int = 0
        self._episode_pos_err_sum: float = 0.0
        self._episode_jerk_sum: float = 0.0
        self._gate_collider: GateCollisionChecker | None = (
            GateCollisionChecker(self.config.gates) if self.config.enable_gate_collision else None
        )
        self._prev_position_w: NDArray[np.float64] = self._target_pos.copy()
        self._last_gate_hit_part: str | None = None
        self._renderer: Any = None

    def _ensure_renderer(self) -> Any:
        """Lazily initialize Panda3D renderer ONLY when `render()` is explicitly called."""
        if self._renderer is not None or self.render_mode is None:
            return self._renderer

        from air65sim.visualization.renderer import Panda3DRenderer, RendererConfig

        veh_cfg = load_vehicle_config(
            self.project_root / "configs" / "vehicles" / f"{self.config.vehicle_name}.yaml"
        )
        mode = "offscreen" if self.render_mode == "rgb_array" else "window"
        self._renderer = Panda3DRenderer(
            self.sim.motor_layout,
            vehicle_cfg=veh_cfg,
            config=RendererConfig(
                mode=mode,  # type: ignore[arg-type]
                enable_fpv_camera=(mode == "offscreen"),
                enable_chase_camera=True,
            ),
        )
        return self._renderer

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)

        # Derive deterministic sensor seed from Gymnasium's per-instance RNG
        sensor_seed = int(self.np_random.integers(0, 2**31 - 1))

        if options and "initial_state" in options:
            init_state = options["initial_state"]
        elif self.config.randomize_init:
            pos_noise = self.np_random.uniform(
                -self.config.init_pos_noise_m, self.config.init_pos_noise_m, size=3
            )
            init_pos = self._target_pos + pos_noise
            init_pos[2] = max(0.35, float(init_pos[2]))

            tilt_roll = float(
                self.np_random.uniform(-self.config.init_tilt_noise_rad, self.config.init_tilt_noise_rad)
            )
            tilt_pitch = float(
                self.np_random.uniform(-self.config.init_tilt_noise_rad, self.config.init_tilt_noise_rad)
            )
            yaw = float(self.np_random.uniform(-np.pi, np.pi))
            init_vel = self.np_random.uniform(
                -self.config.init_vel_noise_m_s, self.config.init_vel_noise_m_s, size=3
            )
            init_state = RigidBodyState.zeros(
                position_w=init_pos,
                velocity_w=init_vel,
                quaternion_wb=quat_from_euler_xyz(tilt_roll, tilt_pitch, yaw),
            )
        else:
            init_state = RigidBodyState.zeros(position_w=self._target_pos)

        sensor_obs = self.sim.reset(initial_state=init_state, seed=sensor_seed)
        self._prev_action = np.array([0.0, 0.0, 0.0, self._hover_throttle_action], dtype=np.float64)
        self._step_count = 0
        self._prev_position_w = self.sim.state.position_w.copy()
        self._last_gate_hit_part = None
        self._episode_pos_err_sum = 0.0
        self._episode_jerk_sum = 0.0

        obs = self._obs_builder.build(
            sensor_obs=sensor_obs,
            state=self.sim.state,
            target_position_w=self._target_pos,
            prev_action=self._prev_action,
        )
        info: dict[str, Any] = {
            "sim_time_s": self.sim.state.time_s,
            "position_w": self.sim.state.position_w.copy(),
            "position_error_m": float(np.linalg.norm(self._target_pos - self.sim.state.position_w)),
            "termination_reason": None,
            "reward_components": {},
        }
        return obs, info

    def _check_termination(
        self,
        state: RigidBodyState,
        events: tuple[Any, ...],
        *,
        prev_position_w: NDArray[np.float64] | None = None,
    ) -> str | None:
        self._last_gate_hit_part = None
        if not (
            np.all(np.isfinite(state.position_w))
            and np.all(np.isfinite(state.velocity_w))
            and np.all(np.isfinite(state.quaternion_wb))
            and np.all(np.isfinite(state.omega_b))
        ):
            return "non_finite_state"

        if any(e.event_type == SimEventType.GROUND_CONTACT for e in events) or (
            float(state.position_w[2]) <= self.config.crash_z_m
        ):
            return "ground_crash"

        if any(e.event_type == SimEventType.BATTERY_DEPLETED for e in events):
            return "battery_depleted"

        rot_wb = quat_to_rotation_matrix(state.quaternion_wb)
        if float(rot_wb[2, 2]) < self.config.min_upright_cos:
            return "inverted_flip"

        if (
            abs(float(state.position_w[0])) > self.config.arena_half_extent_xy_m
            or abs(float(state.position_w[1])) > self.config.arena_half_extent_xy_m
            or float(state.position_w[2]) > self.config.arena_max_z_m
        ):
            return "out_of_bounds"

        if self._gate_collider is not None:
            hit = (
                self._gate_collider.check_segment(prev_position_w, state.position_w)
                if prev_position_w is not None
                else self._gate_collider.check_point(state.position_w)
            )
            if hit.collided:
                self._last_gate_hit_part = f"{hit.gate_name}/{hit.part_name}"
                return "gate_collision"

        return None

    def step(
        self,
        action: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        act = sanitize_action(action)
        step_duration = 1.0 / self.config.rl_action_hz

        prev_pos = self._prev_position_w.copy()
        step_res = self.sim.step_action(act, duration_s=step_duration, armed=True)
        self._step_count += 1

        state = step_res.state
        self._prev_position_w = state.position_w.copy()
        sensor_obs = step_res.sensor_observation
        term_reason = self._check_termination(state, step_res.events, prev_position_w=prev_pos)
        terminated = term_reason is not None
        truncated = (not terminated) and (self._step_count >= self.config.max_episode_steps)

        breakdown = self._reward_calc.compute(
            state=state,
            target_position_w=self._target_pos,
            action=act,
            prev_action=self._prev_action,
            crashed=terminated,
        )

        pos_err = float(np.linalg.norm(self._target_pos - state.position_w))
        action_jerk = float(np.linalg.norm(act - self._prev_action))
        self._episode_pos_err_sum += pos_err
        self._episode_jerk_sum += action_jerk
        self._prev_action = act.copy()

        obs = self._obs_builder.build(
            sensor_obs=sensor_obs,
            state=state,
            target_position_w=self._target_pos,
            prev_action=self._prev_action,
        )

        rot_wb = quat_to_rotation_matrix(state.quaternion_wb)
        mean_pos_err = self._episode_pos_err_sum / max(1, self._step_count)
        is_success = bool(truncated and (mean_pos_err <= self.config.hover_success_radius_m))

        info: dict[str, Any] = {
            "sim_time_s": state.time_s,
            "step_count": self._step_count,
            "position_w": state.position_w.copy(),
            "position_error_m": pos_err,
            "upright_cos": float(rot_wb[2, 2]),
            "action_jerk": action_jerk,
            "battery_voltage_v": state.battery.terminal_voltage_v,
            "battery_soc": state.battery.soc,
            "termination_reason": term_reason,
            "gate_collision_part": self._last_gate_hit_part,
            "is_success": is_success,
            "reward_components": breakdown.components,
        }
        return obs, breakdown.total, terminated, truncated, info

    def render(self) -> NDArray[np.uint8] | None:
        if self.render_mode is None:
            return None
        renderer = self._ensure_renderer()
        if renderer is None:
            return None
        if self.render_mode == "rgb_array":
            return renderer.capture_chase_rgb(self.sim.state, self.sim.sensor_observation)
        renderer.render_window_frame(self.sim.state, self.sim.sensor_observation)
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
