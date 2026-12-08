"""Stage 2 Privileged Gate-Racing Gymnasium Environment (Phase 7 Observation Curriculum).

Implements `PROMPT_AND_PRD.md` (v0.2-draft), Section 20.3 Stage 2 & Milestone M7:
- Exposes body-frame relative gate position/orientation, lookahead next-gate vector,
  body-frame linear velocity, smooth 6D estimated attitude, virtual IMU gyro, battery
  voltage, mission landing flag, and previous action (`Box(28)`).
- Runs 100% **headless** (zero Panda3D import) at ~1,000+ FPS over the 10,000 Hz RK4
  physics engine, 4,000 Hz Betaflight-inspired rate PID, 4-gate solid obstacle loop,
  zero-crash soft landing, gentle roll/pitch stick rules, and provenance-audited
  `DomainRandomizationConfig`.
- EXPLICIT PROVENANCE BOUNDARY: `is_sim_to_real_clean = False` (`development_scaffold_only`).
  Never claim Stage 2 privileged results as camera-only or sim-to-real autonomy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import ArrayLike, NDArray

from air65sim.core.simulator import SimulationCore
from air65sim.core.state import RigidBodyState
from air65sim.physics.obstacles import (
    DEFAULT_ARENA_GATES,
    GateCollisionChecker,
    GateObstacleSpec,
    GateProgressTracker,
)
from air65sim.physics.quaternion import (
    quat_from_euler_xyz,
    quat_to_euler_xyz,
    quat_to_rotation_matrix,
)
from air65sim.rl.action import build_action_space, sanitize_action
from air65sim.rl.domain_randomization import DomainRandomizationConfig, DomainRandomizer
from air65sim.sensors.imu import SensorObservation

STAGE2_FEATURE_NAMES: tuple[str, ...] = (
    "gyro_x_rad_s",
    "gyro_y_rad_s",
    "gyro_z_rad_s",
    "est_rot_r00",
    "est_rot_r10",
    "est_rot_r20",
    "est_rot_r01",
    "est_rot_r11",
    "est_rot_r21",
    "rel_target_b_x_m",
    "rel_target_b_y_m",
    "rel_target_b_z_m",
    "rel_gate_normal_b_x",
    "rel_gate_normal_b_y",
    "rel_gate_normal_b_z",
    "rel_next_target_b_x_m",
    "rel_next_target_b_y_m",
    "rel_next_target_b_z_m",
    "vel_b_x_m_s",
    "vel_b_y_m_s",
    "vel_b_z_m_s",
    "altitude_agl_m",
    "ready_to_land",
    "battery_v_norm",
    "prev_action_roll",
    "prev_action_pitch",
    "prev_action_yaw",
    "prev_action_throttle",
)

_S2_LOW = np.array(
    [
        -40.0, -40.0, -40.0,                 # gyro [rad/s]
        -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,  # 6D attitude
        -15.0, -15.0, -15.0,                 # rel active target [m]
        -1.0, -1.0, -1.0,                    # rel active gate normal
        -15.0, -15.0, -15.0,                 # rel next target [m]
        -25.0, -25.0, -25.0,                 # body linear velocity [m/s]
        -1.0,                                # altitude AGL [m]
        0.0,                                 # ready_to_land flag
        -3.0,                                # battery voltage norm
        -1.0, -1.0, -1.0, -1.0,              # prev_action
    ],
    dtype=np.float32,
)
_S2_HIGH = np.array(
    [
        40.0, 40.0, 40.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        15.0, 15.0, 15.0,
        1.0, 1.0, 1.0,
        15.0, 15.0, 15.0,
        25.0, 25.0, 25.0,
        10.0,
        1.0,
        3.0,
        1.0, 1.0, 1.0, 1.0,
    ],
    dtype=np.float32,
)


class Stage2PrivilegedGateObservationBuilder:
    """Privileged relative-gate observation builder (PRD Section 20.3 Stage 2 scaffold)."""

    is_sim_to_real_clean: bool = False
    observation_stage: str = "stage2_privileged_gates"

    def __init__(self) -> None:
        self.feature_names = STAGE2_FEATURE_NAMES
        self.space = spaces.Box(
            low=_S2_LOW.copy(),
            high=_S2_HIGH.copy(),
            shape=(len(STAGE2_FEATURE_NAMES),),
            dtype=np.float32,
        )

    def build(
        self,
        *,
        sensor_obs: SensorObservation,
        state: RigidBodyState,
        tracker: GateProgressTracker,
        prev_action: ArrayLike,
    ) -> NDArray[np.float32]:
        rot_wb = quat_to_rotation_matrix(state.quaternion_wb)
        rot_bw = rot_wb.T
        rot_est = quat_to_rotation_matrix(sensor_obs.estimated_quaternion_wb)
        rot6d = np.array(
            [
                rot_est[0, 0], rot_est[1, 0], rot_est[2, 0],
                rot_est[0, 1], rot_est[1, 1], rot_est[2, 1],
            ],
            dtype=np.float64,
        )

        active_tgt_w = tracker.active_target_w()
        rel_tgt_b = rot_bw @ (active_tgt_w - state.position_w)

        idx = tracker.active_gate_index
        if idx is not None and tracker.gates:
            nx, ny = tracker.gates[idx].resolved_pass_dir_xy
            normal_w = np.array([nx, ny, 0.0], dtype=np.float64)
            # Lookahead: next gate in loop or landing pad if this is the final gate of target_laps
            next_passed = tracker.gates_passed + 1
            if tracker.target_laps > 0 and (next_passed // len(tracker.gates)) >= tracker.target_laps:
                next_tgt_w = tracker.landing_pad_w
            elif tracker.loop:
                next_tgt_w = np.array(
                    tracker.gates[next_passed % len(tracker.gates)].opening_center_w,
                    dtype=np.float64,
                )
            elif next_passed < len(tracker.gates):
                next_tgt_w = np.array(tracker.gates[next_passed].opening_center_w, dtype=np.float64)
            else:
                next_tgt_w = tracker.finish_position_w
        else:
            normal_w = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            next_tgt_w = active_tgt_w

        rel_normal_b = rot_bw @ normal_w
        rel_next_b = rot_bw @ (next_tgt_w - state.position_w)
        vel_b = rot_bw @ state.velocity_w
        alt_agl = float(state.position_w[2])
        land_flag = 1.0 if tracker.ready_to_land else 0.0
        batt_norm = (sensor_obs.battery_voltage_v - 3.85) / 0.50
        prev_act = np.asarray(prev_action, dtype=np.float64)

        raw = np.concatenate(
            (
                sensor_obs.gyro_rad_s,
                rot6d,
                rel_tgt_b,
                rel_normal_b,
                rel_next_b,
                vel_b,
                np.array([alt_agl, land_flag, batt_norm], dtype=np.float64),
                prev_act,
            )
        ).astype(np.float32)
        return np.clip(raw, _S2_LOW, _S2_HIGH)


@dataclass(frozen=True)
class Stage2GateEnvConfig:
    """Configuration for `Stage2GateRacingEnv` (headless privileged gate curriculum)."""

    vehicle_name: str = "air65_champion"
    rl_action_hz: float = 50.0
    max_episode_steps: int = 500  # 10.0 s at 50 Hz
    high_fidelity: bool = True
    takeoff_from_ground: bool = True
    liftoff_altitude_m: float = 0.20
    takeoff_grace_s: float = 1.80
    max_throttle_slew_per_s: float = 1.6
    max_roll_pitch_slew_per_s: float = 3.2
    max_yaw_slew_per_s: float = 4.0
    randomize_init: bool = True
    init_pos_noise_m: float = 0.12
    init_yaw_noise_rad: float = 0.16
    arena_half_extent_xy_m: float = 3.60
    arena_max_z_m: float = 3.00
    crash_z_m: float = 0.05
    min_upright_cos: float = 0.25
    enable_gate_collision: bool = True
    loop_gates: bool = True
    target_laps: int = 1
    landing_pad_w: tuple[float, float, float] = (0.0, 0.0, 0.0)
    landing_touchdown_z_m: float = 0.08
    landing_max_vz_m_s: float = 1.50
    landing_max_vxy_m_s: float = 1.80
    landing_min_upright_cos: float = 0.75
    landing_bonus: float = 150.0
    gates: tuple[GateObstacleSpec, ...] = DEFAULT_ARENA_GATES
    gate_pass_base_bonus: float = 100.0
    gate_progress_scale: float = 25.0
    gate_race_crash_penalty: float = 60.0
    domain_randomization: DomainRandomizationConfig = field(
        default_factory=lambda: DomainRandomizationConfig(enabled=False)
    )


class Stage2GateRacingEnv(gym.Env[NDArray[np.float32], NDArray[np.float32]]):
    """Headless Stage-2 Privileged Gate-Racing Gymnasium Environment (development scaffold)."""

    metadata = {"render_modes": []}
    is_sim_to_real_clean: bool = False
    observation_stage: str = "stage2_privileged_gates"

    def __init__(
        self,
        *,
        project_root: str | Path | None = None,
        config: Stage2GateEnvConfig | None = None,
    ) -> None:
        super().__init__()
        self.project_root = (
            Path(__file__).resolve().parents[3] if project_root is None else Path(project_root)
        )
        self.config = config or Stage2GateEnvConfig()
        cfg = self.config

        self._obs_builder = Stage2PrivilegedGateObservationBuilder()
        self.action_space = build_action_space()
        self.observation_space = self._obs_builder.space

        self.sim = SimulationCore.from_project_configs(
            self.project_root,
            vehicle_name=cfg.vehicle_name,
            seed=0,
            rl_action_hz=cfg.rl_action_hz,
            enable_ground_plane=True,
            record_flight_log=False,
            high_fidelity=cfg.high_fidelity,
        )
        self._domain_randomizer = DomainRandomizer(
            cfg.domain_randomization,
            nominal_props=self.sim.props,
            nominal_gates=cfg.gates,
            nominal_motor_cfg=self.sim.config.motor_dynamics,
            nominal_aero_cfg=self.sim.config.aerodynamics,
        )
        hover_cmd = self.sim.motor_lookup.estimate_hover_motor_command(
            self.sim.props.mass_kg, gravity_m_s2=self.sim.config.gravity_m_s2
        )
        self._hover_throttle_action = float(np.clip(2.0 * hover_cmd - 1.0, -1.0, 1.0))

        self._active_gates: tuple[GateObstacleSpec, ...] = cfg.gates
        self._gate_collider: GateCollisionChecker | None = (
            GateCollisionChecker(self._active_gates) if cfg.enable_gate_collision else None
        )
        self._gate_tracker = GateProgressTracker(
            self._active_gates,
            loop=cfg.loop_gates,
            target_laps=cfg.target_laps,
            landing_pad_w=cfg.landing_pad_w,
        )
        self._prev_action = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        self._prev_position_w = np.zeros(3, dtype=np.float64)
        self._prev_velocity_w = np.zeros(3, dtype=np.float64)
        self._prev_weighted_dist: float = 0.0
        self._has_lifted_off: bool = False
        self._step_count: int = 0
        self._last_gate_hit_part: str | None = None
        self._episode_pos_err_sum: float = 0.0
        self._episode_jerk_sum: float = 0.0

    def _weighted_dist(self, pos_w: NDArray[np.float64]) -> float:
        tgt = self._gate_tracker.active_target_w()
        dx = float(tgt[0] - pos_w[0])
        dy = float(tgt[1] - pos_w[1])
        dz = 1.45 * float(tgt[2] - pos_w[2])
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        sensor_seed = int(self.np_random.integers(0, 2**31 - 1))
        dr_sample = self._domain_randomizer.sample(self.np_random)
        self._domain_randomizer.apply_to_sim(self.sim, dr_sample)
        self._active_gates = dr_sample.gates
        self._gate_collider = (
            GateCollisionChecker(self._active_gates) if self.config.enable_gate_collision else None
        )
        self._gate_tracker = GateProgressTracker(
            self._active_gates,
            loop=self.config.loop_gates,
            target_laps=self.config.target_laps,
            landing_pad_w=self.config.landing_pad_w,
        )

        if options and "initial_state" in options:
            init_state = options["initial_state"]
        else:
            z0 = 0.0 if self.config.takeoff_from_ground else 0.90
            if self.config.randomize_init:
                px = float(self.np_random.uniform(-self.config.init_pos_noise_m, self.config.init_pos_noise_m))
                py = float(self.np_random.uniform(-self.config.init_pos_noise_m, self.config.init_pos_noise_m))
                yaw = float(
                    math.pi / 2.0
                    + self.np_random.uniform(-self.config.init_yaw_noise_rad, self.config.init_yaw_noise_rad)
                )
            else:
                px, py, yaw = 0.0, 0.0, math.pi / 2.0
            init_state = RigidBodyState.zeros(
                position_w=(px, py, z0),
                quaternion_wb=quat_from_euler_xyz(0.0, 0.0, yaw),
            )

        sensor_obs = self.sim.reset(
            initial_state=init_state,
            initial_soc=dr_sample.initial_battery_soc,
            seed=sensor_seed,
        )
        if self.sim.motor_bank is not None:
            if float(init_state.position_w[2]) > 0.15:
                hover_cmd = self.sim.motor_lookup.estimate_hover_motor_command(
                    self.sim.props.mass_kg, gravity_m_s2=self.sim.config.gravity_m_s2
                )
                _t, w_h, _i = self.sim.motor_lookup.evaluate_fast_si(hover_cmd)
                self.sim.motor_bank.reset((w_h, w_h, w_h, w_h))
            else:
                self.sim.motor_bank.reset((0.0, 0.0, 0.0, 0.0))

        self._has_lifted_off = float(init_state.position_w[2]) >= self.config.liftoff_altitude_m
        init_thr = -1.0 if not self._has_lifted_off else self._hover_throttle_action
        self._prev_action = np.array([0.0, 0.0, 0.0, init_thr], dtype=np.float64)
        self._prev_position_w = self.sim.state.position_w.copy()
        self._prev_velocity_w = self.sim.state.velocity_w.copy()
        self._prev_weighted_dist = self._weighted_dist(self._prev_position_w)
        self._step_count = 0
        self._last_gate_hit_part = None
        self._episode_pos_err_sum = 0.0
        self._episode_jerk_sum = 0.0

        obs = self._obs_builder.build(
            sensor_obs=sensor_obs,
            state=self.sim.state,
            tracker=self._gate_tracker,
            prev_action=self._prev_action,
        )
        info: dict[str, Any] = {
            "time_s": 0.0,
            "observation_stage": self.observation_stage,
            "is_sim_to_real_clean": self.is_sim_to_real_clean,
            "gates_passed": 0,
            "laps_completed": 0,
            "total_gates": len(self._active_gates),
            "position_error_m": float(
                np.linalg.norm(self._gate_tracker.active_target_w() - self.sim.state.position_w)
            ),
            "domain_randomization": dr_sample.to_summary_dict(),
        }
        return obs, info

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        cfg = self.config
        act_raw = sanitize_action(action)
        act = act_raw.copy()
        prev_action = self._prev_action.copy()

        dt = 1.0 / max(1.0, cfg.rl_action_hz)
        if cfg.max_roll_pitch_slew_per_s > 0.0:
            max_drp = cfg.max_roll_pitch_slew_per_s * dt
            for ch in (0, 1):
                act[ch] = float(
                    np.clip(prev_action[ch] + np.clip(act[ch] - prev_action[ch], -max_drp, max_drp), -1.0, 1.0)
                )
        if cfg.max_yaw_slew_per_s > 0.0:
            max_dy = cfg.max_yaw_slew_per_s * dt
            act[2] = float(
                np.clip(prev_action[2] + np.clip(act[2] - prev_action[2], -max_dy, max_dy), -1.0, 1.0)
            )
        if cfg.max_throttle_slew_per_s > 0.0:
            max_dt = cfg.max_throttle_slew_per_s * dt
            act[3] = float(
                np.clip(prev_action[3] + np.clip(act[3] - prev_action[3], -max_dt, max_dt), -1.0, 1.0)
            )

        prev_pos = self._prev_position_w.copy()
        prev_vel = self._prev_velocity_w.copy()
        step_res = self.sim.step_action(act, duration_s=dt, armed=True)
        self._prev_action = act
        self._step_count += 1

        st = step_res.state
        self._prev_position_w = st.position_w.copy()
        self._prev_velocity_w = st.velocity_w.copy()
        if (not self._has_lifted_off) and float(st.position_w[2]) >= cfg.liftoff_altitude_m:
            self._has_lifted_off = True

        # Non-ground crash checks
        self._last_gate_hit_part = None
        term_reason: str | None = None
        rot_wb = quat_to_rotation_matrix(st.quaternion_wb)
        upright_cos = float(rot_wb[2, 2])
        p = st.position_w
        if upright_cos < cfg.min_upright_cos:
            term_reason = "inverted_flip"
        elif (
            abs(float(p[0])) > cfg.arena_half_extent_xy_m
            or abs(float(p[1])) > cfg.arena_half_extent_xy_m
            or float(p[2]) > cfg.arena_max_z_m
        ):
            term_reason = "out_of_bounds"
        elif self._gate_collider is not None:
            hit = self._gate_collider.check_segment(prev_pos, p)
            if hit.collided:
                self._last_gate_hit_part = f"{hit.gate_name}/{hit.part_name}"
                term_reason = "gate_collision"
        if term_reason is None and (not self._has_lifted_off) and float(st.time_s) >= cfg.takeoff_grace_s:
            term_reason = "takeoff_timeout"

        just_passed_gate: str | None = None
        gate_pass_bonus = 0.0
        if term_reason is None:
            pass_ev = self._gate_tracker.update(prev_pos, p)
            if pass_ev.passed and pass_ev.gate_index is not None:
                just_passed_gate = pass_ev.gate_name
                precision = 0.70 + 0.30 * math.exp(-4.0 * (pass_ev.center_error_m ** 2))
                gate_pass_bonus = float(cfg.gate_pass_base_bonus * precision)

        landed_safely = False
        impact_vz = 0.0
        if term_reason is None and self._has_lifted_off:
            v = st.velocity_w
            impact_vz = max(
                abs(float(v[2])),
                abs(float(prev_vel[2])),
                max(0.0, float(prev_pos[2] - p[2])) / dt,
            )
            if self._gate_tracker.ready_to_land:
                if float(p[2]) <= cfg.landing_touchdown_z_m:
                    v_xy = max(
                        math.hypot(float(v[0]), float(v[1])),
                        math.hypot(float(prev_vel[0]), float(prev_vel[1])),
                    )
                    if (
                        impact_vz <= cfg.landing_max_vz_m_s
                        and v_xy <= cfg.landing_max_vxy_m_s
                        and upright_cos >= cfg.landing_min_upright_cos
                    ):
                        landed_safely = True
                    else:
                        term_reason = "hard_landing"
            elif float(p[2]) < cfg.crash_z_m:
                term_reason = "ground_crash"

        crashed = term_reason is not None
        terminated = bool(crashed or landed_safely)
        truncated = (not terminated) and (self._step_count >= cfg.max_episode_steps)

        curr_wdist = self._weighted_dist(p)
        delta_dist = max(0.0, self._prev_weighted_dist) if just_passed_gate else (self._prev_weighted_dist - curr_wdist)
        self._prev_weighted_dist = curr_wdist
        progress_rew = float(cfg.gate_progress_scale * np.clip(delta_dist, -0.10, 0.15))

        curr_tgt = self._gate_tracker.active_target_w()
        _r, _p, yaw_true = quat_to_euler_xyz(st.quaternion_wb)
        desired_yaw = self._gate_tracker.active_desired_yaw_rad(p)

        if self._gate_tracker.ready_to_land:
            alt_corr = 0.0
            yaw_align = 0.0
            upright_att = 0.15 * upright_cos
            excess_vz = max(0.0, -float(st.velocity_w[2]) - 1.0)
            v_xy_now = math.hypot(float(st.velocity_w[0]), float(st.velocity_w[1]))
            descent_ctrl = -0.40 * (excess_vz ** 2) - (0.12 * (v_xy_now ** 2) if float(p[2]) < 0.40 else 0.0)
            time_pen = -0.10
        else:
            alt_corr = 0.05 * math.exp(-3.5 * ((float(p[2]) - float(curr_tgt[2])) ** 2)) if self._has_lifted_off else 0.0
            yaw_align = 0.05 * math.cos(yaw_true - desired_yaw)
            upright_att = 0.05 * upright_cos
            descent_ctrl = 0.0
            time_pen = -0.12

        landing_bonus = 0.0
        if landed_safely:
            pad_xy_err = math.hypot(float(p[0] - cfg.landing_pad_w[0]), float(p[1] - cfg.landing_pad_w[1]))
            landing_bonus = float(
                cfg.landing_bonus
                * (0.60 + 0.40 * math.exp(-1.5 * (pad_xy_err ** 2)))
                * (0.70 + 0.30 * math.exp(-2.0 * (impact_vz ** 2)))
            )

        wx, wy, wz = float(st.omega_b[0]), float(st.omega_b[1]), float(st.omega_b[2])
        rate_pen = -(0.02 * (wx * wx + wy * wy) + 0.008 * (wz * wz))
        raw_diff = act_raw - prev_action
        smooth_pen = -(
            0.80 * (float(raw_diff[0]) ** 2 + float(raw_diff[1]) ** 2)
            + 0.30 * (float(raw_diff[2]) ** 2)
            + 0.15 * (float(raw_diff[3]) ** 2)
        )
        stick_pen = -0.15 * (float(act_raw[0]) ** 2 + float(act_raw[1]) ** 2)
        crash_pen = -float(cfg.gate_race_crash_penalty) if crashed else 0.0

        comps = {
            "progress": progress_rew,
            "gate_pass_bonus": gate_pass_bonus,
            "landing_bonus": landing_bonus,
            "descent_control": descent_ctrl,
            "altitude_corridor": alt_corr,
            "yaw_alignment": yaw_align,
            "upright_attitude": upright_att,
            "time_penalty": time_pen,
            "rate_penalty": rate_pen,
            "action_smoothness": smooth_pen,
            "stick_effort": stick_pen,
            "crash_penalty": crash_pen,
        }
        reward = float(sum(comps.values()))

        pos_err_m = float(np.linalg.norm(curr_tgt - p))
        action_jerk = float(np.linalg.norm(raw_diff))
        self._episode_pos_err_sum += pos_err_m
        self._episode_jerk_sum += action_jerk
        is_success = (
            bool(landed_safely)
            if cfg.target_laps > 0
            else bool((not crashed) and self._gate_tracker.course_completed)
        )

        obs = self._obs_builder.build(
            sensor_obs=step_res.sensor_observation,
            state=st,
            tracker=self._gate_tracker,
            prev_action=self._prev_action,
        )
        info: dict[str, Any] = {
            "time_s": float(st.time_s),
            "sim_time_s": float(st.time_s),
            "step_count": self._step_count,
            "observation_stage": self.observation_stage,
            "is_sim_to_real_clean": self.is_sim_to_real_clean,
            "has_lifted_off": self._has_lifted_off,
            "termination_reason": term_reason,
            "gate_collision_part": self._last_gate_hit_part,
            "landed_safely": landed_safely,
            "ready_to_land": bool(self._gate_tracker.ready_to_land),
            "impact_vz_m_s": float(impact_vz),
            "gates_passed": int(self._gate_tracker.gates_passed),
            "laps_completed": int(self._gate_tracker.laps_completed),
            "total_gates": len(self._active_gates),
            "just_passed_gate": just_passed_gate,
            "is_success": is_success,
            "position_error_m": pos_err_m,
            "action_jerk": action_jerk,
            "reward_components": comps,
        }
        return obs, reward, terminated, truncated, info
