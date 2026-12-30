"""Batched gate-race environment for Stable-Baselines3 on NVIDIA Warp.

`WarpGateRaceVecEnv` is the many-drones-in-one-process counterpart of `VirtualEcosystemGymEnv`
(task `gate_race`, mode `gate_detector_240p`). Physics and camera run on the Warp device; gate
contours, rules and rewards run on the CPU, vectorized over environments. Observations, rewards
and termination are the same as in `rl/visual_env.py`, so checkpoints move freely between both.
`tests/test_warp_race_env.py` flies the two side by side.

The policy boundary is unchanged: observations contain only delayed gate detections, parsed
telemetry values, and the previous action.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from air65sim.core.simulator import SimulationCore
from air65sim.core.state import RigidBodyState
from air65sim.gpu.camera import GATE_FIELDS, GateMaskCamera, pack_gates
from air65sim.gpu.device import resolve_sim_device
from air65sim.gpu.flight import WarpFlightSim
from air65sim.perception.gate_detector import HSVContourGateDetector
from air65sim.perception.state_estimator import AirframeModel
from air65sim.perception.state_observer import (
    STATE_OBS_DIM,
    STATE_OBS_LIMIT,
    CourseMap,
    SimulatedEstimate,
    StateObserver,
)
from air65sim.physics.obstacles import (
    GateCollisionChecker,
    GateObstacleSpec,
    GateProgressTracker,
)
from air65sim.rl.action import build_action_space
from air65sim.rl.domain_randomization import DomainRandomizer
from air65sim.rl.visual_env import (
    _DET_HIGH,
    _DET_LOW,
    _TELEM_HIGH,
    _TELEM_LOW,
    GATE_DETECTOR_OBS_DIM,
    VirtualEcosystemEnvConfig,
    detection_row,
    sample_initial_state,
    sample_leg_start_state,
    sample_start_leg,
)
from air65sim.sensors.camera import FPVCameraConfig

RC_RATE_HZ = 100.0
POLICY_RATE_HZ = 20.0  # also the MAVLink ATTITUDE rate and the camera rate
TICKS = 5  # RC ticks per policy step
MAX_LATENCY_MS = 100.0
_HISTORY = 3  # policy steps of commands, telemetry and detections kept for link latency
_VIDEO_STALE_STEPS = 2  # a frame older than 100 ms is rejected by the video receiver
_RC_LEVELS = 2047.0  # 11-bit channels
_N_DET = 14  # visible, confidence, center xy, size wh, 4 corners xy


def check_supported(config: VirtualEcosystemEnvConfig) -> None:
    """Raise `NotImplementedError` if `config` needs the scalar environment."""
    problems = [
        what
        for bad, what in (
            (config.task != "gate_race", f"task {config.task!r} (only 'gate_race')"),
            (
                config.observation_mode not in ("gate_detector_240p", "state_estimate"),
                f"mode {config.observation_mode!r} (only 'gate_detector_240p' and 'state_estimate')",
            ),
            (config.yolo_weights_path is not None, "YOLO weights"),
            (not config.high_fidelity_physics, "low-fidelity physics"),
            (config.policy_rate_hz != POLICY_RATE_HZ, f"a policy rate other than {POLICY_RATE_HZ:g} Hz"),
            (config.rc_update_rate_hz != RC_RATE_HZ, f"an RC rate other than {RC_RATE_HZ:g} Hz"),
            (
                config.analog_effects_enabled and config.analog_interference_level > 0.0,
                "analog interference bands (--analog-effects)",
            ),
            (
                max(config.mavlink_latency_ms, config.video_latency_ms, config.rc_latency_ms)
                > MAX_LATENCY_MS,
                f"link latency above {MAX_LATENCY_MS:g} ms",
            ),
            (len(config.gates) == 0, "a course without gates"),
        )
        if bad
    ]
    if problems:
        raise NotImplementedError(
            "The Warp backend does not support " + "; ".join(problems) + ". Use --backend cpu."
        )


def _latency_ticks(latency_ms: NDArray[np.float64]) -> NDArray[np.int64]:
    """RC ticks until a packet is polled by its receiver."""
    return np.ceil(latency_ms * RC_RATE_HZ / 1000.0 - 1e-9).astype(np.int64)


def _wrap_steps(ticks: NDArray[np.int64]) -> NDArray[np.int64]:
    return -(-ticks // TICKS)


class WarpGateRaceVecEnv(VecEnv):
    """`n_envs` gate-race environments stepped together, with SB3 auto-reset semantics.

    Finished episodes carry `info["episode"]` like SB3's `Monitor`, so no wrapper is needed.
    """

    def __init__(
        self,
        n_envs: int,
        config: VirtualEcosystemEnvConfig | None = None,
        *,
        project_root: str | Path | None = None,
        device: str = "auto",
        seed: int = 0,
        reference: SimulationCore | None = None,
    ) -> None:
        self.config = cfg = config or VirtualEcosystemEnvConfig()
        check_supported(cfg)
        root = Path(__file__).resolve().parents[3] if project_root is None else Path(project_root)
        # Without a camera to render, the float64 physics is faster on the CPU than on a GPU
        no_camera = cfg.observation_mode == "state_estimate" and cfg.state_source == "simulated"
        self.sim_device = resolve_sim_device("cpu" if no_camera and device == "auto" else device)
        self.render_mode = None
        self._state_mode = cfg.observation_mode == "state_estimate"
        space = gym.spaces.Box(
            low=np.tile(np.concatenate([_DET_LOW, _TELEM_LOW]), cfg.obs_history),
            high=np.tile(np.concatenate([_DET_HIGH, _TELEM_HIGH]), cfg.obs_history),
            shape=(GATE_DETECTOR_OBS_DIM * cfg.obs_history,),
            dtype=np.float32,
        )
        if self._state_mode:
            space = gym.spaces.Box(-STATE_OBS_LIMIT, STATE_OBS_LIMIT, (STATE_OBS_DIM,), np.float32)
        super().__init__(int(n_envs), space, build_action_space())

        core = reference or SimulationCore.from_project_configs(
            root,
            vehicle_name=cfg.vehicle_name,
            rl_action_hz=cfg.policy_rate_hz,
            record_flight_log=False,
            high_fidelity=True,
        )
        self.reference = core
        self.flight = WarpFlightSim(
            core, self.num_envs, device=self.sim_device, rc_rate_hz=RC_RATE_HZ, rc_ticks_per_step=TICKS
        )
        self._detector = HSVContourGateDetector()
        camera = FPVCameraConfig(
            width=cfg.image_width,
            height=cfg.image_height,
            hfov_deg=cfg.hfov_deg,
            tilt_deg=cfg.camera_tilt_deg,
        )
        self.camera = GateMaskCamera(
            camera,
            self._detector.config,
            core.motor_layout,
            device=self.sim_device,
            seed=seed,
            arena=cfg.arena,
        )
        self._randomizer = DomainRandomizer(
            cfg.domain_randomization,
            nominal_props=core.props,
            nominal_gates=cfg.gates,
            nominal_motor_cfg=core.config.motor_dynamics,
            nominal_aero_cfg=core.config.aerodynamics,
        )
        self._collider = GateCollisionChecker(cfg.gates)  # supplies the drone's bounding cylinder
        self._hover_throttle_action = float(
            np.clip(2.0 * self._hover_command(core.props.mass_kg) - 1.0, -1.0, 1.0)
        )

        n, n_gates = self.num_envs, len(cfg.gates)
        self.rngs = [np.random.default_rng() for _ in range(n)]
        self.seed(seed)
        # Course of every environment
        self.gates: list[tuple[GateObstacleSpec, ...]] = [tuple(cfg.gates)] * n
        self._gate_geom = np.zeros((n, n_gates, GATE_FIELDS))
        self._gate_center = np.zeros((n, n_gates, 3))
        self._gate_dir = np.zeros((n, n_gates, 2))
        self._gate_half_inner = np.zeros((n, n_gates))
        self._finish = np.zeros((n, 3))
        for env in range(n):
            self._set_course(env, tuple(cfg.gates))
        # Link latency in RC ticks, and analog video effects
        self._rc_delay = np.zeros(n, dtype=np.int64)
        self._mav_delay = np.zeros(n, dtype=np.int64)
        self._video_delay = np.zeros(n, dtype=np.int64)
        self._noise_std = np.zeros(n)
        self._brightness = np.zeros(n)
        self._scanline_gain = np.ones(n)
        self._set_links(slice(None), cfg.rc_latency_ms, cfg.mavlink_latency_ms, cfg.video_latency_ms)
        if cfg.analog_effects_enabled:
            self._set_analog(
                slice(None),
                cfg.analog_noise_level,
                cfg.analog_brightness_variation,
                cfg.analog_scanline_strength,
            )
        # Episode state
        self.gates_passed = np.zeros(n, dtype=np.int64)
        self._start_leg = np.zeros(n, dtype=np.int64)
        self._steps = np.zeros(n, dtype=np.int64)
        self._lifted = np.zeros(n, dtype=bool)
        self._prev_action = np.zeros((n, 4))
        self._prev_dist = np.zeros(n)
        self._episode_return = np.zeros(n)
        self._episode_start = np.full(n, time.time())
        self._pos_err_sum = np.zeros(n)
        self._jerk_sum = np.zeros(n)
        # Ring buffers, index 0 = newest policy step
        self._sent_sticks = np.zeros((n, _HISTORY, 4))
        self._sent_telemetry = np.zeros((n, _HISTORY, 7), dtype=np.float32)
        self._captured = np.zeros((n, _HISTORY, _N_DET))
        self._battery_v = np.zeros(n)  # last BATTERY_STATUS received
        self._delivered = np.zeros((n, _N_DET))
        self._obs = np.zeros((n, cfg.obs_history, GATE_DETECTOR_OBS_DIM), dtype=np.float32)
        self._corner_points: list[NDArray[np.float32]] = []
        self._reported_rates = np.zeros((n, 3))
        self.observer: StateObserver | None = None
        self.simulated: SimulatedEstimate | None = None
        if self._state_mode:
            self._obs = np.zeros((n, 1, STATE_OBS_DIM), dtype=np.float32)
            # The laptop flies by the nominal gate map; randomized gates are measuring errors.
            course = CourseMap(
                cfg.gates, target_laps=cfg.target_laps, landing_pad_w=cfg.landing_pad_w
            )
            if cfg.state_source == "simulated":
                self.simulated = SimulatedEstimate(n, course, seed=seed)
            else:
                assert core.motor_bank is not None
                airframe = AirframeModel.from_motor_bank(
                    core.motor_bank,
                    mass_kg=core.props.mass_kg,
                    drag_n_per_m_s=core.config.aerodynamics.linear_drag_b_n_per_m_s,
                )
                self.observer = StateObserver(n, course, camera, airframe)
        self._actions = np.zeros((n, 4))

    # ------------------------------------------------------------------ public state

    @property
    def position_w(self) -> NDArray[np.float64]:
        return self.flight.state["pos"]

    @property
    def velocity_w(self) -> NDArray[np.float64]:
        return self.flight.state["vel"]

    @property
    def quaternion_wb(self) -> NDArray[np.float64]:
        return self.flight.state["quat"]

    def tracker(self, env: int) -> GateProgressTracker:
        """Scalar view of one environment's course progress (read-only copy)."""
        cfg = self.config
        out = GateProgressTracker(
            self.gates[env],
            loop=cfg.loop_gates,
            target_laps=cfg.target_laps,
            landing_pad_w=cfg.landing_pad_w,
        )
        out.gates_passed = int(self.gates_passed[env])
        return out

    # ------------------------------------------------------------------ course and links

    def _set_course(self, env: int, gates: tuple[GateObstacleSpec, ...]) -> None:
        self.gates[env] = gates
        self._gate_geom[env] = pack_gates(gates)
        self._gate_center[env] = [g.opening_center_w for g in gates]
        self._gate_dir[env] = [g.resolved_pass_dir_xy for g in gates]
        self._gate_half_inner[env] = [0.5 * g.outer_size_m - g.frame_thickness_m for g in gates]
        tracker = GateProgressTracker(gates, loop=False, target_laps=0)
        self._finish[env] = tracker.finish_position_w

    def _set_links(self, index: Any, rc_ms: float, mavlink_ms: float, video_ms: float) -> None:
        for delay, latency in (
            (self._rc_delay, rc_ms),
            (self._mav_delay, mavlink_ms),
            (self._video_delay, video_ms),
        ):
            if latency > MAX_LATENCY_MS:
                raise NotImplementedError(f"Link latency above {MAX_LATENCY_MS:g} ms: {latency}")
            delay[index] = _latency_ticks(np.asarray(latency, dtype=np.float64))

    def _set_analog(self, index: Any, noise: float, brightness: float, scanline: float) -> None:
        self._noise_std[index] = 50.0 * noise
        self._brightness[index] = 40.0 * brightness
        self._scanline_gain[index] = 1.0 - 0.35 * scanline

    def _progress(self) -> tuple[NDArray[np.bool_], NDArray[np.int64], NDArray[np.float64]]:
        """`(ready to land, active gate or -1, active target)`, as `GateProgressTracker` does."""
        cfg, n_gates = self.config, len(self.config.gates)
        passed = self.gates_passed
        ready = np.zeros(self.num_envs, dtype=bool)
        if cfg.target_laps > 0:
            ready = passed // n_gates >= cfg.target_laps
        if cfg.loop_gates:
            active = np.where(ready, -1, passed % n_gates)
        else:
            active = np.where(ready | (passed >= n_gates), -1, passed)
        target = self._gate_center[np.arange(self.num_envs), active].copy()
        target[active < 0] = self._finish[active < 0]
        target[ready] = cfg.landing_pad_w
        return ready, active, target

    def _hover_command(self, mass_kg: float) -> float:
        core = self.reference
        return core.motor_lookup.estimate_hover_motor_command(
            mass_kg, gravity_m_s2=core.config.gravity_m_s2
        )

    # ------------------------------------------------------------------ perception

    def _detect(self, envs: NDArray[np.int64]) -> NDArray[np.float64]:
        """Render and detect for `envs`; rows are the unclipped detector outputs."""
        state = self.flight.state
        brightness = self._brightness[envs]
        if brightness.any():
            brightness = brightness * np.array([self.rngs[e].uniform(-1.0, 1.0) for e in envs])
        masks = self.camera.render(
            state["pos"][envs],
            state["quat"][envs],
            self._gate_geom[envs],
            noise_std=self._noise_std[envs],
            brightness=brightness,
            scanline_gain=self._scanline_gain[envs],
        )
        # One thread on purpose: these are many tiny OpenCV calls, and threads would spend more
        # time fighting for the GIL than detecting (3.5x slower with four of them).
        out = np.zeros((len(envs), _N_DET))
        self._corner_points.clear()
        for row, mask in zip(out, masks):
            row[:] = detection_row(self._detector.detect_mask(mask))
            if self.observer is not None:
                self._corner_points.append(self._detector.corner_points(mask))
        return out

    def _observe_state(self, envs: NDArray[np.int64], *, reset: bool) -> None:
        """Update the state estimate of `envs` (all of them unless `reset`) and encode it."""
        state = self.flight.state
        telemetry = self._telemetry_sample(envs).astype(np.float64)
        self._reported_rates[envs] = telemetry[:, 3:6]
        if self.simulated is not None:
            position, velocity, euler = state["pos"][envs], state["vel"][envs], telemetry[:, :3]
            if reset:
                self.simulated.reset(
                    envs,
                    position_w=position,
                    velocity_w=velocity,
                    euler=euler,
                    gates_passed=self._start_leg[envs],
                )
            else:
                self.simulated.update(position, velocity, euler)
            obs = self.simulated.observe(self._reported_rates, self._prev_action)
        else:
            assert self.observer is not None
            detection = self._detect(envs)
            frame = {
                "telemetry": telemetry[:, :6],
                "detection": detection,
                "points": self.observer.pad_points(self._corner_points),
                "delay_steps": _wrap_steps(np.maximum(self._video_delay, self._mav_delay))[envs],
            }
            self._delivered[envs] = detection
            if reset:
                self._reset_filter(envs, frame)
            else:
                self.observer.update(self._sent_sticks[:, 0, 3], **frame)
            obs = self.observer.observe(self._reported_rates, self._prev_action)
        self._obs[envs, 0] = obs[envs]

    def _reset_filter(self, envs: NDArray[np.int64], frame: dict[str, Any]) -> None:
        assert self.observer is not None
        state, cfg = self.flight.state, self.config
        for flying in (False, True):
            pick = self._lifted[envs] == flying
            if not pick.any():
                continue
            rows = envs[pick]
            # On the pad the laptop knows where the drone stands, up to how it was put down
            position = np.tile([*cfg.target_position_w[:2], 0.0], (len(rows), 1))
            extra: dict[str, Any] = {}
            if flying:
                # Starts in the air exist only for practice: pretend the filter had been running
                noise = np.stack([self.rngs[e].standard_normal(6) for e in rows])
                position = state["pos"][rows] + 0.03 * noise[:, :3]
                extra = {
                    "velocity_w": state["vel"][rows] + 0.1 * noise[:, 3:],
                    "thrust_n": self.observer.filter.airframe.mass_kg * 9.80665,
                    "position_std": (0.05, 0.05, 0.05),
                    "velocity_std": 0.15,
                }
            self.observer.reset(
                rows,
                position_w=position,
                gates_passed=self._start_leg[rows],
                **{name: values[pick] for name, values in frame.items()},
                **extra,
            )

    def _telemetry_sample(self, envs: NDArray[np.int64]) -> NDArray[np.float32]:
        """What the flight controller would publish now: ATTITUDE fields and battery voltage."""
        state = self.flight.state[envs]
        w, x, y, z = state["est_quat"].T
        sample = np.empty((len(envs), 7), dtype=np.float32)
        sample[:, 0] = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        sample[:, 1] = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
        sample[:, 2] = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        sample[:, 3:6] = state["gyro"]
        sample[:, 6] = np.rint(state["v_term"] * 1000.0) * 1e-3
        return sample

    def _observe(self, envs: NDArray[np.int64], *, reset: bool) -> None:
        """Sample sensors of `envs`, pass them through the links, and push an observation."""
        if self._state_mode:
            self._observe_state(envs, reset=reset)
            return
        cfg = self.config
        for buffer, value in (
            (self._captured, self._detect(envs)),
            (self._sent_telemetry, self._telemetry_sample(envs)),
        ):
            buffer[envs] = np.roll(buffer[envs], 1, axis=1)
            buffer[envs, 0] = value
        step = self._steps[envs]

        # Video link
        lag = _wrap_steps(self._video_delay[envs])
        ok = (step >= lag) & (lag <= _VIDEO_STALE_STEPS)
        det = np.where(ok[:, None], self._captured[envs, np.minimum(lag, _HISTORY - 1)], 0.0)
        previous = self._delivered[envs]
        self._delivered[envs] = det
        visible = det[:, 0] > 0.0
        obs = np.zeros((len(envs), GATE_DETECTOR_OBS_DIM))
        obs[:, :6] = det[:, :6]
        if not reset:
            tracked = visible & (previous[:, 0] > 0.0)
            obs[tracked, 6:10] = (det[tracked, 2:6] - previous[tracked, 2:6]) * 5.0
        obs[:, 10:18] = det[:, 6:14]

        # Telemetry link
        delay = self._mav_delay[envs]
        lag = _wrap_steps(delay)
        ok = step >= lag
        sample = self._sent_telemetry[envs, np.minimum(lag, _HISTORY - 1)].astype(np.float64)
        sample[~ok] = 0.0
        fresh = ok & ((step - lag) % int(POLICY_RATE_HZ) == 0)  # BATTERY_STATUS is sent at 1 Hz
        self._battery_v[envs] = np.where(fresh, sample[:, 6], self._battery_v[envs])
        age_s = np.where(ok, (lag * TICKS - delay) / RC_RATE_HZ, 1.0)

        tel = obs[:, 18:]
        tel[:, 0], tel[:, 1] = np.sin(sample[:, 0]), np.cos(sample[:, 0])
        tel[:, 2], tel[:, 3] = np.sin(sample[:, 1]), np.cos(sample[:, 1])
        if cfg.yaw_invariant_obs:
            landing = self._progress()[0][envs]
            tel[:, 4], tel[:, 5] = np.where(landing, 1.0, 0.0), np.where(landing, -1.0, 1.0)
        else:
            yaw_err = sample[:, 2] - cfg.target_yaw_rad
            tel[:, 4], tel[:, 5] = np.sin(yaw_err), np.cos(yaw_err)
        tel[:, 6:9] = sample[:, 3:6] / 10.0
        tel[:, 9] = (self._battery_v[envs] - 3.85) / 0.50
        tel[:, 10], tel[:, 11] = ok, age_s
        tel[:, 12:16] = self._prev_action[envs]

        vec = np.clip(
            obs.astype(np.float32),
            np.concatenate([_DET_LOW, _TELEM_LOW]),
            np.concatenate([_DET_HIGH, _TELEM_HIGH]),
        )
        if reset:
            self._obs[envs] = vec[:, None, :]
        else:
            self._obs[envs] = np.roll(self._obs[envs], 1, axis=1)
            self._obs[envs, 0] = vec

    # ------------------------------------------------------------------ reset

    def _reset_envs(self, envs: NDArray[np.int64]) -> None:
        cfg, core = self.config, self.reference
        for env in envs.tolist():
            rng = self.rngs[env]
            seed = self._seeds[env]
            sim_seed = int(rng.integers(0, 2**31 - 1)) if seed is None else int(seed)
            init: RigidBodyState = sample_initial_state(rng, cfg)
            mass, soc = core.props.mass_kg, 1.0
            summary = None
            if cfg.domain_randomization.enabled:
                dr = self._randomizer.sample(rng)
                summary = dr.to_summary_dict()
                mass, soc = dr.mass_kg, dr.initial_battery_soc
                nominal = self._randomizer
                motor, drag = nominal.nominal_motor_cfg, nominal.nominal_aero_cfg
                rho = core._density_ratio
                scale = dr.aero_drag_scale
                self.flight.write_params(
                    env,
                    mass=mass,
                    inertia=nominal.nominal_props.inertia_kg_m2 * dr.inertia_scale,
                    cg_xy=(dr.cg_offset_x_m, dr.cg_offset_y_m),
                    tau_up=motor.tau_up_s * dr.motor_tau_scale,
                    tau_down=motor.tau_down_s * dr.motor_tau_scale,
                    rotor_inertia=motor.rotor_inertia_kg_m2 * dr.motor_tau_scale,
                    drag_linear=np.array(drag.linear_drag_b_n_per_m_s) * scale,
                    drag_quadratic=np.array(drag.quadratic_drag_b_n_per_m2_s2) * scale * rho,
                    rate_damping=np.array(drag.rotational_damping_b_n_m_per_rad_s) * scale,
                )
                self._set_course(env, dr.gates)
                self._set_links(env, dr.rc_latency_ms, dr.mavlink_latency_ms, dr.video_latency_ms)
                configured = cfg.analog_effects_enabled  # then the configured scanlines stay
                analog = configured or (
                    max(dr.analog_noise_level, dr.analog_brightness_variation) > 1e-4
                )
                self._set_analog(
                    env,
                    dr.analog_noise_level if analog else 0.0,
                    dr.analog_brightness_variation if analog else 0.0,
                    cfg.analog_scanline_strength if configured else 0.08 if analog else 0.0,
                )

            leg = sample_start_leg(rng, cfg, len(cfg.gates))
            if leg > 0:
                init = sample_leg_start_state(rng, cfg, self.gates[env], leg)
            self.gates_passed[env] = self._start_leg[env] = leg
            altitude = float(init.position_w[2])
            # Mid-air starts spin at hover speed; a drone on the pad starts with stopped motors.
            rotor = 0.0
            if altitude > 0.15:
                rotor = core.motor_lookup.evaluate_fast_si(self._hover_command(mass))[1]
            self.flight.reset(
                env,
                position_w=init.position_w,
                velocity_w=init.velocity_w,
                quaternion_wb=init.quaternion_wb,
                omega_b=init.omega_b,
                rotor_rad_s=rotor,
                soc=soc,
                seed=sim_seed,
            )
            self._lifted[env] = altitude >= cfg.liftoff_altitude_m
            self._prev_action[env] = 0.0
            self._prev_action[env, 3] = self._hover_throttle_action if self._lifted[env] else -1.0
            self.reset_infos[env] = {"domain_randomization": summary}

        self._steps[envs] = 0
        self._battery_v[envs] = 0.0
        self._episode_return[envs] = 0.0
        self._pos_err_sum[envs] = 0.0
        self._jerk_sum[envs] = 0.0
        self._episode_start[envs] = time.time()
        target = self._progress()[2]
        self._prev_dist[envs] = self._weighted_distance(target)[envs]
        self._observe(envs, reset=True)

    def reset(self) -> NDArray[np.float32]:
        for env, seed in enumerate(self._seeds):
            if seed is not None:
                self.rngs[env] = gym.utils.seeding.np_random(int(seed))[0]
        self._reset_envs(np.arange(self.num_envs))
        self._reset_seeds()
        self._reset_options()
        return self._flat_obs()

    def _flat_obs(self) -> NDArray[np.float32]:
        return self._obs.reshape(self.num_envs, -1).copy()

    # ------------------------------------------------------------------ step

    def step_async(self, actions: NDArray[np.float32]) -> None:
        act = np.asarray(actions, dtype=np.float64)
        if act.shape != (self.num_envs, 4):
            raise ValueError(f"Expected actions of shape {(self.num_envs, 4)}, got {act.shape}.")
        if not np.all(np.isfinite(act)):
            raise ValueError("Actions contain non-finite values.")
        self._actions = np.clip(act, -1.0, 1.0)

    def _limit_slew(self, raw: NDArray[np.float64]) -> NDArray[np.float64]:
        cfg = self.config
        out = raw.copy()
        for channels, limit in (
            ((0, 1), cfg.max_roll_pitch_slew_per_s),
            ((2,), cfg.max_yaw_slew_per_s),
            ((3,), cfg.max_throttle_slew_per_s),
        ):
            if limit > 0.0:
                step = limit / cfg.policy_rate_hz
                for ch in channels:
                    prev = self._prev_action[:, ch]
                    out[:, ch] = np.clip(prev + np.clip(raw[:, ch] - prev, -step, step), -1.0, 1.0)
        return out

    def _send_commands(self, action: NDArray[np.float64]) -> None:
        """Quantize `action` to RC channels and deliver it with the RC link latency."""
        channels = np.rint(0.5 * (action + 1.0) * _RC_LEVELS) / _RC_LEVELS
        sticks = 2.0 * channels - 1.0
        sticks[:, 3] = channels[:, 3]
        self._sent_sticks = np.roll(self._sent_sticks, 1, axis=1)
        self._sent_sticks[:, 0] = sticks
        ticks = np.arange(TICKS)[None, :] - self._rc_delay[:, None]  # send time of what arrives
        back = np.minimum(_wrap_steps(np.maximum(-ticks, 0)), _HISTORY - 1)
        received = self._sent_sticks[np.arange(self.num_envs)[:, None], back].copy()
        armed = self._steps[:, None] * TICKS + ticks >= 0
        received[~armed] = 0.0
        self.flight.set_commands(received, armed)

    def step_wait(
        self,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_], list[dict[str, Any]]]:
        cfg = self.config
        raw = self._actions
        prev_action = self._prev_action
        action = self._limit_slew(raw)
        prev_pos, prev_vel = self.position_w.copy(), self.velocity_w.copy()
        self._send_commands(action)
        self.flight.step()
        self._prev_action = action
        self._steps += 1

        pos, vel, quat = self.position_w, self.velocity_w, self.quaternion_wb
        up_z = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
        self._lifted |= pos[:, 2] >= cfg.liftoff_altitude_m

        # 1. Crashes away from the ground, in the order of the scalar environment
        reasons = np.full(self.num_envs, None, dtype=object)
        crashed = np.zeros(self.num_envs, dtype=bool)

        def crash(name: str, hit: NDArray[np.bool_]) -> None:
            reasons[hit & ~crashed] = name
            crashed[hit] = True

        elapsed = self._steps / cfg.policy_rate_hz
        x_min, x_max, y_min, y_max = cfg.arena.flight_bounds()
        out_of_bounds = (
            (pos[:, 0] < x_min) | (pos[:, 0] > x_max) | (pos[:, 1] < y_min) | (pos[:, 1] > y_max)
            | (pos[:, 2] > cfg.arena.max_altitude_m)
        )  # fmt: skip
        crash("inverted_flip", up_z < cfg.min_upright_cos)
        crash("out_of_bounds", out_of_bounds)
        if cfg.enable_gate_collision:
            crash("gate_collision", self._gate_collisions(prev_pos, pos))
        crash("takeoff_timeout", ~self._lifted & (elapsed >= cfg.takeoff_grace_s))

        # 2. Gate passage, which may unlock the landing phase
        clear = ~crashed
        passed, gate_error = self._pass_gates(prev_pos, pos, clear)
        gate_index = self.gates_passed % len(cfg.gates)
        self.gates_passed += passed

        # 3. Ground contact: soft landing or crash
        ready, active, target = self._progress()
        impact = np.maximum(
            np.maximum(np.abs(vel[:, 2]), np.abs(prev_vel[:, 2])),
            np.maximum(0.0, prev_pos[:, 2] - pos[:, 2]) * cfg.policy_rate_hz,
        )
        impact[~(clear & self._lifted)] = 0.0
        speed_xy = np.maximum(
            np.hypot(vel[:, 0], vel[:, 1]), np.hypot(prev_vel[:, 0], prev_vel[:, 1])
        )
        flying = clear & self._lifted
        touchdown = flying & ready & (pos[:, 2] <= cfg.landing_touchdown_z_m)
        soft = (
            (impact <= cfg.landing_max_vz_m_s)
            & (speed_xy <= cfg.landing_max_vxy_m_s)
            & (up_z >= cfg.landing_min_upright_cos)
        )
        landed = touchdown & soft
        crash("hard_landing", touchdown & ~soft)
        crash("ground_crash", flying & ~ready & (pos[:, 2] < cfg.crash_z_m))

        dones = crashed | landed
        truncated = ~dones & (self._steps >= cfg.max_episode_steps)
        comps = self._reward(
            raw, prev_action, up_z, passed, gate_index, gate_error, ready, active, target,
            crashed, landed, impact,
        )  # fmt: skip
        rewards = np.sum(list(comps.values()), axis=0)
        self._episode_return += rewards
        pos_err = np.linalg.norm(target - pos, axis=1)
        jerk = np.linalg.norm(raw - prev_action, axis=1)
        self._pos_err_sum += pos_err
        self._jerk_sum += jerk
        self._observe(np.arange(self.num_envs), reset=False)

        dones = dones | truncated
        success = landed
        if cfg.target_laps <= 0:
            success = ~crashed & (self.gates_passed >= len(cfg.gates))
        columns = {
            "time_s": elapsed.tolist(),
            "step_count": self._steps.tolist(),
            "has_lifted_off": self._lifted.tolist(),
            "termination_reason": reasons.tolist(),
            "landed_safely": landed.tolist(),
            "ready_to_land": ready.tolist(),
            "impact_vz_m_s": impact.tolist(),
            "gates_passed": (self.gates_passed - self._start_leg).tolist(),
            "laps_completed": (self.gates_passed // len(cfg.gates)).tolist(),
            "is_success": success.tolist(),
            "position_error_m": pos_err.tolist(),
            "mean_episode_pos_error_m": (self._pos_err_sum / self._steps).tolist(),
            "action_jerk": jerk.tolist(),
            "mean_episode_action_jerk": (self._jerk_sum / self._steps).tolist(),
            "gate_visible": self._delivered[:, 0].tolist(),
            "TimeLimit.truncated": truncated.tolist(),
        }
        infos = [dict(zip(columns, row)) for row in zip(*columns.values())]
        for info, row in zip(infos, zip(*(c.tolist() for c in comps.values()))):
            info["reward_components"] = dict(zip(comps, row))

        obs = self._flat_obs()
        finished = np.flatnonzero(dones)
        if len(finished):
            now = time.time()
            for env in finished.tolist():
                infos[env]["terminal_observation"] = obs[env].copy()
                infos[env]["episode"] = {
                    "r": round(float(self._episode_return[env]), 6),
                    "l": int(self._steps[env]),
                    "t": round(now - float(self._episode_start[env]), 6),
                }
            self._reset_envs(finished)
            obs[finished] = self._obs[finished].reshape(len(finished), -1)
        return obs, rewards.astype(np.float32), dones, infos

    # ------------------------------------------------------------------ rules and reward

    def _gate_collisions(
        self, start: NDArray[np.float64], end: NDArray[np.float64]
    ) -> NDArray[np.bool_]:
        """Swept bounding cylinder against all gate beams, legs and feet (`GateCollisionChecker`)."""
        radius = self._collider.drone_radius_xy_m
        half_h = self._collider.drone_half_height_z_m
        travel = np.linalg.norm(end - start, axis=1)
        samples = np.maximum(1, np.ceil(travel / self._collider.sweep_step_m)).astype(np.int64)
        i = np.arange(1, samples.max() + 1)
        alpha = np.minimum(i[None, :] / samples[:, None], 1.0)  # (env, sample)
        points = start[:, None, :] + alpha[..., None] * (end - start)[:, None, :]
        x0, y0, cos_h, sin_h, half, border, depth, bottom, leg, inset, foot = (
            self._gate_geom[:, None, :, k] for k in range(GATE_FIELDS)
        )
        dx, dy = points[..., 0:1] - x0, points[..., 1:2] - y0
        z = points[..., 2:3]
        lx, ly = dx * cos_h + dy * sin_h, -dx * sin_h + dy * cos_h
        top, inner = bottom + 2.0 * half, half - border
        beam_dy = np.maximum(np.abs(ly) - depth, 0.0)

        def beam(lo_x: Any, hi_x: Any, lo_z: Any, hi_z: Any) -> NDArray[np.bool_]:
            beam_dx = np.maximum(np.maximum(lo_x - lx, lx - hi_x), 0.0)
            level = (z >= lo_z - half_h) & (z <= hi_z + half_h)
            return level & (beam_dx**2 + beam_dy**2 <= radius**2)

        def post(x: Any) -> NDArray[np.bool_]:
            near = (lx - x) ** 2 + ly**2 <= (leg + radius) ** 2
            return near & (leg > 0.0) & (z <= bottom + half_h) & (z >= -half_h)

        def lying(x: Any) -> NDArray[np.bool_]:
            foot_dx = np.maximum(np.abs(lx - x) - leg, 0.0)
            foot_dy = np.maximum(np.abs(ly) - foot, 0.0)
            level = (z >= -half_h) & (z <= 2.0 * leg + half_h) & (z <= bottom + half_h)
            return level & (leg > 0.0) & (foot > 0.0) & (foot_dx**2 + foot_dy**2 <= radius**2)

        leg_x = half - inset
        hit = (
            beam(-half, half, top - border, top)
            | beam(-half, half, bottom, bottom + border)
            | beam(-half, -inner, bottom + border, top - border)
            | beam(inner, half, bottom + border, top - border)
            | post(-leg_x)
            | post(leg_x)
            | lying(-leg_x)
            | lying(leg_x)
        )
        return hit.any(axis=(1, 2))

    def _pass_gates(
        self, start: NDArray[np.float64], end: NDArray[np.float64], clear: NDArray[np.bool_]
    ) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
        """Which drones flew forward through their active gate, and how far off center."""
        _, active, _ = self._progress()
        rows = np.arange(self.num_envs)
        center = self._gate_center[rows, active]
        nx, ny = self._gate_dir[rows, active].T
        s0 = (start[:, 0] - center[:, 0]) * nx + (start[:, 1] - center[:, 1]) * ny
        s1 = (end[:, 0] - center[:, 0]) * nx + (end[:, 1] - center[:, 1]) * ny
        crossed = clear & (active >= 0) & (s0 < 0.0) & (s1 >= 0.0)
        alpha = -s0 / np.maximum(1e-9, s1 - s0)
        offset = start + alpha[:, None] * (end - start) - center
        lateral = -offset[:, 0] * ny + offset[:, 1] * nx
        limit = self._gate_half_inner[rows, active]
        passed = crossed & (np.abs(lateral) < limit) & (np.abs(offset[:, 2]) < limit)
        return passed, np.hypot(lateral, offset[:, 2])

    def _weighted_distance(self, target: NDArray[np.float64]) -> NDArray[np.float64]:
        d = target - self.position_w
        return np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2 + (1.45 * d[:, 2]) ** 2)

    def _reward(
        self,
        raw: NDArray[np.float64],
        prev_action: NDArray[np.float64],
        up_z: NDArray[np.float64],
        passed: NDArray[np.bool_],
        gate_index: NDArray[np.int64],
        gate_error: NDArray[np.float64],
        ready: NDArray[np.bool_],
        active: NDArray[np.int64],
        target: NDArray[np.float64],
        crashed: NDArray[np.bool_],
        landed: NDArray[np.bool_],
        impact: NDArray[np.float64],
    ) -> dict[str, NDArray[np.float64]]:
        """Vectorized `VirtualEcosystemGymEnv._compute_gate_race_reward`; keep both in step."""
        cfg = self.config
        pos, vel, quat = self.position_w, self.velocity_w, self.quaternion_wb
        rates = self.flight.state["omega"]

        dist = self._weighted_distance(target)
        gain = np.where(passed, np.maximum(0.0, self._prev_dist), self._prev_dist - dist)
        self._prev_dist = dist
        bonus = cfg.gate_pass_base_bonus + gate_index * cfg.gate_pass_extra_per_gate
        gate_bonus = np.where(passed, bonus * (0.70 + 0.30 * np.exp(-4.0 * gate_error**2)), 0.0)

        # Desired heading: at the target, or along the pass direction once close to it
        delta = target - pos
        rows = np.arange(self.num_envs)
        direction = self._gate_dir[rows, active]  # -1 selects the last gate, as the tracker does
        far = np.hypot(delta[:, 0], delta[:, 1]) > 0.25
        heading = np.where(
            far, np.arctan2(delta[:, 1], delta[:, 0]), np.arctan2(direction[:, 1], direction[:, 0])
        )
        w, x, y, z = quat.T
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        speed_xy_sq = vel[:, 0] ** 2 + vel[:, 1] ** 2
        sink = np.maximum(0.0, -vel[:, 2] - cfg.landing_descent_soft_limit_m_s)
        descent = -cfg.landing_descent_weight * sink**2 - np.where(
            pos[:, 2] < 0.40, 0.25 * speed_xy_sq, 0.0
        )
        done_course = self.gates_passed >= len(cfg.gates)
        if cfg.target_laps > 0:
            done_course = ready
        corridor = np.where(self._lifted, 0.12 * np.exp(-3.5 * (pos[:, 2] - target[:, 2]) ** 2), 0.0)
        race_time: Any = -cfg.race_time_penalty
        if not cfg.loop_gates:
            race_time = np.where(done_course, 0.0, race_time)
        finish = np.zeros(self.num_envs)
        if not cfg.loop_gates:
            near = 0.30 + 1.20 * np.exp(-2.0 * np.linalg.norm(delta, axis=1))
            finish = np.where(done_course & ~ready, near, 0.0)

        pad = np.asarray(cfg.landing_pad_w)
        pad_err_sq = (pos[:, 0] - pad[0]) ** 2 + (pos[:, 1] - pad[1]) ** 2
        landing = (
            cfg.landing_bonus
            * (0.60 + 0.40 * np.exp(-1.5 * pad_err_sq))
            * (0.70 + 0.30 * np.exp(-2.0 * impact**2))
        )

        rate_abs = np.abs(rates)
        rp_over = np.maximum(0.0, rate_abs[:, :2] - cfg.rp_rate_soft_limit_rad_s)
        yaw_over = np.maximum(0.0, rate_abs[:, 2] - cfg.yaw_rate_soft_limit_rad_s)
        jerk_sq = (raw - prev_action) ** 2
        stick_over = np.maximum(0.0, np.abs(raw[:, :2]) - cfg.rp_stick_soft_limit)
        overspeed = np.maximum(0.0, np.linalg.norm(vel, axis=1) - cfg.race_speed_soft_limit_m_s)

        return {
            "progress": cfg.gate_progress_scale * np.clip(gain, -0.15, 0.25),
            "gate_pass_bonus": gate_bonus,
            "landing_bonus": np.where(landed, landing, 0.0),
            "descent_control": np.where(ready, descent, 0.0),
            "finish_zone": finish,
            "altitude_corridor": np.where(ready, 0.0, corridor),
            "yaw_alignment": np.where(ready, 0.0, 0.12 * np.cos(yaw - heading)),
            "upright_attitude": np.where(ready, 0.35, 0.12) * up_z,
            "tilt_penalty": -cfg.tilt_excess_weight * np.maximum(0.0, cfg.tilt_comfort_cos - up_z) ** 2,
            "time_penalty": np.where(ready, -0.25, race_time),
            "overspeed_penalty": -cfg.race_overspeed_weight * overspeed**2,
            "rate_penalty": -(
                cfg.rp_rate_weight * (rates[:, 0] ** 2 + rates[:, 1] ** 2)
                + cfg.rp_rate_excess_weight * (rp_over**2).sum(axis=1)
                + cfg.yaw_rate_weight * rates[:, 2] ** 2
                + cfg.yaw_rate_excess_weight * yaw_over**2
            ),
            "action_smoothness": -(
                cfg.rp_jerk_weight * (jerk_sq[:, 0] + jerk_sq[:, 1])
                + cfg.yaw_jerk_weight * jerk_sq[:, 2]
                + cfg.thr_jerk_weight * jerk_sq[:, 3]
            ),
            "stick_effort": -(
                cfg.rp_stick_effort_weight * (raw[:, 0] ** 2 + raw[:, 1] ** 2)
                + cfg.rp_stick_excess_weight * (stick_over**2).sum(axis=1)
                + cfg.yaw_stick_effort_weight * raw[:, 2] ** 2
            ),
            "crash_penalty": np.where(crashed, -cfg.gate_race_crash_penalty, 0.0),
        }

    # ------------------------------------------------------------------ VecEnv plumbing

    def close(self) -> None:
        return None

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        return [getattr(self, attr_name)] * len(self._indices(indices))

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        raise NotImplementedError("WarpGateRaceVecEnv shares its attributes between environments.")

    def env_method(
        self, method_name: str, *method_args: Any, indices: Any = None, **method_kwargs: Any
    ) -> list[Any]:
        raise NotImplementedError("WarpGateRaceVecEnv has no per-environment objects.")

    def env_is_wrapped(self, wrapper_class: type[gym.Wrapper], indices: Any = None) -> list[bool]:
        from stable_baselines3.common.monitor import Monitor

        return [wrapper_class is Monitor] * len(self._indices(indices))

    def _indices(self, indices: int | Sequence[int] | None) -> Sequence[int]:
        return list(self._get_indices(indices))
