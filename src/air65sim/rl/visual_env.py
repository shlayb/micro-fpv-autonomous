"""Gymnasium RL environment wrapping the full Virtual FPV Ecosystem (Addendum v0.3).

STRICT HARDWARE-EQUIVALENT BOUNDARY (NO GROUND-TRUTH LEAK):
- Observations in `telemetry_plus_video` and `telemetry_only` modes are built
  **EXCLUSIVELY** from laptop-side virtual receivers (`MAVLinkReceiver` @ 20 Hz +
  `VirtualVideoReceiver` rolling RGB frame stack + policy-owned `prev_action`).
- World position `(x, y, z)`, altitude `z`, and linear velocity `(vx, vy, vz)` are
  **NEVER** exposed in the observation space.
- Ground-truth simulator state (`EcosystemStepResult.ground_truth_state`) is used
  strictly inside the simulator for training reward & safety termination (standard
  asymmetric sim-to-real RL).
- All policy actions flow through `RLActionAdapter -> VirtualRCTransmitter (100 Hz,
  11-bit quantization) -> VirtualRCLink -> VirtualRCReceiver (failsafe) -> 4 kHz FC`.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from air65sim.communication.common import LinkImpairmentConfig
from air65sim.communication.ecosystem import EcosystemConfig, VirtualFPVEcosystem
from air65sim.communication.rc.channel_mapping import (
    RCChannelMappingConfig,
    quantize_pulse_us,
)
from air65sim.communication.video import AnalogFPVEffectsConfig
from air65sim.core.state import RigidBodyState
from air65sim.perception.gate_detector import (
    GateDetection,
    GateDetector,
    HSVContourGateDetector,
    YOLOGateDetector,
)
from air65sim.perception.state_estimator import AirframeModel
from air65sim.perception.state_observer import (
    STATE_OBS_DIM,
    STATE_OBS_LIMIT,
    CourseMap,
    StateObserver,
)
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
from air65sim.rl.observation_adapter import ObservationMode
from air65sim.rl.reward import HoverRewardCalculator, HoverRewardConfig
from air65sim.sensors.camera import FPVCameraConfig

EcosystemRLMode = Literal[
    "gate_detector_240p", "state_estimate", "telemetry_plus_video", "telemetry_only"
]
EcosystemTaskMode = Literal["gate_race", "hover"]

DETECTION_FEATURE_NAMES: tuple[str, ...] = (
    "gate_visible",
    "gate_confidence",
    "gate_cx_norm",
    "gate_cy_norm",
    "gate_w_norm",
    "gate_h_norm",
    "gate_dcx_rate",
    "gate_dcy_rate",
    "gate_dw_rate",
    "gate_dh_rate",
    "corner_tl_x",
    "corner_tl_y",
    "corner_tr_x",
    "corner_tr_y",
    "corner_br_x",
    "corner_br_y",
    "corner_bl_x",
    "corner_bl_y",
)

_DET_LOW = np.array(
    [
        0.0, 0.0,          # visible, confidence
        -1.0, -1.0,        # cx, cy
        0.0, 0.0,          # width, height
        -3.0, -3.0, -3.0, -3.0,  # visual frame-to-frame rates
        -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,  # 4 corners
    ],
    dtype=np.float32,
)
_DET_HIGH = np.array(
    [
        1.0, 1.0,
        1.0, 1.0,
        1.0, 1.0,
        3.0, 3.0, 3.0, 3.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ],
    dtype=np.float32,
)


def encode_gate_detection_vector(
    det: GateDetection,
    prev_det: GateDetection | None = None,
) -> NDArray[np.float32]:
    """Encode 240p `GateDetection` + frame-to-frame visual rates into an 18-D float32 vector."""
    if not det.visible:
        return np.zeros(len(DETECTION_FEATURE_NAMES), dtype=np.float32)

    if prev_det is not None and prev_det.visible:
        dcx = (det.cx_norm - prev_det.cx_norm) * 5.0
        dcy = (det.cy_norm - prev_det.cy_norm) * 5.0
        dw = (det.width_norm - prev_det.width_norm) * 5.0
        dh = (det.height_norm - prev_det.height_norm) * 5.0
    else:
        dcx = dcy = dw = dh = 0.0

    vec = np.array(
        [
            1.0,
            det.confidence,
            det.cx_norm,
            det.cy_norm,
            det.width_norm,
            det.height_norm,
            dcx,
            dcy,
            dw,
            dh,
            *det.corners_norm,
        ],
        dtype=np.float32,
    )
    return np.clip(vec, _DET_LOW, _DET_HIGH)

TELEMETRY_FEATURE_NAMES: tuple[str, ...] = (
    "sin_roll",
    "cos_roll",
    "sin_pitch",
    "cos_pitch",
    "sin_yaw_err",
    "cos_yaw_err",
    "rollspeed_scaled",
    "pitchspeed_scaled",
    "yawspeed_scaled",
    "battery_v_norm",
    "telemetry_valid",
    "telemetry_age_s",
    "prev_action_roll",
    "prev_action_pitch",
    "prev_action_yaw",
    "prev_action_throttle",
)

_TELEM_LOW = np.array(
    [
        -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,  # sin/cos roll, pitch, yaw_err
        -4.0, -4.0, -4.0,                    # angular rates / 10 rad/s
        -3.0,                                # normalized battery voltage
        0.0, 0.0,                            # telemetry_valid, telemetry_age_s
        -1.0, -1.0, -1.0, -1.0,              # prev_action
    ],
    dtype=np.float32,
)
_TELEM_HIGH = np.array(
    [
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        4.0, 4.0, 4.0,
        3.0,
        1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
    ],
    dtype=np.float32,
)


GATE_DETECTOR_OBS_DIM = len(DETECTION_FEATURE_NAMES) + len(TELEMETRY_FEATURE_NAMES)


def gate_detector_obs_history(observation_space: Any) -> int | None:
    """Number of stacked 34-D vectors in a gate-detector policy's input (None: other policy)."""
    if not isinstance(observation_space, spaces.Box) or len(observation_space.shape) != 1:
        return None
    count, rest = divmod(observation_space.shape[0], GATE_DETECTOR_OBS_DIM)
    return count if count >= 1 and rest == 0 else None


def detection_row(det: GateDetection) -> NDArray[np.float64]:
    """Unclipped detector output: visible, confidence, center, size, corners (14 numbers)."""
    if not det.visible:
        return np.zeros(14)
    return np.array(
        [
            1.0, det.confidence, det.cx_norm, det.cy_norm,
            det.width_norm, det.height_norm, *det.corners_norm,
        ]
    )  # fmt: skip


def stack_obs_history(
    buffer: deque[NDArray[np.float32]], vec: NDArray[np.float32], *, reset: bool
) -> NDArray[np.float32]:
    """Push `vec` into a `deque(maxlen=N)` and return the N vectors, newest first."""
    if reset:
        buffer.clear()
    buffer.appendleft(vec)
    while len(buffer) < (buffer.maxlen or 1):
        buffer.append(vec)
    return np.concatenate(list(buffer))


def encode_mavlink_telemetry_vector(
    eco_obs: dict[str, NDArray[Any]],
    *,
    target_yaw_rad: float = math.pi / 2.0,
    yaw_invariant: bool = False,
    land_mode: bool = False,
) -> NDArray[np.float32]:
    """Encode strictly MAVLink-receiver telemetry dict into a bounded 16-D float32 vector.

    NEVER accepts ground-truth position, altitude, or velocity.
    When `yaw_invariant=True` (used for 4-gate racing & matching magnetometer-free indoor
    Air65 II hardware), absolute compass yaw is replaced by a 1-bit laptop/RC mission command:
      - RACE mode (`land_mode=False`): `(0.0, +1.0)`
      - LAND mode (`land_mode=True`):  `(+1.0, -1.0)`
    """
    att = eco_obs["attitude"]
    rates = eco_obs["angular_rate"]
    roll = float(att[0])
    pitch = float(att[1])
    if yaw_invariant:
        sin_yaw, cos_yaw = (1.0, -1.0) if land_mode else (0.0, 1.0)
    else:
        yaw_err = float(att[2]) - float(target_yaw_rad)
        sin_yaw, cos_yaw = math.sin(yaw_err), math.cos(yaw_err)
    batt_norm = (float(eco_obs["battery_v"][0]) - 3.85) / 0.50
    t_valid = float(eco_obs["telemetry_valid"][0])
    t_age_s = float(eco_obs["telemetry_age_ms"][0]) / 1000.0
    prev_act = eco_obs["prev_action"]

    vec = np.array(
        [
            math.sin(roll),
            math.cos(roll),
            math.sin(pitch),
            math.cos(pitch),
            sin_yaw,
            cos_yaw,
            float(rates[0]) / 10.0,
            float(rates[1]) / 10.0,
            float(rates[2]) / 10.0,
            batt_norm,
            t_valid,
            t_age_s,
            float(prev_act[0]),
            float(prev_act[1]),
            float(prev_act[2]),
            float(prev_act[3]),
        ],
        dtype=np.float32,
    )
    return np.clip(vec, _TELEM_LOW, _TELEM_HIGH)


@dataclass(frozen=True)
class VirtualEcosystemEnvConfig:
    """Configuration for `VirtualEcosystemGymEnv` (MAVLink 20 Hz + FPV Camera + Virtual RC)."""

    vehicle_name: str = "air65_champion"
    observation_mode: EcosystemRLMode = "gate_detector_240p"
    task: EcosystemTaskMode = "gate_race"  # "gate_race" (fly through Gate 1 -> Gate 2) or "hover"
    yolo_weights_path: str | None = None  # Optional Ultralytics YOLO .pt (None -> OpenCV HSV detector)
    high_fidelity_physics: bool = True
    policy_rate_hz: float = 20.0
    rc_update_rate_hz: float = 100.0
    # FPV camera & rolling frame stack (240p = 320x240 RGB, 125 deg HFOV matching BETAFPV C03)
    image_width: int = 320
    image_height: int = 240
    hfov_deg: float = 125.0
    camera_tilt_deg: float = 15.0
    frame_stack: int = 3
    # gate_detector_240p only: observation = the last N 34-D vectors, newest first. One vector
    # holds no speed or height; a short history lets the policy infer them, as a pilot does.
    obs_history: int = 1
    # state_estimate only: "filter" flies on the Kalman filter fed by camera and telemetry;
    # "simulated" trains without a camera, on the true state plus errors of the filter's size.
    state_source: Literal["filter", "simulated"] = "filter"
    # Optional realistic analog FPV image effects & link latency
    analog_effects_enabled: bool = False
    analog_noise_level: float = 0.0
    analog_brightness_variation: float = 0.0
    analog_interference_level: float = 0.0
    analog_scanline_strength: float = 0.0
    mavlink_latency_ms: float = 0.0
    video_latency_ms: float = 0.0
    rc_latency_ms: float = 0.0
    # Ground takeoff & 4-gate closed-loop racing geometry
    takeoff_from_ground: bool = True  # Start resting at z=0 on launch pad (0% thr, 0 RPM) -> ramp -> takeoff -> loop
    liftoff_altitude_m: float = 0.20  # Altitude threshold marking completed liftoff
    takeoff_grace_s: float = 1.80     # Must lift off within grace window (accounts for smooth 0%->hover spool-up)
    # Physical stick slew-rate limits [box-units/s] applied identically in training & 3D viewer:
    # - Throttle: 1.6/s (4%/step @ 20 Hz) -> smooth spool-up from 0% (1000 us)
    # - Roll/Pitch: 3.2/s (0.16/step @ 20 Hz) -> eliminates brutal single-frame stick slams
    # - Yaw: 4.0/s (0.20/step @ 20 Hz) -> smooth 90 deg cornering without violent snap-spins
    max_throttle_slew_per_s: float = 1.6
    max_roll_pitch_slew_per_s: float = 3.2
    max_yaw_slew_per_s: float = 4.0
    max_episode_steps: int = 240      # 12.0 s at 20 Hz (takeoff + full lap + soft landing)
    target_position_w: tuple[float, float, float] = (0.0, 0.0, 0.90)
    target_yaw_rad: float = math.pi / 2.0  # Facing +Y North straight at Gate 1
    randomize_init: bool = True
    init_pos_noise_m: float = 0.14
    init_vel_noise_m_s: float = 0.12
    init_tilt_noise_rad: float = 0.10  # ~5.7 deg (used when takeoff_from_ground=False)
    init_yaw_noise_rad: float = 0.16   # ~9.2 deg around North so gate stays in FOV
    # Arena safety termination bounds (fits 8 m x 8 m 4-gate closed loop with 1.0 m outer buffer)
    arena_half_extent_xy_m: float = 3.60
    arena_max_z_m: float = 3.00
    crash_z_m: float = 0.05
    min_upright_cos: float = 0.25
    hover_success_radius_m: float = 0.45
    enable_gate_collision: bool = True
    loop_gates: bool = True  # Continuous laps: Gate 1 -> 2 -> 3 -> 4 ...
    target_laps: int = 1     # >=1: soft-land on launch pad after N laps (0% crash!); 0: endless laps
    landing_pad_w: tuple[float, float, float] = (0.0, 0.0, 0.0)
    landing_touchdown_z_m: float = 0.08
    landing_max_vz_m_s: float = 1.50
    landing_max_vxy_m_s: float = 1.80
    landing_min_upright_cos: float = 0.75
    landing_bonus: float = 150.0
    landing_descent_soft_limit_m_s: float = 1.0  # sinking faster than this is penalized
    landing_descent_weight: float = 0.80
    yaw_invariant_obs: bool = True  # Ignore absolute compass yaw in gate_race for 4-corner symmetry
    gates: tuple[GateObstacleSpec, ...] = DEFAULT_ARENA_GATES
    # Gate-race asymmetric reward tuning (never exposed in obs)
    gate_pass_base_bonus: float = 100.0
    gate_pass_extra_per_gate: float = 0.0  # Uniform +100 per gate across endless laps
    gate_progress_scale: float = 25.0
    gate_race_crash_penalty: float = 60.0
    # Smooth-control / gentle roll-pitch stick rules (discourages brutal bang-bang flying)
    rp_jerk_weight: float = 1.50
    yaw_jerk_weight: float = 0.60
    thr_jerk_weight: float = 0.30
    rp_stick_effort_weight: float = 0.35
    rp_stick_soft_limit: float = 0.40       # Soft knee above 40% roll/pitch stick deflection
    rp_stick_excess_weight: float = 1.20
    yaw_stick_effort_weight: float = 0.10
    rp_rate_weight: float = 0.045
    rp_rate_soft_limit_rad_s: float = 3.5   # ~200 deg/s soft ceiling for smooth indoor roll/pitch
    rp_rate_excess_weight: float = 0.12
    yaw_rate_weight: float = 0.015
    yaw_rate_soft_limit_rad_s: float = 4.5  # ~258 deg/s soft ceiling for smooth yaw turns
    yaw_rate_excess_weight: float = 0.08
    tilt_comfort_cos: float = 0.82          # ~35 deg smooth banking comfort limit
    tilt_excess_weight: float = 1.50
    # Gates are ~1.4 m apart around 90 deg corners. Without a speed rule the policy blasts
    # through Gate 1 at 5+ m/s to collect progress early and cannot make the next corner.
    race_speed_soft_limit_m_s: float = 2.0
    race_overspeed_weight: float = 0.50
    race_time_penalty: float = 0.30  # cost of every policy step before the landing leg
    # Fraction of gate_race episodes that start in flight at a random later leg (between gates,
    # or on the landing leg), so every corner and the landing are practised from the start.
    # Training only: the evaluation env always flies the full course from the ground.
    random_leg_start_prob: float = 0.0
    random_leg_max_speed_m_s: float = 1.5  # entry speed of those starts: uniform in [0, max]
    random_leg_landing_share: float | None = None  # share on the landing leg (None: equal legs)
    # Asymmetric training reward (computed from simulator ground truth ONLY; never in obs)
    yaw_alignment_weight: float = 0.35
    reward: HoverRewardConfig = field(default_factory=HoverRewardConfig)
    domain_randomization: DomainRandomizationConfig = field(
        default_factory=lambda: DomainRandomizationConfig(enabled=False)
    )

    def __post_init__(self) -> None:
        if self.observation_mode not in get_args(EcosystemRLMode):
            raise ValueError(
                "VirtualEcosystemGymEnv enforces zero ground truth in observations; "
                f"use one of observation_mode={get_args(EcosystemRLMode)}."
            )
        if self.observation_mode == "state_estimate" and (
            self.task != "gate_race" or self.yolo_weights_path is not None or not self.loop_gates
        ):
            raise ValueError(
                "state_estimate needs the looped gate_race task and the HSV gate detector."
            )
        if self.task not in ("gate_race", "hover"):
            raise ValueError(f"Unsupported task={self.task!r}; expected 'gate_race' or 'hover'.")
        if not (0.0 <= self.random_leg_start_prob <= 1.0):
            raise ValueError(
                f"random_leg_start_prob must be in [0, 1], got {self.random_leg_start_prob!r}."
            )
        if self.random_leg_landing_share is not None and not (
            0.0 <= self.random_leg_landing_share <= 1.0
        ):
            raise ValueError(
                f"random_leg_landing_share must be in [0, 1], got {self.random_leg_landing_share!r}."
            )
        if self.obs_history < 1:
            raise ValueError(f"obs_history must be >= 1, got {self.obs_history!r}.")
        if self.obs_history > 1 and self.observation_mode != "gate_detector_240p":
            raise ValueError("obs_history > 1 is only supported with gate_detector_240p.")
        if self.frame_stack < 1:
            raise ValueError(f"frame_stack must be >= 1, got {self.frame_stack!r}.")
        if self.image_width < 36 or self.image_height < 36:
            raise ValueError(
                f"image dimensions must be >= 36 for SB3 CNN compatibility, "
                f"got ({self.image_width}, {self.image_height})."
            )


def sample_initial_state(
    rng: np.random.Generator, config: VirtualEcosystemEnvConfig
) -> RigidBodyState:
    """Random start on the launch pad, or in the air when `takeoff_from_ground` is off."""
    cfg = config
    target_pos = np.array(cfg.target_position_w, dtype=np.float64)
    if cfg.takeoff_from_ground:
        if not cfg.randomize_init:
            q0 = quat_from_euler_xyz(0.0, 0.0, cfg.target_yaw_rad)
            return RigidBodyState.zeros(
                position_w=(target_pos[0], target_pos[1], 0.0),
                quaternion_wb=q0,
            )
        dx = float(rng.uniform(-cfg.init_pos_noise_m, cfg.init_pos_noise_m))
        dy = float(rng.uniform(-cfg.init_pos_noise_m, cfg.init_pos_noise_m))
        yaw = cfg.target_yaw_rad + float(
            rng.uniform(-cfg.init_yaw_noise_rad, cfg.init_yaw_noise_rad)
        )
        quat = quat_from_euler_xyz(0.0, 0.0, yaw)
        return RigidBodyState(
            position_w=np.array(
                [target_pos[0] + dx, target_pos[1] + dy, 0.0], dtype=np.float64
            ),
            velocity_w=np.zeros(3, dtype=np.float64),
            quaternion_wb=quat,
            omega_b=np.zeros(3, dtype=np.float64),
            time_s=0.0,
        )

    if not cfg.randomize_init:
        q0 = quat_from_euler_xyz(0.0, 0.0, cfg.target_yaw_rad)
        return RigidBodyState.zeros(position_w=target_pos, quaternion_wb=q0)

    pos = target_pos + rng.uniform(-cfg.init_pos_noise_m, cfg.init_pos_noise_m, size=3)
    pos[2] = max(cfg.crash_z_m + 0.25, float(pos[2]))
    vel = rng.uniform(-cfg.init_vel_noise_m_s, cfg.init_vel_noise_m_s, size=3)
    roll, pitch = rng.uniform(-cfg.init_tilt_noise_rad, cfg.init_tilt_noise_rad, size=2)
    yaw = cfg.target_yaw_rad + float(
        rng.uniform(-cfg.init_yaw_noise_rad, cfg.init_yaw_noise_rad)
    )
    quat = quat_from_euler_xyz(float(roll), float(pitch), yaw)
    return RigidBodyState(
        position_w=pos,
        velocity_w=vel,
        quaternion_wb=quat,
        omega_b=np.zeros(3, dtype=np.float64),
        time_s=0.0,
    )


def sample_start_leg(
    rng: np.random.Generator, config: VirtualEcosystemEnvConfig, n_gates: int
) -> int:
    """Leg an episode starts on: 0 is the normal start, leg n flies to gate n after n gates."""
    cfg = config
    if (
        cfg.task != "gate_race"
        or cfg.random_leg_start_prob <= 0.0
        or rng.random() >= cfg.random_leg_start_prob
    ):
        return 0
    last_leg = n_gates if cfg.target_laps == 1 else n_gates - 1  # the last leg is the landing
    share = cfg.random_leg_landing_share
    if share is None or last_leg < n_gates:
        return int(rng.integers(1, last_leg + 1))
    if rng.random() < share:
        return n_gates
    return int(rng.integers(1, n_gates))


def sample_leg_start_state(
    rng: np.random.Generator,
    config: VirtualEcosystemEnvConfig,
    gates: tuple[GateObstacleSpec, ...],
    leg: int,
) -> RigidBodyState:
    """Flight just past gate `leg - 1`, facing the target of leg `leg`."""
    prev_gate = gates[leg - 1]
    nx, ny = prev_gate.resolved_pass_dir_xy
    ahead = float(rng.uniform(0.12, 0.35))
    side = float(rng.uniform(-0.15, 0.15))
    cx, cy, cz = prev_gate.opening_center_w
    pos = np.array(
        [cx + ahead * nx - side * ny, cy + ahead * ny + side * nx, cz + rng.uniform(-0.12, 0.12)],
        dtype=np.float64,
    )
    if leg < len(gates):
        target = gates[leg].opening_center_w
    else:
        target = config.landing_pad_w
    yaw_pass = math.atan2(ny, nx)
    yaw_target = math.atan2(target[1] - pos[1], target[0] - pos[0])
    turn = math.remainder(yaw_target - yaw_pass, 2.0 * math.pi)
    yaw = yaw_pass + float(rng.uniform(0.0, 1.0)) * turn
    speed = float(rng.uniform(0.0, config.random_leg_max_speed_m_s))
    return RigidBodyState.zeros(
        position_w=pos,
        velocity_w=(speed * nx, speed * ny, 0.0),
        quaternion_wb=quat_from_euler_xyz(0.0, 0.0, yaw),
    )


class VirtualEcosystemGymEnv(gym.Env[Any, NDArray[np.float32]]):
    """Sim-to-real Gymnasium RL environment over MAVLink 20 Hz + FPV Camera + Virtual RC 100 Hz."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        *,
        project_root: str | Path | None = None,
        config: VirtualEcosystemEnvConfig | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode={render_mode!r}; expected None or 'rgb_array'."
            )

        self.project_root = (
            Path(__file__).resolve().parents[3]
            if project_root is None
            else Path(project_root)
        )
        self.config = config or VirtualEcosystemEnvConfig()
        self.render_mode = render_mode
        cfg = self.config

        use_state = cfg.observation_mode == "state_estimate"
        if use_state and (
            cfg.state_source != "filter"
            or cfg.domain_randomization.enabled
            or max(cfg.mavlink_latency_ms, cfg.video_latency_ms, cfg.rc_latency_ms) > 0.0
        ):
            raise NotImplementedError(
                "state_estimate with a simulated estimate, domain randomization or link latency "
                "needs the Warp backend."
            )
        use_video = use_state or cfg.observation_mode in (
            "gate_detector_240p", "telemetry_plus_video"
        )
        use_gate_detector = cfg.observation_mode == "gate_detector_240p"
        eco_obs_mode: ObservationMode = (
            "telemetry_plus_video" if use_video else "telemetry_only"
        )
        eco_cfg = EcosystemConfig(
            vehicle_name=cfg.vehicle_name,
            runtime_mode="headless_visual_rl" if use_video else "headless_state_rl",
            observation_mode=eco_obs_mode,
            high_fidelity_physics=cfg.high_fidelity_physics,
            seed=0,
            policy_rate_hz=cfg.policy_rate_hz,
            rc_update_rate_hz=cfg.rc_update_rate_hz,
            video_capture_rate_hz=cfg.policy_rate_hz,
            video_camera=FPVCameraConfig(
                width=cfg.image_width,
                height=cfg.image_height,
                hfov_deg=cfg.hfov_deg,
                tilt_deg=cfg.camera_tilt_deg,
                color_order="RGB",
            ),
            mavlink_impairment=LinkImpairmentConfig(
                latency_ms=cfg.mavlink_latency_ms,
                seed=101,
            ),
            video_impairment=LinkImpairmentConfig(
                latency_ms=cfg.video_latency_ms,
                max_queue_size=4,
                drop_old_on_full=True,
                seed=202,
            ),
            rc_impairment=LinkImpairmentConfig(
                latency_ms=cfg.rc_latency_ms,
                max_queue_size=64,
                seed=303,
            ),
            video_analog_effects=AnalogFPVEffectsConfig(
                enabled=cfg.analog_effects_enabled,
                noise_level=cfg.analog_noise_level,
                brightness_variation=cfg.analog_brightness_variation,
                interference_level=cfg.analog_interference_level,
                scanline_strength=cfg.analog_scanline_strength,
                seed=203,
            ),
            enable_video=use_video,
            enable_gcs=False,
            record_telemetry_log=False,
        )

        self.ecosystem = VirtualFPVEcosystem(self.project_root, config=eco_cfg)
        self._reward_calc = HoverRewardCalculator(cfg.reward)
        self.action_space = build_action_space()

        self._use_video = use_video
        self._use_gate_detector = use_gate_detector
        self._gate_detector: GateDetector | None = None
        if use_gate_detector:
            if cfg.yolo_weights_path is not None:
                self._gate_detector = YOLOGateDetector(cfg.yolo_weights_path)
            else:
                self._gate_detector = HSVContourGateDetector()
        self._state_observer: StateObserver | None = None
        if use_state:
            core = self.ecosystem.sim
            assert core.motor_bank is not None
            self._gate_detector = HSVContourGateDetector()
            self._state_observer = StateObserver(
                1,
                CourseMap(
                    cfg.gates, target_laps=cfg.target_laps, landing_pad_w=cfg.landing_pad_w
                ),
                eco_cfg.video_camera,
                AirframeModel.from_motor_bank(
                    core.motor_bank,
                    mass_kg=core.props.mass_kg,
                    drag_n_per_m_s=core.config.aerodynamics.linear_drag_b_n_per_m_s,
                ),
                dt_s=1.0 / cfg.policy_rate_hz,
            )
        self._prev_detection: GateDetection | None = None
        self._last_detection: GateDetection = GateDetection.empty()

        self._telem_space = spaces.Box(
            low=_TELEM_LOW.copy(),
            high=_TELEM_HIGH.copy(),
            shape=(len(TELEMETRY_FEATURE_NAMES),),
            dtype=np.float32,
        )
        if use_gate_detector:
            # Opsi B: 18-D 240p Gate Detection features + 16-D MAVLink 20 Hz telemetry = 34-D float32
            self.observation_space: spaces.Space[Any] = spaces.Box(
                low=np.tile(np.concatenate([_DET_LOW, _TELEM_LOW]), cfg.obs_history),
                high=np.tile(np.concatenate([_DET_HIGH, _TELEM_HIGH]), cfg.obs_history),
                shape=(GATE_DETECTOR_OBS_DIM * cfg.obs_history,),
                dtype=np.float32,
            )
        elif use_state:
            self.observation_space = spaces.Box(
                -STATE_OBS_LIMIT, STATE_OBS_LIMIT, (STATE_OBS_DIM,), np.float32
            )
        elif use_video:
            # Opsi A: Channel-first (3 * frame_stack, H, W) uint8 RGB stack for PyTorch CNN
            self.observation_space = spaces.Dict(
                {
                    "image": spaces.Box(
                        low=0,
                        high=255,
                        shape=(3 * cfg.frame_stack, cfg.image_height, cfg.image_width),
                        dtype=np.uint8,
                    ),
                    "telemetry": self._telem_space,
                }
            )
        else:
            self.observation_space = self._telem_space

        hover_cmd = self.ecosystem.sim.motor_lookup.estimate_hover_motor_command(
            self.ecosystem.sim.props.mass_kg,
            gravity_m_s2=self.ecosystem.sim.config.gravity_m_s2,
        )
        self._hover_throttle_action: float = float(np.clip(2.0 * hover_cmd - 1.0, -1.0, 1.0))
        self._target_pos = np.array(cfg.target_position_w, dtype=np.float64)
        self._prev_action = np.array(
            [0.0, 0.0, 0.0, self._hover_throttle_action], dtype=np.float64
        )
        self._frame_buffer: deque[NDArray[np.uint8]] = deque(maxlen=cfg.frame_stack)
        self._obs_history: deque[NDArray[np.float32]] = deque(maxlen=cfg.obs_history)
        self._last_rgb: NDArray[np.uint8] | None = None
        self._gate_collider: GateCollisionChecker | None = (
            GateCollisionChecker(cfg.gates) if cfg.enable_gate_collision else None
        )
        self._gate_tracker = GateProgressTracker(
            cfg.gates,
            loop=cfg.loop_gates,
            target_laps=cfg.target_laps,
            landing_pad_w=cfg.landing_pad_w,
        )
        self._domain_randomizer = DomainRandomizer(
            cfg.domain_randomization,
            nominal_props=self.ecosystem.sim.props,
            nominal_gates=cfg.gates,
            nominal_motor_cfg=self.ecosystem.sim.config.motor_dynamics,
            nominal_aero_cfg=self.ecosystem.sim.config.aerodynamics,
        )
        self._prev_weighted_dist: float = 0.0
        self._prev_position_w: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._prev_velocity_w: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._last_gate_hit_part: str | None = None
        self._step_count: int = 0
        self._has_lifted_off: bool = not cfg.takeoff_from_ground
        self._episode_idx: int = 0
        self._start_leg: int = 0  # gates skipped by a random-leg start
        self._episode_pos_err_sum: float = 0.0
        self._episode_jerk_sum: float = 0.0

    def _build_initial_state(self, options: dict[str, Any] | None) -> RigidBodyState:
        if options is not None and "initial_state" in options:
            st = options["initial_state"]
            if not isinstance(st, RigidBodyState):
                raise TypeError("options['initial_state'] must be a RigidBodyState.")
            return st
        return sample_initial_state(self.np_random, self.config)

    def _push_frame_and_pack_obs(self, eco_obs: dict[str, NDArray[Any]], *, reset: bool) -> Any:
        telem = encode_mavlink_telemetry_vector(
            eco_obs,
            target_yaw_rad=self.config.target_yaw_rad,
            yaw_invariant=(self.config.task == "gate_race" and self.config.yaw_invariant_obs),
            land_mode=(self.config.task == "gate_race" and self._gate_tracker.ready_to_land),
        )
        if not self._use_video:
            return telem

        hwc = np.asarray(eco_obs["fpv_frame"], dtype=np.uint8)
        self._last_rgb = hwc
        if self._state_observer is not None:
            return self._observe_state(eco_obs, hwc, reset=reset)

        if self._use_gate_detector and self._gate_detector is not None:
            video_ok = float(eco_obs["video_valid"][0]) > 0.5
            det = self._gate_detector.detect(hwc) if video_ok else GateDetection.empty()
            prev_det = None if reset else self._prev_detection
            det_vec = encode_gate_detection_vector(det, prev_det=prev_det)
            self._prev_detection = det
            self._last_detection = det
            vec = np.concatenate([det_vec, telem]).astype(np.float32)
            return stack_obs_history(self._obs_history, vec, reset=reset)

        chw = np.transpose(hwc, (2, 0, 1)).copy()
        if reset:
            self._frame_buffer.clear()
            for _ in range(self.config.frame_stack):
                self._frame_buffer.append(chw)
        else:
            self._frame_buffer.append(chw)

        stacked = np.concatenate(list(self._frame_buffer), axis=0)
        return {"image": stacked, "telemetry": telem}

    def _observe_state(
        self, eco_obs: dict[str, NDArray[Any]], rgb: NDArray[np.uint8], *, reset: bool
    ) -> NDArray[np.float32]:
        """Run the Kalman filter on what the receivers delivered and encode its state."""
        observer, detector = self._state_observer, self._gate_detector
        assert observer is not None and isinstance(detector, HSVContourGateDetector)
        mask = detector.color_mask(rgb)
        det = self._last_detection = detector.detect_mask(mask)
        points = observer.pad_points([detector.corner_points(mask)])
        telemetry = np.concatenate([eco_obs["attitude"], eco_obs["angular_rate"]])[None].astype(float)
        frame = {
            "telemetry": telemetry,
            "detection": detection_row(det)[None],
            "points": points,
            "delay_steps": np.zeros(1, dtype=np.int64),
        }
        action = self._prev_action[None]
        if reset:
            start = self.ecosystem.sim.state
            in_flight = bool(self._has_lifted_off)
            # On the pad the laptop knows where the drone stands, up to how it was put down. Starts
            # in the air exist only for practice and pretend the filter had been running before.
            position = np.array([[self._target_pos[0], self._target_pos[1], 0.0]])
            extra: dict[str, Any] = {}
            if in_flight:
                position = start.position_w[None] + self.np_random.normal(0.0, 0.03, (1, 3))
                extra = {
                    "velocity_w": start.velocity_w[None] + self.np_random.normal(0.0, 0.1, (1, 3)),
                    "thrust_n": observer.filter.airframe.mass_kg * 9.80665,
                    "position_std": (0.05, 0.05, 0.05),
                    "velocity_std": 0.15,
                }
            observer.reset(
                np.zeros(1, dtype=np.int64),
                position_w=position,
                gates_passed=self._start_leg,
                **frame,
                **extra,
            )
        else:
            channels = quantize_pulse_us(1500.0 + 500.0 * action[0, 3], RCChannelMappingConfig())
            observer.update(np.array([(channels - 1000.0) / 1000.0]), **frame)
        return observer.observe(telemetry[:, 3:], action)[0]

    def _check_non_ground_crash(
        self,
        state: RigidBodyState,
        *,
        prev_position_w: NDArray[np.float64] | None = None,
    ) -> str | None:
        cfg = self.config
        p = state.position_w
        self._last_gate_hit_part = None
        rot = quat_to_rotation_matrix(state.quaternion_wb)
        if float(rot[2, 2]) < cfg.min_upright_cos:
            return "inverted_flip"
        if (
            abs(float(p[0])) > cfg.arena_half_extent_xy_m
            or abs(float(p[1])) > cfg.arena_half_extent_xy_m
            or float(p[2]) > cfg.arena_max_z_m
        ):
            return "out_of_bounds"

        if self._gate_collider is not None:
            hit = (
                self._gate_collider.check_segment(prev_position_w, p)
                if prev_position_w is not None
                else self._gate_collider.check_point(p)
            )
            if hit.collided:
                self._last_gate_hit_part = f"{hit.gate_name}/{hit.part_name}"
                return "gate_collision"

        if (not self._has_lifted_off) and float(state.time_s) >= cfg.takeoff_grace_s:
            return "takeoff_timeout"
        return None

    def _check_ground_outcome(
        self,
        state: RigidBodyState,
        *,
        prev_position_w: NDArray[np.float64],
        prev_velocity_w: NDArray[np.float64],
    ) -> tuple[str | None, bool, float]:
        """Classify ground contact: safe soft landing (0 crash!) vs ground/hard-landing crash.

        Returns `(crash_reason, landed_safely, impact_vz_m_s)`.
        """
        cfg = self.config
        if not self._has_lifted_off:
            return None, False, 0.0

        p = state.position_w
        v = state.velocity_w
        step_dt = 1.0 / max(1.0, cfg.policy_rate_hz)
        # Measure true descent speed before SimulationCore ground-plane clamping zeros vz
        impact_vz = max(
            abs(float(v[2])),
            abs(float(prev_velocity_w[2])),
            max(0.0, float(prev_position_w[2] - p[2])) / step_dt,
        )

        if cfg.task == "gate_race" and self._gate_tracker.ready_to_land:
            if float(p[2]) <= cfg.landing_touchdown_z_m:
                rot = quat_to_rotation_matrix(state.quaternion_wb)
                v_xy = max(
                    math.hypot(float(v[0]), float(v[1])),
                    math.hypot(float(prev_velocity_w[0]), float(prev_velocity_w[1])),
                )
                if (
                    impact_vz <= cfg.landing_max_vz_m_s
                    and v_xy <= cfg.landing_max_vxy_m_s
                    and float(rot[2, 2]) >= cfg.landing_min_upright_cos
                ):
                    return None, True, impact_vz
                return "hard_landing", False, impact_vz
            return None, False, impact_vz

        if float(p[2]) < cfg.crash_z_m:
            return "ground_crash", False, impact_vz
        return None, False, impact_vz

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        sim_seed = int(self.np_random.integers(0, 2**31 - 1)) if seed is None else int(seed)
        self._start_leg = 0
        init_state = self._build_initial_state(options)

        self._episode_idx += 1
        init_soc = 1.0
        dr_summary: dict[str, Any] | None = None
        if self.config.domain_randomization.enabled:
            dr_sample = self._domain_randomizer.sample(self.np_random)
            self._domain_randomizer.apply_to_ecosystem(self.ecosystem, dr_sample)
            init_soc = dr_sample.initial_battery_soc
            dr_summary = dr_sample.to_summary_dict()
            self._gate_collider = (
                GateCollisionChecker(dr_sample.gates)
                if self.config.enable_gate_collision
                else None
            )
            self._gate_tracker = GateProgressTracker(
                dr_sample.gates,
                loop=self.config.loop_gates,
                target_laps=self.config.target_laps,
                landing_pad_w=self.config.landing_pad_w,
            )

        self._gate_tracker.reset()
        if not (options and "initial_state" in options):
            gates = self._gate_tracker.gates
            self._start_leg = sample_start_leg(self.np_random, self.config, len(gates))
            if self._start_leg > 0:
                self._gate_tracker.gates_passed = self._start_leg
                init_state = sample_leg_start_state(
                    self.np_random, self.config, gates, self._start_leg
                )

        eco_obs = self.ecosystem.reset(
            initial_state=init_state,
            initial_soc=init_soc,
            seed=sim_seed,
            link_seed_offset=int(sim_seed % 100_000),
        )
        # Ground takeoff starts at 0 RPM (idle); mid-air spawn pre-spins Level-3 motors to hover RPM
        if self.ecosystem.sim.motor_bank is not None:
            if float(init_state.position_w[2]) > 0.15:
                hover_cmd = self.ecosystem.sim.motor_lookup.estimate_hover_motor_command(
                    self.ecosystem.sim.props.mass_kg,
                    gravity_m_s2=self.ecosystem.sim.config.gravity_m_s2,
                )
                _t, w_h, _i = self.ecosystem.sim.motor_lookup.evaluate_fast_si(hover_cmd)
                self.ecosystem.sim.motor_bank.reset((w_h, w_h, w_h, w_h))
            else:
                self.ecosystem.sim.motor_bank.reset((0.0, 0.0, 0.0, 0.0))

        self._has_lifted_off = float(init_state.position_w[2]) >= self.config.liftoff_altitude_m
        init_thr = -1.0 if not self._has_lifted_off else self._hover_throttle_action
        self._prev_action = np.array([0.0, 0.0, 0.0, init_thr], dtype=np.float64)
        self.ecosystem.action_adapter.reset(initial_action=self._prev_action)
        eco_obs["prev_action"] = self._prev_action.astype(np.float32)

        self._step_count = 0
        self._prev_position_w = self.ecosystem.sim.state.position_w.copy()
        self._prev_velocity_w = self.ecosystem.sim.state.velocity_w.copy()
        self._last_gate_hit_part = None
        self._prev_weighted_dist = self._weighted_dist_to_active_target(self._prev_position_w)
        self._episode_pos_err_sum = 0.0
        self._episode_jerk_sum = 0.0

        obs = self._push_frame_and_pack_obs(eco_obs, reset=True)
        active_tgt = (
            self._gate_tracker.active_target_w()
            if self.config.task == "gate_race"
            else self._target_pos
        )
        info: dict[str, Any] = {
            "time_s": 0.0,
            "position_error_m": float(
                np.linalg.norm(active_tgt - self.ecosystem.sim.state.position_w)
            ),
            "gates_passed": 0,
            "total_gates": len(self._gate_tracker.gates),
            "task": self.config.task,
            "observation_mode": self.config.observation_mode,
            "telemetry_valid": float(eco_obs["telemetry_valid"][0]),
            "video_valid": float(eco_obs["video_valid"][0]) if self._use_video else 0.0,
            "domain_randomization": dr_summary,
        }
        return obs, info

    def _weighted_dist_to_active_target(self, position_w: NDArray[np.float64]) -> float:
        """Anisotropic 3D distance favoring climbing to gate altitude (0.90 m) before horizontal surge."""
        tgt = self._gate_tracker.active_target_w()
        dx = float(tgt[0] - position_w[0])
        dy = float(tgt[1] - position_w[1])
        dz = 1.45 * float(tgt[2] - position_w[2])
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def _compute_gate_race_reward(
        self,
        *,
        gt_state: RigidBodyState,
        pass_ev_name: str | None,
        pass_ev_idx: int | None,
        pass_ev_err: float,
        act_raw_f64: NDArray[np.float64],
        act_f64: NDArray[np.float64],
        prev_action: NDArray[np.float64],
        crashed: bool,
        landed_safely: bool,
        impact_vz: float,
    ) -> tuple[float, dict[str, float]]:
        """Asymmetric gate-racing + soft-landing + gentle-stick reward (never exposed to obs!).

        Zero hover-farming trap: hovering yields negative return, each gate passed yields +100,
        gentle upright touchdown on the launch pad yields up to +150 with ZERO crash penalty,
        and strong roll/pitch stick-jerk, stick-deflection, rate, and tilt rules enforce silky
        real-pilot-like control instead of brutal bang-bang stick slamming.
        """
        cfg = self.config
        gate_pass_bonus = 0.0
        if pass_ev_name is not None and pass_ev_idx is not None:
            precision = 0.70 + 0.30 * math.exp(-4.0 * (pass_ev_err ** 2))
            raw_bonus = cfg.gate_pass_base_bonus + float(pass_ev_idx) * cfg.gate_pass_extra_per_gate
            gate_pass_bonus = float(raw_bonus * precision)

        curr_wdist = self._weighted_dist_to_active_target(gt_state.position_w)
        if pass_ev_name is not None:
            # Just reached distance 0 of the passed gate; re-anchor potential to next gate / landing pad
            delta_dist = max(0.0, self._prev_weighted_dist)
        else:
            delta_dist = self._prev_weighted_dist - curr_wdist
        self._prev_weighted_dist = curr_wdist

        progress_rew = float(cfg.gate_progress_scale * np.clip(delta_dist, -0.15, 0.25))

        curr_tgt = self._gate_tracker.active_target_w()
        dist_to_tgt = float(np.linalg.norm(curr_tgt - gt_state.position_w))
        rot_wb = quat_to_rotation_matrix(gt_state.quaternion_wb)
        upright_cos = float(rot_wb[2, 2])
        _r, _p, yaw_true = quat_to_euler_xyz(gt_state.quaternion_wb)
        desired_yaw = self._gate_tracker.active_desired_yaw_rad(gt_state.position_w)

        in_land_phase = self._gate_tracker.ready_to_land
        if in_land_phase:
            altitude_corridor = 0.0
            yaw_align = 0.0
            upright_att = 0.35 * upright_cos
            # Encourage gentle braking & controlled descent toward the launch pad
            v = gt_state.velocity_w
            v_xy = math.hypot(float(v[0]), float(v[1]))
            excess_vz = max(0.0, -float(v[2]) - cfg.landing_descent_soft_limit_m_s)
            descent_ctrl = -cfg.landing_descent_weight * (excess_vz ** 2) - (
                0.25 * (v_xy ** 2) if float(gt_state.position_w[2]) < 0.40 else 0.0
            )
            time_penalty = -0.25
        else:
            altitude_corridor = (
                0.12 * math.exp(-3.5 * ((float(gt_state.position_w[2]) - float(curr_tgt[2])) ** 2))
                if self._has_lifted_off
                else 0.0
            )
            yaw_align = 0.12 * math.cos(yaw_true - desired_yaw)
            upright_att = 0.12 * upright_cos
            descent_ctrl = 0.0
            racing = cfg.loop_gates or (not self._gate_tracker.course_completed)
            time_penalty = -cfg.race_time_penalty if racing else 0.0

        # Penalize aggressive banking/pitching beyond smooth comfort angle (~35 deg)
        excess_tilt = max(0.0, cfg.tilt_comfort_cos - upright_cos)
        tilt_penalty = -cfg.tilt_excess_weight * (excess_tilt ** 2)

        finish_zone = (
            (0.30 + 1.20 * math.exp(-2.0 * dist_to_tgt))
            if ((not cfg.loop_gates) and (not in_land_phase) and self._gate_tracker.course_completed)
            else 0.0
        )

        landing_bonus = 0.0
        if landed_safely:
            pad_xy_err = math.hypot(
                float(gt_state.position_w[0] - cfg.landing_pad_w[0]),
                float(gt_state.position_w[1] - cfg.landing_pad_w[1]),
            )
            pad_factor = 0.60 + 0.40 * math.exp(-1.5 * (pad_xy_err ** 2))
            soft_factor = 0.70 + 0.30 * math.exp(-2.0 * (impact_vz ** 2))
            landing_bonus = float(cfg.landing_bonus * pad_factor * soft_factor)

        # Gentle angular-rate rule (heavier on roll/pitch spin + soft ceiling at ~200 deg/s)
        wx = float(gt_state.omega_b[0])
        wy = float(gt_state.omega_b[1])
        wz = float(gt_state.omega_b[2])
        ex_wx = max(0.0, abs(wx) - cfg.rp_rate_soft_limit_rad_s)
        ex_wy = max(0.0, abs(wy) - cfg.rp_rate_soft_limit_rad_s)
        ex_wz = max(0.0, abs(wz) - cfg.yaw_rate_soft_limit_rad_s)
        rate_penalty = -(
            cfg.rp_rate_weight * (wx * wx + wy * wy)
            + cfg.rp_rate_excess_weight * (ex_wx * ex_wx + ex_wy * ex_wy)
            + cfg.yaw_rate_weight * (wz * wz)
            + cfg.yaw_rate_excess_weight * (ex_wz * ex_wz)
        )

        # Gentle stick-jerk rule evaluated on RAW policy command so the neural net itself becomes silky
        raw_diff = act_raw_f64 - prev_action
        action_smoothness = -(
            cfg.rp_jerk_weight * (float(raw_diff[0]) ** 2 + float(raw_diff[1]) ** 2)
            + cfg.yaw_jerk_weight * (float(raw_diff[2]) ** 2)
            + cfg.thr_jerk_weight * (float(raw_diff[3]) ** 2)
        )

        # Gentle roll/pitch deflection rule (soft knee above 40% stick prevents slamming to +-1.0)
        r_cmd = float(act_raw_f64[0])
        p_cmd = float(act_raw_f64[1])
        y_cmd = float(act_raw_f64[2])
        ex_r = max(0.0, abs(r_cmd) - cfg.rp_stick_soft_limit)
        ex_p = max(0.0, abs(p_cmd) - cfg.rp_stick_soft_limit)
        stick_effort = -(
            cfg.rp_stick_effort_weight * (r_cmd * r_cmd + p_cmd * p_cmd)
            + cfg.rp_stick_excess_weight * (ex_r * ex_r + ex_p * ex_p)
            + cfg.yaw_stick_effort_weight * (y_cmd * y_cmd)
        )

        excess_speed = max(
            0.0, float(np.linalg.norm(gt_state.velocity_w)) - cfg.race_speed_soft_limit_m_s
        )
        overspeed_penalty = -cfg.race_overspeed_weight * excess_speed**2

        crash_penalty = -float(cfg.gate_race_crash_penalty) if crashed else 0.0

        comps = {
            "progress": progress_rew,
            "gate_pass_bonus": gate_pass_bonus,
            "landing_bonus": landing_bonus,
            "descent_control": descent_ctrl,
            "finish_zone": finish_zone,
            "altitude_corridor": altitude_corridor,
            "yaw_alignment": yaw_align,
            "upright_attitude": upright_att,
            "tilt_penalty": tilt_penalty,
            "time_penalty": time_penalty,
            "overspeed_penalty": overspeed_penalty,
            "rate_penalty": rate_penalty,
            "action_smoothness": action_smoothness,
            "stick_effort": stick_effort,
            "crash_penalty": crash_penalty,
        }
        return float(sum(comps.values())), comps

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        act_raw_f64 = sanitize_action(action)
        act_f64 = act_raw_f64.copy()
        prev_action = self._prev_action.copy()

        # Apply smooth physical RC stick slew-rate limits (identical in training & 3D viewer)
        inv_hz = 1.0 / max(1.0, self.config.policy_rate_hz)
        if self.config.max_roll_pitch_slew_per_s > 0.0:
            max_drp = self.config.max_roll_pitch_slew_per_s * inv_hz
            for ch in (0, 1):
                delta = float(np.clip(act_f64[ch] - prev_action[ch], -max_drp, max_drp))
                act_f64[ch] = float(np.clip(prev_action[ch] + delta, -1.0, 1.0))
        if self.config.max_yaw_slew_per_s > 0.0:
            max_dyaw = self.config.max_yaw_slew_per_s * inv_hz
            dyaw = float(np.clip(act_f64[2] - prev_action[2], -max_dyaw, max_dyaw))
            act_f64[2] = float(np.clip(prev_action[2] + dyaw, -1.0, 1.0))
        if self.config.max_throttle_slew_per_s > 0.0:
            max_dthr = self.config.max_throttle_slew_per_s * inv_hz
            dthr = float(np.clip(act_f64[3] - prev_action[3], -max_dthr, max_dthr))
            act_f64[3] = float(np.clip(prev_action[3] + dthr, -1.0, 1.0))

        prev_pos = self._prev_position_w.copy()
        prev_vel = self._prev_velocity_w.copy()
        step_res = self.ecosystem.step_policy_action(act_f64, armed=True)
        self._prev_action = act_f64
        self._step_count += 1

        gt_state = step_res.ground_truth_state
        self._prev_position_w = gt_state.position_w.copy()
        self._prev_velocity_w = gt_state.velocity_w.copy()
        if (not self._has_lifted_off) and float(gt_state.position_w[2]) >= self.config.liftoff_altitude_m:
            self._has_lifted_off = True

        # 1. Check non-ground crashes first (gate collision, flip, OOB, takeoff timeout)
        term_reason = self._check_non_ground_crash(gt_state, prev_position_w=prev_pos)

        # 2. If clear of collisions, check sequential gate passage (may unlock LAND phase!)
        just_passed_gate: str | None = None
        pass_ev_idx: int | None = None
        pass_ev_err: float = 0.0
        if term_reason is None and self.config.task == "gate_race":
            pass_ev = self._gate_tracker.update(prev_pos, gt_state.position_w)
            if pass_ev.passed and pass_ev.gate_index is not None:
                just_passed_gate = pass_ev.gate_name
                pass_ev_idx = pass_ev.gate_index
                pass_ev_err = pass_ev.center_error_m

        # 3. Check ground contact: safe soft landing (0 crash!) vs ground/hard-landing crash
        landed_safely = False
        impact_vz = 0.0
        if term_reason is None:
            term_reason, landed_safely, impact_vz = self._check_ground_outcome(
                gt_state,
                prev_position_w=prev_pos,
                prev_velocity_w=prev_vel,
            )

        crashed = term_reason is not None
        terminated = bool(crashed or landed_safely)
        truncated = (not terminated) and (self._step_count >= self.config.max_episode_steps)

        if self.config.task == "gate_race":
            reward, comps = self._compute_gate_race_reward(
                gt_state=gt_state,
                pass_ev_name=just_passed_gate,
                pass_ev_idx=pass_ev_idx,
                pass_ev_err=pass_ev_err,
                act_raw_f64=act_raw_f64,
                act_f64=act_f64,
                prev_action=prev_action,
                crashed=crashed,
                landed_safely=landed_safely,
                impact_vz=impact_vz,
            )
            active_tgt = self._gate_tracker.active_target_w()
            pos_err_m = float(np.linalg.norm(active_tgt - gt_state.position_w))
            is_success = (
                bool(landed_safely)
                if self.config.target_laps > 0
                else bool((not crashed) and self._gate_tracker.course_completed)
            )
        else:
            # Asymmetric simulator hover reward (ground truth NEVER leaks into obs!)
            rew_bd = self._reward_calc.compute(
                state=gt_state,
                target_position_w=self._target_pos,
                action=act_f64,
                prev_action=prev_action,
                crashed=crashed,
            )
            _r, _p, yaw_true = quat_to_euler_xyz(gt_state.quaternion_wb)
            yaw_align = self.config.yaw_alignment_weight * math.cos(
                yaw_true - self.config.target_yaw_rad
            )
            grounded_penalty = (
                -self.config.reward.alive_bonus
                if (not self._has_lifted_off and float(gt_state.position_w[2]) < 0.15)
                else 0.0
            )
            reward = float(rew_bd.total + yaw_align + grounded_penalty)
            comps = dict(rew_bd.components)
            comps["yaw_alignment"] = float(yaw_align)
            comps["grounded_penalty"] = float(grounded_penalty)
            pos_err_m = float(np.linalg.norm(self._target_pos - gt_state.position_w))
            is_success = bool(
                truncated and self._has_lifted_off and (pos_err_m <= self.config.hover_success_radius_m)
            )

        action_jerk = float(np.linalg.norm(act_raw_f64 - prev_action))
        self._episode_pos_err_sum += pos_err_m
        self._episode_jerk_sum += action_jerk

        obs = self._push_frame_and_pack_obs(step_res.policy_observation, reset=False)
        info: dict[str, Any] = {
            "time_s": float(gt_state.time_s),
            "step_count": self._step_count,
            "has_lifted_off": self._has_lifted_off,
            "termination_reason": term_reason,
            "landed_safely": landed_safely,
            "ready_to_land": bool(self._gate_tracker.ready_to_land),
            "impact_vz_m_s": float(impact_vz),
            "gate_collision_part": self._last_gate_hit_part,
            # Gates flown in this episode; a random-leg start does not count the skipped ones
            "gates_passed": int(self._gate_tracker.gates_passed) - self._start_leg,
            "laps_completed": int(self._gate_tracker.laps_completed),
            "total_gates": int(len(self._gate_tracker.gates)),
            "just_passed_gate": just_passed_gate,
            "is_success": is_success,
            "position_error_m": pos_err_m,
            "mean_episode_pos_error_m": self._episode_pos_err_sum / self._step_count,
            "action_jerk": action_jerk,
            "mean_episode_action_jerk": self._episode_jerk_sum / self._step_count,
            "reward_components": comps,
            "telemetry_valid": float(step_res.policy_observation["telemetry_valid"][0]),
            "video_valid": (
                float(step_res.policy_observation["video_valid"][0])
                if self._use_video
                else 0.0
            ),
            "gate_visible": float(self._last_detection.visible) if self._use_gate_detector else 0.0,
            "gate_confidence": float(self._last_detection.confidence) if self._use_gate_detector else 0.0,
            "rc_failsafe": bool(step_res.rc_output.failsafe_active),
        }
        return obs, reward, terminated, truncated, info

    def render(self) -> NDArray[np.uint8] | None:
        if self.render_mode == "rgb_array":
            return None if self._last_rgb is None else self._last_rgb.copy()
        return None

    def close(self) -> None:
        self.ecosystem.close()
