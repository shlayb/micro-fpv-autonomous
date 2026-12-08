"""Phase 7 Deterministic Gate-Navigation Evaluator & Annotated FPV Video Recorder.

Implements `PROMPT_AND_PRD.md` (v0.2-draft), Section 20.5 & Milestone M7:
- Auto-detects Stage 2 (`Box(28)`, privileged scaffold) and Stage 3 (`Box(34)` 240p gate
  detector, `Dict` raw-pixel CNN, `Box(16)` MAVLink-only; strictly zero ground truth).
- Evaluates deterministically across fixed seeds (nominal or under provenance-audited
  `DomainRandomizationConfig`).
- Reports success rate, soft-landing rate, gate-collision rate, total crash rate,
  gates/laps completed, completion time, action jerk, roll/pitch angular rate RMS & max,
  and decomposed reward-component means.
- Optionally exports a playable 2x-upscaled (640x480) annotated FPV flight recording
  (`*.avi` / `*.mp4`) via OpenCV `cv2.VideoWriter`.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO

from air65sim.perception.gate_detector import GateDetection, draw_detection_overlay
from air65sim.rl.domain_randomization import DomainRandomizationConfig
from air65sim.rl.evaluate import _load_obs_normalizer
from air65sim.rl.stage2_gate_env import STAGE2_FEATURE_NAMES, Stage2GateEnvConfig, Stage2GateRacingEnv
from air65sim.rl.visual_env import (
    DETECTION_FEATURE_NAMES,
    TELEMETRY_FEATURE_NAMES,
    VirtualEcosystemEnvConfig,
    VirtualEcosystemGymEnv,
)
from air65sim.utils.logging import configure_logging


@dataclass(frozen=True)
class Phase7EvaluationMetrics:
    """Comprehensive deterministic gate-racing & soft-landing evaluation report (PRD M7)."""

    observation_stage: str
    observation_mode: str
    is_sim_to_real_clean: bool
    domain_randomization_enabled: bool
    target_laps: int
    episodes: int
    seeds: tuple[int, ...]
    mean_reward: float
    std_reward: float
    mean_episode_length: float
    mean_completion_time_s: float
    mean_gates_passed: float
    mean_laps_completed: float
    success_rate: float
    landed_rate: float
    crash_rate: float
    gate_collision_rate: float
    mean_action_jerk: float
    rms_roll_pitch_rate_deg_s: float
    max_roll_pitch_rate_deg_s: float
    mean_reward_components: dict[str, float]
    termination_counts: dict[str, int]
    video_path: str | None = None

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True), encoding="utf-8")
        return out_path


def _annotate_eval_video_frame(
    rgb_240p: np.ndarray,
    det: GateDetection | None,
    *,
    ep_idx: int,
    time_s: float,
    gates_passed: int,
    total_gates: int,
    ready_to_land: bool,
    action: np.ndarray,
    banner: str | None = None,
) -> np.ndarray:
    """Render a crisp 640x480 BGR frame with 240p Gate-Lock polygon & telemetry HUD bars."""
    base = draw_detection_overlay(rgb_240p, det) if det is not None else rgb_240p.copy()
    up_rgb = cv2.resize(base, (640, 480), interpolation=cv2.INTER_NEAREST)
    bgr = cv2.cvtColor(up_rgb, cv2.COLOR_RGB2BGR)

    # Top translucent dark telemetry header
    overlay = bgr.copy()
    cv2.rectangle(overlay, (0, 0), (640, 34), (24, 18, 12), -1)
    cv2.rectangle(overlay, (0, 444), (640, 480), (24, 18, 12), -1)
    cv2.addWeighted(overlay, 0.78, bgr, 0.22, 0, bgr)

    phase = "LANDING" if ready_to_land else "GATE-RACE"
    hdr = f"EP #{ep_idx} | {phase} | GATES {gates_passed}/{total_gates} | t={time_s:4.2f}s"
    cv2.putText(bgr, hdr, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 225, 110), 1, cv2.LINE_AA)

    thr_pct = int(round(50.0 * (float(action[3]) + 1.0)))
    ftr = (
        f"RC STICK  THR:{thr_pct:3d}%  ROL:{float(action[0]):+.2f}  "
        f"PIT:{float(action[1]):+.2f}  YAW:{float(action[2]):+.2f}"
    )
    cv2.putText(bgr, ftr, (10, 468), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (215, 230, 245), 1, cv2.LINE_AA)

    if banner is not None:
        is_ok = banner.startswith("MISSION COMPLETE")
        col = (80, 230, 100) if is_ok else (70, 80, 245)
        cv2.rectangle(bgr, (30, 210), (610, 265), (18, 18, 22), -1)
        cv2.rectangle(bgr, (30, 210), (610, 265), col, 2)
        cv2.putText(bgr, banner, (46, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2, cv2.LINE_AA)
    return bgr


def _open_video_writer(path: Path, fps: float = 20.0) -> tuple[cv2.VideoWriter, Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    candidates = (
        [(path, "mp4v"), (path.with_suffix(".avi"), "MJPG")]
        if path.suffix.lower() == ".mp4"
        else [(path, "MJPG"), (path.with_suffix(".avi"), "XVID")]
    )
    for out_p, codec in candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        vw = cv2.VideoWriter(str(out_p), fourcc, float(fps), (640, 480))
        if vw.isOpened():
            return vw, out_p
        vw.release()
    raise RuntimeError(f"Could not open OpenCV VideoWriter for {path}")


def evaluate_phase7_policy(
    model_or_path: PPO | str | Path,
    *,
    project_root: str | Path,
    vecnormalize_path: str | Path | None = None,
    n_episodes: int = 5,
    base_seed: int = 2000,
    target_laps: int = 1,
    domain_randomization: DomainRandomizationConfig | None = None,
    record_video_path: str | Path | None = None,
    yolo_weights_path: str | Path | None = None,
) -> Phase7EvaluationMetrics:
    """Deterministically evaluate a Stage-2 or Stage-3 gate-racing PPO policy (+ optional FPV video)."""
    root = Path(project_root)
    dr_cfg = domain_randomization or DomainRandomizationConfig(enabled=False)
    model = (
        model_or_path
        if isinstance(model_or_path, PPO)
        else PPO.load(str(model_or_path), device="cpu")
    )
    obs_rms, clip_obs, eps = _load_obs_normalizer(model_or_path, vecnormalize_path)

    obs_space = model.observation_space
    s3_det_dim = len(DETECTION_FEATURE_NAMES) + len(TELEMETRY_FEATURE_NAMES)
    s3_tel_dim = len(TELEMETRY_FEATURE_NAMES)
    s2_dim = len(STAGE2_FEATURE_NAMES)

    env: gym.Env[Any, Any]
    if isinstance(obs_space, spaces.Dict):
        img_shape = obs_space["image"].shape
        assert img_shape is not None
        obs_stage = "stage3_visual_fpv"
        obs_mode = "telemetry_plus_video"
        is_clean = True
        env = VirtualEcosystemGymEnv(
            project_root=root,
            config=VirtualEcosystemEnvConfig(
                observation_mode="telemetry_plus_video",
                task="gate_race",
                target_laps=target_laps,
                image_height=int(img_shape[1]),
                image_width=int(img_shape[2]),
                frame_stack=max(1, int(img_shape[0]) // 3),
                domain_randomization=dr_cfg,
            ),
            render_mode="rgb_array" if record_video_path is not None else None,
        )
    elif isinstance(obs_space, spaces.Box) and obs_space.shape == (s3_det_dim,):
        obs_stage = "stage3_visual_fpv"
        obs_mode = "gate_detector_240p"
        is_clean = True
        env = VirtualEcosystemGymEnv(
            project_root=root,
            config=VirtualEcosystemEnvConfig(
                observation_mode="gate_detector_240p",
                task="gate_race",
                target_laps=target_laps,
                yolo_weights_path=str(yolo_weights_path) if yolo_weights_path is not None else None,
                domain_randomization=dr_cfg,
            ),
            render_mode="rgb_array" if record_video_path is not None else None,
        )
    elif isinstance(obs_space, spaces.Box) and obs_space.shape == (s3_tel_dim,):
        obs_stage = "stage3_visual_fpv"
        obs_mode = "telemetry_only"
        is_clean = True
        env = VirtualEcosystemGymEnv(
            project_root=root,
            config=VirtualEcosystemEnvConfig(
                observation_mode="telemetry_only",
                task="gate_race",
                target_laps=target_laps,
                domain_randomization=dr_cfg,
            ),
        )
    elif isinstance(obs_space, spaces.Box) and obs_space.shape == (s2_dim,):
        obs_stage = "stage2_privileged_gates"
        obs_mode = "stage2_privileged_relative_gates"
        is_clean = False
        env = Stage2GateRacingEnv(
            project_root=root,
            config=Stage2GateEnvConfig(target_laps=target_laps, domain_randomization=dr_cfg),
        )
    else:
        raise ValueError(f"Unsupported Phase-7 checkpoint observation space: {obs_space!r}")

    vw: cv2.VideoWriter | None = None
    saved_video_path: Path | None = None
    if record_video_path is not None and isinstance(env, VirtualEcosystemGymEnv) and env._use_video:
        vw, saved_video_path = _open_video_writer(
            Path(record_video_path), fps=float(env.config.policy_rate_hz)
        )

    seeds = tuple(int(base_seed + i) for i in range(n_episodes))
    ep_rewards: list[float] = []
    ep_lengths: list[int] = []
    ep_times: list[float] = []
    ep_gates: list[float] = []
    ep_laps: list[float] = []
    ep_jerks: list[float] = []
    rp_rates_sq: list[float] = []
    max_rp_deg_s = 0.0
    comp_sums: dict[str, list[float]] = defaultdict(list)
    term_counter: Counter[str] = Counter()
    successes = 0
    landings = 0
    crashes = 0
    gate_collisions = 0

    try:
        for ep_i, ep_seed in enumerate(seeds, start=1):
            obs, _info = env.reset(seed=ep_seed)
            done = False
            ep_rew = 0.0
            ep_len = 0
            jerks: list[float] = []
            last_info: dict[str, Any] = {}
            last_act = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float64)

            while not done:
                if obs_rms is not None and isinstance(obs, np.ndarray):
                    p_obs: Any = np.clip(
                        (obs - obs_rms.mean) / np.sqrt(obs_rms.var + eps), -clip_obs, clip_obs
                    ).astype(np.float32)
                else:
                    p_obs = obs

                action, _ = model.predict(p_obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                last_act = np.asarray(action, dtype=np.float64)
                ep_rew += float(reward)
                ep_len += 1
                jerks.append(float(info.get("action_jerk", 0.0)))
                for k, v in info.get("reward_components", {}).items():
                    comp_sums[k].append(float(v))

                # Measure roll/pitch gyro rates in deg/s
                sim_ref = env.ecosystem.sim if isinstance(env, VirtualEcosystemGymEnv) else env.sim  # type: ignore[attr-defined]
                om_deg = np.rad2deg(sim_ref.state.omega_b[:2])
                rp_rates_sq.extend([float(om_deg[0] ** 2), float(om_deg[1] ** 2)])
                max_rp_deg_s = max(max_rp_deg_s, float(np.max(np.abs(om_deg))))

                if vw is not None and isinstance(env, VirtualEcosystemGymEnv) and env._last_rgb is not None:
                    det_obj = env._last_detection if env._use_gate_detector else None
                    frame_bgr = _annotate_eval_video_frame(
                        env._last_rgb,
                        det_obj,
                        ep_idx=ep_i,
                        time_s=float(info.get("time_s", 0.0)),
                        gates_passed=int(info.get("gates_passed", 0)),
                        total_gates=int(info.get("total_gates", 4)),
                        ready_to_land=bool(info.get("ready_to_land", False)),
                        action=env._prev_action,
                    )
                    vw.write(frame_bgr)

                last_info = info
                done = bool(terminated or truncated)

            ep_rewards.append(ep_rew)
            ep_lengths.append(ep_len)
            ep_times.append(float(last_info.get("time_s", 0.0)))
            ep_gates.append(float(last_info.get("gates_passed", 0)))
            ep_laps.append(float(last_info.get("laps_completed", 0)))
            ep_jerks.append(float(np.mean(jerks)) if jerks else 0.0)

            reason = last_info.get("termination_reason")
            landed = bool(last_info.get("landed_safely", False))
            if landed:
                landings += 1
                term_counter["soft_landing"] += 1
            elif reason is not None:
                crashes += 1
                term_counter[str(reason)] += 1
                if str(reason) == "gate_collision":
                    gate_collisions += 1
            else:
                term_counter["truncated_horizon"] += 1

            if last_info.get("is_success"):
                successes += 1

            # Hold 15 end-of-episode summary frames in recorded video
            if vw is not None and isinstance(env, VirtualEcosystemGymEnv) and env._last_rgb is not None:
                end_banner = (
                    f"MISSION COMPLETE! {int(last_info.get('gates_passed', 0))} GATES + SOFT LANDING"
                    if landed
                    else (f"CRASH: {reason}" if reason is not None else "TIME LIMIT REACHED")
                )
                det_obj = env._last_detection if env._use_gate_detector else None
                end_bgr = _annotate_eval_video_frame(
                    env._last_rgb,
                    det_obj,
                    ep_idx=ep_i,
                    time_s=float(last_info.get("time_s", 0.0)),
                    gates_passed=int(last_info.get("gates_passed", 0)),
                    total_gates=int(last_info.get("total_gates", 4)),
                    ready_to_land=bool(last_info.get("ready_to_land", False)),
                    action=last_act if not landed else np.array([0.0, 0.0, 0.0, -1.0]),
                    banner=end_banner,
                )
                for _ in range(15):
                    vw.write(end_bgr)
    finally:
        if vw is not None:
            vw.release()
        env.close()

    rms_rp = float(np.sqrt(np.mean(rp_rates_sq))) if rp_rates_sq else 0.0
    mean_comps = {k: float(np.mean(vals)) for k, vals in sorted(comp_sums.items()) if vals}

    return Phase7EvaluationMetrics(
        observation_stage=obs_stage,
        observation_mode=obs_mode,
        is_sim_to_real_clean=is_clean,
        domain_randomization_enabled=bool(dr_cfg.enabled),
        target_laps=int(target_laps),
        episodes=int(n_episodes),
        seeds=seeds,
        mean_reward=float(np.mean(ep_rewards)),
        std_reward=float(np.std(ep_rewards)),
        mean_episode_length=float(np.mean(ep_lengths)),
        mean_completion_time_s=float(np.mean(ep_times)),
        mean_gates_passed=float(np.mean(ep_gates)),
        mean_laps_completed=float(np.mean(ep_laps)),
        success_rate=float(successes / max(1, n_episodes)),
        landed_rate=float(landings / max(1, n_episodes)),
        crash_rate=float(crashes / max(1, n_episodes)),
        gate_collision_rate=float(gate_collisions / max(1, n_episodes)),
        mean_action_jerk=float(np.mean(ep_jerks)),
        rms_roll_pitch_rate_deg_s=rms_rp,
        max_roll_pitch_rate_deg_s=max_rp_deg_s,
        mean_reward_components=mean_comps,
        termination_counts=dict(sorted(term_counter.items())),
        video_path=str(saved_video_path) if saved_video_path is not None else None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 7 Deterministic Gate-Navigation Evaluator & FPV Video Recorder."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vecnormalize", type=Path, default=None)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--target-laps", type=int, default=1)
    parser.add_argument("--domain-rand", action="store_true")
    parser.add_argument("--record-video", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--yolo-weights", type=Path, default=None)
    args = parser.parse_args(argv)

    logger = configure_logging("INFO")
    dr_yaml = args.project_root / "configs" / "domain_randomization.yaml"
    dr_cfg = (
        DomainRandomizationConfig.from_yaml(dr_yaml, enabled=True)
        if (args.domain_rand and dr_yaml.is_file())
        else DomainRandomizationConfig(enabled=bool(args.domain_rand))
    )

    metrics = evaluate_phase7_policy(
        args.checkpoint,
        project_root=args.project_root,
        vecnormalize_path=args.vecnormalize,
        n_episodes=args.episodes,
        base_seed=args.seed,
        target_laps=args.target_laps,
        domain_randomization=dr_cfg,
        record_video_path=args.record_video,
        yolo_weights_path=args.yolo_weights,
    )
    logger.info(
        "Phase-7 Eval (%s | DR=%s | %d eps) | reward=%+.1f +- %.1f | gates=%.2f | "
        "success=%.1f%% | landed=%.1f%% | crash=%.1f%% (gate_col=%.1f%%) | "
        "time=%.2fs | jerk=%.3f | rp_rms=%.1f deg/s (max=%.1f)",
        metrics.observation_mode,
        metrics.domain_randomization_enabled,
        metrics.episodes,
        metrics.mean_reward,
        metrics.std_reward,
        metrics.mean_gates_passed,
        100.0 * metrics.success_rate,
        100.0 * metrics.landed_rate,
        100.0 * metrics.crash_rate,
        100.0 * metrics.gate_collision_rate,
        metrics.mean_completion_time_s,
        metrics.mean_action_jerk,
        metrics.rms_roll_pitch_rate_deg_s,
        metrics.max_roll_pitch_rate_deg_s,
    )
    if metrics.video_path is not None:
        logger.info("Saved annotated FPV evaluation video: %s", metrics.video_path)
    if args.output_json is not None:
        saved = metrics.save_json(args.output_json)
        logger.info("Saved Phase-7 evaluation JSON report: %s", saved)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
