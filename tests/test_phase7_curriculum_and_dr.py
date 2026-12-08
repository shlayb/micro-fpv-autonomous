"""Phase 7 tests: 3-Stage Observation Curriculum, Provenance Domain Randomization & Video Eval.

Verifies every Phase 7 / Milestone M7 acceptance criterion in `PROMPT_AND_PRD.md`:
1. `DomainRandomizationConfig` & `configs/domain_randomization.yaml` carry mandatory provenance
   categories and non-empty `source_ref` citations; deterministic seeding reproduces identical
   physical/link/gate samples and trajectories; 3D Panda3D gate nodes synchronize with colliders.
2. `Stage2GateRacingEnv` passes SB3 `check_env(env, warn=True)`, enforces
   `is_sim_to_real_clean is False` (development scaffold), and runs `train_stage2_gate_ppo`.
3. `CURRICULUM_STAGES` & `make_curriculum_env` cleanly separate Stage 1, Stage 2 (privileged),
   and Stage 3 (`is_sim_to_real_clean is True`).
4. `evaluate_phase7_policy` deterministically evaluates both Stage-2 and Stage-3 checkpoints
   and exports a playable non-empty annotated FPV video recording + JSON metrics report.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from air65sim.rl import (
    CURRICULUM_STAGES,
    DomainRandomizationConfig,
    DomainRandomizer,
    RandomizationRangeSpec,
    Stage2GateEnvConfig,
    Stage2GateRacingEnv,
    VirtualEcosystemEnvConfig,
    VirtualEcosystemGymEnv,
    evaluate_phase7_policy,
    make_curriculum_env,
    train_stage2_gate_ppo,
    train_visual_ppo,
)
from air65sim.rl.domain_randomization import VALID_PROVENANCE_CATEGORIES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DR_YAML_PATH = PROJECT_ROOT / "configs" / "domain_randomization.yaml"


def test_domain_randomization_provenance_audit_and_validation() -> None:
    assert DR_YAML_PATH.is_file()
    cfg = DomainRandomizationConfig.from_yaml(DR_YAML_PATH, enabled=True)
    assert cfg.enabled is True

    # Reject undocumented or inverted randomization ranges
    with pytest.raises(ValueError, match="source_ref"):
        RandomizationRangeSpec(
            low=0.0,
            high=1.0,
            unit="g",
            provenance_category="documented_vendor_uncertainty",
            source_ref="   ",
        )
    with pytest.raises(ValueError, match="low="):
        RandomizationRangeSpec(
            low=2.0,
            high=1.0,
            unit="g",
            provenance_category="documented_vendor_uncertainty",
            source_ref="PROMPT_AND_PRD.md",
        )

    # Audit every range in configs/domain_randomization.yaml
    env = Stage2GateRacingEnv(project_root=PROJECT_ROOT, config=Stage2GateEnvConfig(domain_randomization=cfg))
    try:
        manifest = env._domain_randomizer.provenance_manifest()
        assert len(manifest) >= 12
        for name, spec in manifest.items():
            assert spec["provenance_category"] in VALID_PROVENANCE_CATEGORIES, name
            assert len(spec["source_ref"].strip()) > 5, name
            assert spec["low"] <= spec["high"], name
    finally:
        env.close()


def test_domain_randomization_deterministic_seeding_and_3d_gate_sync() -> None:
    dr_cfg = DomainRandomizationConfig.from_yaml(DR_YAML_PATH, enabled=True)
    env_cfg = VirtualEcosystemEnvConfig(
        observation_mode="gate_detector_240p",
        task="gate_race",
        max_episode_steps=6,
        domain_randomization=dr_cfg,
    )
    env_a = VirtualEcosystemGymEnv(project_root=PROJECT_ROOT, config=env_cfg)
    env_b = VirtualEcosystemGymEnv(project_root=PROJECT_ROOT, config=env_cfg)
    try:
        obs_a, info_a = env_a.reset(seed=777)
        obs_b, info_b = env_b.reset(seed=777)
        assert np.array_equal(obs_a, obs_b)
        assert info_a["domain_randomization"] == info_b["domain_randomization"]

        # Verify 3D Panda3D gate NodePath positions match randomized solid collider gates!
        renderer = env_a.ecosystem._renderer
        assert renderer is not None and renderer._arena_np is not None
        for g in env_a._gate_tracker.gates:
            np_gate = renderer._arena_np.find(f"**/{g.name}")
            assert not np_gate.isEmpty()
            assert float(np_gate.getX()) == pytest.approx(g.center_xy[0], abs=1e-5)
            assert float(np_gate.getY()) == pytest.approx(g.center_xy[1], abs=1e-5)
            assert float(np_gate.getH()) == pytest.approx(g.heading_deg, abs=1e-4)

        # Different seed produces genuinely distinct randomized realization
        _, info_c = env_a.reset(seed=778)
        assert info_c["domain_randomization"] != info_a["domain_randomization"]
    finally:
        env_a.close()
        env_b.close()


def test_stage2_privileged_env_curriculum_and_ppo_smoke_eval(tmp_path: Path) -> None:
    assert [s.stage_id for s in CURRICULUM_STAGES] == [
        "stage1_rate_hover",
        "stage2_privileged_gates",
        "stage3_visual_fpv",
    ]
    assert CURRICULUM_STAGES[0].is_sim_to_real_clean is False
    assert CURRICULUM_STAGES[1].is_sim_to_real_clean is False
    assert CURRICULUM_STAGES[2].is_sim_to_real_clean is True

    s2_env = make_curriculum_env("stage2_privileged_gates", project_root=PROJECT_ROOT)
    try:
        assert isinstance(s2_env, Stage2GateRacingEnv)
        assert s2_env.is_sim_to_real_clean is False
        check_env(s2_env, warn=True)
    finally:
        s2_env.close()

    res_s2 = train_stage2_gate_ppo(
        project_root=PROJECT_ROOT,
        output_dir=tmp_path / "s2_exp",
        total_timesteps=32,
        n_envs=2,
        seed=42,
        domain_randomization=DomainRandomizationConfig.from_yaml(DR_YAML_PATH, enabled=True),
        ppo_overrides={"n_steps": 16, "batch_size": 8, "n_epochs": 1},
        verbose=0,
    )
    assert res_s2.checkpoint_path.is_file()
    snap = json.loads(res_s2.snapshot_path.read_text(encoding="utf-8"))
    assert snap["configs"]["is_sim_to_real_clean"] is False

    m_s2 = evaluate_phase7_policy(
        res_s2.checkpoint_path,
        project_root=PROJECT_ROOT,
        n_episodes=2,
        base_seed=3000,
    )
    assert m_s2.observation_stage == "stage2_privileged_gates"
    assert m_s2.is_sim_to_real_clean is False
    assert m_s2.episodes == 2


def test_stage3_phase7_deterministic_eval_and_fpv_video_recording(tmp_path: Path) -> None:
    env_cfg = VirtualEcosystemEnvConfig(
        observation_mode="gate_detector_240p",
        task="gate_race",
        max_episode_steps=10,
    )
    res_s3 = train_visual_ppo(
        project_root=PROJECT_ROOT,
        output_dir=tmp_path / "s3_exp",
        observation_mode="gate_detector_240p",
        total_timesteps=16,
        n_envs=1,
        seed=42,
        env_config=env_cfg,
        ppo_overrides={"n_steps": 16, "batch_size": 8, "n_epochs": 1},
        enable_tensorboard=False,
        use_subproc=False,
        eval_freq=0,
        verbose=0,
    )

    vid_target = tmp_path / "videos" / "eval_fpv.avi"
    json_target = tmp_path / "reports" / "eval_phase7.json"
    m1 = evaluate_phase7_policy(
        res_s3.checkpoint_path,
        project_root=PROJECT_ROOT,
        n_episodes=2,
        base_seed=4000,
        record_video_path=vid_target,
    )
    m2 = evaluate_phase7_policy(
        res_s3.checkpoint_path,
        project_root=PROJECT_ROOT,
        n_episodes=2,
        base_seed=4000,
    )
    assert m1.observation_stage == "stage3_visual_fpv"
    assert m1.is_sim_to_real_clean is True
    assert m1.mean_reward == pytest.approx(m2.mean_reward, abs=1e-9)
    assert m1.video_path is not None
    assert Path(m1.video_path).is_file()
    assert Path(m1.video_path).stat().st_size > 5_000

    saved_json = m1.save_json(json_target)
    assert saved_json.is_file()
