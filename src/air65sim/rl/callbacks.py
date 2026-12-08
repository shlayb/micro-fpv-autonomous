"""Stable-Baselines3 callbacks for decomposed reward, flight stats, and best-model checkpointing."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from air65sim.rl.env import Air65EnvConfig, Air65GymEnv


class RewardComponentsCallback(BaseCallback):
    """Logs individual reward components and flight termination stats per rollout."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self._component_buffers: dict[str, list[float]] = defaultdict(list)
        self._pos_errors: list[float] = []
        self._jerks: list[float] = []
        self._gates_passed_ep: list[float] = []
        self._episodes_landed: int = 0
        self._episodes_finished: int = 0
        self._episodes_succeeded: int = 0
        self._episodes_crashed: int = 0
        self.history: list[dict[str, float]] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for idx, info in enumerate(infos):
            comps = info.get("reward_components")
            if isinstance(comps, dict):
                for key, val in comps.items():
                    self._component_buffers[key].append(float(val))
            if "position_error_m" in info:
                self._pos_errors.append(float(info["position_error_m"]))
            if "action_jerk" in info:
                self._jerks.append(float(info["action_jerk"]))

            is_done = bool(dones[idx]) if idx < len(dones) else False
            if is_done:
                self._episodes_finished += 1
                if "gates_passed" in info:
                    self._gates_passed_ep.append(float(info["gates_passed"]))
                if info.get("landed_safely"):
                    self._episodes_landed += 1
                if info.get("is_success"):
                    self._episodes_succeeded += 1
                if info.get("termination_reason") is not None:
                    self._episodes_crashed += 1

        return True

    def _on_rollout_end(self) -> None:
        row: dict[str, float] = {"timesteps": float(self.num_timesteps)}
        for key, values in self._component_buffers.items():
            if values:
                m = float(np.mean(values))
                self.logger.record(f"reward_components/{key}", m)
                row[f"reward_components/{key}"] = m
        if self._pos_errors:
            m_err = float(np.mean(self._pos_errors))
            self.logger.record("flight/mean_pos_error_m", m_err)
            row["flight/mean_pos_error_m"] = m_err
        if self._jerks:
            m_jerk = float(np.mean(self._jerks))
            self.logger.record("flight/mean_action_jerk", m_jerk)
            row["flight/mean_action_jerk"] = m_jerk
        if self._episodes_finished > 0:
            succ = float(self._episodes_succeeded / self._episodes_finished)
            crash = float(self._episodes_crashed / self._episodes_finished)
            landed = float(self._episodes_landed / self._episodes_finished)
            self.logger.record("flight/success_rate", succ)
            self.logger.record("flight/crash_rate", crash)
            self.logger.record("flight/landed_rate", landed)
            row["flight/success_rate"] = succ
            row["flight/crash_rate"] = crash
            row["flight/landed_rate"] = landed
        if self._gates_passed_ep:
            m_gates = float(np.mean(self._gates_passed_ep))
            self.logger.record("flight/gates_passed", m_gates)
            row["flight/gates_passed"] = m_gates

        # Capture SB3 Monitor episode mean reward & length for direct CSV/PNG plotting
        ep_buf = getattr(self.model, "ep_info_buffer", None)
        if ep_buf:
            rews = [float(ep["r"]) for ep in ep_buf if "r" in ep]
            lens = [float(ep["l"]) for ep in ep_buf if "l" in ep]
            if rews:
                row["rollout/ep_rew_mean"] = float(np.mean(rews))
            if lens:
                row["rollout/ep_len_mean"] = float(np.mean(lens))

        self.history.append(row)

        self._component_buffers.clear()
        self._pos_errors.clear()
        self._jerks.clear()
        self._gates_passed_ep.clear()
        self._episodes_landed = 0
        self._episodes_finished = 0
        self._episodes_succeeded = 0
        self._episodes_crashed = 0


class BestPolicyEvalCallback(BaseCallback):
    """Periodic deterministic evaluator saving the best PPO checkpoint + matching VecNormalize stats."""

    def __init__(
        self,
        *,
        project_root: Path,
        env_config: Air65EnvConfig,
        best_checkpoint_stem: Path,
        eval_freq_timesteps: int = 16_384,
        n_eval_episodes: int = 5,
        base_seed: int = 2000,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self._project_root = Path(project_root)
        self._env_config = env_config
        self._best_stem = Path(best_checkpoint_stem)
        self._eval_freq = max(1, int(eval_freq_timesteps))
        self._n_eval_episodes = max(1, int(n_eval_episodes))
        self._base_seed = int(base_seed)
        self._next_eval_step = self._eval_freq
        self.best_mean_reward: float = -float("inf")
        self.best_checkpoint_path: Path | None = None
        self.best_vecnormalize_path: Path | None = None
        self._eval_env: Air65GymEnv | None = None
        self.history: list[dict[str, float]] = []

    def _on_training_start(self) -> None:
        self._eval_env = Air65GymEnv(
            project_root=self._project_root,
            config=self._env_config,
            render_mode=None,
        )

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next_eval_step:
            return True
        while self._next_eval_step <= self.num_timesteps:
            self._next_eval_step += self._eval_freq
        self._run_eval()
        return True

    def _normalize_obs_if_needed(self, obs: np.ndarray) -> np.ndarray:
        vec_env = self.model.get_env()
        if isinstance(vec_env, VecNormalize) and vec_env.norm_obs:
            mean = vec_env.obs_rms.mean
            var = vec_env.obs_rms.var
            eps = float(getattr(vec_env, "epsilon", 1e-8))
            clip_obs = float(vec_env.clip_obs)
            return np.clip((obs - mean) / np.sqrt(var + eps), -clip_obs, clip_obs).astype(np.float32)
        return obs

    def _run_eval(self) -> None:
        assert self._eval_env is not None
        ep_rewards: list[float] = []
        ep_lengths: list[int] = []
        ep_pos_errs: list[float] = []
        successes = 0
        crashes = 0

        for i in range(self._n_eval_episodes):
            obs, _info = self._eval_env.reset(seed=self._base_seed + i)
            done = False
            ep_rew = 0.0
            ep_len = 0
            pos_errs: list[float] = []
            last_info: dict[str, Any] = {}
            while not done:
                norm_obs = self._normalize_obs_if_needed(obs)
                action, _ = self.model.predict(norm_obs, deterministic=True)
                obs, reward, terminated, truncated, info = self._eval_env.step(action)
                ep_rew += float(reward)
                ep_len += 1
                pos_errs.append(float(info["position_error_m"]))
                last_info = info
                done = bool(terminated or truncated)
            ep_rewards.append(ep_rew)
            ep_lengths.append(ep_len)
            ep_pos_errs.append(float(np.mean(pos_errs)) if pos_errs else 0.0)
            if last_info.get("is_success"):
                successes += 1
            if last_info.get("termination_reason") is not None:
                crashes += 1

        mean_rew = float(np.mean(ep_rewards))
        mean_len = float(np.mean(ep_lengths))
        mean_err = float(np.mean(ep_pos_errs))
        succ_rate = float(successes / self._n_eval_episodes)
        crash_rate = float(crashes / self._n_eval_episodes)

        self.logger.record("eval/mean_reward", mean_rew)
        self.logger.record("eval/mean_ep_length", mean_len)
        self.logger.record("eval/mean_pos_error_m", mean_err)
        self.logger.record("eval/success_rate", succ_rate)
        self.logger.record("eval/crash_rate", crash_rate)
        self.history.append(
            {
                "timesteps": float(self.num_timesteps),
                "eval/mean_reward": mean_rew,
                "eval/mean_ep_length": mean_len,
                "eval/mean_pos_error_m": mean_err,
                "eval/success_rate": succ_rate,
                "eval/crash_rate": crash_rate,
            }
        )

        if mean_rew > self.best_mean_reward:
            self.best_mean_reward = mean_rew
            self._best_stem.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self._best_stem))
            self.best_checkpoint_path = self._best_stem.with_suffix(".zip")

            vec_env = self.model.get_env()
            if isinstance(vec_env, VecNormalize):
                vn_path = self._best_stem.with_name(f"{self._best_stem.name}_vecnormalize.pkl")
                vec_env.save(str(vn_path))
                self.best_vecnormalize_path = vn_path

            if self.verbose > 0:
                print(
                    f"[EVAL @ {self.num_timesteps:7d}] NEW BEST! mean_rew={mean_rew:+7.2f} | "
                    f"len={mean_len:5.1f} | success={succ_rate*100:5.1f}% | "
                    f"crash={crash_rate*100:5.1f}% | pos_err={mean_err:.3f}m -> {self.best_checkpoint_path.name}"
                )
        elif self.verbose > 0:
            print(
                f"[EVAL @ {self.num_timesteps:7d}] mean_rew={mean_rew:+7.2f} (best={self.best_mean_reward:+7.2f}) | "
                f"len={mean_len:5.1f} | success={succ_rate*100:5.1f}% | crash={crash_rate*100:5.1f}%"
            )

    def _on_training_end(self) -> None:
        if self._eval_env is not None:
            self._eval_env.close()
            self._eval_env = None
