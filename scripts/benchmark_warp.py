"""Measure how fast the batched Warp simulator runs on this computer.

    python scripts/benchmark_warp.py
    python scripts/benchmark_warp.py --sim-device cpu --n-envs 32
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from air65sim.gpu.race_env import WarpGateRaceVecEnv
from air65sim.rl.visual_env import VirtualEcosystemEnvConfig


def measure(n_envs: int, device: str, seconds: float) -> str:
    env = WarpGateRaceVecEnv(
        n_envs, VirtualEcosystemEnvConfig(random_leg_start_prob=0.5), device=device
    )
    spent = {"physics": 0.0, "camera": 0.0}

    def timed(name, function):
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = function(*args, **kwargs)
            spent[name] += time.perf_counter() - start
            return result

        return wrapper

    rng = np.random.default_rng(0)
    actions = rng.normal([0, 0, 0, -0.3], 0.1, (64, n_envs, 4)).astype(np.float32)
    env.reset()
    env.step(actions[0])  # compiles the kernels
    env.flight.step = timed("physics", env.flight.step)  # type: ignore[method-assign]
    env.camera.render = timed("camera", env.camera.render)  # type: ignore[method-assign]
    steps = 0
    start = time.perf_counter()
    while (elapsed := time.perf_counter() - start) < seconds:
        env.step(actions[steps % len(actions)])
        steps += 1
    ms = {k: 1000.0 * v / steps for k, v in spent.items()}
    total = 1000.0 * elapsed / steps
    return (
        f"{n_envs:5d} envs on {env.sim_device}: {steps * n_envs / elapsed:8.0f} steps/s | "
        f"{total:6.1f} ms per batch step (physics {ms['physics']:.1f}, camera {ms['camera']:.1f}, "
        f"detector and rules {total - sum(ms.values()):.1f})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-envs", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--sim-device", default="auto", help="auto, cuda, cuda:N or cpu")
    parser.add_argument("--seconds", type=float, default=5.0, help="measurement time per batch size")
    args = parser.parse_args()
    for n_envs in args.n_envs:
        print(measure(n_envs, args.sim_device, args.seconds), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
