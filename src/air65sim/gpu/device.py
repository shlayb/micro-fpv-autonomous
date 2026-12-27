"""Device selection and launching for the Warp backend."""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

import warp as wp

T = TypeVar("T")

_CPU_WORKERS = (
    len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
)
_pool: ThreadPoolExecutor | None = None


def resolve_sim_device(name: str = "auto") -> str:
    """Turn `auto`, `cpu`, `cuda` or `cuda:N` into a Warp device alias that exists here."""
    wp.init()
    if name == "auto":
        return str(wp.get_cuda_device()) if wp.is_cuda_available() else "cpu"
    if name.startswith("cuda") and not wp.is_cuda_available():
        raise RuntimeError(
            f"Simulation device {name!r} was requested, but Warp found no usable CUDA device. "
            "Check the NVIDIA driver with `nvidia-smi`, or use `cpu`."
        )
    return str(wp.get_device(name))


def _worker_pool() -> ThreadPoolExecutor:
    """Threads for CPU kernels, which release the GIL."""
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(max_workers=_CPU_WORKERS, thread_name_prefix="air65-warp")
    return _pool


def _split_rows(n: int, parts: int) -> list[slice]:
    """Split `range(n)` into at most `parts` contiguous, equally sized slices."""
    parts = max(1, min(n, parts))
    edges = [n * i // parts for i in range(parts + 1)]
    return [slice(a, b) for a, b in zip(edges, edges[1:])]


def run_sharded(launch: Callable[[slice], T], n: int, device: str) -> list[T]:
    """Run `launch(rows)` over all `n` rows and return the results in order.

    A GPU gets everything in one launch. Warp's CPU device runs a launch on a single thread,
    so there the rows are divided over all cores.
    """
    if device != "cpu":
        return [launch(slice(0, n))]
    return list(_worker_pool().map(launch, _split_rows(n, _CPU_WORKERS)))
