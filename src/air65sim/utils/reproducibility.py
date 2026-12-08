"""Deterministic seeding and configuration snapshot helpers (PRD Section 13)."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

_TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "scipy",
    "PyYAML",
    "pydantic",
    "pandas",
    "matplotlib",
    "pytest",
    "panda3d",
    "torch",
    "gymnasium",
    "stable-baselines3",
    "tensorboard",
)


def seed_everything(seed: int) -> np.random.Generator:
    """Seed Python's stdlib RNG and return a deterministic NumPy Generator."""
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}.")
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def collect_environment_versions() -> dict[str, str | None]:
    """Capture installed versions of key simulation and RL packages."""
    versions: dict[str, str | None] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def write_config_snapshot(
    output_path: str | Path,
    *,
    seed: int,
    configs: dict[str, BaseModel | dict[str, Any]],
) -> Path:
    """Write a JSON snapshot of active configs, seed, and package versions."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    serialized_configs: dict[str, Any] = {}
    for key, cfg in configs.items():
        if isinstance(cfg, BaseModel):
            serialized_configs[key] = cfg.model_dump(mode="json")
        else:
            serialized_configs[key] = cfg

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "environment": collect_environment_versions(),
        "configs": serialized_configs,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path
