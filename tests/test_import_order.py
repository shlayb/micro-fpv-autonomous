"""Public entry points must import in a fresh interpreter, whatever was imported before them.

`communication.ecosystem` imports `rl.action_adapter`, which runs `rl/__init__.py`. Nothing that
package imports eagerly may import `communication.ecosystem` back. Each statement runs in its own
subprocess because modules already loaded by other tests hide such a cycle.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


@pytest.mark.parametrize(
    "statement",
    [
        "import air65sim.communication.ecosystem",
        "from air65sim.communication import VirtualFPVEcosystem",
        "from air65sim.rl import VirtualEcosystemGymEnv",
    ],
)
def test_import_works_in_fresh_interpreter(statement: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", statement],
        env={**os.environ, "PYTHONPATH": str(SRC_DIR)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
