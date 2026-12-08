"""Virtual communication links & ecosystem orchestrator (Addendum v0.3)."""

from __future__ import annotations

from typing import Any

from air65sim.communication.common import (
    LinkImpairmentConfig,
    LinkStatistics,
    TimestampedPacket,
    VirtualTransportChannel,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EcosystemConfig": ("air65sim.communication.ecosystem", "EcosystemConfig"),
    "EcosystemStepResult": ("air65sim.communication.ecosystem", "EcosystemStepResult"),
    "RuntimeMode": ("air65sim.communication.ecosystem", "RuntimeMode"),
    "VirtualFPVEcosystem": ("air65sim.communication.ecosystem", "VirtualFPVEcosystem"),
}


def __getattr__(name: str) -> Any:
    """Lazy-load `VirtualFPVEcosystem` to keep low-level link subpackages cycle-free."""
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "EcosystemConfig",
    "EcosystemStepResult",
    "LinkImpairmentConfig",
    "LinkStatistics",
    "RuntimeMode",
    "TimestampedPacket",
    "VirtualFPVEcosystem",
    "VirtualTransportChannel",
]
