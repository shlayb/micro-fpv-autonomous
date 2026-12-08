"""Phase 0 tests for provenance schema and fidelity gating (PRD Section 24 & 26)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from air65sim.data.provenance import (
    FidelityGateError,
    FidelityMode,
    ProvenanceStatus,
    TrackedParameter,
    Uncertainty,
    collect_tracked_parameters,
    summarize_provenance,
)
from air65sim.utils.config import load_vehicle_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_unknown_parameter_forbids_non_none_value() -> None:
    with pytest.raises(ValidationError, match="MUST have value=None"):
        TrackedParameter[float](
            value=1.23,
            unit="g",
            status=ProvenanceStatus.UNKNOWN,
            notes="Should fail because unknown cannot carry a fabricated number.",
        )


def test_non_unknown_parameter_forbids_none_value() -> None:
    with pytest.raises(ValidationError, match="MUST provide a non-None value"):
        TrackedParameter[float](
            value=None,
            unit="g",
            status=ProvenanceStatus.VENDOR_SPEC,
            source_name="BETAFPV",
        )


def test_vendor_spec_requires_source_metadata() -> None:
    with pytest.raises(ValidationError, match="MUST specify at least source_name or source_url"):
        TrackedParameter[float](
            value=16.6,
            unit="g",
            status=ProvenanceStatus.VENDOR_SPEC,
        )


@pytest.mark.parametrize(
    "status",
    [
        ProvenanceStatus.ESTIMATED,
        ProvenanceStatus.DERIVED_ASSUMED,
        ProvenanceStatus.COMMUNITY_SOURCED,
    ],
)
def test_assumption_statuses_require_notes(status: ProvenanceStatus) -> None:
    with pytest.raises(ValidationError, match="MUST include non-empty notes"):
        TrackedParameter[float](
            value=4000.0,
            unit="Hz",
            status=status,
        )


def test_uncertainty_bounds_validation() -> None:
    valid = Uncertainty(plus_minus=0.1, min_value=4.0, max_value=4.2, notes="vendor tolerance")
    assert valid.plus_minus == 0.1

    with pytest.raises(ValidationError, match="min_value"):
        Uncertainty(min_value=5.0, max_value=4.0)

    with pytest.raises(ValidationError):
        Uncertainty(plus_minus=-0.1)


def test_high_fidelity_gate_blocks_unmeasured_profiles() -> None:
    for vehicle_file in (
        "air65_champion.yaml",
        "air65_racing.yaml",
        "air65_freestyle.yaml",
    ):
        cfg = load_vehicle_config(PROJECT_ROOT / "configs" / "vehicles" / vehicle_file)

        # Low-fidelity mode reports blockers without raising
        blockers = cfg.check_fidelity_readiness(FidelityMode.LOW_FIDELITY_ESTIMATED)
        assert len(blockers) > 0

        # High-fidelity mode must block until unknowns/estimates/mismatches are resolved
        with pytest.raises(FidelityGateError):
            cfg.check_fidelity_readiness(FidelityMode.HIGH_FIDELITY_MEASURED)

        # Verify recursive collection finds tracked parameters and summary matches total
        collected = collect_tracked_parameters(cfg)
        summary = summarize_provenance(cfg)
        assert sum(summary.values()) == len(collected)
        assert summary.get("unknown", 0) > 0
        assert summary.get("vendor_spec", 0) > 0
