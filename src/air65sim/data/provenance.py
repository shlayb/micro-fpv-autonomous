"""Data provenance schema and fidelity-gating utilities (Phase 0).

Implements PROMPT_AND_PRD.md (v0.2-draft) Section 24 and Source-Data Rules:
- Every hardware parameter stores value, unit, status, source metadata, notes,
  and optional uncertainty.
- Unknown values MUST have value=None and MUST NEVER be silently filled with
  fabricated defaults.
- High-fidelity profiles are blocked when required parameters are unknown,
  estimated, derived+assumed, or community_sourced.
"""

from __future__ import annotations

from collections import Counter
from enum import StrEnum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

T = TypeVar("T")


class ProvenanceStatus(StrEnum):
    """Exhaustive source-provenance classifications from PRD v0.2."""

    MEASURED = "measured"
    VENDOR_SPEC = "vendor_spec"
    TRANSCRIBED_VENDOR_TEST = "transcribed_vendor_test"
    VENDOR_TEST_SAMPLE = "vendor_test_sample"
    DERIVED = "derived"
    DERIVED_ASSUMED = "derived+assumed"
    ESTIMATED = "estimated"
    DESIGN_CHOICE = "design_choice"
    COMMUNITY_SOURCED = "community_sourced"
    REVISED = "revised"
    UNKNOWN = "unknown"


class FidelityMode(StrEnum):
    """Simulation fidelity gating mode (PRD Section 24)."""

    LOW_FIDELITY_ESTIMATED = "low_fidelity_estimated"
    HIGH_FIDELITY_MEASURED = "high_fidelity_measured"


class FidelityGateError(ValueError):
    """Raised when a profile does not meet requirements for the requested fidelity mode."""


class Uncertainty(BaseModel):
    """Structured uncertainty bounds for a tracked physical parameter."""

    model_config = ConfigDict(extra="forbid")

    plus_minus: float | None = Field(
        default=None,
        ge=0.0,
        description="Symmetric half-width uncertainty in the parameter's own unit.",
    )
    min_value: float | None = Field(
        default=None,
        description="Lower bound in the parameter's own unit.",
    )
    max_value: float | None = Field(
        default=None,
        description="Upper bound in the parameter's own unit.",
    )
    distribution: str | None = Field(
        default=None,
        description="Optional assumed uncertainty distribution (e.g. 'uniform', 'normal').",
    )
    notes: str | None = Field(
        default=None,
        description="Explanation of how uncertainty was obtained or bounded.",
    )

    @model_validator(mode="after")
    def _validate_bounds(self) -> Uncertainty:
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError(
                f"Uncertainty min_value ({self.min_value}) must be <= max_value ({self.max_value})."
            )
        return self


_STATUSES_REQUIRING_SOURCE = frozenset(
    {
        ProvenanceStatus.VENDOR_SPEC,
        ProvenanceStatus.TRANSCRIBED_VENDOR_TEST,
        ProvenanceStatus.VENDOR_TEST_SAMPLE,
    }
)

_STATUSES_REQUIRING_NOTES = frozenset(
    {
        ProvenanceStatus.ESTIMATED,
        ProvenanceStatus.DERIVED_ASSUMED,
        ProvenanceStatus.COMMUNITY_SOURCED,
    }
)

_HIGH_FIDELITY_ALLOWED_STATUSES = frozenset(
    {
        ProvenanceStatus.MEASURED,
        ProvenanceStatus.VENDOR_SPEC,
        ProvenanceStatus.TRANSCRIBED_VENDOR_TEST,
        ProvenanceStatus.VENDOR_TEST_SAMPLE,
        ProvenanceStatus.DERIVED,
    }
)


class TrackedParameter(BaseModel, Generic[T]):
    """A single hardware or configuration parameter with mandatory provenance metadata."""

    model_config = ConfigDict(extra="forbid")

    value: T | None = Field(
        default=None,
        description="Parameter value in the declared unit; MUST be None when status == 'unknown'.",
    )
    unit: str = Field(
        ...,
        min_length=1,
        description="Explicit physical or categorical unit (raw vendor units preserved in reference data).",
    )
    status: ProvenanceStatus = Field(
        ...,
        description="Provenance classification per PRD Section 24 and v0.2 updates.",
    )
    source_name: str | None = Field(
        default=None,
        description="Human-readable name of the primary source document or measurement.",
    )
    source_url: str | None = Field(
        default=None,
        description="Canonical URL of the source document/image when applicable.",
    )
    source_date: str | None = Field(
        default=None,
        description="Publication or revision date of the source (ISO YYYY-MM-DD).",
    )
    retrieved_at: str | None = Field(
        default=None,
        description="Date the source was accessed/transcribed (ISO YYYY-MM-DD).",
    )
    notes: str | None = Field(
        default=None,
        description="Interpretation notes, assumptions, validity range, and replacement path.",
    )
    uncertainty: Uncertainty | None = Field(
        default=None,
        description="Known measurement or estimation uncertainty.",
    )

    @model_validator(mode="after")
    def _enforce_provenance_rules(self) -> TrackedParameter[T]:
        if self.status == ProvenanceStatus.UNKNOWN:
            if self.value is not None:
                raise ValueError(
                    "TrackedParameter with status='unknown' MUST have value=None "
                    f"(got {self.value!r}). Never invent unknown hardware values."
                )
        else:
            if self.value is None:
                raise ValueError(
                    f"TrackedParameter with status='{self.status.value}' MUST provide a non-None value."
                )

        if self.status in _STATUSES_REQUIRING_SOURCE:
            if not (self.source_name or self.source_url):
                raise ValueError(
                    f"TrackedParameter with status='{self.status.value}' MUST specify "
                    "at least source_name or source_url."
                )

        if self.status in _STATUSES_REQUIRING_NOTES:
            if not self.notes or not self.notes.strip():
                raise ValueError(
                    f"TrackedParameter with status='{self.status.value}' MUST include "
                    "non-empty notes documenting the assumption/approximation and replacement path."
                )

        return self

    def is_unknown(self) -> bool:
        """Return True if the parameter is explicitly unknown."""
        return self.status == ProvenanceStatus.UNKNOWN

    def is_high_fidelity_eligible(self) -> bool:
        """Return True if the parameter status is acceptable for high-fidelity mode."""
        return self.status in _HIGH_FIDELITY_ALLOWED_STATUSES


def collect_tracked_parameters(
    obj: Any,
    prefix: str = "",
) -> dict[str, TrackedParameter[Any]]:
    """Recursively collect every TrackedParameter inside a Pydantic model or container."""
    found: dict[str, TrackedParameter[Any]] = {}

    if isinstance(obj, TrackedParameter):
        key = prefix or "<root>"
        found[key] = obj
        return found

    if isinstance(obj, BaseModel):
        for field_name in type(obj).model_fields:
            field_val = getattr(obj, field_name)
            child_prefix = f"{prefix}.{field_name}" if prefix else field_name
            found.update(collect_tracked_parameters(field_val, child_prefix))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            child_prefix = f"{prefix}.{k}" if prefix else str(k)
            found.update(collect_tracked_parameters(v, child_prefix))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            child_prefix = f"{prefix}[{idx}]"
            found.update(collect_tracked_parameters(item, child_prefix))

    return found


def summarize_provenance(obj: Any) -> dict[str, int]:
    """Return a count of TrackedParameters grouped by ProvenanceStatus value."""
    params = collect_tracked_parameters(obj)
    counts = Counter(p.status.value for p in params.values())
    return dict(sorted(counts.items()))


def find_non_high_fidelity_parameters(obj: Any) -> dict[str, ProvenanceStatus]:
    """Return paths of parameters that block HIGH_FIDELITY_MEASURED execution."""
    params = collect_tracked_parameters(obj)
    return {
        path: param.status
        for path, param in params.items()
        if not param.is_high_fidelity_eligible()
    }
