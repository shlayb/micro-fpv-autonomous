"""Interim ESC / motor-command adapter (Phase 1).

Isolates the conversion from normalized simulator motor command (`motor_command in [0, 1]`)
to vendor test-stand throttle domain (`bench_throttle_pct in [0, 100]`) behind a single
explicitly-provenanced boundary function per PROMPT_AND_PRD.md (v0.2-draft),
Section 17.4 and Section 39.

IMPORTANT:
- `bench_throttle_pct` is the vendor test-stand throttle domain, NOT a validated
  mapping to DShot300/600 command, Bluejay ESC duty cycle, or mixer output.
- This linear adapter carries `status = ProvenanceStatus.ESTIMATED` and MUST be
  replaced once real DShot-command-to-RPM/thrust calibration data is measured.
"""

from __future__ import annotations

from dataclasses import dataclass

from air65sim.data.provenance import ProvenanceStatus

INTERIM_LINEAR_ADAPTER_SCALE: float = 100.0


@dataclass(frozen=True)
class AdaptedBenchThrottle:
    """Result of adapting a normalized motor command to the bench throttle domain."""

    motor_command: float
    bench_throttle_pct: float
    adapter_name: str
    status: ProvenanceStatus
    notes: str


def motor_command_to_bench_throttle_pct(
    motor_command: float,
    *,
    scale: float = INTERIM_LINEAR_ADAPTER_SCALE,
) -> AdaptedBenchThrottle:
    """Interim Phase 1 linear adapter: `motor_command [0, 1] -> bench_throttle_pct [0, 100]`.

    Args:
        motor_command: Normalized mixer motor command in `[0.0, 1.0]`.
        scale: Linear scale factor (default 100.0 pct per unit command).

    Returns:
        AdaptedBenchThrottle carrying explicit `ProvenanceStatus.ESTIMATED` provenance.

    Raises:
        ValueError: If `motor_command` is outside `[0.0, 1.0]` or non-finite, or `scale <= 0`.
    """
    cmd = float(motor_command)
    if not (0.0 <= cmd <= 1.0):
        raise ValueError(
            f"motor_command must be within [0.0, 1.0], got {motor_command!r}."
        )
    if scale <= 0.0:
        raise ValueError(f"Adapter scale must be positive, got {scale!r}.")

    return AdaptedBenchThrottle(
        motor_command=cmd,
        bench_throttle_pct=cmd * float(scale),
        adapter_name="linear_interim_phase1",
        status=ProvenanceStatus.ESTIMATED,
        notes=(
            "Interim Phase 1 linear mapping (bench_throttle_pct = motor_command * 100). "
            "Not validated against DShot300/600 or Bluejay ESC response; replace once "
            "real DShot-to-RPM/thrust logging is available (PRD Section 17.4 & 39)."
        ),
    )
