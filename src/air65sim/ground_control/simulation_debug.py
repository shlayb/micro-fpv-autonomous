"""GCS Simulation Diagnostics panel — EXPLICITLY labelled SIMULATED/GROUND_TRUTH (Addendum §14)."""

from __future__ import annotations

from dataclasses import dataclass

from air65sim.core.state import RigidBodyState
from air65sim.data.units import newtons_to_gf, rad_s_to_rpm


@dataclass(frozen=True)
class SimulationDebugSnapshot:
    """Explicitly labelled ground-truth physics diagnostics (strictly separate from FC telemetry)."""

    source_label: str  # Always "SIMULATED/GROUND_TRUTH (DEBUG ONLY)"
    sim_time_s: float
    position_enu_m: tuple[float, float, float]
    velocity_enu_m_s: tuple[float, float, float]
    motor_rpm: tuple[float, float, float, float]
    motor_thrust_gf: tuple[float, float, float, float]
    reward_components: dict[str, float]


class SimulationDebugPanel:
    """Read-only ground-truth diagnostic panel clearly segregated from FC telemetry."""

    SOURCE_LABEL = "SIMULATED/GROUND_TRUTH (DEBUG ONLY)"

    def __init__(self) -> None:
        self._latest: SimulationDebugSnapshot | None = None

    @property
    def latest(self) -> SimulationDebugSnapshot | None:
        return self._latest

    def update(
        self,
        state: RigidBodyState | None,
        *,
        reward_components: dict[str, float] | None = None,
    ) -> SimulationDebugSnapshot | None:
        if state is None:
            return self._latest
        self._latest = SimulationDebugSnapshot(
            source_label=self.SOURCE_LABEL,
            sim_time_s=float(state.time_s),
            position_enu_m=(
                float(state.position_w[0]),
                float(state.position_w[1]),
                float(state.position_w[2]),
            ),
            velocity_enu_m_s=(
                float(state.velocity_w[0]),
                float(state.velocity_w[1]),
                float(state.velocity_w[2]),
            ),
            motor_rpm=(
                float(rad_s_to_rpm(float(state.motor_omega_rad_s[0]))),
                float(rad_s_to_rpm(float(state.motor_omega_rad_s[1]))),
                float(rad_s_to_rpm(float(state.motor_omega_rad_s[2]))),
                float(rad_s_to_rpm(float(state.motor_omega_rad_s[3]))),
            ),
            motor_thrust_gf=(
                float(newtons_to_gf(float(state.motor_thrust_n[0]))),
                float(newtons_to_gf(float(state.motor_thrust_n[1]))),
                float(newtons_to_gf(float(state.motor_thrust_n[2]))),
                float(newtons_to_gf(float(state.motor_thrust_n[3]))),
            ),
            reward_components=dict(reward_components or {}),
        )
        return self._latest
