"""Provenance-audited Domain Randomization for BETAFPV Air65 II (Phase 7).

Implements `PROMPT_AND_PRD.md` (v0.2-draft, line 1363, Sections 17 & 39) and
`VIRTUAL_FPV_ECOSYSTEM_ADDENDUM.md` (v0.3, Sections 5.6, 7, 30):
- Every randomized parameter range carries an explicit `provenance_category` and
  a traceable `source_ref` (never fabricating undocumented hardware numbers).
- Separates documented vendor uncertainty / operating envelopes (e.g. FC mass
  variants `3.76 g` vs `4.1 +- 0.1 g`, 1S LiHV `3.85..4.35 V` operating SoC) from
  explicitly flagged sensitivity ranges around unmeasured `estimated` placeholders
  (inertia/CG, motor time constants, aerodynamic drag) and virtual link/camera
  impairment profiles.
- Deterministically samples per-episode perturbations from Gymnasium's `np_random`
  and applies them cleanly to `SimulationCore`, `VirtualFPVEcosystem`, and
  synchronized 3D visual + solid-collider gate specs.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import yaml

from air65sim.communication.common import LinkImpairmentConfig
from air65sim.communication.video import AnalogFPVEffectsConfig
from air65sim.core.simulator import SimulationCore
from air65sim.physics.aerodynamics import WhoopAerodynamicsConfig, WhoopAerodynamicsModel
from air65sim.physics.motor import DynamicMotorBank, DynamicMotorConfig
from air65sim.physics.obstacles import DEFAULT_ARENA_GATES, GateObstacleSpec
from air65sim.physics.rigid_body import RigidBodyProperties

if TYPE_CHECKING:
    # `communication.ecosystem` imports `rl.action_adapter`, which runs `rl/__init__.py` and
    # this module, so importing it back at runtime would be circular.
    from air65sim.communication.ecosystem import VirtualFPVEcosystem

RandomizationProvenanceCategory = Literal[
    "documented_vendor_uncertainty",
    "documented_vendor_operating_range",
    "estimated_placeholder_sensitivity",
    "design_choice_link_impairment",
    "design_choice_course_jitter",
]

VALID_PROVENANCE_CATEGORIES: tuple[str, ...] = (
    "documented_vendor_uncertainty",
    "documented_vendor_operating_range",
    "estimated_placeholder_sensitivity",
    "design_choice_link_impairment",
    "design_choice_course_jitter",
)


@dataclass(frozen=True)
class RandomizationRangeSpec:
    """Bounded `[low, high]` randomization interval with mandatory provenance citation."""

    low: float
    high: float
    unit: str
    provenance_category: RandomizationProvenanceCategory
    source_ref: str
    notes: str = ""

    def __post_init__(self) -> None:
        if float(self.low) > float(self.high):
            raise ValueError(f"Randomization low={self.low} > high={self.high}.")
        if self.provenance_category not in VALID_PROVENANCE_CATEGORIES:
            raise ValueError(f"Invalid provenance_category={self.provenance_category!r}.")
        if not self.source_ref.strip():
            raise ValueError("RandomizationRangeSpec requires a non-empty source_ref.")

    def sample(self, rng: np.random.Generator) -> float:
        if float(self.low) == float(self.high):
            return float(self.low)
        return float(rng.uniform(float(self.low), float(self.high)))


@dataclass(frozen=True)
class DomainRandomizationConfig:
    """Provenance-audited Phase 7 Domain Randomization profile."""

    enabled: bool = False
    # 1. Documented vendor mass uncertainty: Matrix 1S 5IN1 II solder-required (3.76 g) vs
    #    solder-free (4.1 +- 0.1 g) around baseline 24.8 g AUW -> [-0.34 g, +0.10 g].
    mass_delta_g: RandomizationRangeSpec = field(
        default_factory=lambda: RandomizationRangeSpec(
            low=-0.34,
            high=0.10,
            unit="g",
            provenance_category="documented_vendor_uncertainty",
            source_ref="configs/vehicles/air65_champion.yaml:mass.fc_solder_free_g & fc_solder_required_g",
            notes="Exact vendor FC mass spread: 3.76 g (solder-required) to 4.1 +- 0.1 g (solder-free).",
        )
    )
    # 2. Documented 1S LiHV operating SoC window (3.85 V storage .. 4.35 V full charge)
    initial_battery_soc: RandomizationRangeSpec = field(
        default_factory=lambda: RandomizationRangeSpec(
            low=0.65,
            high=1.00,
            unit="soc_fraction",
            provenance_category="documented_vendor_operating_range",
            source_ref="configs/vehicles/air65_champion.yaml:battery.storage_voltage_v..max_voltage_v",
            notes="1S LAVA II 320 mAh LiHV operational flight charge envelope (3.85 V..4.35 V).",
        )
    )
    # 3. Sensitivity around unmeasured Phase-2 component-wise inertia & CG placeholders
    inertia_scale: RandomizationRangeSpec = field(
        default_factory=lambda: RandomizationRangeSpec(
            low=0.88,
            high=1.12,
            unit="multiplier",
            provenance_category="estimated_placeholder_sensitivity",
            source_ref="PROMPT_AND_PRD.md:Section 17.6 & Section 39 (unmeasured inertia tensor)",
            notes="+-12% sensitivity around provisional component-wise inertia estimate pending pendulum test.",
        )
    )
    cg_offset_xy_m: RandomizationRangeSpec = field(
        default_factory=lambda: RandomizationRangeSpec(
            low=-0.0012,
            high=0.0012,
            unit="m",
            provenance_category="estimated_placeholder_sensitivity",
            source_ref="PROMPT_AND_PRD.md:Section 17.6 & Section 39 (battery sliding CG variation)",
            notes="+-1.2 mm horizontal CG shift from 1S stick battery placement in tray.",
        )
    )
    # 4. Sensitivity around unmeasured Level-3 motor lag & whoop aerodynamic drag placeholders
    motor_tau_scale: RandomizationRangeSpec = field(
        default_factory=lambda: RandomizationRangeSpec(
            low=0.85,
            high=1.15,
            unit="multiplier",
            provenance_category="estimated_placeholder_sensitivity",
            source_ref="configs/vehicles/air65_champion.yaml:propulsion.motor.rise_time_s (status=unknown)",
            notes="+-15% sensitivity around provisional Level-3 rotor time constants pending optical RPM bench.",
        )
    )
    aero_drag_scale: RandomizationRangeSpec = field(
        default_factory=lambda: RandomizationRangeSpec(
            low=0.85,
            high=1.15,
            unit="multiplier",
            provenance_category="estimated_placeholder_sensitivity",
            source_ref="configs/vehicles/air65_champion.yaml:aerodynamics.linear_drag_coeffs (status=unknown)",
            notes="+-15% sensitivity around provisional whoop drag coefficients pending flight-log sys-ID.",
        )
    )
    # 5. Virtual FPV communication link & analog video impairment ranges (Addendum v0.3)
    mavlink_latency_ms: RandomizationRangeSpec = field(
        default_factory=lambda: RandomizationRangeSpec(
            low=0.0,
            high=12.0,
            unit="ms",
            provenance_category="design_choice_link_impairment",
            source_ref="VIRTUAL_FPV_ECOSYSTEM_ADDENDUM.md:Section 5.6 & Section 30",
            notes="Simulated telemetry transport latency window.",
        )
    )
    video_latency_ms: RandomizationRangeSpec = field(
        default_factory=lambda: RandomizationRangeSpec(
            low=0.0,
            high=20.0,
            unit="ms",
            provenance_category="design_choice_link_impairment",
            source_ref="VIRTUAL_FPV_ECOSYSTEM_ADDENDUM.md:Section 7 & Section 30",
            notes="Simulated 240p video receiver transport latency window.",
        )
    )
    rc_latency_ms: RandomizationRangeSpec = field(
        default_factory=lambda: RandomizationRangeSpec(
            low=0.0,
            high=6.0,
            unit="ms",
            provenance_category="design_choice_link_impairment",
            source_ref="VIRTUAL_FPV_ECOSYSTEM_ADDENDUM.md:Section 11 & Section 30",
            notes="Simulated RC control link latency window.",
        )
    )
    analog_noise_level: RandomizationRangeSpec = field(
        default_factory=lambda: RandomizationRangeSpec(
            low=0.0,
            high=0.05,
            unit="fraction",
            provenance_category="design_choice_link_impairment",
            source_ref="VIRTUAL_FPV_ECOSYSTEM_ADDENDUM.md:Section 7 & Section 30",
            notes="Analog 5.8 GHz FPV static noise intensity.",
        )
    )
    analog_brightness_variation: RandomizationRangeSpec = field(
        default_factory=lambda: RandomizationRangeSpec(
            low=0.0,
            high=0.05,
            unit="fraction",
            provenance_category="design_choice_link_impairment",
            source_ref="VIRTUAL_FPV_ECOSYSTEM_ADDENDUM.md:Section 6 & Section 30",
            notes="Camera auto-exposure / brightness variation.",
        )
    )
    # 6. Gate course placement perturbation (synchronized across 3D scene, collider & tracker!)
    gate_xy_jitter_m: RandomizationRangeSpec = field(
        default_factory=lambda: RandomizationRangeSpec(
            low=-0.06,
            high=0.06,
            unit="m",
            provenance_category="design_choice_course_jitter",
            source_ref="PROMPT_AND_PRD.md:Phase 7 racing gate robustness",
            notes="+-6 cm per-gate XY placement tolerance around nominal 4-gate square circuit.",
        )
    )
    gate_heading_jitter_deg: RandomizationRangeSpec = field(
        default_factory=lambda: RandomizationRangeSpec(
            low=-4.0,
            high=4.0,
            unit="deg",
            provenance_category="design_choice_course_jitter",
            source_ref="PROMPT_AND_PRD.md:Phase 7 racing gate robustness",
            notes="+-4 deg per-gate yaw placement tolerance.",
        )
    )

    @classmethod
    def from_yaml(cls, path: str | Path, *, enabled: bool = True) -> DomainRandomizationConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        ranges_raw = raw.get("ranges", {})
        kwargs: dict[str, Any] = {"enabled": bool(raw.get("enabled", enabled))}
        for fld_name in (
            "mass_delta_g",
            "initial_battery_soc",
            "inertia_scale",
            "cg_offset_xy_m",
            "motor_tau_scale",
            "aero_drag_scale",
            "mavlink_latency_ms",
            "video_latency_ms",
            "rc_latency_ms",
            "analog_noise_level",
            "analog_brightness_variation",
            "gate_xy_jitter_m",
            "gate_heading_jitter_deg",
        ):
            if fld_name in ranges_raw:
                kwargs[fld_name] = RandomizationRangeSpec(**ranges_raw[fld_name])
        return cls(**kwargs)


@dataclass(frozen=True)
class DomainRandomizationSample:
    """Concrete per-episode sampled domain randomization realization."""

    mass_delta_g: float
    mass_kg: float
    initial_battery_soc: float
    inertia_scale: float
    cg_offset_x_m: float
    cg_offset_y_m: float
    motor_tau_scale: float
    aero_drag_scale: float
    mavlink_latency_ms: float
    video_latency_ms: float
    rc_latency_ms: float
    analog_noise_level: float
    analog_brightness_variation: float
    gates: tuple[GateObstacleSpec, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "mass_delta_g": self.mass_delta_g,
            "mass_kg": self.mass_kg,
            "initial_battery_soc": self.initial_battery_soc,
            "inertia_scale": self.inertia_scale,
            "cg_offset_xy_m": (self.cg_offset_x_m, self.cg_offset_y_m),
            "motor_tau_scale": self.motor_tau_scale,
            "aero_drag_scale": self.aero_drag_scale,
            "mavlink_latency_ms": self.mavlink_latency_ms,
            "video_latency_ms": self.video_latency_ms,
            "rc_latency_ms": self.rc_latency_ms,
            "analog_noise_level": self.analog_noise_level,
            "analog_brightness_variation": self.analog_brightness_variation,
            "gate_centers_xy": [g.center_xy for g in self.gates],
            "gate_headings_deg": [g.heading_deg for g in self.gates],
        }


class DomainRandomizer:
    """Applies provenance-tracked per-episode domain randomization cleanly & reversibly."""

    def __init__(
        self,
        config: DomainRandomizationConfig,
        *,
        nominal_props: RigidBodyProperties,
        nominal_gates: tuple[GateObstacleSpec, ...] = DEFAULT_ARENA_GATES,
        nominal_motor_cfg: DynamicMotorConfig | None = None,
        nominal_aero_cfg: WhoopAerodynamicsConfig | None = None,
    ) -> None:
        self.config = config
        self.nominal_props = nominal_props
        self.nominal_gates = tuple(nominal_gates)
        self.nominal_motor_cfg = nominal_motor_cfg or DynamicMotorConfig()
        self.nominal_aero_cfg = nominal_aero_cfg or WhoopAerodynamicsConfig()

    def provenance_manifest(self) -> dict[str, Any]:
        """Export full provenance audit table for all randomized ranges."""
        d = asdict(self.config)
        d.pop("enabled", None)
        return d

    def sample(self, rng: np.random.Generator) -> DomainRandomizationSample:
        cfg = self.config
        if not cfg.enabled:
            return DomainRandomizationSample(
                mass_delta_g=0.0,
                mass_kg=self.nominal_props.mass_kg,
                initial_battery_soc=1.0,
                inertia_scale=1.0,
                cg_offset_x_m=float(self.nominal_props.cg_body_m[0]),
                cg_offset_y_m=float(self.nominal_props.cg_body_m[1]),
                motor_tau_scale=1.0,
                aero_drag_scale=1.0,
                mavlink_latency_ms=0.0,
                video_latency_ms=0.0,
                rc_latency_ms=0.0,
                analog_noise_level=0.0,
                analog_brightness_variation=0.0,
                gates=self.nominal_gates,
            )

        dm_g = cfg.mass_delta_g.sample(rng)
        mass_kg = max(0.015, self.nominal_props.mass_kg + dm_g * 1e-3)
        soc = float(np.clip(cfg.initial_battery_soc.sample(rng), 0.15, 1.0))
        j_scale = cfg.inertia_scale.sample(rng)
        cg_x = float(self.nominal_props.cg_body_m[0]) + cfg.cg_offset_xy_m.sample(rng)
        cg_y = float(self.nominal_props.cg_body_m[1]) + cfg.cg_offset_xy_m.sample(rng)
        tau_scale = cfg.motor_tau_scale.sample(rng)
        drag_scale = cfg.aero_drag_scale.sample(rng)

        mav_lat = cfg.mavlink_latency_ms.sample(rng)
        vid_lat = cfg.video_latency_ms.sample(rng)
        rc_lat = cfg.rc_latency_ms.sample(rng)
        noise = cfg.analog_noise_level.sample(rng)
        bright = cfg.analog_brightness_variation.sample(rng)

        perturbed_gates: list[GateObstacleSpec] = []
        for g in self.nominal_gates:
            jx = cfg.gate_xy_jitter_m.sample(rng)
            jy = cfg.gate_xy_jitter_m.sample(rng)
            jh = cfg.gate_heading_jitter_deg.sample(rng)
            # Rotate the pass direction with the gate itself. The gate geometry turns
            # counter-clockwise with heading (Panda3D setH), whereas the `pass_dir_xy=None`
            # fallback is a clockwise compass bearing and would skew the gate plane by 2 * jh.
            nx, ny = g.resolved_pass_dir_xy
            cj, sj = math.cos(math.radians(jh)), math.sin(math.radians(jh))
            perturbed_gates.append(
                replace(
                    g,
                    center_xy=(float(g.center_xy[0]) + jx, float(g.center_xy[1]) + jy),
                    heading_deg=float(g.heading_deg) + jh,
                    pass_dir_xy=(cj * nx - sj * ny, sj * nx + cj * ny),
                )
            )

        return DomainRandomizationSample(
            mass_delta_g=dm_g,
            mass_kg=mass_kg,
            initial_battery_soc=soc,
            inertia_scale=j_scale,
            cg_offset_x_m=cg_x,
            cg_offset_y_m=cg_y,
            motor_tau_scale=tau_scale,
            aero_drag_scale=drag_scale,
            mavlink_latency_ms=mav_lat,
            video_latency_ms=vid_lat,
            rc_latency_ms=rc_lat,
            analog_noise_level=noise,
            analog_brightness_variation=bright,
            gates=tuple(perturbed_gates),
        )

    def apply_to_sim(self, sim: SimulationCore, sample: DomainRandomizationSample) -> None:
        """Apply sampled physical mass/inertia/CG, motor dynamics, and aerodynamics to `SimulationCore`."""
        new_props = RigidBodyProperties.create(
            mass_kg=sample.mass_kg,
            inertia_kg_m2=self.nominal_props.inertia_kg_m2 * sample.inertia_scale,
            cg_body_m=(
                sample.cg_offset_x_m,
                sample.cg_offset_y_m,
                float(self.nominal_props.cg_body_m[2]),
            ),
            mass_status=self.nominal_props.mass_status,
            inertia_status=self.nominal_props.inertia_status,
            cg_status=self.nominal_props.cg_status,
            notes=self.nominal_props.notes,
        )
        if sim._fast_aero is not None:
            lin = tuple(v * sample.aero_drag_scale for v in self.nominal_aero_cfg.linear_drag_b_n_per_m_s)
            quad = tuple(v * sample.aero_drag_scale for v in self.nominal_aero_cfg.quadratic_drag_b_n_per_m2_s2)
            # Rate damping is the same rotor drag acting at the motor arms, so it scales too.
            damp = tuple(
                v * sample.aero_drag_scale
                for v in self.nominal_aero_cfg.rotational_damping_b_n_m_per_rad_s
            )
            new_aero = WhoopAerodynamicsModel(
                replace(
                    self.nominal_aero_cfg,
                    linear_drag_b_n_per_m_s=lin,  # type: ignore[arg-type]
                    quadratic_drag_b_n_per_m2_s2=quad,  # type: ignore[arg-type]
                    rotational_damping_b_n_m_per_rad_s=damp,  # type: ignore[arg-type]
                ),
                density_ratio=sim.config.atmosphere.density_ratio,
            )
            sim.env_forces = new_aero
            sim._fast_aero = new_aero
        if sim.motor_bank is not None:
            new_mcfg = replace(
                self.nominal_motor_cfg,
                tau_up_s=self.nominal_motor_cfg.tau_up_s * sample.motor_tau_scale,
                tau_down_s=self.nominal_motor_cfg.tau_down_s * sample.motor_tau_scale,
                rotor_inertia_kg_m2=self.nominal_motor_cfg.rotor_inertia_kg_m2
                * sample.motor_tau_scale,
            )
            sim.motor_bank = DynamicMotorBank(sim.motor_lookup, new_mcfg)
        sim.apply_rigid_body_properties(new_props)

    def apply_to_ecosystem(
        self,
        ecosystem: VirtualFPVEcosystem,
        sample: DomainRandomizationSample,
    ) -> None:
        """Apply physical + virtual comms/video link & 3D scene gate poses to `VirtualFPVEcosystem`."""
        self.apply_to_sim(ecosystem.sim, sample)
        ecosystem.update_gate_poses(sample.gates)

        if self.config.enabled:
            ecosystem.mavlink_link.config = replace(
                ecosystem.mavlink_link.config,
                impairment=LinkImpairmentConfig(
                    latency_ms=sample.mavlink_latency_ms,
                    seed=ecosystem.config.mavlink_impairment.seed,
                ),
            )
            ecosystem.rc_link.config = replace(
                ecosystem.rc_link.config,
                impairment=LinkImpairmentConfig(
                    latency_ms=sample.rc_latency_ms,
                    max_queue_size=ecosystem.config.rc_impairment.max_queue_size,
                    seed=ecosystem.config.rc_impairment.seed,
                ),
            )
            if ecosystem.video_link is not None:
                use_analog = (sample.analog_noise_level > 1e-4) or (
                    sample.analog_brightness_variation > 1e-4
                )
                ecosystem.video_link.config = replace(
                    ecosystem.video_link.config,
                    impairment=LinkImpairmentConfig(
                        latency_ms=sample.video_latency_ms,
                        max_queue_size=ecosystem.config.video_impairment.max_queue_size,
                        drop_old_on_full=True,
                        seed=ecosystem.config.video_impairment.seed,
                    ),
                    analog_effects=AnalogFPVEffectsConfig(
                        enabled=use_analog,
                        noise_level=sample.analog_noise_level,
                        brightness_variation=sample.analog_brightness_variation,
                        scanline_strength=0.08 if use_analog else 0.0,
                        seed=ecosystem.config.video_analog_effects.seed,
                    ),
                )
