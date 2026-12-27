"""Validated Pydantic configuration models and YAML loaders (Phase 0).

Enforces PROMPT_AND_PRD.md (v0.2-draft) source-data and architecture constraints:
- Explicit ENU world / FLU body / [w, x, y, z] quaternion / SI units metadata.
- Decoupled physics (10,000 Hz) vs per-vehicle controller (4,000 Hz derived+assumed)
  vs RL action (50-100 Hz) vs render (60 FPS) timing.
- Prominent Freestyle GF1207-bench vs GF1219S-stock propeller mismatch flagging.
- Strict separation between published Betaflight CLI values and Python-tuned gains.
- Fidelity gating so required unknowns block HIGH_FIDELITY_MEASURED execution.
"""

from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from air65sim.data.provenance import (
    FidelityGateError,
    FidelityMode,
    ProvenanceStatus,
    TrackedParameter,
    find_non_high_fidelity_parameters,
    summarize_provenance,
)

if TYPE_CHECKING:
    from air65sim.physics.atmosphere import AtmosphereConfig

T = TypeVar("T")


class CoordinateConventionsConfig(BaseModel):
    """Explicit coordinate frame and quaternion conventions (PRD Section 17.3)."""

    model_config = ConfigDict(extra="forbid")

    world_frame: Literal["ENU"] = "ENU"
    world_axes: str = "+X East, +Y North, +Z Up (right-handed)"
    body_frame: Literal["FLU"] = "FLU"
    body_axes: str = "+X Forward, +Y Left, +Z Up (right-handed)"
    quaternion_order: Literal["wxyz"] = "wxyz"
    internal_units: Literal["SI"] = "SI"
    angular_unit: Literal["rad"] = "rad"
    angular_rate_unit: Literal["rad/s"] = "rad/s"


class VehicleIdentity(BaseModel):
    """Top-level vehicle identification and baseline metadata."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["air65_champion", "air65_racing", "air65_freestyle"]
    variant: Literal["champion", "racing", "freestyle"]
    name: str = Field(..., min_length=1)
    is_primary_baseline: bool
    source_name: str = Field(..., min_length=1)
    source_url: str = Field(..., min_length=1)
    retrieved_at: str = Field(..., min_length=1)


class MassConfig(BaseModel):
    """Vehicle component and all-up mass records with provenance."""

    model_config = ConfigDict(extra="forbid")

    aircraft_g: TrackedParameter[float]
    battery_g: TrackedParameter[float]
    auw_g: TrackedParameter[float]
    motor_single_g: TrackedParameter[float]
    fc_solder_free_g: TrackedParameter[float]
    fc_solder_required_g: TrackedParameter[float]


class FrameConfig(BaseModel):
    """Airframe mechanical and duct geometry metadata."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(..., min_length=1)
    material: TrackedParameter[str]
    mass_g: TrackedParameter[float]
    wheelbase_mm: TrackedParameter[float]
    max_dimensions_mm: TrackedParameter[list[float]]
    duct_diameter_mm: TrackedParameter[float]
    duct_height_mm: TrackedParameter[float]
    vendor_thrust_claim_applied: Literal[False] = False
    vendor_thrust_claim_note: str | None = None


class MotorSpecConfig(BaseModel):
    """Motor specifications and unknown dynamic parameters."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(..., min_length=1)
    kv: TrackedParameter[int]
    max_power_w: TrackedParameter[float]
    max_current_a: TrackedParameter[float]
    rated_voltage_v: TrackedParameter[float]
    bearing: TrackedParameter[str]
    motor_poles: TrackedParameter[int]
    rise_time_s: TrackedParameter[float]
    fall_time_s: TrackedParameter[float]
    rotor_inertia_kg_m2: TrackedParameter[float]


class PropellerSpecConfig(BaseModel):
    """Stock propeller metadata (unknown geometry never guessed from code)."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(..., min_length=1)
    stock_code: str = Field(..., min_length=1)
    blades: TrackedParameter[int]
    diameter_mm: TrackedParameter[float]
    pitch_mm: TrackedParameter[float]
    torque_coeff_kq: TrackedParameter[float]


class CommandToBenchAdapterConfig(BaseModel):
    """Interim Phase 1 motor_command [0,1] -> bench_throttle_pct [0,100] adapter metadata."""

    model_config = ConfigDict(extra="forbid")

    mapping_type: Literal["linear_interim"] = "linear_interim"
    scale: TrackedParameter[float]
    status: Literal[ProvenanceStatus.ESTIMATED] = ProvenanceStatus.ESTIMATED
    notes: str = Field(..., min_length=1)


class ThrustDatasetConfig(BaseModel):
    """Reference to raw bench CSV and explicit stock-vs-bench propeller check."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., min_length=1)
    motor_variant: Literal["champion", "racing", "freestyle"]
    bench_propeller: str = Field(..., min_length=1)
    status: Literal[ProvenanceStatus.TRANSCRIBED_VENDOR_TEST] = (
        ProvenanceStatus.TRANSCRIBED_VENDOR_TEST
    )
    propeller_matches_stock: bool
    propeller_mismatch_warning: str | None = None
    derived_kt_30_100_pct: TrackedParameter[float]
    command_to_bench_adapter: CommandToBenchAdapterConfig

    @model_validator(mode="after")
    def _validate_propeller_mismatch(self) -> ThrustDatasetConfig:
        if not self.propeller_matches_stock:
            if not self.propeller_mismatch_warning or not self.propeller_mismatch_warning.strip():
                raise ValueError(
                    "propeller_matches_stock is False; a prominent non-empty "
                    "propeller_mismatch_warning MUST be documented."
                )
        return self


class TWRCrossCheckConfig(BaseModel):
    """Static bench TWR arithmetic cross-check (never used to tune physics)."""

    model_config = ConfigDict(extra="forbid")

    vendor_advertised_twr: TrackedParameter[float]
    computed_static_bench_twr: TrackedParameter[float]


class PropulsionConfig(BaseModel):
    """Complete vehicle propulsion configuration."""

    model_config = ConfigDict(extra="forbid")

    motor: MotorSpecConfig
    propeller: PropellerSpecConfig
    thrust_dataset: ThrustDatasetConfig
    twr_cross_check: TWRCrossCheckConfig

    @model_validator(mode="after")
    def _enforce_stock_vs_bench_consistency(self) -> PropulsionConfig:
        matches = self.propeller.stock_code == self.thrust_dataset.bench_propeller
        if self.thrust_dataset.propeller_matches_stock != matches:
            raise ValueError(
                f"Inconsistent propeller_matches_stock={self.thrust_dataset.propeller_matches_stock}: "
                f"stock_code={self.propeller.stock_code!r} vs "
                f"bench_propeller={self.thrust_dataset.bench_propeller!r}."
            )
        return self


class BatteryConfig(BaseModel):
    """Battery vendor specifications and unmeasured dynamic parameters."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(..., min_length=1)
    chemistry: TrackedParameter[str]
    cell_count: TrackedParameter[int]
    capacity_mah: TrackedParameter[float]
    mass_g: TrackedParameter[float]
    energy_wh: TrackedParameter[float]
    max_voltage_v: TrackedParameter[float]
    storage_voltage_v: TrackedParameter[float]
    c_rating: TrackedParameter[float]
    connector: TrackedParameter[str]
    ocv_vs_soc_curve: TrackedParameter[Any]
    internal_resistance_ohm: TrackedParameter[float]


class FlightControllerHardwareConfig(BaseModel):
    """FC/ESC hardware reference and per-vehicle configurable controller loop rate."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(..., min_length=1)
    mcu: TrackedParameter[str]
    supported_gyro_variants: list[str] = Field(..., min_length=1)
    active_gyro_variant: TrackedParameter[str]
    gyro_odr_hz: TrackedParameter[float]
    pid_process_denom: TrackedParameter[int]
    controller_loop_hz: TrackedParameter[float]
    esc_continuous_current_a: TrackedParameter[float]
    esc_peak_current_a: TrackedParameter[float]
    motor_protocol_hardware_ref: TrackedParameter[str]
    board_yaw_alignment_deg: TrackedParameter[float]

    @model_validator(mode="after")
    def _validate_gyro_variant(self) -> FlightControllerHardwareConfig:
        if (
            self.active_gyro_variant.value is not None
            and self.active_gyro_variant.value not in self.supported_gyro_variants
        ):
            raise ValueError(
                f"active_gyro_variant={self.active_gyro_variant.value!r} not in "
                f"supported_gyro_variants={self.supported_gyro_variants!r}."
            )
        return self


class InertiaAndCGConfig(BaseModel):
    """Center of gravity and inertia tensor (unknown until measured or explicitly estimated)."""

    model_config = ConfigDict(extra="forbid")

    cg_body_m: TrackedParameter[list[float]]
    inertia_diag_kg_m2: TrackedParameter[list[float]]
    inertia_offdiag_kg_m2: TrackedParameter[list[float]]


class AerodynamicsConfig(BaseModel):
    """Airframe drag and duct interaction parameters (unknown in Phase 0)."""

    model_config = ConfigDict(extra="forbid")

    linear_drag_coeffs: TrackedParameter[list[float]]
    duct_effect_model: TrackedParameter[str]


class CameraHardwareConfig(BaseModel):
    """FPV camera hardware reference and mount parameters."""

    model_config = ConfigDict(extra="forbid")

    model: TrackedParameter[str]
    mount_position_body_m: TrackedParameter[list[float]]
    tilt_deg: TrackedParameter[float]
    fov_deg: TrackedParameter[float]


class VehicleConfig(BaseModel):
    """Validated top-level vehicle profile schema (FR-001, FR-002, FR-003, FR-019)."""

    model_config = ConfigDict(extra="forbid")

    vehicle: VehicleIdentity
    mass: MassConfig
    frame: FrameConfig
    propulsion: PropulsionConfig
    battery: BatteryConfig
    flight_controller: FlightControllerHardwareConfig
    inertia_and_cg: InertiaAndCGConfig
    aerodynamics: AerodynamicsConfig
    camera: CameraHardwareConfig

    def provenance_summary(self) -> dict[str, int]:
        """Count all tracked parameters in this vehicle profile by status."""
        return summarize_provenance(self)

    def check_fidelity_readiness(self, mode: FidelityMode) -> list[str]:
        """Check whether this vehicle profile can run under the requested fidelity mode.

        Returns a list of warnings/blockers. Raises FidelityGateError if
        `mode == FidelityMode.HIGH_FIDELITY_MEASURED` and any blockers exist.
        """
        blockers: list[str] = []

        if not self.propulsion.thrust_dataset.propeller_matches_stock:
            blockers.append(
                f"propulsion.thrust_dataset: {self.propulsion.thrust_dataset.propeller_mismatch_warning}"
            )

        non_hf = find_non_high_fidelity_parameters(self)
        for path, status in sorted(non_hf.items()):
            blockers.append(f"{path} (status={status.value})")

        if mode == FidelityMode.HIGH_FIDELITY_MEASURED and blockers:
            joined = "; ".join(blockers[:10])
            extra = f" (+{len(blockers) - 10} more)" if len(blockers) > 10 else ""
            raise FidelityGateError(
                f"Vehicle '{self.vehicle.id}' is blocked from HIGH_FIDELITY_MEASURED mode "
                f"due to {len(blockers)} unvalidated/unknown/mismatched items: {joined}{extra}"
            )

        return blockers


class SimulationTimingConfig(BaseModel):
    """Decoupled multi-rate timing parameters (PRD Section 22)."""

    model_config = ConfigDict(extra="forbid")

    physics_hz: TrackedParameter[float]
    convergence_test_hz: list[float] = Field(..., min_length=4)
    rl_action_hz: float = Field(..., ge=10.0, le=500.0)
    render_fps: float = Field(..., gt=0.0)
    telemetry_hz: float = Field(..., ge=1.0, le=1000.0)

    @model_validator(mode="after")
    def _validate_timing_hierarchy(self) -> SimulationTimingConfig:
        assert self.physics_hz.value is not None
        if self.physics_hz.value <= 0:
            raise ValueError("physics_hz must be positive.")
        if self.rl_action_hz > self.physics_hz.value:
            raise ValueError("rl_action_hz cannot exceed physics_hz.")
        return self


class EnvironmentConfig(BaseModel):
    """Ambient air for the simulated flight site. Defaults to still ISA sea-level air."""

    model_config = ConfigDict(extra="forbid")

    air_temperature_c: float = Field(default=15.0, ge=-40.0, le=60.0)
    air_pressure_pa: float = Field(default=101_325.0, ge=30_000.0, le=110_000.0)
    relative_humidity: float = Field(default=0.0, ge=0.0, le=1.0)
    wind_w_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gust_std_m_s: float = Field(default=0.0, ge=0.0, le=20.0)
    gust_time_constant_s: float = Field(default=0.5, gt=0.0)

    def to_atmosphere(self) -> AtmosphereConfig:
        # Imported lazily: `air65sim.physics` itself imports this module.
        from air65sim.physics.atmosphere import AtmosphereConfig

        return AtmosphereConfig(
            temperature_c=self.air_temperature_c,
            pressure_pa=self.air_pressure_pa,
            relative_humidity=self.relative_humidity,
            wind_w_m_s=self.wind_w_m_s,
            gust_std_m_s=self.gust_std_m_s,
            gust_time_constant_s=self.gust_time_constant_s,
        )


class SimulationConfig(BaseModel):
    """Top-level simulation configuration (`configs/simulation.yaml`)."""

    model_config = ConfigDict(extra="forbid")

    fidelity_mode: FidelityMode = FidelityMode.LOW_FIDELITY_ESTIMATED
    headless: bool = True
    seed: int = Field(default=42, ge=0)
    gravity_m_s2: TrackedParameter[float]
    timing: SimulationTimingConfig
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    coordinates: CoordinateConventionsConfig = Field(
        default_factory=CoordinateConventionsConfig
    )


class RCInputConventionConfig(BaseModel):
    """RC-standard 1000-2000 us channel mapping convention (PRD Section 20.2)."""

    model_config = ConfigDict(extra="forbid")

    convention: Literal["rc_standard_1000_2000_us"] = "rc_standard_1000_2000_us"
    min_us: float = 1000.0
    center_us: float = 1500.0
    max_us: float = 2000.0
    throttle_zero_us: float = 1000.0
    channels: tuple[str, str, str, str] = ("roll", "pitch", "yaw", "throttle")


class PythonControllerGainsPlaceholder(BaseModel):
    """Separate Python controller tuning block (never copies raw Betaflight CLI values)."""

    model_config = ConfigDict(extra="forbid")

    roll_kp: TrackedParameter[float]
    roll_ki: TrackedParameter[float]
    roll_kd: TrackedParameter[float]
    pitch_kp: TrackedParameter[float]
    pitch_ki: TrackedParameter[float]
    pitch_kd: TrackedParameter[float]
    yaw_kp: TrackedParameter[float]
    yaw_ki: TrackedParameter[float]
    yaw_kd: TrackedParameter[float]


class ControllerRatesYAMLConfig(BaseModel):
    """Configurable Betaflight-inspired Actual Rates block in controller YAML."""

    model_config = ConfigDict(extra="forbid")

    curve_type: Literal["actual"] = "actual"
    roll_center_deg_s: float = 70.0
    roll_max_deg_s: float = 670.0
    roll_expo: float = 0.0
    pitch_center_deg_s: float = 70.0
    pitch_max_deg_s: float = 670.0
    pitch_expo: float = 0.0
    yaw_center_deg_s: float = 70.0
    yaw_max_deg_s: float = 500.0
    yaw_expo: float = 0.0


class ControllerFiltersYAMLConfig(BaseModel):
    """Configurable gyro & D-term filter cutoffs [Hz] in controller YAML."""

    model_config = ConfigDict(extra="forbid")

    gyro_pt1_cutoff_hz: float = 0.0
    gyro_biquad_cutoff_hz: float = 550.0
    gyro_notch_center_hz: float = 0.0
    gyro_notch_q: float = 4.0
    dterm_pt1_cutoff_hz: float = 120.0
    dterm_biquad_cutoff_hz: float = 0.0


class ControllerMixerYAMLConfig(BaseModel):
    """Configurable Quad-X mixer output bounds and airmode flag in controller YAML."""

    model_config = ConfigDict(extra="forbid")

    idle_command: float = 0.0
    max_command: float = 1.0
    airmode: bool = True


class ControllerConfig(BaseModel):
    """Betaflight-inspired Python flight controller config (`configs/controller/*.yaml`)."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: Literal["air65_champion", "air65_racing", "air65_freestyle"]
    implementation_label: Literal["betaflight-inspired"] = "betaflight-inspired"
    is_bit_exact_betaflight: Literal[False] = False
    fidelity_statement: str = Field(..., min_length=1)
    reference_cli_file: str | None = None
    reference_cli_url: str = Field(..., min_length=1)
    rc_input: RCInputConventionConfig = Field(default_factory=RCInputConventionConfig)
    rates: ControllerRatesYAMLConfig = Field(default_factory=ControllerRatesYAMLConfig)
    filters: ControllerFiltersYAMLConfig = Field(default_factory=ControllerFiltersYAMLConfig)
    mixer: ControllerMixerYAMLConfig = Field(default_factory=ControllerMixerYAMLConfig)
    python_tuning: PythonControllerGainsPlaceholder


class ActionSpaceConfig(BaseModel):
    """Uniform Box[-1, 1] 4-channel RL action space specification (PRD Section 20.2)."""

    model_config = ConfigDict(extra="forbid")

    space_type: Literal["Box"] = "Box"
    low: float = -1.0
    high: float = 1.0
    shape: tuple[int] = (4,)
    channels: tuple[str, str, str, str] = ("roll", "pitch", "yaw", "throttle")
    rc_mapping_convention: Literal["rc_standard_1000_2000_us"] = (
        "rc_standard_1000_2000_us"
    )


class RLConfig(BaseModel):
    """RL task and PPO baseline configuration (`configs/rl/*.yaml`)."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str = Field(..., min_length=1)
    algorithm: Literal["PPO", "SAC"] = "PPO"
    vehicle_config: str = Field(..., min_length=1)
    controller_config: str = Field(..., min_length=1)
    observation_stage: Literal[
        "stage1_rate_attitude",
        "stage2_privileged_gates",
        "stage3_visual_fpv",
    ]
    headless_required: Literal[True] = True
    rl_action_hz: float = Field(..., ge=10.0, le=100.0)
    seed: int = Field(default=42, ge=0)
    action_space: ActionSpaceConfig = Field(default_factory=ActionSpaceConfig)
    ppo_hyperparameters: dict[str, Any] = Field(default_factory=dict)
    # Changed fields of `VirtualEcosystemEnvConfig` (rewards and rules of the gate race) and of
    # `TeacherConfig` (autopilot imitated by `air65sim.rl.pretrain`)
    env_overrides: dict[str, Any] = Field(default_factory=dict)
    teacher_overrides: dict[str, Any] = Field(default_factory=dict)


class AppConfig(BaseModel):
    """Application root configuration (`configs/app.yaml`)."""

    model_config = ConfigDict(extra="forbid")

    project_name: str = Field(..., min_length=1)
    prd_version: str = Field(..., min_length=1)
    default_vehicle_config: str = Field(..., min_length=1)
    default_simulation_config: str = Field(..., min_length=1)
    default_controller_config: str = Field(..., min_length=1)
    reference_data_dir: str = Field(..., min_length=1)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


def _load_yaml(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"YAML configuration file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of YAML file: {file_path}")
    return data


def load_vehicle_config(path: str | Path) -> VehicleConfig:
    """Load and validate a vehicle YAML profile."""
    return VehicleConfig.model_validate(_load_yaml(path))


def load_simulation_config(path: str | Path) -> SimulationConfig:
    """Load and validate `configs/simulation.yaml`."""
    return SimulationConfig.model_validate(_load_yaml(path))


def load_controller_config(path: str | Path) -> ControllerConfig:
    """Load and validate a controller YAML configuration."""
    return ControllerConfig.model_validate(_load_yaml(path))


def load_rl_config(path: str | Path) -> RLConfig:
    """Load and validate an RL experiment YAML configuration."""
    return RLConfig.model_validate(_load_yaml(path))


def apply_overrides(config: T, overrides: dict[str, Any], *, section: str) -> T:
    """Copy of dataclass `config` with the fields named in a YAML `section` replaced."""
    known = {f.name for f in fields(config)}  # type: ignore[arg-type]
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise ValueError(f"{section}: {type(config).__name__} has no field {', '.join(unknown)}.")
    return replace(config, **overrides)  # type: ignore[type-var]


def load_app_config(path: str | Path) -> AppConfig:
    """Load and validate `configs/app.yaml`."""
    return AppConfig.model_validate(_load_yaml(path))


def load_source_registry(path: str | Path) -> dict[str, Any]:
    """Load `reference_data/sources.yaml`."""
    return _load_yaml(path)
