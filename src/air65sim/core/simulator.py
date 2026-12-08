"""Authoritative headless closed-loop simulation orchestrator (Phase 4, audited & optimized).

Implements PROMPT_AND_PRD.md (v0.2-draft), Sections 15, 16, 19, and 22:
- `SimulationCore` owns the authoritative `RigidBodyState`, `SimulationClock`,
  and `MultiRateScheduler` with zero shared mutable state across instances.
- Exact event-aligned sub-stepping across nominal 10,000 Hz physics ticks:
  * Ensures rational frequency ratios (e.g. 4,000 Hz controller = 0.250000 ms,
    8,000 Hz gyro = 0.125000 ms, 1,000 Hz accel = 1.000000 ms on a 10,000 Hz
    physics grid) execute with ZERO phase/dt jitter.
  * Never double-samples gyro/accel at `t = 0.0` (initialized once in `reset()`).
  * Applies physical ground normal reaction force to the virtual accelerometer
    when resting on the ground (`z = ground_z_m` with downward net force), so
    a stationary grounded drone reads `[0, 0, +9.80665] m/s^2`.
  * Uses allocation-free float64 RK4 and fast SI lookup inside `step_action` for
    high headless RL training throughput without altering any physics equation.
- Runs 100% headless with zero renderer dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.controller.pid import (
    ArmingState,
    BetaflightInspiredController,
    BetaflightInspiredControllerConfig,
    ControllerOutput,
    TPAConfig,
)
from air65sim.controller.rc_input import NormalizedRCCommand
from air65sim.core.clock import SimulationClock
from air65sim.core.events import SimEvent, SimEventType
from air65sim.core.scheduler import MultiRateScheduler
from air65sim.core.state import BatteryState, RigidBodyState
from air65sim.data.flight_log import FlightLogFrame, FlightLogRecorder
from air65sim.data.provenance import FidelityMode, ProvenanceStatus, TrackedParameter
from air65sim.data.units import STANDARD_GRAVITY_M_S2
from air65sim.physics.aerodynamics import WhoopAerodynamicsConfig, WhoopAerodynamicsModel
from air65sim.physics.battery import TheveninBatteryConfig, TheveninBatteryModel
from air65sim.physics.dynamics_6dof import (
    compute_state_derivative_tuple,
    evaluate_state_derivative,
)
from air65sim.physics.environment_forces import EnvironmentForceModel, ZeroEnvironmentForces
from air65sim.physics.integrator import PhysicsEngine
from air65sim.physics.motor import DynamicMotorBank, DynamicMotorConfig, StaticMotorLookup
from air65sim.physics.propeller import QuadXMotorLayout, SpinLayoutName
from air65sim.physics.rigid_body import RigidBodyProperties, estimate_air65_component_inertia
from air65sim.sensors.accelerometer import AccelerometerConfig
from air65sim.sensors.gyro import GyroConfig
from air65sim.sensors.imu import (
    IMUSuiteConfig,
    PrivilegedState,
    SensorObservation,
    SensorSuite,
)
from air65sim.utils.config import (
    ControllerConfig,
    SimulationConfig,
    VehicleConfig,
    load_controller_config,
    load_simulation_config,
    load_vehicle_config,
)


@dataclass(frozen=True)
class ClosedLoopStepResult:
    """Outcome of executing one action-hold window (or single physics step)."""

    state: RigidBodyState
    sensor_observation: SensorObservation
    privileged_state: PrivilegedState
    controller_output: ControllerOutput | None
    events: tuple[SimEvent, ...]
    physics_steps_run: int
    controller_steps_run: int
    gyro_samples_run: int
    accel_samples_run: int


@dataclass(frozen=True)
class SimulationCoreConfig:
    """Explicit configuration bundle for `SimulationCore`."""

    physics_hz: float = 10_000.0
    controller_hz: float = 4_000.0
    rl_action_hz: float = 50.0
    telemetry_hz: float = 50.0
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2
    spin_layout: SpinLayoutName = "props_in"
    enable_ground_plane: bool = True
    ground_z_m: float = 0.0
    record_flight_log: bool = True
    allow_low_throttle_extrapolation: bool = True
    seed: int = 42
    imu: IMUSuiteConfig = field(default_factory=IMUSuiteConfig)
    battery: TheveninBatteryConfig = field(default_factory=TheveninBatteryConfig)
    controller: BetaflightInspiredControllerConfig = field(
        default_factory=BetaflightInspiredControllerConfig
    )
    kq_param: TrackedParameter[float] | None = None
    enable_motor_dynamics: bool = False
    motor_dynamics: DynamicMotorConfig = field(default_factory=DynamicMotorConfig)
    enable_aerodynamics: bool = False
    aerodynamics: WhoopAerodynamicsConfig = field(default_factory=WhoopAerodynamicsConfig)


class SimulationCore:
    """Headless closed-loop 6-DOF flight simulator for BETAFPV Air65 II."""

    def __init__(
        self,
        *,
        props: RigidBodyProperties,
        motor_layout: QuadXMotorLayout,
        motor_lookup: StaticMotorLookup,
        config: SimulationCoreConfig | None = None,
        env_forces: EnvironmentForceModel | None = None,
    ) -> None:
        self.props = props
        self.motor_layout = motor_layout
        self.motor_lookup = motor_lookup
        self.config = config or SimulationCoreConfig()
        if env_forces is not None:
            self.env_forces: EnvironmentForceModel = env_forces
        elif self.config.enable_aerodynamics:
            self.env_forces = WhoopAerodynamicsModel(self.config.aerodynamics)
        else:
            self.env_forces = ZeroEnvironmentForces()
        self._zero_env: bool = isinstance(self.env_forces, ZeroEnvironmentForces)
        self._fast_aero: WhoopAerodynamicsModel | None = (
            self.env_forces if isinstance(self.env_forces, WhoopAerodynamicsModel) else None
        )
        self.motor_bank: DynamicMotorBank | None = (
            DynamicMotorBank(motor_lookup, self.config.motor_dynamics)
            if self.config.enable_motor_dynamics
            else None
        )

        self.clock = SimulationClock(physics_hz=self.config.physics_hz)
        self.scheduler = MultiRateScheduler(
            {
                "gyro": self.config.imu.gyro.sample_rate_hz,
                "accel": self.config.imu.accelerometer.sample_rate_hz,
                "controller": self.config.controller_hz,
                "telemetry": self.config.telemetry_hz,
            }
        )
        self.engine = PhysicsEngine(
            props,
            motor_layout=motor_layout,
            kq_param=self.config.kq_param,
            gravity_m_s2=self.config.gravity_m_s2,
            env_forces=self.env_forces,
        )
        self.controller = BetaflightInspiredController(motor_layout, self.config.controller)
        self.sensors = SensorSuite(self.config.imu, seed=self.config.seed)
        self.battery = TheveninBatteryModel(self.config.battery)
        self.flight_log = FlightLogRecorder()

        # Pre-unpacked quad-X geometry & kQ scalars for fast wrench aggregation
        cgx, cgy = float(props.cg_body_m[0]), float(props.cg_body_m[1])
        self._slot_geom: tuple[tuple[float, float, float], ...] = tuple(
            (
                float(slot.position_body_m[0]) - cgx,
                float(slot.position_body_m[1]) - cgy,
                slot.reaction_yaw_sign,
            )
            for slot in motor_layout.slots
        )
        self._kq_val: float = (
            0.0
            if (self.config.kq_param is None or self.config.kq_param.value is None)
            else float(self.config.kq_param.value)
        )

    def apply_rigid_body_properties(self, props: RigidBodyProperties) -> None:
        """Update rigid-body mass, CG, and inertia tensor cleanly across engine & cached Quad-X arms."""
        self.props = props
        self.engine = PhysicsEngine(
            props,
            motor_layout=self.motor_layout,
            kq_param=self.config.kq_param,
            gravity_m_s2=self.config.gravity_m_s2,
            env_forces=self.env_forces,
        )
        cgx, cgy = float(props.cg_body_m[0]), float(props.cg_body_m[1])
        self._slot_geom = tuple(
            (
                float(slot.position_body_m[0]) - cgx,
                float(slot.position_body_m[1]) - cgy,
                slot.reaction_yaw_sign,
            )
            for slot in self.motor_layout.slots
        )

        # Internal fast state representation (synced into immutable RigidBodyState snapshots)
        self._y: tuple[float, ...] = (0.0,) * 6 + (1.0, 0.0, 0.0, 0.0) + (0.0, 0.0, 0.0)
        self._motor_thrusts: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._motor_omegas: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._wrench_scalars: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # (fz, tx, ty, tz)
        self._total_current_a: float = 0.0
        self._batt_tuple: tuple[float, float, float] = (1.0, 4.35, 0.0)  # (soc, v_term, i)

        self._state: RigidBodyState = RigidBodyState.zeros()
        self._last_ctrl_out: ControllerOutput | None = None
        self._held_motor_commands: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._propulsion_dirty: bool = True
        self._low_batt_warned: bool = False
        self._depleted_warned: bool = False
        self._failsafe_prev: bool = False

        self.reset(seed=self.config.seed)

    @classmethod
    def from_project_configs(
        cls,
        project_root: str | Path,
        *,
        vehicle_name: str = "air65_champion",
        fidelity_mode: FidelityMode = FidelityMode.LOW_FIDELITY_ESTIMATED,
        allow_propeller_mismatch: bool = False,
        spin_layout: SpinLayoutName = "props_in",
        kq_param: TrackedParameter[float] | None = None,
        seed: int | None = None,
        rl_action_hz: float | None = None,
        record_flight_log: bool = True,
        enable_ground_plane: bool = True,
        imu_config: IMUSuiteConfig | None = None,
        high_fidelity: bool = False,
        enable_motor_dynamics: bool | None = None,
        enable_aerodynamics: bool | None = None,
        tpa_rate: float | None = None,
    ) -> SimulationCore:
        """Assemble a fully wired `SimulationCore` from validated YAML configs."""
        root = Path(project_root)
        sim_cfg: SimulationConfig = load_simulation_config(root / "configs" / "simulation.yaml")
        veh_cfg: VehicleConfig = load_vehicle_config(
            root / "configs" / "vehicles" / f"{vehicle_name}.yaml"
        )
        ctrl_cfg: ControllerConfig = load_controller_config(
            root / "configs" / "controller" / f"{vehicle_name}.yaml"
        )

        # Enforce fidelity gate (blocks HIGH_FIDELITY_MEASURED while unknowns/mismatches remain)
        veh_cfg.check_fidelity_readiness(fidelity_mode)

        props = estimate_air65_component_inertia(veh_cfg)
        assert veh_cfg.frame.wheelbase_mm.value is not None
        layout = QuadXMotorLayout.from_wheelbase_mm(
            veh_cfg.frame.wheelbase_mm.value,
            spin_layout=spin_layout,
        )
        motor_lookup = StaticMotorLookup.from_vehicle_config(
            veh_cfg,
            project_root=root,
            allow_propeller_mismatch=allow_propeller_mismatch,
        )

        bf_ctrl_cfg = BetaflightInspiredControllerConfig.from_configs(veh_cfg, ctrl_cfg)
        use_motor_dyn = high_fidelity if enable_motor_dynamics is None else bool(enable_motor_dynamics)
        use_aero = high_fidelity if enable_aerodynamics is None else bool(enable_aerodynamics)
        effective_tpa = (0.25 if high_fidelity else 0.0) if tpa_rate is None else float(tpa_rate)
        if effective_tpa > 0.0:
            bf_ctrl_cfg = BetaflightInspiredControllerConfig(
                controller_loop_hz=bf_ctrl_cfg.controller_loop_hz,
                controller_loop_status=bf_ctrl_cfg.controller_loop_status,
                gains=bf_ctrl_cfg.gains,
                rc_input=bf_ctrl_cfg.rc_input,
                rates=bf_ctrl_cfg.rates,
                filters=bf_ctrl_cfg.filters,
                anti_windup=bf_ctrl_cfg.anti_windup,
                feedforward=bf_ctrl_cfg.feedforward,
                mixer=bf_ctrl_cfg.mixer,
                tpa=TPAConfig(rate=effective_tpa, breakpoint=0.65, mode="D"),
                axis_output_limit=bf_ctrl_cfg.axis_output_limit,
            )
        batt_cfg = TheveninBatteryConfig.from_vehicle_config(veh_cfg)

        if imu_config is None:
            gyro_variant = str(veh_cfg.flight_controller.active_gyro_variant.value or "ICM42688P")
            gyro_odr_hz = float(veh_cfg.flight_controller.gyro_odr_hz.value or 8000.0)
            imu_config = IMUSuiteConfig(
                gyro=GyroConfig(gyro_variant=gyro_variant, sample_rate_hz=gyro_odr_hz),
                accelerometer=AccelerometerConfig(
                    sample_rate_hz=1000.0,
                    gravity_m_s2=float(sim_cfg.gravity_m_s2.value or STANDARD_GRAVITY_M_S2),
                ),
            )

        assert sim_cfg.timing.physics_hz.value is not None
        assert veh_cfg.flight_controller.controller_loop_hz.value is not None

        active_kq = kq_param
        if active_kq is None:
            active_kq = TrackedParameter[float](
                value=1.8e-10 if use_motor_dyn else 1.0e-10,
                unit="N*m/(rad/s)^2",
                status=ProvenanceStatus.ESTIMATED,
                notes=(
                    "Provisional estimated propeller reaction torque coefficient for "
                    "closed-loop yaw authority pending torque-stand measurement (PRD Section 39)."
                ),
            )

        core_cfg = SimulationCoreConfig(
            physics_hz=float(sim_cfg.timing.physics_hz.value),
            controller_hz=float(veh_cfg.flight_controller.controller_loop_hz.value),
            rl_action_hz=sim_cfg.timing.rl_action_hz if rl_action_hz is None else float(rl_action_hz),
            telemetry_hz=sim_cfg.timing.telemetry_hz,
            gravity_m_s2=float(sim_cfg.gravity_m_s2.value or STANDARD_GRAVITY_M_S2),
            spin_layout=spin_layout,
            enable_ground_plane=enable_ground_plane,
            record_flight_log=record_flight_log,
            seed=sim_cfg.seed if seed is None else int(seed),
            imu=imu_config,
            battery=batt_cfg,
            controller=bf_ctrl_cfg,
            kq_param=active_kq,
            enable_motor_dynamics=use_motor_dyn,
            enable_aerodynamics=use_aero,
        )
        return cls(
            props=props,
            motor_layout=layout,
            motor_lookup=motor_lookup,
            config=core_cfg,
        )

    @property
    def state(self) -> RigidBodyState:
        """Current read-only ground-truth physics state snapshot."""
        return self._state

    @property
    def sensor_observation(self) -> SensorObservation:
        """Current plausible onboard `SensorObservation`."""
        return self.sensors.observation(self._state)

    @property
    def privileged_state(self) -> PrivilegedState:
        """Current `PrivilegedState` wrapper around ground truth."""
        return self.sensors.privileged(self._state)

    def _materialize_state(self, time_s: float) -> RigidBodyState:
        y = self._y
        soc, v_term, curr = self._batt_tuple
        return RigidBodyState(
            position_w=(y[0], y[1], y[2]),
            velocity_w=(y[3], y[4], y[5]),
            quaternion_wb=(y[6], y[7], y[8], y[9]),
            omega_b=(y[10], y[11], y[12]),
            time_s=time_s,
            motor_omega_rad_s=self._motor_omegas,
            motor_thrust_n=self._motor_thrusts,
            battery=BatteryState(
                soc=soc,
                terminal_voltage_v=v_term,
                current_a=curr,
                temperature_c=self.battery.config.ambient_temperature_c,
            ),
        )

    def reset(
        self,
        *,
        initial_state: RigidBodyState | None = None,
        initial_soc: float = 1.0,
        seed: int | None = None,
    ) -> SensorObservation:
        """Deterministically reset physics state, clock, scheduler, controller, battery, and sensors."""
        self.clock.reset()
        self.flight_log.clear()
        self._last_ctrl_out = None
        self._held_motor_commands = (0.0, 0.0, 0.0, 0.0)
        self._propulsion_dirty = True
        self._low_batt_warned = False
        self._depleted_warned = False
        self._failsafe_prev = False

        # Prevent t=0 double-sampling: sensors.reset() already captures t=0.0;
        # next gyro/accel/telemetry triggers occur at 1/rate_hz, while controller fires at t=0.0.
        self.scheduler.trigger("gyro").reset(start_at_zero=False)
        self.scheduler.trigger("accel").reset(start_at_zero=False)
        self.scheduler.trigger("controller").reset(start_at_zero=True)
        self.scheduler.trigger("telemetry").reset(start_at_zero=False)

        batt_state = self.battery.reset(initial_soc=initial_soc)
        self._batt_tuple = (batt_state.soc, batt_state.terminal_voltage_v, batt_state.current_a)

        base = initial_state if initial_state is not None else RigidBodyState.zeros()
        self._y = (
            float(base.position_w[0]),
            float(base.position_w[1]),
            float(base.position_w[2]),
            float(base.velocity_w[0]),
            float(base.velocity_w[1]),
            float(base.velocity_w[2]),
            float(base.quaternion_wb[0]),
            float(base.quaternion_wb[1]),
            float(base.quaternion_wb[2]),
            float(base.quaternion_wb[3]),
            float(base.omega_b[0]),
            float(base.omega_b[1]),
            float(base.omega_b[2]),
        )
        self._motor_omegas = tuple(float(v) for v in base.motor_omega_rad_s)  # type: ignore[assignment]
        self._motor_thrusts = tuple(float(v) for v in base.motor_thrust_n)  # type: ignore[assignment]
        if self.motor_bank is not None:
            self.motor_bank.reset(self._motor_omegas)
        self._total_current_a = 0.0
        self._wrench_scalars = (0.0, 0.0, 0.0, 0.0)
        self._state = self._materialize_state(0.0)
        self.controller.reset(self._state.omega_b)
        return self.sensors.reset(
            self._state,
            seed=self.config.seed if seed is None else int(seed),
            linear_accel_w_m_s2=(0.0, 0.0, 0.0),
        )

    def _compute_wrench_from_propulsion(
        self,
        thrusts: tuple[float, float, float, float],
        omegas: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        t0, t1, t2, t3 = thrusts
        w0, w1, w2, w3 = omegas
        g0, g1, g2, g3 = self._slot_geom
        kq = self._kq_val
        fz = t0 + t1 + t2 + t3
        tx = g0[1] * t0 + g1[1] * t1 + g2[1] * t2 + g3[1] * t3
        ty = -(g0[0] * t0 + g1[0] * t1 + g2[0] * t2 + g3[0] * t3)
        tz = kq * (
            g0[2] * w0 * w0 + g1[2] * w1 * w1 + g2[2] * w2 * w2 + g3[2] * w3 * w3
        )
        return (fz, tx, ty, tz)

    def _update_cached_propulsion(self, dt_sub: float = 0.0) -> None:
        """Compute 4-motor SI thrusts/omegas/current and aggregated body wrench."""
        allow_low = self.config.allow_low_throttle_extrapolation
        if self.motor_bank is not None:
            thrusts, omegas, total_i = self.motor_bank.step(
                self._held_motor_commands,
                battery_voltage_v=self._batt_tuple[1],
                dt_s=dt_sub,
                allow_low_throttle_extrapolation=allow_low,
            )
            self._motor_thrusts = thrusts
            self._motor_omegas = omegas
            self._total_current_a = total_i
            self._wrench_scalars = self._compute_wrench_from_propulsion(thrusts, omegas)
            self._propulsion_dirty = False
            return

        eval_fast = self.motor_lookup.evaluate_fast_si
        c0, c1, c2, c3 = self._held_motor_commands

        t0, w0, i0 = eval_fast(c0, allow_low_throttle_extrapolation=allow_low)
        t1, w1, i1 = eval_fast(c1, allow_low_throttle_extrapolation=allow_low)
        t2, w2, i2 = eval_fast(c2, allow_low_throttle_extrapolation=allow_low)
        t3, w3, i3 = eval_fast(c3, allow_low_throttle_extrapolation=allow_low)

        self._motor_thrusts = (t0, t1, t2, t3)
        self._motor_omegas = (w0, w1, w2, w3)
        self._total_current_a = i0 + i1 + i2 + i3
        self._wrench_scalars = self._compute_wrench_from_propulsion(
            self._motor_thrusts, self._motor_omegas
        )
        self._propulsion_dirty = False

    def _sample_accel_at(self, t_cur: float) -> None:
        """Sample virtual accelerometer including physical ground normal force when grounded."""
        if self._propulsion_dirty:
            self._update_cached_propulsion()
        fz, tx, ty, tz = self._wrench_scalars
        y = self._y

        if self._zero_env or self._fast_aero is not None:
            j = self.engine._j_flat
            ji = self.engine._ji_flat
            if self._fast_aero is not None:
                ax, ay, az, tax, tay, taz = self._fast_aero.compute_body_wrench_tuple(y, fz)
            else:
                ax, ay, az, tax, tay, taz = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            dy = compute_state_derivative_tuple(
                y,
                inv_mass=self.engine._inv_mass,
                j00=j[0], j01=j[1], j02=j[2], j10=j[3], j11=j[4], j12=j[5], j20=j[6], j21=j[7], j22=j[8],
                ji00=ji[0], ji01=ji[1], ji02=ji[2], ji10=ji[3], ji11=ji[4], ji12=ji[5], ji20=ji[6], ji21=ji[7], ji22=ji[8],
                fbx=ax, fby=ay, fbz=fz + az, tbx=tx + tax, tby=ty + tay, tbz=tz + taz,
                gravity_m_s2=self.config.gravity_m_s2,
            )
            ax_w, ay_w, az_w = dy[3], dy[4], dy[5]
            ap_b, aq_b, ar_b = dy[10], dy[11], dy[12]
        else:
            snap = self._materialize_state(t_cur)
            deriv = evaluate_state_derivative(
                snap,
                props=self.props,
                force_b_n=(0.0, 0.0, fz),
                torque_b_n_m=(tx, ty, tz),
                gravity_m_s2=self.config.gravity_m_s2,
                env_forces=self.env_forces,
            )
            ax_w, ay_w, az_w = float(deriv[3]), float(deriv[4]), float(deriv[5])
            ap_b, aq_b, ar_b = float(deriv[10]), float(deriv[11]), float(deriv[12])

        # Physical ground normal reaction force: resting on floor with net downward force -> a_W = 0
        if (
            self.config.enable_ground_plane
            and y[2] <= self.config.ground_z_m + 1e-9
            and y[5] <= 1e-9
            and az_w < 0.0
        ):
            ax_w, ay_w, az_w = 0.0, 0.0, 0.0
            ap_b, aq_b, ar_b = 0.0, 0.0, 0.0

        snap_now = self._materialize_state(t_cur)
        self.sensors.sample_accelerometer(
            snap_now,
            linear_accel_w_m_s2=(ax_w, ay_w, az_w),
            angular_accel_b_rad_s2=(ap_b, aq_b, ar_b),
        )

    def _integrate_substep(
        self,
        dt_sub: float,
        t_next: float,
        events: list[SimEvent],
    ) -> None:
        """Advance Level-3 motor dynamics, battery, and 6-DOF rigid-body dynamics over `[t_cur, t_next]`."""
        if self.motor_bank is not None:
            self._update_cached_propulsion(dt_sub=dt_sub)
        elif self._propulsion_dirty:
            self._update_cached_propulsion(dt_sub=0.0)

        soc, v_term, curr = self.battery.step_fast(self._total_current_a, dt_sub)
        self._batt_tuple = (soc, v_term, curr)
        if v_term <= self.battery.config.low_voltage_warning_v and not self._low_batt_warned:
            self._low_batt_warned = True
            events.append(
                SimEvent(
                    time_s=t_next,
                    event_type=SimEventType.LOW_BATTERY_WARNING,
                    message=f"Battery voltage dropped to {v_term:.2f} V.",
                )
            )
        if (soc <= 0.0 or v_term <= self.battery.config.min_terminal_voltage_v) and not self._depleted_warned:
            self._depleted_warned = True
            events.append(
                SimEvent(
                    time_s=t_next,
                    event_type=SimEventType.BATTERY_DEPLETED,
                    message="Battery depleted (SOC=0 or cutoff reached).",
                )
            )

        fz, tx, ty, tz = self._wrench_scalars
        if (self._zero_env or self._fast_aero is not None) and self.engine.method == "rk4":
            y_next = self.engine.rk4_step_tuple(
                self._y,
                fbx=0.0,
                fby=0.0,
                fbz=fz,
                tbx=tx,
                tby=ty,
                tbz=tz,
                dt_s=dt_sub,
                aero_fn=(
                    self._fast_aero.compute_body_wrench_tuple
                    if self._fast_aero is not None
                    else None
                ),
                total_thrust_n=fz,
            )
        else:
            cur_snap = self._materialize_state(t_next - dt_sub)
            next_snap = self.engine.step_with_wrench(
                cur_snap,
                force_b_n=(0.0, 0.0, fz),
                torque_b_n_m=(tx, ty, tz),
                dt_s=dt_sub,
                motor_omega_rad_s=self._motor_omegas,
                motor_thrust_n=self._motor_thrusts,
                next_time_s=t_next,
            )
            y_next = tuple(float(v) for v in next_snap.to_ode_vector())

        if self.config.enable_ground_plane and y_next[2] < self.config.ground_z_m:
            y_next = (
                y_next[0],
                y_next[1],
                self.config.ground_z_m,
                0.0,
                0.0,
                max(0.0, y_next[5]),
                y_next[6],
                y_next[7],
                y_next[8],
                y_next[9],
                0.0,
                0.0,
                0.0,
            )
            events.append(
                SimEvent(
                    time_s=t_next,
                    event_type=SimEventType.GROUND_CONTACT,
                    message=f"Ground contact at z={self.config.ground_z_m:.3f} m.",
                )
            )

        self._y = y_next

    def _run_one_physics_tick(
        self,
        act: NDArray[np.float64] | None,
        *,
        rc_command: NormalizedRCCommand | None = None,
        armed: bool,
        failsafe_active: bool = False,
        events: list[SimEvent],
    ) -> tuple[int, int, int]:
        """Advance exactly one nominal physics tick `[t_start, t_end]` with exact event sub-stepping."""
        t_start = self.clock.time_s
        t_end = self.clock.advance(1)

        if failsafe_active and not self._failsafe_prev:
            self._failsafe_prev = True
            events.append(
                SimEvent(
                    time_s=t_start,
                    event_type=SimEventType.RC_FAILSAFE_ENTERED,
                    message="RC failsafe entered; FC cutting motors safely.",
                )
            )
        elif (not failsafe_active) and self._failsafe_prev:
            self._failsafe_prev = False
            events.append(
                SimEvent(
                    time_s=t_start,
                    event_type=SimEventType.RC_FAILSAFE_CLEARED,
                    message="RC failsafe cleared; valid RC link restored.",
                )
            )

        gyro_trig = self.scheduler.trigger("gyro")
        accel_trig = self.scheduler.trigger("accel")
        ctrl_trig = self.scheduler.trigger("controller")
        telem_trig = self.scheduler.trigger("telemetry")
        dt_ctrl = 1.0 / self.config.controller_hz

        ctrl_runs = 0
        gyro_runs = 0
        accel_runs = 0

        t_cur = t_start
        while True:
            # Fire gyro, accel, and controller at exact scheduled time t_cur (< t_end)
            if gyro_trig.should_fire(t_cur):
                gyro_trig.mark_fired()
                self.sensors.sample_gyro_raw((self._y[10], self._y[11], self._y[12]), t_cur)
                gyro_runs += 1

            if accel_trig.should_fire(t_cur):
                accel_trig.mark_fired()
                self._sample_accel_at(t_cur)
                accel_runs += 1

            if ctrl_trig.should_fire(t_cur):
                ctrl_trig.mark_fired()
                is_depleted = (
                    self._batt_tuple[0] <= 0.0
                    or self._batt_tuple[1] <= self.battery.config.min_terminal_voltage_v
                )
                if rc_command is not None:
                    ctrl_out = self.controller.step_rc_command(
                        rc_command,
                        self.sensors.gyro._last_reading,
                        armed=armed and (not is_depleted),
                        failsafe_active=failsafe_active,
                        dt_s=dt_ctrl,
                    )
                else:
                    assert act is not None
                    ctrl_out = self.controller.step_action_box(
                        act,
                        self.sensors.gyro._last_reading,
                        armed=armed and (not is_depleted),
                        failsafe_active=failsafe_active,
                        dt_s=dt_ctrl,
                    )
                self._last_ctrl_out = ctrl_out
                mc = ctrl_out.motor_commands
                self._held_motor_commands = (float(mc[0]), float(mc[1]), float(mc[2]), float(mc[3]))
                self._propulsion_dirty = True
                ctrl_runs += 1
                if ctrl_out.mixer.is_saturated:
                    events.append(
                        SimEvent(
                            time_s=t_cur,
                            event_type=SimEventType.MIXER_SATURATED,
                            message="Motor mixer reached saturation limit.",
                        )
                    )

            # Find earliest subsystem event strictly inside (t_cur, t_end)
            next_t = t_end
            g_due = gyro_trig.next_due_s
            if g_due < next_t - 1e-12:
                next_t = g_due
            a_due = accel_trig.next_due_s
            if a_due < next_t - 1e-12:
                next_t = a_due
            c_due = ctrl_trig.next_due_s
            if c_due < next_t - 1e-12:
                next_t = c_due

            dt_sub = next_t - t_cur
            if dt_sub > 1e-15:
                self._integrate_substep(dt_sub, next_t, events)
            t_cur = next_t

            if t_cur >= t_end - 1e-12:
                break

        # Sample gyro/accel due right on the t_end tick boundary so state & sensor timestamps align
        if gyro_trig.should_fire(t_end):
            gyro_trig.mark_fired()
            self.sensors.sample_gyro_raw((self._y[10], self._y[11], self._y[12]), t_end)
            gyro_runs += 1
        if accel_trig.should_fire(t_end):
            accel_trig.mark_fired()
            self._sample_accel_at(t_end)
            accel_runs += 1

        # Record telemetry frame at exact scheduled timestamp t_end
        if self.config.record_flight_log and telem_trig.should_fire(t_end):
            telem_trig.mark_fired()
            snap = self._materialize_state(t_end)
            self._state = snap
            obs = self.sensors.observation(snap)
            action_for_log = (
                act
                if act is not None
                else np.array(
                    [
                        rc_command.roll,
                        rc_command.pitch,
                        rc_command.yaw,
                        2.0 * rc_command.throttle - 1.0,
                    ],
                    dtype=np.float64,
                )
                if rc_command is not None
                else np.zeros(4, dtype=np.float64)
            )
            self.flight_log.record(
                FlightLogFrame.from_step(
                    state=snap,
                    sensor_obs=obs,
                    action_box=action_for_log,
                    ctrl_out=self._last_ctrl_out,
                )
            )

        return ctrl_runs, gyro_runs, accel_runs

    def step_physics(
        self,
        action: ArrayLike,
        *,
        armed: bool = True,
        failsafe_active: bool = False,
    ) -> ClosedLoopStepResult:
        """Advance simulation by exactly one nominal physics tick (`dt = 1 / physics_hz`)."""
        act = np.asarray(action, dtype=np.float64)
        if act.shape != (4,):
            raise ValueError(f"action must have shape (4,), got {act.shape}.")

        events: list[SimEvent] = []
        ctrl_runs, gyro_runs, accel_runs = self._run_one_physics_tick(
            act, armed=armed, failsafe_active=failsafe_active, events=events
        )
        self._state = self._materialize_state(self.clock.time_s)
        obs = self.sensors.observation(self._state)

        return ClosedLoopStepResult(
            state=self._state,
            sensor_observation=obs,
            privileged_state=self.sensors.privileged(self._state),
            controller_output=self._last_ctrl_out,
            events=tuple(events),
            physics_steps_run=1,
            controller_steps_run=ctrl_runs,
            gyro_samples_run=gyro_runs,
            accel_samples_run=accel_runs,
        )

    def step_rc_command(
        self,
        rc_command: NormalizedRCCommand,
        *,
        duration_s: float | None = None,
        armed: bool = True,
        failsafe_active: bool = False,
    ) -> ClosedLoopStepResult:
        """Hold a receiver-boundary `NormalizedRCCommand` across an update interval (Addendum V5)."""
        dt_window = (1.0 / self.config.rl_action_hz) if duration_s is None else float(duration_s)
        if dt_window <= 0.0:
            raise ValueError(f"duration_s must be positive, got {dt_window!r}.")

        n_phys = max(1, int(round(dt_window * self.config.physics_hz)))
        all_events: list[SimEvent] = []
        total_ctrl = 0
        total_gyro = 0
        total_accel = 0

        for _ in range(n_phys):
            c_r, g_r, a_r = self._run_one_physics_tick(
                None,
                rc_command=rc_command,
                armed=armed,
                failsafe_active=failsafe_active,
                events=all_events,
            )
            total_ctrl += c_r
            total_gyro += g_r
            total_accel += a_r

        self._state = self._materialize_state(self.clock.time_s)
        obs = self.sensors.observation(self._state)
        return ClosedLoopStepResult(
            state=self._state,
            sensor_observation=obs,
            privileged_state=self.sensors.privileged(self._state),
            controller_output=self._last_ctrl_out,
            events=tuple(all_events),
            physics_steps_run=n_phys,
            controller_steps_run=total_ctrl,
            gyro_samples_run=total_gyro,
            accel_samples_run=total_accel,
        )

    def step_action(
        self,
        action: ArrayLike,
        *,
        duration_s: float | None = None,
        armed: bool = True,
        failsafe_active: bool = False,
    ) -> ClosedLoopStepResult:
        """Hold `action` across an RL/manual control interval (nested multi-rate loop)."""
        act = np.asarray(action, dtype=np.float64)
        if act.shape != (4,):
            raise ValueError(f"action must have shape (4,), got {act.shape}.")

        dt_window = (1.0 / self.config.rl_action_hz) if duration_s is None else float(duration_s)
        if dt_window <= 0.0:
            raise ValueError(f"duration_s must be positive, got {dt_window!r}.")

        n_phys = max(1, int(round(dt_window * self.config.physics_hz)))
        all_events: list[SimEvent] = []
        total_ctrl = 0
        total_gyro = 0
        total_accel = 0

        for _ in range(n_phys):
            c_r, g_r, a_r = self._run_one_physics_tick(
                act,
                armed=armed,
                failsafe_active=failsafe_active,
                events=all_events,
            )
            total_ctrl += c_r
            total_gyro += g_r
            total_accel += a_r

        self._state = self._materialize_state(self.clock.time_s)
        obs = self.sensors.observation(self._state)
        return ClosedLoopStepResult(
            state=self._state,
            sensor_observation=obs,
            privileged_state=self.sensors.privileged(self._state),
            controller_output=self._last_ctrl_out,
            events=tuple(all_events),
            physics_steps_run=n_phys,
            controller_steps_run=total_ctrl,
            gyro_samples_run=total_gyro,
            accel_samples_run=total_accel,
        )
