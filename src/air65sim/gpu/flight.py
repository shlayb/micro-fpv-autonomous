"""Batched port of the high-fidelity `SimulationCore` closed loop to one NVIDIA Warp kernel.

Every environment runs the same 10 kHz physics, 8 kHz gyro + attitude estimator, 4 kHz flight
controller, motor, battery, aerodynamics and ground-contact equations as `core/simulator.py`,
in float64. A whole policy step (500 physics ticks) is a single kernel launch, so the device is
never waiting for Python. The scalar simulator stays the reference implementation:
`tests/test_warp_flight.py` checks both against each other.

Sensor noise uses Warp's generator, so noisy runs agree statistically, not sample by sample.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np
import warp as wp
from numpy.typing import NDArray

from air65sim.controller.rates import ActualAxisRates
from air65sim.core.simulator import SimulationCore
from air65sim.gpu.device import run_sharded

wp.set_module_options({"enable_backward": False})

F = wp.float64
V3 = wp.vec3d
V4 = wp.vec4d
_Contacts = wp.types.matrix(shape=(9, 9), dtype=wp.float64)

ZERO = wp.constant(wp.float64(0.0))
HALF = wp.constant(wp.float64(0.5))
ONE = wp.constant(wp.float64(1.0))
TWO = wp.constant(wp.float64(2.0))
FOUR = wp.constant(wp.float64(4.0))


@wp.struct
class DroneState:
    """Everything one simulated drone carries between policy steps."""

    pos: V3
    vel: V3
    quat: V4  # w, x, y, z
    omega: V3
    rotor: V4
    motor_cmd: V4
    soc: F
    v_pol: F
    v_term: F
    current: F
    sag_time: F
    est_quat: V4
    gyro: V3
    accel: V3
    gyro_z1: V3
    gyro_z2: V3
    dterm: V3
    integral: V3
    prev_gyro: V3
    gust: V3
    has_prev_gyro: wp.int32
    saturated: wp.int32
    depleted: wp.int32
    rng: wp.uint32


@wp.struct
class DroneParams:
    """Per-drone physical parameters (these are what domain randomization changes)."""

    mass: F
    inv_mass: F
    inertia: wp.mat33d
    inertia_inv: wp.mat33d
    arm_x: V4  # motor positions relative to the center of gravity
    arm_y: V4
    tau_up: F
    tau_down: F
    rotor_inertia: F
    drag_linear: V3
    drag_quadratic: V3
    rate_damping: V3


@wp.struct
class RCCommand:
    """What the flight controller receives during one RC link tick."""

    rates: V3
    throttle: F
    p_scale: F
    d_scale: F
    armed: wp.int32


@wp.struct
class FlightModel:
    """Constants shared by all drones."""

    gravity: F
    density_ratio: F
    kq: F
    yaw_sign: V4
    mix_roll: V4
    mix_pitch: V4
    # Motors
    v_scale_min: F
    v_scale_max: F
    knot_cmd: wp.array(dtype=F)
    knots: wp.array(dtype=V4)  # omega^2, current, voltage, transient conductance
    curve_w2: wp.array(dtype=F)
    curve_t: wp.array(dtype=F)
    kt_low: F
    kt_high: F
    # Battery
    soc_knots: wp.array(dtype=F)
    ocv_knots: wp.array(dtype=F)
    capacity_c: F
    r0: F
    r1: F
    rc_time: F
    v_min: F
    depletion_hold: F
    # Aerodynamics
    rotor_scale_sq: F
    prop_radius: F
    ge_max: F
    ge_cutoff: F
    wind: V3
    gust_std: F
    gust_time: F
    # Controller
    dt_ctrl: F
    kp: V3
    ki: V3
    kd: V3
    axis_limit: V3
    i_limit: V3
    i_min_throttle: F
    freeze_on_saturation: wp.int32
    airmode: wp.int32
    idle: F
    max_cmd: F
    b0: F
    b1: F
    b2: F
    a1: F
    a2: F
    dterm_alpha: F
    # Sensors and estimator
    dt_gyro: F
    gyro_std: V3
    gyro_bias: V3
    gyro_scale: V3
    accel_std: V3
    accel_bias: V3
    accel_scale: V3
    est_kp: F
    est_min_g: F
    est_max_g: F
    est_max_omega_sq: F
    # Ground contact
    friction: F
    restitution: F
    restitution_min_speed: F
    skid: F
    rim_height: F
    canopy_height: F
    reach: F
    iterations: wp.int32


# --------------------------------------------------------------------------- rotation helpers


@wp.func
def _rotation(q: V4) -> wp.mat33d:
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]
    s = TWO / wp.dot(q, q)
    return wp.mat33d(
        ONE - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y),
        s * (x * y + w * z), ONE - s * (x * x + z * z), s * (y * z - w * x),
        s * (x * z - w * y), s * (y * z + w * x), ONE - s * (x * x + y * y),
    )  # fmt: skip


@wp.func
def _quat_rate(q: V4, w: V3) -> V4:
    return V4(
        HALF * (-q[1] * w[0] - q[2] * w[1] - q[3] * w[2]),
        HALF * (q[0] * w[0] + q[2] * w[2] - q[3] * w[1]),
        HALF * (q[0] * w[1] - q[1] * w[2] + q[3] * w[0]),
        HALF * (q[0] * w[2] + q[1] * w[1] - q[2] * w[0]),
    )


# --------------------------------------------------------------------------- propulsion


@wp.func
def _thrust(m: FlightModel, omega: F) -> F:
    if omega <= ZERO:
        return ZERO
    w2 = omega * omega
    n = m.curve_w2.shape[0]
    if w2 <= m.curve_w2[0]:
        return m.kt_low * w2
    if w2 >= m.curve_w2[n - 1]:
        return m.kt_high * w2
    for i in range(n - 1):
        if w2 <= m.curve_w2[i + 1]:
            frac = (w2 - m.curve_w2[i]) / (m.curve_w2[i + 1] - m.curve_w2[i])
            return m.curve_t[i] + frac * (m.curve_t[i + 1] - m.curve_t[i])
    return m.kt_high * w2


@wp.func
def _operating_point(m: FlightModel, command: F) -> V4:
    """`(steady speed, current, voltage, transient conductance)` at a motor command."""
    n = m.knot_cmd.shape[0]
    i = wp.int32(1)
    while i < n - 1 and command > m.knot_cmd[i]:
        i = i + 1
    frac = wp.min(ONE, (command - m.knot_cmd[i - 1]) / (m.knot_cmd[i] - m.knot_cmd[i - 1]))
    lo = m.knots[i - 1]
    hi = m.knots[i]
    mixed = lo + (hi - lo) * frac
    speed = wp.sqrt(mixed[0])
    if i == 1:
        speed = frac * wp.sqrt(hi[0])
    return V4(speed, mixed[1], mixed[2], mixed[3])


@wp.func
def _ocv(m: FlightModel, soc: F) -> F:
    n = m.soc_knots.shape[0]
    if soc <= m.soc_knots[0]:
        return m.ocv_knots[0]
    for j in range(n - 1):
        i = n - 1 - j
        lo = m.soc_knots[i - 1]
        if soc >= lo:
            frac = wp.min(ONE, (soc - lo) / (m.soc_knots[i] - lo))
            return m.ocv_knots[i - 1] + frac * (m.ocv_knots[i] - m.ocv_knots[i - 1])
    return m.ocv_knots[0]


# --------------------------------------------------------------------------- rigid body


@wp.func
def _aero_force(m: FlightModel, p: DroneParams, vb: V3, up_z: F, z: F, thrust: F) -> V3:
    rotor = ZERO
    if thrust > ZERO:
        rotor = wp.sqrt(thrust * m.rotor_scale_sq)
    speed = wp.length(vb)
    force = -wp.cw_mul(p.drag_linear * rotor + p.drag_quadratic * speed, vb)
    if z < m.ge_cutoff and up_z > ZERO and thrust > ZERO:
        ratio = m.prop_radius / (FOUR * wp.max(z, F(0.75) * m.prop_radius))
        gain = wp.min(m.ge_max, ONE / (ONE - ratio * ratio)) - ONE
        fade_start = F(0.65) * m.ge_cutoff
        if z > fade_start:
            t = (z - fade_start) / (m.ge_cutoff - fade_start)
            gain = gain * (ONE - t * t * (F(3.0) - TWO * t))
        force = force + V3(ZERO, ZERO, gain * up_z * thrust)
    return force


@wp.func
def _aero_torque(m: FlightModel, p: DroneParams, omega: V3, thrust: F) -> V3:
    if thrust <= ZERO:
        return V3(ZERO, ZERO, ZERO)
    return -wp.cw_mul(p.rate_damping, omega) * wp.sqrt(thrust * m.rotor_scale_sq)


@wp.func
def _linear_accel(
    m: FlightModel, p: DroneParams, wind: V3, z: F, vel: V3, q: V4, thrust: F
) -> V3:
    rot = _rotation(q)
    vb = wp.transpose(rot) @ (vel - wind)
    force = _aero_force(m, p, vb, rot[2, 2], z, thrust) + V3(ZERO, ZERO, thrust)
    return (rot @ force) * p.inv_mass - V3(ZERO, ZERO, m.gravity)


@wp.func
def _angular_accel(m: FlightModel, p: DroneParams, omega: V3, torque: V3, thrust: F, h: F) -> V3:
    momentum = p.inertia @ omega + V3(ZERO, ZERO, h)
    total = torque + _aero_torque(m, p, omega, thrust)
    return p.inertia_inv @ (total - wp.cross(omega, momentum))


# --------------------------------------------------------------------------- ground contact


@wp.func
def _contact_point(m: FlightModel, i: wp.int32) -> V3:
    if i == 8:
        return V3(ZERO, ZERO, m.canopy_height)
    k = i % 4
    x = m.skid
    y = m.skid
    if k >= 2:
        x = -m.skid
    if k % 2 == 1:
        y = -m.skid
    z = ZERO
    if i >= 4:
        z = m.rim_height
    return V3(x, y, z)


@wp.func
def _is_static(
    m: FlightModel, p: DroneParams, z: F, vel: V3, q: V4, omega: V3, force: V3, torque: V3
) -> wp.bool:
    if z > F(1.0e-4):
        return False
    if wp.max(wp.abs(vel)) > F(0.01) or wp.max(wp.abs(omega)) > F(0.3):
        return False
    if ONE - TWO * (q[1] * q[1] + q[2] * q[2]) < F(0.99995):
        return False
    normal = p.mass * m.gravity - force[2]
    if normal <= ZERO:
        return False
    lever = normal * m.skid
    slide = wp.sqrt(force[0] * force[0] + force[1] * force[1])
    twist = wp.abs(torque[2]) / (m.skid * wp.sqrt(TWO))
    return (
        wp.abs(torque[0]) <= lever
        and wp.abs(torque[1]) <= lever
        and slide + twist <= m.friction * normal
    )


@wp.func
def _inverse_mass(p: DroneParams, r: V3, d: V3) -> F:
    lever = wp.cross(r, d)
    return p.inv_mass + wp.dot(lever, p.inertia_inv @ lever)


@wp.func
def _lowest_point(m: FlightModel, z: F, normal: V3) -> F:
    lowest = z + wp.dot(normal, _contact_point(m, 0))
    for i in range(1, 9):
        lowest = wp.min(lowest, z + wp.dot(normal, _contact_point(m, i)))
    return lowest


@wp.func
def _resolve_contact(
    m: FlightModel, p: DroneParams, z: F, vel: V3, q: V4, omega: V3
) -> wp.spatial_vectord:
    """Post-impact `(world velocity, body rates)` from sequential impulses on the floor."""
    x = q[1]
    y = q[2]
    zq = q[3]
    w = q[0]
    rot = wp.mat33d(
        ONE - TWO * (y * y + zq * zq), TWO * (x * y - w * zq), TWO * (x * zq + w * y),
        TWO * (x * y + w * zq), ONE - TWO * (x * x + zq * zq), TWO * (y * zq - w * x),
        TWO * (x * zq - w * y), TWO * (y * zq + w * x), ONE - TWO * (x * x + y * y),
    )  # fmt: skip
    normal = V3(rot[2, 0], rot[2, 1], rot[2, 2])
    u = wp.transpose(rot) @ vel
    rate = V3(omega[0], omega[1], omega[2])

    # Rows: point xyz, 1 / normal inverse mass, target speed, normal impulse, friction xyz
    con = _Contacts()
    count = wp.int32(0)
    for i in range(9):
        r = _contact_point(m, i)
        if z + wp.dot(normal, r) > F(2.0e-5):
            continue
        vn = wp.dot(u + wp.cross(rate, r), normal)
        bounce = ZERO
        if vn < -m.restitution_min_speed:
            bounce = -m.restitution * vn
        con[count, 0] = r[0]
        con[count, 1] = r[1]
        con[count, 2] = r[2]
        con[count, 3] = ONE / _inverse_mass(p, r, normal)
        con[count, 4] = bounce
        con[count, 5] = ZERO
        con[count, 6] = ZERO
        con[count, 7] = ZERO
        con[count, 8] = ZERO
        count = count + 1

    for _ in range(m.iterations):
        for i in range(count):
            r = V3(con[i, 0], con[i, 1], con[i, 2])
            c = u + wp.cross(rate, r)
            vn = wp.dot(c, normal)
            total = wp.max(ZERO, con[i, 5] + (con[i, 4] - vn) * con[i, 3])
            impulse = normal * (total - con[i, 5])
            con[i, 5] = total
            slip = c - normal * vn
            speed = wp.length(slip)
            if speed > F(1.0e-12):
                k_t = _inverse_mass(p, r, slip / speed)
                old = V3(con[i, 6], con[i, 7], con[i, 8])
                fric = old - slip / k_t
                mag = wp.length(fric)
                if mag > m.friction * total:
                    fric = fric * (m.friction * total / mag)
                impulse = impulse + fric - old
                con[i, 6] = fric[0]
                con[i, 7] = fric[1]
                con[i, 8] = fric[2]
            u = u + impulse * p.inv_mass
            rate = rate + p.inertia_inv @ wp.cross(r, impulse)

    v = rot @ u
    return wp.spatial_vectord(v[0], v[1], v[2], rate[0], rate[1], rate[2])


# --------------------------------------------------------------------------- sensors


@wp.func
def _update_estimator(m: FlightModel, q: V4, gyro: V3, accel: V3) -> V4:
    o = gyro
    norm = wp.length(accel)
    g_ratio = norm / m.gravity
    if (
        m.est_kp > ZERO
        and g_ratio >= m.est_min_g
        and g_ratio <= m.est_max_g
        and wp.dot(gyro, gyro) <= m.est_max_omega_sq
    ):
        up = V3(
            TWO * (q[1] * q[3] - q[0] * q[2]),
            TWO * (q[2] * q[3] + q[0] * q[1]),
            ONE - TWO * (q[1] * q[1] + q[2] * q[2]),
        )
        o = o + wp.cross(accel / norm, up) * m.est_kp
    return wp.normalize(q + _quat_rate(q, o) * m.dt_gyro)


# --------------------------------------------------------------------------- main kernel


@wp.kernel
def _advance(
    m: FlightModel,
    params: wp.array(dtype=DroneParams),
    commands: wp.array(dtype=RCCommand, ndim=2),
    sched_dt: wp.array(dtype=F),
    sched_ctrl: wp.array(dtype=wp.int32),
    sched_gyro: wp.array(dtype=wp.int32),
    sched_accel: wp.array(dtype=wp.int32),
    substeps_per_command: wp.int32,
    states: wp.array(dtype=DroneState),
):
    env = wp.tid()
    s = states[env]
    p = params[env]

    pos = s.pos
    vel = s.vel
    quat = s.quat
    omega = s.omega
    rotor = s.rotor
    motor_cmd = s.motor_cmd
    soc = s.soc
    v_pol = s.v_pol
    v_term = s.v_term
    current = s.current
    sag_time = s.sag_time
    est_quat = s.est_quat
    gyro = s.gyro
    accel = s.accel
    gyro_z1 = s.gyro_z1
    gyro_z2 = s.gyro_z2
    dterm = s.dterm
    integral = s.integral
    prev_gyro = s.prev_gyro
    gust = s.gust
    has_prev_gyro = s.has_prev_gyro
    saturated = s.saturated
    depleted = s.depleted
    rng = s.rng

    points = wp.mat44d()
    for i in range(4):
        points[i] = _operating_point(m, motor_cmd[i])

    n_commands = commands.shape[1]
    for step in range(n_commands * substeps_per_command):
        k = step % substeps_per_command

        # ---- flight controller
        if sched_ctrl[k] != 0:
            cmd = commands[env, step // substeps_per_command]
            filtered = gyro * m.b0 + gyro_z1
            gyro_z1 = gyro * m.b1 - filtered * m.a1 + gyro_z2
            gyro_z2 = gyro * m.b2 - filtered * m.a2
            if cmd.armed == 0 or depleted != 0:
                integral = V3(ZERO, ZERO, ZERO)
                saturated = 0
                motor_cmd = V4(ZERO, ZERO, ZERO, ZERO)
            else:
                err = cmd.rates - filtered
                if m.airmode != 0 or cmd.throttle >= m.i_min_throttle:
                    for a in range(3):
                        delta = m.ki[a] * err[a] * m.dt_ctrl
                        if (
                            saturated != 0
                            and m.freeze_on_saturation != 0
                            and integral[a] * delta > ZERO
                        ):
                            continue
                        integral[a] = wp.clamp(integral[a] + delta, -m.i_limit[a], m.i_limit[a])
                raw_d = V3(ZERO, ZERO, ZERO)
                if has_prev_gyro != 0:
                    raw_d = (filtered - prev_gyro) / m.dt_ctrl
                dterm = dterm + (raw_d - dterm) * m.dterm_alpha
                axis = (
                    wp.cw_mul(m.kp, err) * cmd.p_scale
                    + integral
                    - wp.cw_mul(m.kd, dterm) * cmd.d_scale
                )
                axis = wp.max(wp.min(axis, m.axis_limit), -m.axis_limit)

                # Motor mixer with airmode desaturation
                thr = wp.clamp(cmd.throttle, m.idle, m.max_cmd)
                diff = m.mix_roll * axis[0] + m.mix_pitch * axis[1] + m.yaw_sign * axis[2]
                out = V4(thr, thr, thr, thr) + diff
                lo = wp.min(out)
                hi = wp.max(out)
                saturated = 0
                if hi > m.max_cmd or lo < m.idle:
                    saturated = 1
                    if m.airmode != 0:
                        span = m.max_cmd - m.idle
                        if hi - lo > span:
                            out = V4(thr, thr, thr, thr) + diff * (span / (hi - lo))
                            lo = wp.min(out)
                            hi = wp.max(out)
                        shift = ZERO
                        if hi > m.max_cmd:
                            shift = m.max_cmd - hi
                        elif lo < m.idle:
                            shift = m.idle - lo
                        out = out + V4(shift, shift, shift, shift)
                for i in range(4):
                    motor_cmd[i] = wp.clamp(out[i], m.idle, m.max_cmd)
            prev_gyro = filtered
            has_prev_gyro = 1
            for i in range(4):
                points[i] = _operating_point(m, motor_cmd[i])

        dt = sched_dt[k]

        # ---- motors and battery
        alpha_up = ONE - wp.exp(-dt / p.tau_up)
        alpha_down = ONE - wp.exp(-dt / p.tau_down)
        thrusts = V4()
        rotor_dot = V4()
        total_i = ZERO
        slope = ZERO
        for i in range(4):
            point = points[i]
            ratio = v_term / point[2]
            sensitivity = ONE / point[2]
            if ratio < m.v_scale_min:
                ratio = m.v_scale_min
                sensitivity = ZERO
            elif ratio > m.v_scale_max:
                ratio = m.v_scale_max
                sensitivity = ZERO
            target = point[0] * ratio
            alpha = alpha_down
            if target >= rotor[i]:
                alpha = alpha_up
            delta = alpha * (target - rotor[i])
            rotor[i] = rotor[i] + delta
            rotor_dot[i] = delta / dt
            thrusts[i] = m.density_ratio * _thrust(m, rotor[i])
            amps = point[1] * ratio * ratio + point[3] * (target - rotor[i])
            if amps > ZERO:
                total_i = total_i + amps
                slope = slope + sensitivity * (TWO * point[1] * ratio + point[3] * point[0])
        emf = _ocv(m, soc) - v_pol
        current = wp.max(ZERO, (total_i + slope * (emf - v_term)) / (ONE + slope * m.r0))

        fz = thrusts[0] + thrusts[1] + thrusts[2] + thrusts[3]
        torque = V3(
            wp.dot(p.arm_y, thrusts),
            -wp.dot(p.arm_x, thrusts),
            m.kq * wp.dot(m.yaw_sign, wp.cw_mul(rotor, rotor))
            + p.rotor_inertia * wp.dot(m.yaw_sign, rotor_dot),
        )
        h = -p.rotor_inertia * wp.dot(m.yaw_sign, rotor)

        soc = wp.clamp(soc - current * dt / m.capacity_c, ZERO, ONE)
        if m.r1 > ZERO:
            decay = wp.exp(-dt / m.rc_time)
            v_pol = v_pol * decay + current * m.r1 * (ONE - decay)
        v_term = wp.max(m.v_min, _ocv(m, soc) - v_pol - current * m.r0)
        if v_term <= m.v_min:
            sag_time = sag_time + dt
        else:
            sag_time = ZERO
        if soc <= ZERO or sag_time >= m.depletion_hold:
            depleted = 1

        if m.gust_std > ZERO:
            keep = wp.exp(-dt / m.gust_time)
            kick = m.gust_std * wp.sqrt(ONE - keep * keep)
            gust = gust * keep + V3(F(wp.randn(rng)), F(wp.randn(rng)), F(wp.randn(rng))) * kick
        wind = m.wind + gust

        # ---- rigid body
        grounded = False
        touched = False
        impact_accel = V3(ZERO, ZERO, ZERO)
        if pos[2] <= F(1.0e-4):
            rot = _rotation(quat)
            vb = wp.transpose(rot) @ (vel - wind)
            force = _aero_force(m, p, vb, rot[2, 2], pos[2], fz) + V3(ZERO, ZERO, fz)
            moment = torque + _aero_torque(m, p, omega, fz)
            grounded = _is_static(m, p, pos[2], vel, quat, omega, force, moment)
        if grounded:
            n = wp.sqrt(quat[0] * quat[0] + quat[3] * quat[3])
            pos = V3(pos[0], pos[1], ZERO)
            vel = V3(ZERO, ZERO, ZERO)
            quat = V4(quat[0] / n, ZERO, ZERO, quat[3] / n)
            omega = V3(ZERO, ZERO, ZERO)
        else:
            hd = HALF * dt
            a1 = _linear_accel(m, p, wind, pos[2], vel, quat, fz)
            q1 = _quat_rate(quat, omega) / wp.length(quat)
            w1 = _angular_accel(m, p, omega, torque, fz, h)

            v2 = vel + a1 * hd
            quat2 = quat + q1 * hd
            o2 = omega + w1 * hd
            a2 = _linear_accel(m, p, wind, pos[2] + hd * vel[2], v2, quat2, fz)
            q2 = _quat_rate(quat2, o2) / wp.length(quat2)
            w2 = _angular_accel(m, p, o2, torque, fz, h)

            v3 = vel + a2 * hd
            quat3 = quat + q2 * hd
            o3 = omega + w2 * hd
            a3 = _linear_accel(m, p, wind, pos[2] + hd * v2[2], v3, quat3, fz)
            q3 = _quat_rate(quat3, o3) / wp.length(quat3)
            w3 = _angular_accel(m, p, o3, torque, fz, h)

            v4 = vel + a3 * dt
            quat4 = quat + q3 * dt
            o4 = omega + w3 * dt
            a4 = _linear_accel(m, p, wind, pos[2] + dt * v3[2], v4, quat4, fz)
            q4 = _quat_rate(quat4, o4) / wp.length(quat4)
            w4 = _angular_accel(m, p, o4, torque, fz, h)

            c = dt / F(6.0)
            near_ground = pos[2] < F(0.1)
            vel_before = vel
            pos = pos + (vel + (v2 + v3) * TWO + v4) * c
            vel = vel + (a1 + (a2 + a3) * TWO + a4) * c
            quat_new = wp.normalize(quat + (q1 + (q2 + q3) * TWO + q4) * c)
            if wp.dot(quat_new, quat) < ZERO:
                quat_new = -quat_new
            quat = quat_new
            omega = omega + (w1 + (w2 + w3) * TWO + w4) * c

            if near_ground and pos[2] <= m.reach:
                up = V3(
                    TWO * (quat[1] * quat[3] - quat[0] * quat[2]),
                    TWO * (quat[2] * quat[3] + quat[0] * quat[1]),
                    ONE - TWO * (quat[1] * quat[1] + quat[2] * quat[2]),
                )
                lowest = _lowest_point(m, pos[2], up)
                if lowest < ZERO:
                    after = _resolve_contact(m, p, pos[2], vel, quat, omega)
                    pos = V3(pos[0], pos[1], pos[2] - lowest)
                    vel = V3(after[0], after[1], after[2])
                    omega = V3(after[3], after[4], after[5])
                    impact_accel = (vel - vel_before) / dt
                    touched = True

        # ---- sensors sampled at the end of the substep
        if sched_gyro[k] != 0:
            noise = V3(F(wp.randn(rng)), F(wp.randn(rng)), F(wp.randn(rng)))
            gyro = wp.cw_mul(m.gyro_scale, omega) + m.gyro_bias + wp.cw_mul(m.gyro_std, noise)
            est_quat = _update_estimator(m, est_quat, gyro, accel)
        if sched_accel[k] != 0:
            rot = _rotation(quat)
            a_w = V3(ZERO, ZERO, ZERO)
            if touched:
                a_w = impact_accel
            elif not grounded:
                a_w = _linear_accel(m, p, wind, pos[2], vel, quat, fz)
            true_accel = wp.transpose(rot) @ (a_w + V3(ZERO, ZERO, m.gravity))
            noise = V3(F(wp.randn(rng)), F(wp.randn(rng)), F(wp.randn(rng)))
            accel = (
                wp.cw_mul(m.accel_scale, true_accel)
                + m.accel_bias
                + wp.cw_mul(m.accel_std, noise)
            )

    s.pos = pos
    s.vel = vel
    s.quat = quat
    s.omega = omega
    s.rotor = rotor
    s.motor_cmd = motor_cmd
    s.soc = soc
    s.v_pol = v_pol
    s.v_term = v_term
    s.current = current
    s.sag_time = sag_time
    s.est_quat = est_quat
    s.gyro = gyro
    s.accel = accel
    s.gyro_z1 = gyro_z1
    s.gyro_z2 = gyro_z2
    s.dterm = dterm
    s.integral = integral
    s.prev_gyro = prev_gyro
    s.gust = gust
    s.has_prev_gyro = has_prev_gyro
    s.saturated = saturated
    s.depleted = depleted
    s.rng = rng
    states[env] = s


# --------------------------------------------------------------------------- host side


def _event_schedule(period_s: Fraction, rates_hz: dict[str, float]) -> dict[str, NDArray[Any]]:
    """Substeps of one RC tick, split at every gyro, accelerometer and controller event.

    The controller fires at the start of a substep and the sensors at its end, which is the
    order `SimulationCore` uses at a shared timestamp.
    """
    grids: dict[str, set[Fraction]] = {}
    for name, rate in rates_hz.items():
        count = period_s * Fraction(rate)
        if count.denominator != 1 or count < 1:
            raise NotImplementedError(
                f"{name} rate {rate:g} Hz must be a multiple of the RC link rate."
            )
        grids[name] = {period_s * i / int(count) for i in range(int(count) + 1)}
    times = sorted(set().union(*grids.values()))
    return {
        "dt": np.array([float(b - a) for a, b in zip(times, times[1:])], dtype=np.float64),
        "ctrl": np.array([t in grids["controller"] for t in times[:-1]], dtype=np.int32),
        "gyro": np.array([t in grids["gyro"] for t in times[1:]], dtype=np.int32),
        "accel": np.array([t in grids["accelerometer"] for t in times[1:]], dtype=np.int32),
    }


def _require(condition: bool, what: str) -> None:
    if not condition:
        raise NotImplementedError(f"The Warp backend does not support {what}.")


class WarpFlightSim:
    """`n_envs` independent drones with the physics and flight controller of a `SimulationCore`.

    `reference` supplies every parameter and is not modified. `state` and `params` are NumPy
    structured arrays, one row per drone; edits to them reach the device on the next `step`.
    """

    def __init__(
        self,
        reference: SimulationCore,
        n_envs: int,
        *,
        device: str = "cpu",
        rc_rate_hz: float = 100.0,
        rc_ticks_per_step: int = 5,
    ) -> None:
        cfg = reference.config
        ctrl = cfg.controller
        filt = ctrl.filters
        gyro_noise = cfg.imu.gyro.noise
        accel_noise = cfg.imu.accelerometer.noise
        bank = reference.motor_bank
        aero = reference._fast_aero
        _require(bank is not None and aero is not None, "low-fidelity motor or aero physics")
        assert bank is not None and aero is not None
        _require(cfg.enable_ground_plane and cfg.ground_z_m == 0.0, "a floor other than z = 0")
        _require(
            filt.gyro_pt1_cutoff_hz <= 0.0
            and filt.gyro_notch_center_hz <= 0.0
            and filt.dterm_biquad_cutoff_hz <= 0.0,
            "gyro PT1, gyro notch or D-term biquad filters",
        )
        _require(
            not reference.controller._has_feedforward and bank.config.voltage_compensation,
            "feedforward or disabled motor voltage compensation",
        )
        _require(
            all(n.quantization_lsb <= 0.0 and n.latency_samples == 0 for n in (gyro_noise, accel_noise))
            and not any(cfg.imu.accelerometer.sensor_offset_body_m),
            "sensor quantization, latency or offset",
        )
        rates = (ctrl.rates.roll, ctrl.rates.pitch, ctrl.rates.yaw)
        _require(all(isinstance(r, ActualAxisRates) for r in rates), "legacy rate curves")
        self._rates = rates
        self._tpa = ctrl.tpa

        self.reference = reference
        self.n_envs = int(n_envs)
        self.device = device
        self.rc_ticks_per_step = int(rc_ticks_per_step)
        sched = _event_schedule(
            1 / Fraction(rc_rate_hz),
            {
                "physics": cfg.physics_hz,
                "gyro": cfg.imu.gyro.sample_rate_hz,
                "accelerometer": cfg.imu.accelerometer.sample_rate_hz,
                "controller": cfg.controller_hz,
            },
        )
        self._substeps = len(sched["dt"])
        self._schedule = [
            wp.array(sched["dt"], dtype=wp.float64, device=device),
            *(wp.array(sched[k], dtype=wp.int32, device=device) for k in ("ctrl", "gyro", "accel")),
        ]
        self._model = self._build_model(bank, aero)
        self.params = np.zeros(self.n_envs, dtype=DroneParams.numpy_dtype())
        self.set_params(slice(None), reference)
        self.state = np.zeros(self.n_envs, dtype=DroneState.numpy_dtype())
        self._params_wp = wp.zeros(self.n_envs, dtype=DroneParams, device=device)
        self._state_wp = wp.zeros(self.n_envs, dtype=DroneState, device=device)
        self._commands = np.zeros(
            (self.n_envs, self.rc_ticks_per_step), dtype=RCCommand.numpy_dtype()
        )
        self._params_dirty = True

    def _build_model(self, bank: Any, aero: Any) -> FlightModel:
        ref, cfg, device = self.reference, self.reference.config, self.device
        ctrl, batt, contact = cfg.controller, cfg.battery, cfg.ground_contact

        def table(values: Any, dtype: Any = wp.float64) -> wp.array:
            return wp.array(np.asarray(values, dtype=np.float64), dtype=dtype, device=device)

        m = FlightModel()
        m.gravity = cfg.gravity_m_s2
        m.density_ratio = ref._density_ratio
        m.kq = ref._kq_val
        mix = ref.controller._mixer.mix_matrix
        m.mix_roll, m.mix_pitch, m.yaw_sign = (V4(*mix[:, i].tolist()) for i in range(3))

        m.v_scale_min, m.v_scale_max = bank.config.min_voltage_scale, bank.config.max_voltage_scale
        m.knot_cmd, m.knots = table(bank._knot_cmd), table(bank._knots, wp.vec4d)
        m.curve_w2, m.curve_t = table(bank._curve_w2), table(bank._curve_t)
        m.kt_low, m.kt_high = bank._kt_low, bank._kt_high

        m.soc_knots, m.ocv_knots = table(batt.soc_knots), table(batt.ocv_knots_v)
        m.capacity_c = ref.battery._capacity_coulombs
        m.r0, m.r1, m.rc_time = batt.r0_ohm, batt.r1_ohm, max(batt.r1_ohm * batt.c1_f, 1e-12)
        m.v_min, m.depletion_hold = batt.min_terminal_voltage_v, cfg.depletion_hold_s

        a = cfg.aerodynamics
        m.rotor_scale_sq = aero._rotor_scale_sq
        m.prop_radius, m.ge_max = a.prop_radius_m, a.ground_effect_max_multiplier
        m.ge_cutoff = a.ground_effect_cutoff_z_m if a.enable_ground_effect else -math.inf
        m.wind = V3(*cfg.atmosphere.wind_w_m_s)
        m.gust_std, m.gust_time = cfg.atmosphere.gust_std_m_s, cfg.atmosphere.gust_time_constant_s

        m.dt_ctrl = 1.0 / cfg.controller_hz
        m.kp, m.ki, m.kd = V3(*ctrl.gains.kp), V3(*ctrl.gains.ki), V3(*ctrl.gains.kd)
        m.axis_limit, m.i_limit = V3(*ctrl.axis_output_limit), V3(*ctrl.anti_windup.i_limit)
        m.i_min_throttle = ctrl.anti_windup.min_throttle_for_i
        m.freeze_on_saturation = int(ctrl.anti_windup.freeze_on_saturation)
        m.airmode = int(ctrl.mixer.airmode)
        m.idle, m.max_cmd = ctrl.mixer.idle_command, ctrl.mixer.max_command
        m.b0, m.dterm_alpha = 1.0, 1.0
        for flt in ref.controller._gyro_filter._stages[0]:
            m.b0, m.b1, m.b2, m.a1, m.a2 = flt.b0, flt.b1, flt.b2, flt.a1, flt.a2  # type: ignore[attr-defined]
        for flt in ref.controller._dterm_filter._stages[0]:
            m.dterm_alpha = flt.alpha  # type: ignore[attr-defined]

        imu = cfg.imu
        m.dt_gyro = 1.0 / imu.gyro.sample_rate_hz
        for prefix, noise in (("gyro", imu.gyro.noise), ("accel", imu.accelerometer.noise)):
            setattr(m, f"{prefix}_std", V3(*noise.noise_std))
            setattr(m, f"{prefix}_bias", V3(*noise.bias))
            setattr(m, f"{prefix}_scale", V3(*(1.0 + v for v in noise.scale_error)))
        m.est_kp = imu.estimator.kp_accel
        m.est_min_g, m.est_max_g = imu.estimator.accel_gate_min_g, imu.estimator.accel_gate_max_g
        m.est_max_omega_sq = imu.estimator.max_omega_for_accel_rad_s**2

        m.friction, m.restitution = contact.friction_coeff, contact.restitution
        m.restitution_min_speed = contact.restitution_min_speed_m_s
        m.skid, m.rim_height = contact.skid_half_span_m, contact.duct_rim_height_m
        m.canopy_height, m.reach = contact.canopy_height_m, ref.contact.reach_m
        m.iterations = contact.solver_iterations
        return m

    # ----------------------------------------------------------------- parameters and state

    def set_params(self, index: Any, sim: SimulationCore) -> None:
        """Copy mass, inertia, CG, motor lag and drag of `sim` into the selected drones."""
        assert sim.motor_bank is not None and sim._fast_aero is not None
        aero, motor = sim._fast_aero, sim.motor_bank.config
        self.write_params(
            index,
            mass=sim.props.mass_kg,
            inertia=sim.props.inertia_kg_m2,
            cg_xy=sim.props.cg_body_m[:2],
            tau_up=motor.tau_up_s,
            tau_down=motor.tau_down_s,
            rotor_inertia=motor.rotor_inertia_kg_m2,
            drag_linear=(aero._kl0, aero._kl1, aero._kl2),
            drag_quadratic=(aero._kq0, aero._kq1, aero._kq2),
            rate_damping=(aero._kr0, aero._kr1, aero._kr2),
        )

    def write_params(
        self, index: Any, *, mass: float, inertia: Any, cg_xy: Any, **values: Any
    ) -> None:
        """Set the parameters of the drones in `index`; `values` are `DroneParams` fields."""
        row = self.params
        row["mass"][index] = mass
        row["inv_mass"][index] = 1.0 / mass
        row["inertia"][index] = inertia
        row["inertia_inv"][index] = np.linalg.inv(np.asarray(inertia, dtype=np.float64))
        slots = self.reference.motor_layout.slots
        row["arm_x"][index] = [float(s.position_body_m[0]) - float(cg_xy[0]) for s in slots]
        row["arm_y"][index] = [float(s.position_body_m[1]) - float(cg_xy[1]) for s in slots]
        for name, value in values.items():
            row[name][index] = value
        self._params_dirty = True

    def reset(
        self,
        env: int,
        *,
        position_w: Any,
        velocity_w: Any = (0.0, 0.0, 0.0),
        quaternion_wb: Any = (1.0, 0.0, 0.0, 0.0),
        omega_b: Any = (0.0, 0.0, 0.0),
        rotor_rad_s: float = 0.0,
        soc: float = 1.0,
        seed: int = 0,
    ) -> None:
        """Put one drone into a fresh start state, like `SimulationCore.reset`."""
        batt = self.reference.config.battery
        rng = np.random.default_rng(seed)
        row = np.zeros((), dtype=self.state.dtype)
        row["pos"], row["vel"], row["quat"] = position_w, velocity_w, quaternion_wb
        row["omega"], row["gyro"] = omega_b, omega_b
        row["rotor"] = max(0.0, rotor_rad_s)
        row["soc"] = soc
        ocv = float(np.interp(soc, batt.soc_knots, batt.ocv_knots_v))
        row["v_term"] = max(batt.min_terminal_voltage_v, ocv)
        quat = np.asarray(quaternion_wb, dtype=np.float64)
        row["est_quat"] = quat / np.linalg.norm(quat)
        # Gyro filter at rest on the initial rates
        rates = np.asarray(omega_b, dtype=np.float64)
        m = self._model
        row["gyro_z2"] = (float(m.b2) - float(m.a2)) * rates
        row["gyro_z1"] = (float(m.b1) - float(m.a1)) * rates + row["gyro_z2"]
        # First accelerometer sample: the drone is taken to be at rest at t = 0
        noise = self.reference.config.imu.accelerometer.noise
        w, x, y, z = row["est_quat"]
        up = np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])
        row["accel"] = (
            (1.0 + np.array(noise.scale_error)) * float(m.gravity) * up
            + np.array(noise.bias)
            + np.array(noise.noise_std) * rng.standard_normal(3)
        )
        row["gust"] = self.reference.config.atmosphere.gust_std_m_s * rng.standard_normal(3)
        row["rng"] = rng.integers(0, 2**32, dtype=np.uint32)
        self.state[env] = row

    # ----------------------------------------------------------------- stepping

    def set_commands(self, sticks: NDArray[np.float64], armed: NDArray[np.bool_]) -> None:
        """Set `(n_envs, rc_ticks, 4)` received sticks (throttle in [0, 1]) for the next step."""
        cmd = self._commands
        for axis, curve in enumerate(self._rates):
            x = np.clip(sticks[..., axis], -1.0, 1.0)
            ax = np.abs(x)
            center = curve.center_sensitivity_deg_s  # type: ignore[union-attr]
            span = curve.max_rate_deg_s - center  # type: ignore[union-attr]
            shape = ax * (ax**5 * curve.expo + ax * (1.0 - curve.expo))  # type: ignore[union-attr]
            cmd["rates"][..., axis] = np.radians(center * x + span * np.copysign(shape, x))
        throttle = sticks[..., 3]
        cmd["throttle"] = throttle
        factor = np.ones_like(throttle)
        if self._tpa.rate > 0.0:
            over = (np.clip(throttle, 0.0, 1.0) - self._tpa.breakpoint) / (1.0 - self._tpa.breakpoint)
            factor = np.maximum(0.05, 1.0 - self._tpa.rate * np.maximum(over, 0.0))
        cmd["d_scale"] = factor
        cmd["p_scale"] = factor if self._tpa.mode == "PD" else 1.0
        cmd["armed"] = armed

    def step(self) -> None:
        """Advance every drone by `rc_ticks_per_step` RC ticks and refresh `state`."""
        if self._params_dirty:
            self._params_wp.assign(self.params)
            self._params_dirty = False
        self._state_wp.assign(self.state)
        commands = wp.array(self._commands, dtype=RCCommand, device=self.device)

        def launch(rows: slice) -> None:
            wp.launch(
                _advance,
                dim=rows.stop - rows.start,
                inputs=[
                    self._model,
                    self._params_wp[rows],
                    commands[rows],
                    *self._schedule,
                    self._substeps,
                    self._state_wp[rows],
                ],
                device=self.device,
            )

        run_sharded(launch, self.n_envs, self.device)
        self.state = self._state_wp.numpy().copy()
