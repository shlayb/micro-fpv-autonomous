"""Phase 4 tests for virtual gyro, accelerometer, estimator, and sensor seeding (PRD Section 30)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from air65sim.core.state import RigidBodyState
from air65sim.data.provenance import ProvenanceStatus
from air65sim.data.units import STANDARD_GRAVITY_M_S2
from air65sim.physics.quaternion import (
    quat_angular_error_rad,
    quat_from_euler_xyz,
)
from air65sim.sensors import (
    AccelerometerConfig,
    AttitudeEstimatorConfig,
    AxisNoiseModelConfig,
    ComplementaryAttitudeEstimator,
    GyroConfig,
    IMUSuiteConfig,
    SensorSuite,
    VirtualAccelerometer,
    VirtualGyroscope,
    compute_true_specific_force_body,
)


def test_gyro_bias_scale_noise_quantization_and_latency() -> None:
    cfg = GyroConfig(
        gyro_variant="BMI270",
        sample_rate_hz=3200.0,
        noise=AxisNoiseModelConfig(
            bias=(0.05, -0.02, 0.01),
            noise_std=(0.0, 0.0, 0.0),
            scale_error=(0.10, 0.0, -0.05),
            quantization_lsb=0.01,
            latency_samples=2,
        ),
    )
    assert cfg.noise.status == ProvenanceStatus.ESTIMATED
    gyro = VirtualGyroscope(cfg)
    gyro.reset(initial_omega_b=(0.0, 0.0, 0.0))

    # Feed a step to [1.0, 2.0, 4.0]: latency=2 delays step by 2 samples
    s_step = RigidBodyState.zeros(omega_b=(1.0, 2.0, 4.0), time_s=0.001)
    r1 = gyro.sample(s_step)
    r2 = gyro.sample(s_step)
    r3 = gyro.sample(s_step)
    assert np.allclose(r1, [0.0, 0.0, 0.0])
    assert np.allclose(r2, [0.0, 0.0, 0.0])
    # Expected: [1.10 + 0.05, 2.0 - 0.02, 3.80 + 0.01] = [1.15, 1.98, 3.81]
    assert np.allclose(r3, [1.15, 1.98, 3.81], atol=1e-12)

    # White-noise statistical check & deterministic seeding
    noisy_cfg = GyroConfig(
        noise=AxisNoiseModelConfig(
            bias=(0.1, -0.2, 0.3),
            noise_std=(0.05, 0.05, 0.05),
        )
    )
    g_a = VirtualGyroscope(noisy_cfg, rng=np.random.default_rng(99))
    g_b = VirtualGyroscope(noisy_cfg, rng=np.random.default_rng(99))
    s_zero = RigidBodyState.zeros()

    samples_a = np.array([g_a.sample(s_zero) for _ in range(4000)])
    samples_b = np.array([g_b.sample(s_zero) for _ in range(4000)])
    assert np.array_equal(samples_a, samples_b)
    assert np.allclose(np.mean(samples_a, axis=0), [0.1, -0.2, 0.3], atol=0.01)
    assert np.allclose(np.std(samples_a, axis=0), [0.05, 0.05, 0.05], atol=0.005)


def test_accelerometer_specific_force_conventions_and_lever_arm() -> None:
    # 1. Stationary hover level in ENU/FLU: specific force = [0, 0, +g]
    s_level = RigidBodyState.zeros()
    f_hover = compute_true_specific_force_body(s_level, linear_accel_w_m_s2=(0.0, 0.0, 0.0))
    assert np.allclose(f_hover, [0.0, 0.0, STANDARD_GRAVITY_M_S2], atol=1e-14)

    # 2. Pure free-fall (a_W = [0, 0, -g]): specific force = [0, 0, 0]
    f_ff = compute_true_specific_force_body(
        s_level, linear_accel_w_m_s2=(0.0, 0.0, -STANDARD_GRAVITY_M_S2)
    )
    assert np.allclose(f_ff, [0.0, 0.0, 0.0], atol=1e-14)

    # 3. Rolled +90 deg about +X (Left wing points World +Z Up): gravity reaction aligns with Body +Y
    s_rolled = RigidBodyState.zeros(quaternion_wb=quat_from_euler_xyz(0.5 * math.pi, 0.0, 0.0))
    f_rolled = compute_true_specific_force_body(s_rolled, linear_accel_w_m_s2=(0.0, 0.0, 0.0))
    assert np.allclose(f_rolled, [0.0, STANDARD_GRAVITY_M_S2, 0.0], atol=1e-13)

    # 4. Non-zero lever arm: spinning at omega=[0, 0, 10] with r=[0.01, 0, 0] -> centripetal [-1.0, 0, 0]
    s_spin = RigidBodyState.zeros(omega_b=(0.0, 0.0, 10.0))
    f_offset = compute_true_specific_force_body(
        s_spin,
        linear_accel_w_m_s2=(0.0, 0.0, -STANDARD_GRAVITY_M_S2),  # free-fall isolates lever arm
        angular_accel_b_rad_s2=(0.0, 0.0, 20.0),
        sensor_offset_body_m=(0.01, 0.0, 0.0),
    )
    # tangential = alpha x r = [0, 0.2, 0]; centripetal = omega x (omega x r) = [-1.0, 0, 0]
    assert np.allclose(f_offset, [-1.0, 0.2, 0.0], atol=1e-14)

    # VirtualAccelerometer preserves deterministic noise
    acc_cfg = AccelerometerConfig(noise=AxisNoiseModelConfig(noise_std=(0.02, 0.02, 0.02)))
    a1 = VirtualAccelerometer(acc_cfg, rng=np.random.default_rng(7))
    a2 = VirtualAccelerometer(acc_cfg, rng=np.random.default_rng(7))
    assert np.array_equal(
        a1.sample(s_level, linear_accel_w_m_s2=(0.0, 0.0, 0.0)),
        a2.sample(s_level, linear_accel_w_m_s2=(0.0, 0.0, 0.0)),
    )


def test_complementary_attitude_estimator_converges_and_gates_freefall() -> None:
    est = ComplementaryAttitudeEstimator(AttitudeEstimatorConfig(kp_accel=5.0))
    true_q = quat_from_euler_xyz(0.25, -0.20, 0.0)
    # Start estimator with a ~18 deg roll/pitch tilt error
    est.reset(quat_from_euler_xyz(0.0, 0.0, 0.0))

    true_state = RigidBodyState.zeros(quaternion_wb=true_q)
    spec_force = compute_true_specific_force_body(true_state, linear_accel_w_m_s2=(0.0, 0.0, 0.0))
    true_up_b = spec_force / np.linalg.norm(spec_force)

    def tilt_error_rad(q_wb: np.ndarray) -> float:
        from air65sim.physics.quaternion import quat_rotate_vector_inverse

        est_up_b = quat_rotate_vector_inverse(q_wb, (0.0, 0.0, 1.0))
        return float(math.acos(min(1.0, max(-1.0, float(np.dot(est_up_b, true_up_b))))))

    tilt_before = tilt_error_rad(est.quaternion_wb)
    for _ in range(1000):  # 1.0 s at 1 kHz (e^-5 = 0.0067 decay)
        est.update(gyro_rad_s=(0.0, 0.0, 0.0), accel_m_s2=spec_force, dt_s=0.001)
    tilt_after = tilt_error_rad(est.quaternion_wb)
    assert tilt_after < 0.01 * tilt_before
    assert tilt_after < 0.005

    # Free-fall (0 g accel) is gated out: zero gyro -> quaternion unchanged
    q_frozen = est.quaternion_wb
    est.update(gyro_rad_s=(0.0, 0.0, 0.0), accel_m_s2=(0.0, 0.0, 0.0), dt_s=0.01)
    assert quat_angular_error_rad(est.quaternion_wb, q_frozen) < 1e-15


def test_sensor_suite_separates_observation_from_privileged_state() -> None:
    suite = SensorSuite(IMUSuiteConfig(), seed=1234)
    state = RigidBodyState.zeros(position_w=(3.0, -4.0, 2.0), omega_b=(1.0, -0.5, 0.2))
    obs = suite.reset(state, seed=1234)
    priv = suite.privileged(state)

    # SensorObservation intentionally does NOT expose ground-truth world position
    assert not hasattr(obs, "position_w")
    assert not hasattr(obs, "velocity_w")
    assert np.allclose(priv.state.position_w, [3.0, -4.0, 2.0])
