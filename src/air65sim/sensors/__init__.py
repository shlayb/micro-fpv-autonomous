"""Virtual sensor suite package (Phases 4 & 5)."""

from air65sim.sensors.accelerometer import (
    AccelerometerConfig,
    VirtualAccelerometer,
    compute_true_specific_force_body,
)
from air65sim.sensors.camera import (
    CameraFrame,
    ColorOrder,
    FPVCameraConfig,
    FrameSource,
    VirtualFPVCamera,
)
from air65sim.sensors.estimator import AttitudeEstimatorConfig, ComplementaryAttitudeEstimator
from air65sim.sensors.gyro import GyroConfig, VirtualGyroscope
from air65sim.sensors.imu import (
    IMUSuiteConfig,
    PrivilegedState,
    SensorObservation,
    SensorSuite,
)
from air65sim.sensors.noise import AxisNoiseModelConfig, ThreeAxisSensorChannel

__all__ = [
    "AccelerometerConfig",
    "AttitudeEstimatorConfig",
    "AxisNoiseModelConfig",
    "CameraFrame",
    "ColorOrder",
    "ComplementaryAttitudeEstimator",
    "FPVCameraConfig",
    "FrameSource",
    "GyroConfig",
    "IMUSuiteConfig",
    "PrivilegedState",
    "SensorObservation",
    "SensorSuite",
    "ThreeAxisSensorChannel",
    "VirtualAccelerometer",
    "VirtualFPVCamera",
    "VirtualGyroscope",
    "compute_true_specific_force_body",
]
