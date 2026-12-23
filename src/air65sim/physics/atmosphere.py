"""Ambient air model: moist-air density, steady wind, and correlated gust turbulence.

- Density follows the ideal-gas law for a dry-air / water-vapour mixture with the
  Tetens saturation-pressure equation. Agrees with CIPM-2007 to better than 0.1 % over
  0-40 degC near sea level.
- Rotor thrust, rotor torque, and drag all scale linearly with density at a given rotor
  speed, so the simulator applies one `density_ratio = rho / rho_ref`.
- `rho_ref` is ISA sea level (1.225 kg/m^3). The vendor thrust stand did not publish its
  ambient conditions, so treating the bench table as ISA is an ASSUMPTION worth up to
  about +-5 % of thrust.
- Gusts are a first-order Gauss-Markov process per World axis (Dryden longitudinal
  spectrum) with exact discretization: variance is independent of the physics timestep.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_R_DRY_J_KG_K = 287.055
_R_VAPOUR_J_KG_K = 461.495
_KELVIN_OFFSET = 273.15
_NORMAL_BUFFER = 1024 * 3


def air_density_kg_m3(
    temperature_c: float = 15.0,
    pressure_pa: float = 101_325.0,
    relative_humidity: float = 0.0,
) -> float:
    """Return moist-air density [kg/m^3] from temperature, static pressure, and humidity."""
    if temperature_c <= -_KELVIN_OFFSET or pressure_pa <= 0.0:
        raise ValueError("temperature_c must exceed absolute zero and pressure_pa must be positive.")
    if not (0.0 <= relative_humidity <= 1.0):
        raise ValueError(f"relative_humidity must be in [0, 1], got {relative_humidity!r}.")
    t_k = temperature_c + _KELVIN_OFFSET
    p_sat = 610.78 * math.exp(17.27 * temperature_c / (temperature_c + 237.3))
    p_vapour = min(relative_humidity * p_sat, pressure_pa)
    return (pressure_pa - p_vapour) / (_R_DRY_J_KG_K * t_k) + p_vapour / (_R_VAPOUR_J_KG_K * t_k)


RHO_ISA_SEA_LEVEL_KG_M3: float = air_density_kg_m3()


@dataclass(frozen=True)
class AtmosphereConfig:
    """Ambient conditions. Defaults are still ISA sea-level air (density ratio exactly 1)."""

    temperature_c: float = 15.0
    pressure_pa: float = 101_325.0
    relative_humidity: float = 0.0
    wind_w_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gust_std_m_s: float = 0.0
    gust_time_constant_s: float = 0.5

    def __post_init__(self) -> None:
        self.density_kg_m3  # validates thermodynamic inputs
        if len(self.wind_w_m_s) != 3 or not all(math.isfinite(v) for v in self.wind_w_m_s):
            raise ValueError(f"wind_w_m_s must be 3 finite values, got {self.wind_w_m_s!r}.")
        if self.gust_std_m_s < 0.0 or self.gust_time_constant_s <= 0.0:
            raise ValueError("gust_std_m_s must be >= 0 and gust_time_constant_s must be > 0.")

    @property
    def density_kg_m3(self) -> float:
        return air_density_kg_m3(self.temperature_c, self.pressure_pa, self.relative_humidity)

    @property
    def density_ratio(self) -> float:
        """Density relative to the ISA reference assumed for the vendor bench table."""
        return self.density_kg_m3 / RHO_ISA_SEA_LEVEL_KG_M3

    @property
    def is_still_air(self) -> bool:
        return self.gust_std_m_s == 0.0 and not any(self.wind_w_m_s)


class WindModel:
    """Deterministic, seedable World-ENU wind: steady mean plus Gauss-Markov gusts."""

    def __init__(self, config: AtmosphereConfig, *, seed: int = 0) -> None:
        self.config = config
        self._mean = tuple(float(v) for v in config.wind_w_m_s)
        self.reset(seed)

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng([int(seed), 0x57494E44])  # independent of IMU streams
        self._normals: list[float] = []
        std = self.config.gust_std_m_s
        # Start from the stationary distribution so there is no turbulence ramp-up transient.
        self._gust = tuple(std * v for v in self._rng.standard_normal(3).tolist())

    @property
    def velocity_w(self) -> tuple[float, float, float]:
        m, g = self._mean, self._gust
        return (m[0] + g[0], m[1] + g[1], m[2] + g[2])

    def step(self, dt_s: float) -> tuple[float, float, float]:
        """Advance gusts by `dt_s` and return the total wind velocity [m/s]."""
        std = self.config.gust_std_m_s
        if std > 0.0:
            if not self._normals:
                self._normals = self._rng.standard_normal(_NORMAL_BUFFER).tolist()
            a = math.exp(-dt_s / self.config.gust_time_constant_s)
            b = std * math.sqrt(1.0 - a * a)
            n = self._normals
            g = self._gust
            self._gust = (a * g[0] + b * n.pop(), a * g[1] + b * n.pop(), a * g[2] + b * n.pop())
        return self.velocity_w
