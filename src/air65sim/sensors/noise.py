"""Configurable deterministic sensor imperfection primitives (Phase 4).

Provides bias, scale error, Gaussian white noise, uniform quantization, and
discrete sample-delay FIFO latency driven strictly by an explicit
`np.random.Generator` (never global RNG state) so sensor traces are reproducible.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from air65sim.data.provenance import ProvenanceStatus


@dataclass(frozen=True)
class AxisNoiseModelConfig:
    """Configurable 3-axis sensor noise, bias, scale, quantization, and latency parameters.

    All default values are provisional (`status = ProvenanceStatus.ESTIMATED`) until
    measured on the target physical Matrix 1S 5IN1 II gyro revision (PRD Section 39).
    """

    bias: tuple[float, float, float] = (0.0, 0.0, 0.0)
    noise_std: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale_error: tuple[float, float, float] = (0.0, 0.0, 0.0)  # fractional: 0.01 = +1%
    quantization_lsb: float = 0.0  # <= 0 disables quantization
    latency_samples: int = 0
    status: ProvenanceStatus = ProvenanceStatus.ESTIMATED
    notes: str = (
        "Provisional sensor noise/bias/latency parameters pending static and dynamic "
        "hardware IMU logging on the unit's specific gyro chip (PRD Section 39)."
    )

    def __post_init__(self) -> None:
        if any(s < 0.0 for s in self.noise_std):
            raise ValueError(f"noise_std entries must be non-negative, got {self.noise_std!r}.")
        if self.quantization_lsb < 0.0:
            raise ValueError(f"quantization_lsb must be non-negative, got {self.quantization_lsb!r}.")
        if self.latency_samples < 0:
            raise ValueError(f"latency_samples must be non-negative, got {self.latency_samples!r}.")


class ThreeAxisSensorChannel:
    """Applies scale, bias, Gaussian noise, quantization, and sample-delay latency."""

    def __init__(
        self,
        config: AxisNoiseModelConfig,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config
        self._rng = rng if rng is not None else np.random.default_rng(0)
        self._bias = np.array(config.bias, dtype=np.float64)
        self._noise_std = np.array(config.noise_std, dtype=np.float64)
        self._scale = 1.0 + np.array(config.scale_error, dtype=np.float64)
        self._has_noise: bool = bool(np.any(self._noise_std > 0.0))
        self._lsb: float = config.quantization_lsb
        self._latency: int = config.latency_samples
        self._scale_t = tuple(self._scale.tolist())
        self._bias_t = tuple(self._bias.tolist())
        self._std_t = tuple(self._noise_std.tolist())
        self._normals: list[float] = []  # pre-drawn unit normals, consumed from the end
        self._delay_line: deque[NDArray[np.float64]] = deque()

    def reset(
        self,
        initial_value: ArrayLike = (0.0, 0.0, 0.0),
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Clear latency buffer and optionally rebind RNG for deterministic resets."""
        if rng is not None:
            self._rng = rng
        self._normals = []
        self._delay_line.clear()
        init = np.array(initial_value, dtype=np.float64, copy=True)
        for _ in range(self._latency):
            self._delay_line.append(init.copy())

    def corrupt(self, true_vec3: ArrayLike) -> NDArray[np.float64]:
        """Apply imperfections and discrete FIFO latency to a true 3-vector measurement."""
        if len(true_vec3) != 3:  # type: ignore[arg-type]
            raise ValueError(f"Expected 3-vector, got length {len(true_vec3)}.")  # type: ignore[arg-type]

        v0, v1, v2 = true_vec3  # type: ignore[misc]
        s, b = self._scale_t, self._bias_t
        m0, m1, m2 = s[0] * v0 + b[0], s[1] * v1 + b[1], s[2] * v2 + b[2]
        if self._has_noise:
            n = self._normals
            if not n:
                # Block draws yield the same sample sequence as one draw per call.
                n = self._normals = self._rng.standard_normal(3 * 256)[::-1].tolist()
            std = self._std_t
            m0 += std[0] * n.pop()
            m1 += std[1] * n.pop()
            m2 += std[2] * n.pop()
        measured = np.array((m0, m1, m2), dtype=np.float64)

        if self._lsb > 0.0:
            measured = np.round(measured / self._lsb) * self._lsb

        if self._latency == 0:
            return measured

        self._delay_line.append(measured)
        if len(self._delay_line) > self._latency:
            return self._delay_line.popleft()
        return self._delay_line[0].copy()
