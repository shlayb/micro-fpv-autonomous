"""Configurable digital gyro and D-term filters (Phase 3).

Implements standard discrete-time filters inspired by Betaflight's filter chain:
- `PT1Filter`: 1st-order low-pass filter (`alpha = dt / (RC + dt)`).
- `BiquadLowpassFilter`: 2nd-order Butterworth low-pass (RBJ audio EQ cookbook).
- `BiquadNotchFilter`: 2nd-order notch filter parameterized by center freq `f0` and `Q`.
- `ThreeAxisFilterChain`: composable per-axis filter chain for `[p, q, r]` signals.

All filters support explicit `cutoff_hz <= 0` bypass, clean `reset()`, and work at
any configured `sample_rate_hz` (e.g., per-vehicle 4,000 Hz controller rate).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray


class ScalarFilter(Protocol):
    """Protocol for single-channel discrete-time filters."""

    def apply(self, x: float) -> float:
        """Process one scalar sample and return filtered output."""
        ...

    def reset(self, initial_value: float = 0.0) -> None:
        """Reset internal filter state."""
        ...


class PT1Filter:
    """First-order PT1 low-pass filter (`y[k] = y[k-1] + alpha * (x[k] - y[k-1])`)."""

    def __init__(self, cutoff_hz: float, sample_rate_hz: float) -> None:
        if sample_rate_hz <= 0.0:
            raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz!r}.")
        self.cutoff_hz = float(cutoff_hz)
        self.sample_rate_hz = float(sample_rate_hz)
        self.dt_s = 1.0 / self.sample_rate_hz

        if self.cutoff_hz <= 0.0:
            self.alpha = 1.0  # bypass
        else:
            rc = 1.0 / (2.0 * math.pi * self.cutoff_hz)
            self.alpha = self.dt_s / (rc + self.dt_s)

        self._state = 0.0

    def apply(self, x: float) -> float:
        val = float(x)
        if self.cutoff_hz <= 0.0:
            self._state = val
            return val
        self._state += self.alpha * (val - self._state)
        return self._state

    def reset(self, initial_value: float = 0.0) -> None:
        self._state = float(initial_value)


class _BiquadBase:
    """Direct Form II Transposed biquad filter base with unity DC initialization."""

    def __init__(
        self,
        b0: float,
        b1: float,
        b2: float,
        a1: float,
        a2: float,
        *,
        bypass: bool = False,
    ) -> None:
        self.b0 = b0
        self.b1 = b1
        self.b2 = b2
        self.a1 = a1
        self.a2 = a2
        self.bypass = bypass
        self._z1 = 0.0
        self._z2 = 0.0

    def apply(self, x: float) -> float:
        val = float(x)
        if self.bypass:
            return val
        y = self.b0 * val + self._z1
        self._z1 = self.b1 * val - self.a1 * y + self._z2
        self._z2 = self.b2 * val - self.a2 * y
        return y

    def reset(self, initial_value: float = 0.0) -> None:
        v = float(initial_value)
        if self.bypass or v == 0.0:
            self._z1 = 0.0
            self._z2 = 0.0
            return
        # Steady-state DF-II-T registers for constant input v (assuming unity DC gain)
        self._z2 = (self.b2 - self.a2) * v
        self._z1 = (self.b1 - self.a1) * v + self._z2


class BiquadLowpassFilter(_BiquadBase):
    """Second-order Butterworth low-pass biquad filter (`Q = 1 / sqrt(2)`)."""

    def __init__(
        self,
        cutoff_hz: float,
        sample_rate_hz: float,
        *,
        q: float = 1.0 / math.sqrt(2.0),
    ) -> None:
        if sample_rate_hz <= 0.0:
            raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz!r}.")
        if q <= 0.0:
            raise ValueError(f"q must be positive, got {q!r}.")

        self.cutoff_hz = float(cutoff_hz)
        self.sample_rate_hz = float(sample_rate_hz)
        self.q = float(q)

        if self.cutoff_hz <= 0.0:
            super().__init__(1.0, 0.0, 0.0, 0.0, 0.0, bypass=True)
            return

        if self.cutoff_hz >= 0.5 * self.sample_rate_hz:
            raise ValueError(
                f"cutoff_hz ({self.cutoff_hz}) must be strictly below Nyquist "
                f"({0.5 * self.sample_rate_hz})."
            )

        omega = 2.0 * math.pi * self.cutoff_hz / self.sample_rate_hz
        sn = math.sin(omega)
        cs = math.cos(omega)
        alpha = sn / (2.0 * self.q)

        b0 = 0.5 * (1.0 - cs)
        b1 = 1.0 - cs
        b2 = 0.5 * (1.0 - cs)
        a0 = 1.0 + alpha
        a1 = -2.0 * cs
        a2 = 1.0 - alpha

        super().__init__(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0, bypass=False)


class BiquadNotchFilter(_BiquadBase):
    """Second-order notch biquad filter centered at `center_hz` with quality factor `q`."""

    def __init__(
        self,
        center_hz: float,
        sample_rate_hz: float,
        *,
        q: float = 4.0,
    ) -> None:
        if sample_rate_hz <= 0.0:
            raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz!r}.")
        if q <= 0.0:
            raise ValueError(f"q must be positive, got {q!r}.")

        self.center_hz = float(center_hz)
        self.sample_rate_hz = float(sample_rate_hz)
        self.q = float(q)

        if self.center_hz <= 0.0:
            super().__init__(1.0, 0.0, 0.0, 0.0, 0.0, bypass=True)
            return

        if self.center_hz >= 0.5 * self.sample_rate_hz:
            raise ValueError(
                f"center_hz ({self.center_hz}) must be strictly below Nyquist "
                f"({0.5 * self.sample_rate_hz})."
            )

        omega = 2.0 * math.pi * self.center_hz / self.sample_rate_hz
        sn = math.sin(omega)
        cs = math.cos(omega)
        alpha = sn / (2.0 * self.q)

        a0 = 1.0 + alpha
        b0 = 1.0 / a0
        b1 = (-2.0 * cs) / a0
        b2 = 1.0 / a0
        a1 = (-2.0 * cs) / a0
        a2 = (1.0 - alpha) / a0

        super().__init__(b0, b1, b2, a1, a2, bypass=False)


class ThreeAxisFilterChain:
    """Applies an ordered sequence of independent scalar filters to each of `[x, y, z]`."""

    def __init__(self, stages_per_axis: tuple[list[ScalarFilter], list[ScalarFilter], list[ScalarFilter]]) -> None:
        if len(stages_per_axis) != 3:
            raise ValueError("stages_per_axis must contain exactly 3 axis filter lists.")
        self._stages = stages_per_axis

    @classmethod
    def from_cutoff_spec(
        cls,
        *,
        sample_rate_hz: float,
        pt1_cutoff_hz: float = 0.0,
        biquad_cutoff_hz: float = 0.0,
        notch_center_hz: float = 0.0,
        notch_q: float = 4.0,
    ) -> ThreeAxisFilterChain:
        """Build symmetric 3-axis filter chain from cutoff specifications."""
        axes: list[list[ScalarFilter]] = []
        for _ in range(3):
            chain: list[ScalarFilter] = []
            if pt1_cutoff_hz > 0.0:
                chain.append(PT1Filter(pt1_cutoff_hz, sample_rate_hz))
            if biquad_cutoff_hz > 0.0:
                chain.append(BiquadLowpassFilter(biquad_cutoff_hz, sample_rate_hz))
            if notch_center_hz > 0.0:
                chain.append(BiquadNotchFilter(notch_center_hz, sample_rate_hz, q=notch_q))
            axes.append(chain)
        return cls((axes[0], axes[1], axes[2]))

    def apply(self, vec3: ArrayLike) -> NDArray[np.float64]:
        arr = np.asarray(vec3, dtype=np.float64)
        if arr.shape != (3,):
            raise ValueError(f"Expected 3-vector, got shape {arr.shape}.")
        return np.array(self.apply_scalars(arr.tolist()), dtype=np.float64)

    def apply_scalars(self, vec3: Sequence[float]) -> list[float]:
        """Filter three plain floats (controller hot path, same arithmetic as `apply`)."""
        out = []
        for val, stages in zip(vec3, self._stages):
            for flt in stages:
                val = flt.apply(val)
            out.append(val)
        return out

    def reset(self, initial_vec3: ArrayLike = (0.0, 0.0, 0.0)) -> None:
        arr = np.asarray(initial_vec3, dtype=np.float64)
        if arr.shape != (3,):
            raise ValueError(f"Expected 3-vector, got shape {arr.shape}.")
        for i in range(3):
            for flt in self._stages[i]:
                flt.reset(float(arr[i]))
