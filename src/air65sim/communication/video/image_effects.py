"""Deterministic image-domain analog FPV degradation effects (Addendum V6, §2.1 & §7).

Explicitly an image-domain visual approximation (static noise, brightness fluctuation,
horizontal interference tear bands, scanlines) — NOT a physical 5.8 GHz RF simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from air65sim.data.provenance import ProvenanceStatus


@dataclass(frozen=True)
class AnalogFPVEffectsConfig:
    """Configurable image-domain analog FPV noise & interference profile."""

    enabled: bool = False
    noise_level: float = 0.0  # [0, 1] -> Gaussian static std up to 50 uint8 levels
    brightness_variation: float = 0.0  # [0, 1] -> per-frame global brightness jitter
    interference_level: float = 0.0  # [0, 1] -> probability/intensity of horizontal static tear bands
    scanline_strength: float = 0.0  # [0, 1] -> alternating scanline darkening
    seed: int = 203
    status: ProvenanceStatus = ProvenanceStatus.DESIGN_CHOICE
    notes: str = (
        "Image-domain analog FPV visual degradation approximation (status='design_choice'); "
        "NOT a physical 5.8 GHz analog RF waveform model."
    )

    def __post_init__(self) -> None:
        for name, val in (
            ("noise_level", self.noise_level),
            ("brightness_variation", self.brightness_variation),
            ("interference_level", self.interference_level),
            ("scanline_strength", self.scanline_strength),
        ):
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0.0, 1.0], got {val!r}.")


class AnalogFPVEffectProcessor:
    """Applies deterministic image-domain analog FPV artifacts using an isolated RNG stream."""

    def __init__(self, config: AnalogFPVEffectsConfig | None = None) -> None:
        self.config = config or AnalogFPVEffectsConfig()
        self._rng = np.random.default_rng(self.config.seed)

    def reset(self, *, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(self.config.seed if seed is None else int(seed))

    def apply(self, image: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Return a new `(H, W, 3)` or `(H, W)` uint8 array with configured analog FPV effects."""
        if not self.config.enabled:
            return image.copy()

        out = image.astype(np.float32, copy=True)
        h = out.shape[0]

        if self.config.brightness_variation > 0.0:
            delta = float(self._rng.uniform(-1.0, 1.0)) * (40.0 * self.config.brightness_variation)
            out += delta

        if self.config.noise_level > 0.0:
            std = 50.0 * self.config.noise_level
            out += self._rng.normal(0.0, std, size=out.shape).astype(np.float32)

        if self.config.interference_level > 0.0:
            if float(self._rng.random()) < self.config.interference_level:
                band_h = max(1, int(round(h * (0.04 + 0.10 * self.config.interference_level))))
                y0 = int(self._rng.integers(0, max(1, h - band_h + 1)))
                static_band = self._rng.uniform(0.0, 255.0, size=out[y0 : y0 + band_h].shape).astype(np.float32)
                blend = min(0.85, 0.35 + 0.50 * self.config.interference_level)
                out[y0 : y0 + band_h] = (1.0 - blend) * out[y0 : y0 + band_h] + blend * static_band

        if self.config.scanline_strength > 0.0 and h >= 2:
            atten = 1.0 - 0.35 * self.config.scanline_strength
            out[1::2] *= atten

        return np.clip(np.round(out), 0.0, 255.0).astype(np.uint8)
