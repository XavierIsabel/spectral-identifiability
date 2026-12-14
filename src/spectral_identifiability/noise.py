"""Pluggable noise models for spectra.

A *noise model* is any object with an ``apply(y, rng) -> ndarray`` method: it
takes a clean spectrum ``y`` and a NumPy random ``Generator`` and returns a
corrupted copy of the same shape. That tiny contract (the :class:`NoiseModel`
protocol) lets you drop noise onto *anything* on a grid -- a raw line shape, a
molar absorptivity, a total absorbance, or a reflectance curve -- and swap one
noise mechanism for another without touching the rest of the pipeline::

    from spectral_identifiability.lineshapes import gaussian
    from spectral_identifiability.noise import GaussianNoise, corrupt

    y = gaussian(x, 550, 25, amplitude=1.0)
    noisy = corrupt(y, GaussianNoise(sigma=0.02), seed=0)

Models compose with :class:`CompositeNoise` (e.g. shot noise *and* a baseline
drift). Passing a ``seed`` makes any run reproducible.

The point of having several mechanisms is that they degrade *identifiability*
differently: additive white noise hits every wavelength equally, proportional
noise scales with the signal (worst at the peaks), shot noise is heaviest where
the signal is large, and a baseline drift is a low-frequency systematic that a
linear unmixer can mistake for a broad component.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "NoiseModel",
    "GaussianNoise",
    "ProportionalNoise",
    "PoissonNoise",
    "BaselineDrift",
    "CompositeNoise",
    "as_rng",
    "corrupt",
    "floored_variance",
]

# Variances below this fraction of the largest one are raised to it, so that
# inverse-variance weights stay finite where the signal (and shot noise) is ~0.
VARIANCE_FLOOR_FRACTION = 1e-12


@runtime_checkable
class NoiseModel(Protocol):
    """Anything that can corrupt a spectrum given a random generator."""

    def apply(
        self, y: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        """Return a noisy copy of ``y`` (same shape)."""
        ...

    def variance(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Per-point noise variance as a function of the clean signal ``y``.

        This is what inverse-variance (maximum-likelihood) weighting needs: the
        optimal weight at each point is ``1 / variance(y)``. Models for which a
        diagonal variance is ill-defined (e.g. correlated baseline drift) raise
        ``NotImplementedError``.
        """
        ...


@dataclass
class GaussianNoise:
    """Additive white Gaussian noise: ``y -> y + N(0, sigma)``.

    Detector / read noise: independent at every grid point, signal-independent.
    """

    sigma: float

    def apply(
        self, y: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        y = np.asarray(y, dtype=np.float64)
        return y + rng.normal(0.0, self.sigma, size=y.shape)

    def variance(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        # Homoscedastic: same variance everywhere, independent of the signal.
        return np.full_like(np.asarray(y, dtype=np.float64), self.sigma**2)


@dataclass
class ProportionalNoise:
    """Multiplicative noise: ``y -> y * (1 + N(0, rel))``.

    Signal-dependent: the absolute spread grows with the signal, so it is worst
    at the peaks and vanishes on a zero baseline (gain / source fluctuation).
    """

    rel: float

    def apply(
        self, y: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        y = np.asarray(y, dtype=np.float64)
        return y * (1.0 + rng.normal(0.0, self.rel, size=y.shape))

    def variance(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        # Heteroscedastic: std scales with the signal, so var ~ (rel * y)^2.
        return (self.rel * np.asarray(y, dtype=np.float64)) ** 2


@dataclass
class PoissonNoise:
    """Shot noise. ``y`` is read as photon counts via ``counts = y * scale``.

    The counts are Poisson-sampled and rescaled back. Larger ``scale`` means
    more photons -> higher SNR (relative noise ~ ``1 / sqrt(y * scale)``).
    Negative inputs are clipped to zero before sampling.
    """

    scale: float

    def apply(
        self, y: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        y = np.asarray(y, dtype=np.float64)
        expected_counts = np.clip(y * self.scale, 0.0, None)
        return rng.poisson(expected_counts).astype(np.float64) / self.scale

    def variance(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        # Shot noise: var(counts) = counts = y*scale; rescaled by 1/scale^2 -> y/scale.
        return np.clip(np.asarray(y, dtype=np.float64), 0.0, None) / self.scale


@dataclass
class BaselineDrift:
    """Smooth low-order polynomial baseline added to the spectrum.

    A *systematic* (correlated) error rather than point-wise noise. A random
    polynomial of degree ``order`` is drawn, rescaled so its largest excursion
    equals ``amplitude``, and added. A linear unmixer can confuse this slow ramp
    for a real broad component, which is exactly how it harms identifiability.
    """

    amplitude: float
    order: int = 2

    def apply(
        self, y: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        y = np.asarray(y, dtype=np.float64)
        position = np.linspace(-1.0, 1.0, y.shape[-1])  # grid rescaled to [-1, 1]
        coefficients = rng.normal(0.0, 1.0, size=self.order + 1)
        baseline = np.polyval(coefficients, position)
        largest_excursion = float(np.max(np.abs(baseline)))
        if largest_excursion > 0.0:
            baseline = baseline / largest_excursion
        return y + self.amplitude * baseline

    def variance(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        # Baseline drift is correlated across the grid -- a single low-order
        # polynomial, not point-wise noise -- so a diagonal variance for
        # inverse-variance weighting is ill-defined.
        raise NotImplementedError(
            "BaselineDrift is correlated; no diagonal variance for NWLS weighting"
        )


@dataclass
class CompositeNoise:
    """Apply several noise models in sequence (e.g. shot noise then drift)."""

    models: list[NoiseModel] = field(default_factory=list)

    def apply(
        self, y: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        out = np.asarray(y, dtype=np.float64)
        for model in self.models:
            out = model.apply(out, rng)
        return out

    def variance(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        # Independent components -> variances add (evaluated at the clean signal;
        # exact for additive components, a good approximation for small noise).
        y = np.asarray(y, dtype=np.float64)
        return sum(model.variance(y) for model in self.models)


def as_rng(seed_or_rng: int | np.random.Generator | None = None) -> np.random.Generator:
    """Coerce a seed (or an existing Generator, or None) into a Generator."""
    if isinstance(seed_or_rng, np.random.Generator):
        return seed_or_rng
    return np.random.default_rng(seed_or_rng)


def corrupt(
    y: ArrayLike,
    model: NoiseModel,
    seed: int | np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Apply a noise model to a spectrum once. Convenience wrapper.

    Parameters
    ----------
    y : array_like
        Clean spectrum.
    model : NoiseModel
        Any object implementing ``apply(y, rng)``.
    seed : int | Generator | None
        Seed for reproducibility, or an existing Generator to draw from.
    """
    return model.apply(np.asarray(y, dtype=np.float64), as_rng(seed))


def floored_variance(variance: ArrayLike) -> NDArray[np.float64]:
    """Per-point variance with near-zero entries raised to a small floor.

    The floor is :data:`VARIANCE_FLOOR_FRACTION` of the largest variance (1.0 if
    every variance is zero), so ``1 / variance`` is always finite.
    """
    variance = np.asarray(variance, dtype=np.float64)
    largest = np.max(variance)
    floor = largest * VARIANCE_FLOOR_FRACTION if largest > 0 else 1.0
    return np.maximum(variance, floor)
