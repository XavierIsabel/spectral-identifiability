"""Quantify how distinguishable two spectral line shapes are.

When you fit a measured peak you have to *choose a model* -- Lorentzian or
Gaussian. If the two candidate shapes look nearly the same on your grid, the
fit cannot tell them apart: the model is **not identifiable** from the data.
This module turns that intuition into numbers.

Given two peaks sampled on the same coordinate grid we report several
complementary similarity measures:

* **cosine similarity** -- the normalized inner product
  ``<L, G> / (||L|| ||G||)``. This is the matched-filter overlap from
  detection theory: ``1`` means the two shapes are indistinguishable
  directions in signal space, ``0`` means orthogonal. The single best
  proxy for identifiability.
* **Pearson correlation** -- cosine similarity after removing each shape's
  mean. Insensitive to a constant baseline offset.
* **Bhattacharyya coefficient** -- ``∫ sqrt(p·q) dx`` for the two shapes
  read as probability densities (area-normalized). ``1`` = identical
  distributions; the associated Hellinger distance ``sqrt(1 - BC)`` is a
  true metric.
* **overlap area** -- ``∫ min(p, q) dx`` of the area-normalized shapes: the
  fraction of probability mass the two distributions share.
* **rms difference** -- root-mean-square gap between the two *peak-height-
  normalized* shapes; a plain "how far apart do they look" number.

All measures are reported so you can see the agreement (or disagreement)
between a signal-space view (cosine) and a distribution view
(Bhattacharyya / overlap).

The same cosine applied to the *sensitivity columns* of a chromophore mixture
(:func:`pair_identifiability`) asks whether two concentrations can be fitted
independently; :func:`condition_number` gives the matching linear-algebra view.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from spectral_identifiability.forward_model import Chromophore, sensitivity_columns

__all__ = [
    "Similarity",
    "spectral_similarity",
    "condition_number",
    "pair_identifiability",
]


@dataclass(frozen=True)
class Similarity:
    """Bundle of similarity measures between two spectra on a shared grid.

    Every field lives in ``[0, 1]`` except ``rms_difference`` (>= 0, smaller
    means more similar). For the identity-style measures, larger means more
    similar and therefore *less* identifiable.
    """

    cosine: float
    pearson: float
    bhattacharyya: float
    overlap_area: float
    rms_difference: float
    hellinger: float

    def summary(self) -> str:
        """One-line-per-metric human-readable report."""
        return (
            f"cosine similarity   : {self.cosine:.4f}  (1 = indistinguishable)\n"
            f"Pearson correlation : {self.pearson:.4f}\n"
            f"Bhattacharyya coeff : {self.bhattacharyya:.4f}\n"
            f"overlap area        : {self.overlap_area:.4f}  (shared prob. mass)\n"
            f"Hellinger distance  : {self.hellinger:.4f}  (0 = identical)\n"
            f"rms difference      : {self.rms_difference:.4f}  (peak-normalized)"
        )


def spectral_similarity(
    a: ArrayLike,
    b: ArrayLike,
    x: ArrayLike | None = None,
) -> Similarity:
    """Compute similarity / identifiability measures between two spectra.

    Parameters
    ----------
    a, b : array_like
        Intensity samples of the two spectra on the *same* grid.
    x : array_like, optional
        The coordinate grid. Used for the integral-based measures
        (Bhattacharyya, overlap area). If ``None``, a unit-spaced grid is
        assumed -- fine for the cosine/Pearson/rms measures, which are
        grid-spacing invariant, but the distribution measures then implicitly
        assume uniform sampling.

    Returns
    -------
    Similarity
        Dataclass bundling the measures (see module docstring).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape")
    if x is None:
        grid = np.arange(a.size, dtype=np.float64)
    else:
        grid = np.asarray(x, dtype=np.float64)
        if grid.shape != a.shape:
            raise ValueError("x must have the same shape as the spectra")

    # --- signal-space view: cosine similarity & Pearson correlation ---
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("spectra must be non-zero")
    cosine = float(a @ b) / (norm_a * norm_b)

    centered_a = a - a.mean()
    centered_b = b - b.mean()
    centered_norms = float(np.linalg.norm(centered_a) * np.linalg.norm(centered_b))
    pearson = float(centered_a @ centered_b) / centered_norms if centered_norms > 0 else 1.0

    # --- distribution view: area-normalize, then Bhattacharyya / overlap ---
    area_a = float(np.trapezoid(a, grid))
    area_b = float(np.trapezoid(b, grid))
    if area_a <= 0 or area_b <= 0:
        raise ValueError("spectra must have positive area for distribution measures")
    density_a = a / area_a
    density_b = b / area_b
    bhattacharyya = float(np.trapezoid(np.sqrt(density_a * density_b), grid))
    bhattacharyya = min(bhattacharyya, 1.0)  # clamp tiny numerical overshoot
    overlap_area = float(np.trapezoid(np.minimum(density_a, density_b), grid))
    hellinger = float(np.sqrt(max(0.0, 1.0 - bhattacharyya)))

    # --- plain visual gap: rms of peak-height-normalized shapes ---
    rms_difference = float(np.sqrt(np.mean((a / a.max() - b / b.max()) ** 2)))

    return Similarity(
        cosine=cosine,
        pearson=pearson,
        bhattacharyya=bhattacharyya,
        overlap_area=overlap_area,
        rms_difference=rms_difference,
        hellinger=hellinger,
    )


def condition_number(columns: NDArray[np.float64]) -> float:
    """Condition number of the sensitivity Gram matrix ``columns @ columns.T``.

    Large values flag a near-degenerate fit: small changes in the observable map
    to large, poorly determined changes in concentration.
    """
    return float(np.linalg.cond(columns @ columns.T))


def pair_identifiability(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> tuple[Similarity, float]:
    """Identifiability of a *two*-chromophore mixture under one observable.

    Compares the two sensitivity columns with :func:`spectral_similarity`
    (``.cosine`` near 1 means confounded) and returns it with the Gram
    :func:`condition_number`. Reflectance and transmittance sensitivities are
    negative, so the columns are compared in magnitude.
    """
    if len(chromophores) != 2:
        raise ValueError("pair_identifiability expects exactly two chromophores")
    columns = sensitivity_columns(x, chromophores, observable, pathlength, scattering)
    similarity = spectral_similarity(np.abs(columns[0]), np.abs(columns[1]), x)
    return similarity, condition_number(columns)
