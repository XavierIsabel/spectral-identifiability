"""Depth-layered samples: when heavy scattering makes reflectance see only the surface.

The homogeneous model in :mod:`spectral_identifiability.forward_model` assumes one composition
throughout the sample, and the noise study there generates *and* recovers with
that same flat model -- so it can only ever report *random* error. Real diffuse
reflectance is **surface-weighted**: the more a sample scatters, the shallower
light penetrates, so the measurement reports the near-surface composition rather
than the bulk. If composition varies with depth, the recovered concentration is
then **biased** toward the surface -- a *systematic* error the homogeneous study
is blind to.

This module adds the missing ingredient: a minimal **two-layer** sample (a
surface layer of thickness ``d`` over a semi-infinite bulk) and a depth-weighting
kernel whose characteristic depth shrinks as scattering grows. The reflectance of
such a sample is approximated as that of a *homogeneous* sample whose
concentrations are the depth-weighted average

    c_eff = w * c_surface + (1 - w) * c_bulk

where ``w`` is the fraction of the (exponential) remission kernel that falls
within the surface layer. The data are generated from ``c_eff`` but recovered
with the homogeneous model, so the recovered value lands near ``c_eff`` -- biased
away from the bulk by exactly the surface weight.

Depth-weighting follows the diffusion-approximation sampling depth

    delta = 1 / sqrt( 3 * mu_a * (mu_a + mu_s') ),     w = 1 - exp(-d / delta)

with ``mu_a`` the absorption coefficient (a band-representative scalar here, kept
wavelength-independent for a clean linear story) and ``mu_s'`` the reduced
scattering coefficient (our ``scattering``). Larger scattering -> smaller delta
-> larger ``w`` -> more surface-dominated. This is the knob that trades **noise
for bias**: small scattering samples deep (unbiased) but inverts noisily;
large scattering samples shallow (low noise) but biased.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from spectral_identifiability.estimators import recover_with_design
from spectral_identifiability.forward_model import (
    Chromophore,
    design_matrix,
    forward,
    stored_concentrations,
    total_absorbance,
)
from spectral_identifiability.monte_carlo import noisy_estimates
from spectral_identifiability.noise import NoiseModel

__all__ = [
    "sampling_depth",
    "surface_weight",
    "effective_concentrations",
    "depth_bias_under_noise",
]


def sampling_depth(scattering: float, absorption_ref: float) -> float:
    """Diffusion-approximation 1/e penetration depth ``delta = 1/mu_eff``.

    ``mu_eff = sqrt(3 * mu_a * (mu_a + mu_s'))`` with ``mu_a = absorption_ref``
    and ``mu_s' = scattering``. Larger scattering (or absorption) -> shallower.
    Returns ``inf`` when both coefficients vanish (light never attenuates).
    """
    if scattering < 0 or absorption_ref < 0:
        raise ValueError("coefficients must be non-negative")
    mu_eff_sq = 3.0 * absorption_ref * (absorption_ref + scattering)
    if mu_eff_sq <= 0.0:
        return float("inf")
    return 1.0 / float(np.sqrt(mu_eff_sq))


def surface_weight(thickness: float, scattering: float, absorption_ref: float) -> float:
    """Fraction of the exponential remission kernel inside the top ``thickness``.

    ``w = 1 - exp(-thickness / delta)`` in ``[0, 1]``. ``w -> 0`` for a vanishing
    surface layer or very deep sampling (small scattering); ``w -> 1`` for a thick
    layer or very shallow sampling (large scattering).
    """
    if thickness < 0:
        raise ValueError("thickness must be non-negative")
    delta = sampling_depth(scattering, absorption_ref)
    if not np.isfinite(delta):
        return 0.0
    return float(1.0 - np.exp(-thickness / delta))


def effective_concentrations(
    c_surface: ArrayLike,
    c_bulk: ArrayLike,
    thickness: float,
    scattering: float,
    absorption_ref: float,
) -> NDArray[np.float64]:
    """Depth-weighted concentrations the reflectance measurement actually reports.

    ``c_eff = w * c_surface + (1 - w) * c_bulk`` -- a convex blend that slides
    from the bulk (deep sampling) to the surface (shallow sampling) as scattering
    grows.
    """
    c_surface = np.asarray(c_surface, dtype=np.float64)
    c_bulk = np.asarray(c_bulk, dtype=np.float64)
    w = surface_weight(thickness, scattering, absorption_ref)
    return w * c_surface + (1.0 - w) * c_bulk


def depth_bias_under_noise(
    x: ArrayLike,
    species: list[Chromophore],
    c_surface: ArrayLike,
    thickness: float,
    noise: NoiseModel,
    observable: str = "reflectance",
    n_trials: int = 300,
    pathlength: float = 1.0,
    scattering: float = 1.0,
    absorption_ref: float | None = None,
    seed: int | None = 0,
) -> dict:
    """Monte-Carlo: recover concentrations from a depth-layered sample.

    ``species`` supply the chromophore spectra; their stored concentrations are
    read as the **bulk** composition (the quantity of interest). ``c_surface`` is
    the (different) composition of a surface layer of given ``thickness``. The
    measured signal is generated from the surface-weighted ``c_eff`` but recovered
    with the homogeneous model, so the result is biased toward the surface.

    Returns a dict separating the two error types: ``bias`` (recovered mean minus
    bulk -- systematic, grows with scattering) and ``std`` (random scatter --
    shrinks with scattering), plus ``rmse`` (their combination), the
    ``surface_weight`` ``w``, the ``sampling_depth``, and ``c_eff``.
    """
    x = np.asarray(x, dtype=np.float64)
    c_bulk = stored_concentrations(species)
    c_surface = np.asarray(c_surface, dtype=np.float64)
    if absorption_ref is None:
        absorption_ref = float(total_absorbance(x, species, pathlength).max())

    w = surface_weight(thickness, scattering, absorption_ref)
    c_eff = effective_concentrations(c_surface, c_bulk, thickness, scattering, absorption_ref)

    # The depth-layered sample reflects like a homogeneous one with c_eff, but is
    # recovered with the homogeneous model of the bulk species.
    eff_species = [Chromophore(s.name, float(ce), s.peaks) for s, ce in zip(species, c_eff)]
    clean = forward(x, eff_species, observable, pathlength, scattering)
    design = design_matrix(x, species, pathlength)

    def estimate(noisy: NDArray[np.float64]) -> NDArray[np.float64]:
        return recover_with_design(design, noisy, observable, scattering, "linear", None)

    estimates = noisy_estimates(clean, noise, estimate, n_trials, len(species), seed)
    mean = estimates.mean(axis=0)
    return {
        "scattering": scattering,
        "sampling_depth": sampling_depth(scattering, absorption_ref),
        "surface_weight": w,
        "c_bulk": c_bulk,
        "c_surface": c_surface,
        "c_eff": c_eff,
        "recovered_mean": mean,
        "bias": mean - c_bulk,  # systematic error vs the quantity of interest (bulk)
        "std": estimates.std(axis=0, ddof=1),
        "rmse": np.sqrt(np.mean((estimates - c_bulk) ** 2, axis=0)),
        "estimates": estimates,
    }
