"""Estimators: recover chromophore concentrations from a measured spectrum.

Four least-squares estimators, from fastest to statistically best:

* **linear** -- map the measurement back to absorbance and unmix against the
  design matrix ``D``. Fast, but the back-mapping amplifies noise where the
  reflectance is small.
* **wls** -- the same linear unmixing with inverse-variance weights, which
  down-weights the noise-amplified points. Still a closed-form solve.
* **nls** -- nonlinear least squares in the measurement's own space: forward-model
  the observable and fit it directly. Noise is never inverted.
* **nwls** -- nls with inverse-variance weights from a noise model. The
  maximum-likelihood estimator for heteroscedastic (Poisson, proportional) noise.

Plus :func:`recover_concentrations_joint`, one fit over several observables.

The chromophores supply only their *shapes* (molar absorptivities); their stored
concentrations are ignored. Each public function builds the design matrix ``D``
and hands it to a ``_fit_*`` function; :func:`recover_with_design` exposes that
step so Monte-Carlo loops can build ``D`` once and reuse it across trials.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from spectral_identifiability.forward_model import (
    Chromophore,
    design_matrix,
    observe,
    reflectance,
    reflectance_slope,
    to_absorbance,
)
from spectral_identifiability.multimodal import (
    channels_as_sensors,
    recover_concentrations_sensors,
)
from spectral_identifiability.noise import NoiseModel, floored_variance

__all__ = [
    "recover_concentrations",
    "recover_with_design",
    "recover_concentrations_wls",
    "recover_concentrations_nls",
    "recover_concentrations_nwls",
    "recover_concentrations_joint",
]

METHODS = ("linear", "wls", "nls", "nwls")

# Squared reflectance slopes below this fraction of the largest are raised to it,
# so the propagated absorbance variance var(R) / (dR/dA)^2 stays finite.
SLOPE_FLOOR_FRACTION = 1e-12


def recover_concentrations(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observed: ArrayLike,
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
    method: str = "linear",
    noise: NoiseModel | None = None,
) -> NDArray[np.float64]:
    """Least-squares estimate of concentrations from a (possibly noisy) observable.

    ``method`` is one of ``"linear"``, ``"wls"``, ``"nls"`` or ``"nwls"`` (see the
    module docstring); ``"nwls"`` needs the ``noise`` model for its weights. For
    the ``"absorbance"`` observable the forward map is linear, so linear and nls
    coincide.
    """
    design = design_matrix(x, chromophores, pathlength)
    return recover_with_design(design, observed, observable, scattering, method, noise)


def recover_with_design(
    design: NDArray[np.float64],
    observed: ArrayLike,
    observable: str,
    scattering: float,
    method: str,
    noise: NoiseModel | None,
) -> NDArray[np.float64]:
    """:func:`recover_concentrations` with a prebuilt design matrix ``D``.

    Lets a Monte-Carlo loop build ``D`` once instead of once per trial.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method: {method!r}")
    if method == "linear":
        return _fit_linear(design, observed, observable, scattering)
    if method == "wls":
        return _fit_wls(design, observed, observable, "auto", scattering)
    if method == "nls":
        return _fit_nls(design, observed, observable, scattering)
    if noise is None:
        raise ValueError("method='nwls' requires a noise model (noise=...)")
    return _fit_nwls(design, observed, noise, observable, scattering)


def _fit_linear(
    design: NDArray[np.float64], observed: ArrayLike, observable: str, scattering: float
) -> NDArray[np.float64]:
    """Back-map to absorbance, then ordinary least squares against ``D``."""
    absorbance = to_absorbance(observed, observable, scattering)
    concentrations, *_ = np.linalg.lstsq(design, absorbance, rcond=None)
    return concentrations


def _solve_weighted(
    design: NDArray[np.float64], absorbance: NDArray[np.float64], weights: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Solve the weighted normal equations ``(D^T W D) c = D^T W a``."""
    weighted_design_t = design.T * weights
    return np.linalg.solve(weighted_design_t @ design, weighted_design_t @ absorbance)


def recover_concentrations_wls(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observed: ArrayLike,
    observable: str = "absorbance",
    weights: ArrayLike | str = "auto",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> NDArray[np.float64]:
    """Weighted linear least squares (inverse-variance unmixing).

    Solves ``(D^T W D) c = D^T W a`` with ``W`` a diagonal of per-point weights in
    absorbance space. The optimal weight is the inverse variance of each point.

    Why it matters for reflectance: the Kubelka-Munk inversion ``R -> A`` turns
    uniform measurement noise into absorbance noise of variance
    ``(dA/dR)^2 sigma_R^2``, which explodes as ``R -> 0``. Plain least squares
    trusts those points equally and is wrecked by them; weights
    ``w ∝ (dR/dA)^2`` down-weight them and recover most of what nonlinear least
    squares gets, while staying a closed-form solve.

    ``weights="auto"`` uses uniform weights for absorbance and transmittance and
    ``(dR/dA)^2`` for reflectance (the unknown ``sigma_R`` scale cancels).
    """
    design = design_matrix(x, chromophores, pathlength)
    return _fit_wls(design, observed, observable, weights, scattering)


def _fit_wls(
    design: NDArray[np.float64],
    observed: ArrayLike,
    observable: str,
    weights: ArrayLike | str,
    scattering: float,
) -> NDArray[np.float64]:
    absorbance = to_absorbance(observed, observable, scattering)
    if isinstance(weights, str):
        if weights != "auto":
            raise ValueError(f"unknown weights spec: {weights!r}")
        if observable == "reflectance":
            # Evaluate dR/dA at a noise-free absorbance, not at the noisy inverted
            # data: weights correlated with the noise would bias the estimate
            # (errors-in-variables). An unweighted fit gives that clean spectrum.
            unweighted_fit, *_ = np.linalg.lstsq(design, absorbance, rcond=None)
            weights = reflectance_slope(design @ unweighted_fit, scattering) ** 2
        else:
            weights = np.ones_like(absorbance)
    return _solve_weighted(design, absorbance, np.asarray(weights, dtype=np.float64))


def recover_concentrations_nls(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observed: ArrayLike,
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
    x0: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Nonlinear least squares: fit the observable directly, no inversion.

    Minimizes ``|| g(D c) - observed ||^2`` with :func:`scipy.optimize.least_squares`.
    The residual lives in the measurement space, so additive noise stays additive
    and is never amplified by an inversion. Starts from the linear estimate unless
    ``x0`` is given.
    """
    design = design_matrix(x, chromophores, pathlength)
    return _fit_nls(design, observed, observable, scattering, x0)


def _fit_nls(
    design: NDArray[np.float64],
    observed: ArrayLike,
    observable: str,
    scattering: float,
    x0: ArrayLike | None = None,
) -> NDArray[np.float64]:
    observed = np.asarray(observed, dtype=np.float64)
    if x0 is None:
        x0 = _fit_linear(design, observed, observable, scattering)

    def residual(c: NDArray[np.float64]) -> NDArray[np.float64]:
        return observe(design @ c, observable, scattering) - observed

    return least_squares(residual, np.asarray(x0, dtype=np.float64), method="lm").x


def recover_concentrations_nwls(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observed: ArrayLike,
    noise: NoiseModel,
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
    n_reweight: int = 2,
    x0: ArrayLike | None = None,
    space: str = "measurement",
) -> NDArray[np.float64]:
    """Nonlinear *weighted* least squares with inverse-variance weights.

    Minimizes ``sum_k w_k (g(D c)_k - observed_k)^2`` with
    ``w_k = 1 / noise.variance(g(D c))_k``. This is the maximum-likelihood
    estimator for heteroscedastic noise (Poisson, proportional), so it reaches the
    Cramer-Rao bound where plain NLS does not; for homoscedastic Gaussian noise it
    coincides with NLS. The weights are evaluated at the current fit's clean
    spectrum, refreshed over ``n_reweight`` steps (IRLS), never at the noisy data,
    which would bias the estimate (errors-in-variables).

    ``space`` picks where the weighted residual lives. ``"measurement"`` (default)
    fits in the observable's own space, where the noise physically is.
    ``"absorbance"`` (reflectance only) inverts the data to absorbance, propagates
    the variance by the delta method ``var(A) = var(R) / (dR/dA)^2`` and fits the
    linear absorbance model; the inversion makes the noise non-Gaussian and biased,
    which diagonal weights cannot fully correct. For other observables
    ``"absorbance"`` falls back to the measurement-space fit.

    Raises ``NotImplementedError`` if the noise model has no diagonal variance
    (e.g. :class:`spectral_identifiability.noise.BaselineDrift`).
    """
    if space not in ("measurement", "absorbance"):
        raise ValueError(f"unknown space: {space!r}")
    design = design_matrix(x, chromophores, pathlength)
    if space == "absorbance" and observable == "reflectance":
        return _fit_nwls_absorbance_space(design, observed, noise, scattering, n_reweight)
    return _fit_nwls(design, observed, noise, observable, scattering, n_reweight, x0)


def _fit_nwls(
    design: NDArray[np.float64],
    observed: ArrayLike,
    noise: NoiseModel,
    observable: str,
    scattering: float,
    n_reweight: int = 2,
    x0: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Measurement-space NWLS: reweight, refit, repeat."""
    observed = np.asarray(observed, dtype=np.float64)
    if x0 is None:
        x0 = _fit_nls(design, observed, observable, scattering)
    concentrations = np.asarray(x0, dtype=np.float64)

    for _ in range(max(1, n_reweight)):
        predicted = observe(design @ concentrations, observable, scattering)
        sqrt_weights = 1.0 / np.sqrt(floored_variance(noise.variance(predicted)))

        def weighted_residual(c: NDArray[np.float64]) -> NDArray[np.float64]:
            return sqrt_weights * (observe(design @ c, observable, scattering) - observed)

        concentrations = least_squares(weighted_residual, concentrations, method="lm").x
    return concentrations


def _fit_nwls_absorbance_space(
    design: NDArray[np.float64],
    observed_reflectance: ArrayLike,
    noise: NoiseModel,
    scattering: float,
    n_reweight: int,
) -> NDArray[np.float64]:
    """Absorbance-space NWLS: invert R -> A once, then reweighted linear solves."""
    absorbance = to_absorbance(observed_reflectance, "reflectance", scattering)
    concentrations, *_ = np.linalg.lstsq(design, absorbance, rcond=None)
    for _ in range(max(1, n_reweight)):
        predicted_absorbance = design @ concentrations
        variance_r = noise.variance(reflectance(predicted_absorbance, scattering))
        slope_sq = reflectance_slope(predicted_absorbance, scattering) ** 2
        slope_sq = np.maximum(slope_sq, np.max(slope_sq) * SLOPE_FLOOR_FRACTION)
        variance_a = floored_variance(np.asarray(variance_r, dtype=np.float64) / slope_sq)
        concentrations = _solve_weighted(design, absorbance, 1.0 / variance_a)
    return concentrations


def recover_concentrations_joint(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observations: list[ArrayLike],
    channels: list[dict],
    pathlength: float = 1.0,
    x0: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Joint nonlinear least squares over several observables at once.

    Minimizes ``sum_m || (g_m(D_m c) - observed_m) / sigma_m ||^2``: the
    maximum-likelihood estimator for independent Gaussian noise, which attains
    :func:`~spectral_identifiability.error_bounds.cramer_rao_bound_combined`.
    ``observations`` is parallel to ``channels`` (see
    :func:`~spectral_identifiability.multimodal.channels_as_sensors`).
    """
    if len(observations) != len(channels):
        raise ValueError("observations and channels must have equal length")
    sensors = channels_as_sensors(x, chromophores, channels, pathlength)
    return recover_concentrations_sensors(sensors, observations, x0)
