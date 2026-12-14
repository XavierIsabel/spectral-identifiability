"""Monte-Carlo checks: add noise many times, recover, and measure the error.

These are the empirical side of every closed-form claim in
:mod:`spectral_identifiability.error_bounds`: the scatter of the recovered
concentrations should match the SVD prediction (linear case) and the Cramer-Rao
bound (maximum-likelihood estimators).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from spectral_identifiability.error_bounds import (
    cramer_rao_bound,
    fisher_information,
    predicted_parameter_std,
)
from spectral_identifiability.estimators import recover_with_design
from spectral_identifiability.forward_model import (
    Chromophore,
    design_matrix,
    forward,
    stored_concentrations,
)
from spectral_identifiability.noise import GaussianNoise, NoiseModel

__all__ = [
    "noisy_estimates",
    "identifiability_under_noise",
    "validate_error_prediction",
    "validate_cramer_rao",
]


def noisy_estimates(
    clean: NDArray[np.float64],
    noise: NoiseModel,
    estimate: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    n_trials: int,
    n_params: int,
    seed: int | None,
) -> NDArray[np.float64]:
    """Corrupt ``clean`` ``n_trials`` times and estimate each; rows are trials."""
    rng = np.random.default_rng(seed)
    estimates = np.empty((n_trials, n_params), dtype=np.float64)
    for trial in range(n_trials):
        estimates[trial] = estimate(noise.apply(clean, rng))
    return estimates


def identifiability_under_noise(
    x: ArrayLike,
    chromophores: list[Chromophore],
    noise: NoiseModel,
    observable: str = "absorbance",
    n_trials: int = 200,
    pathlength: float = 1.0,
    scattering: float = 1.0,
    seed: int | None = 0,
    method: str = "linear",
) -> dict:
    """How badly does measurement noise corrupt the recovered concentrations?

    Builds the clean observable from the chromophores' true concentrations, adds
    ``noise`` in the measurement space, recovers with
    :func:`~spectral_identifiability.estimators.recover_concentrations`
    (``method``), and repeats ``n_trials`` times.

    Returns the per-component ``bias``, ``std`` and ``rmse``, the raw
    ``estimates``, and their correlation matrix ``corr``. For two confounded
    chromophores the off-diagonal of ``corr`` is strongly **negative** -- noise
    makes the fit trade one concentration for the other -- the operational
    fingerprint of poor identifiability.
    """
    true = stored_concentrations(chromophores)
    clean = forward(x, chromophores, observable, pathlength, scattering)
    design = design_matrix(x, chromophores, pathlength)

    def estimate(noisy: NDArray[np.float64]) -> NDArray[np.float64]:
        return recover_with_design(design, noisy, observable, scattering, method, noise)

    estimates = noisy_estimates(clean, noise, estimate, n_trials, len(chromophores), seed)
    correlation = (
        np.corrcoef(estimates, rowvar=False) if len(chromophores) > 1 else np.ones((1, 1))
    )
    return {
        "observable": observable,
        "true": true,
        "estimates": estimates,
        "bias": estimates.mean(axis=0) - true,
        "std": estimates.std(axis=0, ddof=1),
        "rmse": np.sqrt(np.mean((estimates - true) ** 2, axis=0)),
        "corr": np.atleast_2d(correlation),
    }


def validate_error_prediction(
    x: ArrayLike,
    chromophores: list[Chromophore],
    sigma: float,
    n_trials: int = 2000,
    pathlength: float = 1.0,
    seed: int | None = 0,
) -> dict:
    """Compare the SVD-predicted concentration error with the Monte-Carlo RMSE.

    Linear recovery from absorbance with Gaussian noise of std ``sigma``. Returns
    ``predicted_std``, ``empirical_std``, ``empirical_rmse``, their ``ratio``
    (empirical / predicted, ~1), the design ``condition_number``
    ``kappa = s_max / s_min``, and the error ``amplification`` (rmse / sigma),
    which is ~1 for well-separated peaks and grows with ``kappa``.
    """
    report = identifiability_under_noise(
        x,
        chromophores,
        GaussianNoise(sigma),
        observable="absorbance",
        n_trials=n_trials,
        pathlength=pathlength,
        seed=seed,
    )
    predicted = predicted_parameter_std(x, chromophores, sigma, pathlength)
    singular_values = np.linalg.svd(design_matrix(x, chromophores, pathlength), compute_uv=False)
    return {
        "sigma": sigma,
        "predicted_std": predicted,
        "empirical_std": report["std"],
        "empirical_rmse": report["rmse"],
        "ratio": report["rmse"] / predicted,
        "condition_number": float(singular_values.max() / singular_values.min()),
        "amplification": report["rmse"] / sigma,
    }


def validate_cramer_rao(
    x: ArrayLike,
    chromophores: list[Chromophore],
    sigma: float,
    observable: str = "reflectance",
    n_trials: int = 2000,
    pathlength: float = 1.0,
    scattering: float = 1.0,
    seed: int | None = 0,
) -> dict:
    """Check that nonlinear least squares (maximum likelihood) attains the Cramer-Rao bound.

    Returns ``crb``, ``empirical_std``, ``empirical_rmse``, the ``efficiency``
    (crb / empirical std: ~1, and above 1 only by sampling error -- beating the
    bound would signal a bug or bias) and the ``fisher`` matrix.
    """
    report = identifiability_under_noise(
        x,
        chromophores,
        GaussianNoise(sigma),
        observable=observable,
        n_trials=n_trials,
        pathlength=pathlength,
        scattering=scattering,
        seed=seed,
        method="nls",
    )
    crb = cramer_rao_bound(x, chromophores, sigma, None, observable, pathlength, scattering)
    return {
        "observable": observable,
        "crb": crb,
        "empirical_std": report["std"],
        "empirical_rmse": report["rmse"],
        "efficiency": crb / report["std"],
        "fisher": fisher_information(
            x, chromophores, sigma, None, observable, pathlength, scattering
        ),
    }
