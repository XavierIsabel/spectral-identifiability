"""Closed-form error predictions: how precisely can the concentrations be known?

Two views that agree where they overlap:

* **SVD of the design matrix** -- for the linear absorbance model with i.i.d.
  Gaussian noise of std ``sigma``, the estimate covariance is
  ``sigma^2 (D^T D)^-1 = sigma^2 V S^-2 V^T``.
* **Fisher information and the Cramer-Rao bound** -- for any observable,
  ``F = J^T Sigma^-1 J`` with ``J`` the forward-model Jacobian, and no unbiased
  estimator has a smaller std than ``sqrt(diag(F^-1))``. For absorbance ``J = D``
  and the bound equals the SVD prediction.

Fisher information from independent channels adds, which is why combining
complementary observables can pin down a direction no single one sees.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from spectral_identifiability.forward_model import (
    Chromophore,
    design_matrix,
    forward,
    jacobian,
    stored_concentrations,
)
from spectral_identifiability.multimodal import channels_as_sensors, fisher_total
from spectral_identifiability.noise import NoiseModel, floored_variance

__all__ = [
    "predicted_parameter_std",
    "fisher_information",
    "cramer_rao_bound",
    "cramer_rao_bound_noise",
    "fisher_information_combined",
    "cramer_rao_bound_combined",
]


def _std_bound(fisher: NDArray[np.float64]) -> NDArray[np.float64]:
    """Cramer-Rao std bound ``sqrt(diag(F^-1))`` of a Fisher matrix."""
    return np.sqrt(np.diag(np.linalg.inv(fisher)))


def predicted_parameter_std(
    x: ArrayLike,
    chromophores: list[Chromophore],
    sigma: float,
    pathlength: float = 1.0,
) -> NDArray[np.float64]:
    """SVD-predicted std of each concentration recovered from noisy absorbance.

    For ``A = D c`` with i.i.d. Gaussian noise of std ``sigma``, the estimate
    covariance is ``sigma^2 (D^T D)^-1``. With the SVD ``D = U S V^T`` the std of
    concentration ``i`` is::

        sigma * sqrt( sum_j  V[i, j]^2 / s_j^2 )

    Exact for the absorbance observable; a small-noise approximation otherwise.
    """
    design = design_matrix(x, chromophores, pathlength)
    _, singular_values, vt = np.linalg.svd(design, full_matrices=False)
    variance_per_unit_noise = np.sum((vt.T / singular_values**2) * vt.T, axis=1)
    return sigma * np.sqrt(variance_per_unit_noise)


def fisher_information(
    x: ArrayLike,
    chromophores: list[Chromophore],
    sigma: float,
    concentrations: ArrayLike | None = None,
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> NDArray[np.float64]:
    """Fisher information ``F = J^T J / sigma^2`` for i.i.d. Gaussian noise in the observable."""
    jac = jacobian(x, chromophores, concentrations, observable, pathlength, scattering)
    return (jac.T @ jac) / sigma**2


def cramer_rao_bound(
    x: ArrayLike,
    chromophores: list[Chromophore],
    sigma: float,
    concentrations: ArrayLike | None = None,
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> NDArray[np.float64]:
    """Cramer-Rao lower bound on the std of each recovered concentration.

    ``CRB_i = sqrt((F^-1)_ii)`` with ``F`` from :func:`fisher_information`. No
    unbiased estimator does better; nonlinear least squares attains it in the
    small-noise limit. For absorbance this equals :func:`predicted_parameter_std`.
    For reflectance ``J = (dR/dA) D``, so ``F`` uses exactly the inverse-variance
    weights of weighted least squares -- which is why WLS approaches the bound.
    """
    return _std_bound(
        fisher_information(
            x, chromophores, sigma, concentrations, observable, pathlength, scattering
        )
    )


def cramer_rao_bound_noise(
    x: ArrayLike,
    chromophores: list[Chromophore],
    noise: NoiseModel,
    concentrations: ArrayLike | None = None,
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> NDArray[np.float64]:
    """Cramer-Rao bound for a (possibly heteroscedastic) noise model.

    ``F = J^T Sigma^-1 J`` with ``Sigma = diag(noise.variance(clean))`` at the
    true concentrations' clean observable. NWLS attains this floor; plain NLS
    generally sits above it when the noise is heteroscedastic.
    """
    if concentrations is None:
        concentrations = stored_concentrations(chromophores)
    jac = jacobian(x, chromophores, concentrations, observable, pathlength, scattering)
    clean = forward(x, chromophores, observable, pathlength, scattering)
    inverse_variance = 1.0 / floored_variance(noise.variance(clean))
    return _std_bound((jac.T * inverse_variance) @ jac)


def fisher_information_combined(
    x: ArrayLike,
    chromophores: list[Chromophore],
    channels: list[dict],
    concentrations: ArrayLike | None = None,
    pathlength: float = 1.0,
) -> NDArray[np.float64]:
    """Fisher information from several independent observables: ``F = sum_m J_m^T J_m / sigma_m^2``.

    Each channel is ``{"observable", "sigma", "scattering" (default 1.0),
    "x" (default: the shared grid)}``. Redundant channels (absorbance and
    reflectance both encode the same ``D c``) add little; complementary ones,
    such as a blue-window and a red-window detector, can rescue a direction
    neither sees alone.
    """
    if not channels:
        raise ValueError("need at least one channel")
    if concentrations is None:
        concentrations = stored_concentrations(chromophores)
    sensors = channels_as_sensors(x, chromophores, channels, pathlength)
    return fisher_total(sensors, concentrations)


def cramer_rao_bound_combined(
    x: ArrayLike,
    chromophores: list[Chromophore],
    channels: list[dict],
    concentrations: ArrayLike | None = None,
    pathlength: float = 1.0,
) -> NDArray[np.float64]:
    """Cramer-Rao std bound for a joint fit over several observables (never above any single one)."""
    return _std_bound(
        fisher_information_combined(x, chromophores, channels, concentrations, pathlength)
    )
