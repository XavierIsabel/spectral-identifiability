"""Forward model: from chromophore concentrations to a measured spectrum.

Each chromophore carries a *concentration* and a *molar absorptivity* spectrum
built from the line shapes in :mod:`spectral_identifiability.lineshapes`. Total
absorbance is the concentration-weighted sum of those spectra (Beer-Lambert)::

    A(x) = sum_i  c_i * pathlength * eps_i(x)  =  (D @ c)(x)

with ``D`` the design matrix whose column ``i`` is ``pathlength * eps_i``.

The instrument then observes ``g(A)`` for one of three observables:

* ``"absorbance"``    -- ``g(A) = A`` (linear);
* ``"reflectance"``   -- inverse Kubelka-Munk diffuse reflectance (nonlinear);
* ``"transmittance"`` -- ``g(A) = 10 ** -A`` (nonlinear).

The Jacobian of the observable with respect to the concentrations is
``J = diag(g'(D c)) @ D``. A nonlinear ``g`` reweights every column across the
grid, which is what can change how *identifiable* the concentrations are.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from spectral_identifiability.lineshapes import sum_of_peaks

__all__ = [
    "Chromophore",
    "stored_concentrations",
    "total_absorbance",
    "component_absorbances",
    "design_matrix",
    "transmittance",
    "reflectance",
    "reflectance_slope",
    "absorbance_from_reflectance",
    "absorbance_from_transmittance",
    "observe",
    "observable_slope",
    "to_absorbance",
    "forward",
    "jacobian",
    "sensitivity_columns",
]

OBSERVABLES = ("absorbance", "reflectance", "transmittance")

# Smallest reflectance accepted by the Kubelka-Munk inversion: keeps 1/R finite
# where a noisy measurement reads a black (or negative) sample.
MIN_REFLECTANCE = 1e-6

# Smallest transmittance accepted by -log10(T): no light at all would be A = inf.
MIN_TRANSMITTANCE = 1e-12


@dataclass
class Chromophore:
    """An absorbing species: a concentration plus a peak-built spectrum.

    ``peaks`` is a list of keyword dicts for
    :func:`spectral_identifiability.lineshapes.add_peak`, e.g.::

        Chromophore(
            name="oxy",
            concentration=0.7,
            peaks=[{"center": 540, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0},
                   {"center": 576, "shape": "gaussian", "fwhm": 25, "amplitude": 0.9}],
        )

    The ``amplitude`` of each peak is read as the molar absorptivity (extinction)
    at the peak center; ``concentration`` and ``pathlength`` then scale the
    absorptivity into absorbance.
    """

    name: str
    concentration: float
    peaks: list[dict[str, Any]] = field(default_factory=list)

    def molar_absorptivity(self, x: ArrayLike) -> NDArray[np.float64]:
        """Concentration-independent absorptivity spectrum eps(x) (sum of peaks)."""
        return sum_of_peaks(x, self.peaks)

    def absorbance(self, x: ArrayLike, pathlength: float = 1.0) -> NDArray[np.float64]:
        """Beer-Lambert absorbance contribution of this chromophore alone."""
        return self.concentration * pathlength * self.molar_absorptivity(x)


def stored_concentrations(chromophores: list[Chromophore]) -> NDArray[np.float64]:
    """The chromophores' own concentrations as a vector (the "true" values)."""
    return np.array([c.concentration for c in chromophores], dtype=np.float64)


def total_absorbance(
    x: ArrayLike,
    chromophores: list[Chromophore],
    pathlength: float = 1.0,
) -> NDArray[np.float64]:
    """Total Beer-Lambert absorbance summed over all chromophores."""
    x = np.asarray(x, dtype=np.float64)
    absorbance = np.zeros_like(x)
    for chromophore in chromophores:
        absorbance += chromophore.absorbance(x, pathlength)
    return absorbance


def component_absorbances(
    x: ArrayLike,
    chromophores: list[Chromophore],
    pathlength: float = 1.0,
) -> NDArray[np.float64]:
    """Per-chromophore absorbance stacked as rows ``(n_chromophores, n_x)``."""
    return np.stack([c.absorbance(x, pathlength) for c in chromophores])


def design_matrix(
    x: ArrayLike,
    chromophores: list[Chromophore],
    pathlength: float = 1.0,
) -> NDArray[np.float64]:
    """Design matrix ``D`` of shape ``(n_x, n_chromophores)``: absorbance is ``D @ c``."""
    x = np.asarray(x, dtype=np.float64)
    return np.stack([pathlength * c.molar_absorptivity(x) for c in chromophores], axis=1)


def transmittance(absorbance: ArrayLike) -> NDArray[np.float64]:
    """Beer-Lambert transmittance ``T = 10 ** (-A)`` in ``[0, 1]``."""
    return np.power(10.0, -np.asarray(absorbance, dtype=np.float64))


def reflectance(absorbance: ArrayLike, scattering: float = 1.0) -> NDArray[np.float64]:
    """Diffuse reflectance from absorbance via inverse Kubelka-Munk.

    For an optically thick diffuse scatterer the Kubelka-Munk remission function
    is ``F(R) = (1 - R) ** 2 / (2 R) = k / s``, with ``k`` the absorption
    coefficient and ``s`` the scattering coefficient. Taking ``k`` proportional to
    the absorbance and ``s = scattering`` inverts to::

        R = 1 + (k/s) - sqrt((k/s) ** 2 + 2 (k/s))

    ``R`` is 1 where nothing absorbs and falls monotonically toward 0 as
    absorbance grows. Larger ``scattering`` (> 0) flattens the nonlinearity.
    """
    if scattering <= 0:
        raise ValueError("scattering must be positive")
    k_over_s = np.asarray(absorbance, dtype=np.float64) / scattering
    return 1.0 + k_over_s - np.sqrt(k_over_s**2 + 2.0 * k_over_s)


def reflectance_slope(absorbance: ArrayLike, scattering: float = 1.0) -> NDArray[np.float64]:
    """Derivative ``dR/dA`` of :func:`reflectance`.

    With ``u = A / s``: ``dR/dA = (1/s) * (1 - (u + 1) / sqrt(u ** 2 + 2u))``.
    The slope diverges at ``u = 0`` (no absorption); there it is returned as 0.
    """
    u = np.asarray(absorbance, dtype=np.float64) / scattering
    root = np.sqrt(u**2 + 2.0 * u)
    root_or_nan = np.where(root > 0.0, root, np.nan)
    slope = (1.0 / scattering) * (1.0 - (u + 1.0) / root_or_nan)
    return np.nan_to_num(slope, nan=0.0)


def absorbance_from_reflectance(r: ArrayLike, scattering: float = 1.0) -> NDArray[np.float64]:
    """Invert Kubelka-Munk: ``A = s * (1 - R) ** 2 / (2 R)``.

    This *amplifies* noise as ``R -> 0`` (deep absorption), the key reason that
    unmixing after inversion can hurt concentration recovery.
    """
    r = np.clip(np.asarray(r, dtype=np.float64), MIN_REFLECTANCE, 1.0)
    return scattering * (1.0 - r) ** 2 / (2.0 * r)


def absorbance_from_transmittance(t: ArrayLike) -> NDArray[np.float64]:
    """Invert Beer-Lambert transmittance: ``A = -log10(T)``."""
    t = np.clip(np.asarray(t, dtype=np.float64), MIN_TRANSMITTANCE, None)
    return -np.log10(t)


def _check_observable(observable: str) -> None:
    if observable not in OBSERVABLES:
        raise ValueError(f"unknown observable: {observable!r}")


def observe(
    absorbance: NDArray[np.float64], observable: str, scattering: float = 1.0
) -> NDArray[np.float64]:
    """Map an absorbance spectrum to the observable ``g(A)``."""
    _check_observable(observable)
    if observable == "reflectance":
        return reflectance(absorbance, scattering)
    if observable == "transmittance":
        return transmittance(absorbance)
    return absorbance


def observable_slope(
    absorbance: NDArray[np.float64], observable: str, scattering: float = 1.0
) -> NDArray[np.float64]:
    """Pointwise derivative ``g'(A)`` of the observable with respect to absorbance."""
    _check_observable(observable)
    if observable == "reflectance":
        return reflectance_slope(absorbance, scattering)
    if observable == "transmittance":
        return -np.log(10.0) * np.power(10.0, -absorbance)
    return np.ones_like(absorbance)


def to_absorbance(
    observed: ArrayLike, observable: str, scattering: float = 1.0
) -> NDArray[np.float64]:
    """Map a measured observable back to absorbance (the inverse of :func:`observe`)."""
    _check_observable(observable)
    if observable == "reflectance":
        return absorbance_from_reflectance(observed, scattering)
    if observable == "transmittance":
        return absorbance_from_transmittance(observed)
    return np.asarray(observed, dtype=np.float64)


def forward(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> NDArray[np.float64]:
    """Clean (noise-free) observable produced by the mixture's true concentrations."""
    return observe(total_absorbance(x, chromophores, pathlength), observable, scattering)


def jacobian(
    x: ArrayLike,
    chromophores: list[Chromophore],
    concentrations: ArrayLike | None = None,
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> NDArray[np.float64]:
    """Jacobian ``J[k, i] = d(observable_k) / d(c_i)``, shape ``(n_x, n_chromophores)``.

    By the chain rule ``J = diag(g'(D c)) @ D``: for absorbance ``J = D``; for
    reflectance ``J = (dR/dA) * D``; for transmittance ``J = (-ln10 * 10**-A) * D``.
    Evaluated at ``concentrations`` (default: the chromophores' stored values).
    """
    design = design_matrix(x, chromophores, pathlength)
    if concentrations is None:
        concentrations = stored_concentrations(chromophores)
    absorbance = design @ np.asarray(concentrations, dtype=np.float64)
    return observable_slope(absorbance, observable, scattering)[:, None] * design


def sensitivity_columns(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> NDArray[np.float64]:
    """Per-concentration sensitivity ``d(observable)/d(c_i)`` as rows ``(n_chromophores, n_x)``.

    The transposed :func:`jacobian` at the stored concentrations.
    """
    return jacobian(x, chromophores, None, observable, pathlength, scattering).T
