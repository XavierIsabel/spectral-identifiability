"""Spectral line-shape generators for absorption / Raman spectra.

Real spectral peaks are a blend of two broadening regimes:

* **Lorentzian** -- homogeneous broadening (natural lifetime, pressure /
  collisional). Sharp core, heavy tails.
* **Gaussian** -- inhomogeneous broadening (Doppler, instrumental response,
  sample inhomogeneity). Compact, fast-decaying tails.

When both act at once the true shape is their *convolution*, the **Voigt**
profile. A cheaper and very common approximation is the **pseudo-Voigt**, a
linear mix ``eta * L + (1 - eta) * G`` of the two.

All functions take a coordinate array ``x`` (a wavelength / wavenumber /
energy grid -- whatever your spectrum lives on) and return an array of the
same shape. Peaks are area-normalized unless an ``amplitude`` is given, in
which case ``amplitude`` becomes the peak height at the center.

Widths are specified as **FWHM** (full width at half maximum) throughout,
because that is what spectroscopists read off a plot.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import wofz

__all__ = [
    "gaussian",
    "lorentzian",
    "pseudo_voigt",
    "voigt",
    "add_peak",
    "sum_of_peaks",
]

# sqrt(8 ln 2): converts a Gaussian standard deviation sigma to its FWHM.
_FWHM_PER_SIGMA: float = 2.0 * math.sqrt(2.0 * math.log(2.0))


def gaussian(
    x: ArrayLike,
    center: float,
    fwhm: float,
    amplitude: float | None = None,
) -> NDArray[np.float64]:
    """Gaussian peak.

    Parameters
    ----------
    x : array_like
        Coordinate grid (e.g. wavelength array).
    center : float
        Peak position (same units as ``x``).
    fwhm : float
        Full width at half maximum (> 0).
    amplitude : float, optional
        Peak height at ``center``. If ``None`` (default) the peak is
        normalized to unit area.
    """
    if fwhm <= 0:
        raise ValueError("fwhm must be positive")
    x = np.asarray(x, dtype=np.float64)
    sigma = fwhm / _FWHM_PER_SIGMA
    z = (x - center) / sigma
    if amplitude is None:
        norm = 1.0 / (sigma * math.sqrt(2.0 * math.pi))  # unit area
    else:
        norm = amplitude  # exp(0) == 1 at center -> peak height == amplitude
    return norm * np.exp(-0.5 * z * z)


def lorentzian(
    x: ArrayLike,
    center: float,
    fwhm: float,
    amplitude: float | None = None,
) -> NDArray[np.float64]:
    """Lorentzian (Cauchy) peak.

    Parameters mirror :func:`gaussian`. ``fwhm`` is the full width at half
    maximum; the Lorentzian half-width is ``gamma = fwhm / 2``.
    """
    if fwhm <= 0:
        raise ValueError("fwhm must be positive")
    x = np.asarray(x, dtype=np.float64)
    gamma = fwhm / 2.0
    denom = (x - center) ** 2 + gamma**2
    if amplitude is None:
        norm = gamma / np.pi  # unit area
    else:
        norm = amplitude * gamma**2  # peak value at center == amplitude
    return norm / denom


def pseudo_voigt(
    x: ArrayLike,
    center: float,
    fwhm: float,
    eta: float = 0.5,
    amplitude: float | None = None,
) -> NDArray[np.float64]:
    """Pseudo-Voigt peak: linear mix of Lorentzian and Gaussian.

    ``eta * L + (1 - eta) * G`` where both components share the same FWHM.
    This is the cheap, standard fitting profile.

    Parameters
    ----------
    eta : float
        Mixing fraction in [0, 1]. ``eta = 0`` -> pure Gaussian,
        ``eta = 1`` -> pure Lorentzian.
    amplitude : float, optional
        Peak height at ``center``. If ``None`` the result has unit area
        (each component is area-normalized before mixing, so the mix is too).
    """
    if not 0.0 <= eta <= 1.0:
        raise ValueError("eta must be in [0, 1]")
    g = gaussian(x, center, fwhm)  # unit-area components
    lo = lorentzian(x, center, fwhm)
    profile = eta * lo + (1.0 - eta) * g
    if amplitude is None:
        return profile  # already unit area (convex combo of unit-area shapes)
    peak = eta * lorentzian(center, center, fwhm) + (1.0 - eta) * gaussian(center, center, fwhm)
    return amplitude * profile / peak


def voigt(
    x: ArrayLike,
    center: float,
    fwhm_gauss: float,
    fwhm_lorentz: float,
    amplitude: float | None = None,
) -> NDArray[np.float64]:
    """True Voigt profile: the convolution of a Gaussian and a Lorentzian.

    Evaluated exactly via the Faddeeva function ``wofz``. Unlike
    :func:`pseudo_voigt`, the Gaussian and Lorentzian contributions have
    independent widths -- which maps directly onto physics: ``fwhm_gauss``
    is the Doppler/instrumental part, ``fwhm_lorentz`` the lifetime/pressure
    part.

    Parameters
    ----------
    fwhm_gauss : float
        FWHM of the Gaussian component (>= 0).
    fwhm_lorentz : float
        FWHM of the Lorentzian component (>= 0).
    amplitude : float, optional
        Peak height at ``center``. If ``None`` the peak has unit area.
    """
    if fwhm_gauss < 0 or fwhm_lorentz < 0:
        raise ValueError("widths must be non-negative")
    if fwhm_gauss == 0 and fwhm_lorentz == 0:
        raise ValueError("at least one width must be positive")
    x = np.asarray(x, dtype=np.float64)
    sigma = fwhm_gauss / _FWHM_PER_SIGMA
    gamma = fwhm_lorentz / 2.0

    # Pure-Lorentzian limit: sigma -> 0 makes the wofz argument diverge.
    if sigma == 0:
        return lorentzian(x, center, fwhm_lorentz, amplitude)

    profile = _unit_area_voigt(x - center, sigma, gamma)
    if amplitude is None:
        return profile
    peak = float(_unit_area_voigt(np.float64(0.0), sigma, gamma))
    return amplitude * profile / peak


def _unit_area_voigt(
    offset: NDArray[np.float64], sigma: float, gamma: float
) -> NDArray[np.float64]:
    """Unit-area Voigt profile at ``offset`` from the center (Faddeeva function)."""
    z = (offset + 1j * gamma) / (sigma * math.sqrt(2.0))
    return (np.real(wofz(z)) / (sigma * math.sqrt(2.0 * math.pi))).astype(np.float64)


def add_peak(
    spectrum: NDArray[np.float64],
    x: ArrayLike,
    center: float,
    *,
    shape: str = "pseudo_voigt",
    **kwargs: float,
) -> NDArray[np.float64]:
    """Return ``spectrum`` plus one peak of the chosen line shape.

    Stack several peaks on one grid::

        x = np.linspace(400, 700, 3000)
        y = np.zeros_like(x)
        y = add_peak(y, x, 532, shape="voigt",
                     fwhm_gauss=2.0, fwhm_lorentz=1.0, amplitude=1.0)
        y = add_peak(y, x, 620, shape="lorentzian", fwhm=4.0, amplitude=0.5)

    Parameters
    ----------
    spectrum : ndarray
        Existing intensity array (same shape as ``x``). A copy is returned;
        the input is not mutated.
    shape : {'gaussian', 'lorentzian', 'pseudo_voigt', 'voigt'}
        Which line shape to add.
    **kwargs
        Passed through to the chosen shape function (``fwhm``, ``eta``,
        ``fwhm_gauss``, ``fwhm_lorentz``, ``amplitude``, ...).
    """
    shapes = {
        "gaussian": gaussian,
        "lorentzian": lorentzian,
        "pseudo_voigt": pseudo_voigt,
        "voigt": voigt,
    }
    if shape not in shapes:
        raise ValueError(f"unknown shape {shape!r}; choose from {sorted(shapes)}")
    return np.asarray(spectrum, dtype=np.float64) + shapes[shape](x, center, **kwargs)


def sum_of_peaks(x: ArrayLike, peaks: list[dict[str, Any]]) -> NDArray[np.float64]:
    """Spectrum made of several peaks, each a keyword dict for :func:`add_peak`.

    Every dict carries a ``"center"`` plus the shape keywords, e.g.
    ``{"center": 540, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}``.
    An empty list gives an all-zero spectrum.
    """
    x = np.asarray(x, dtype=np.float64)
    spectrum = np.zeros_like(x)
    for peak in peaks:
        shape_keywords = dict(peak)
        center = shape_keywords.pop("center")
        spectrum = add_peak(spectrum, x, center, **shape_keywords)
    return spectrum
