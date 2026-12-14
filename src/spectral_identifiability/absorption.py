"""Multi-chromophore absorption and its conversion to reflectance.

Each chromophore carries a *concentration* and a *molar absorptivity* spectrum
built from the line shapes in :mod:`spectral_identifiability.lineshapes`. Total absorbance is the
concentration-weighted sum of those spectra (Beer-Lambert)::

    A(x) = sum_i  c_i * pathlength * eps_i(x)

Absorbance is then mapped to diffuse **reflectance** via the Kubelka-Munk
remission function -- a *nonlinear* transform. Because the map is nonlinear, the
sensitivity of the observable to each concentration is reweighted across the
grid, which can change how *identifiable* the individual concentrations are.

That is the question this module is built to probe: does reflectance help tell
two chromophore concentrations apart when their absorption peaks **overlap**, as
opposed to when they are well **separated**? Identifiability is measured by
reusing :func:`spectral_identifiability.identifiability.spectral_similarity` on the per-
concentration sensitivity columns -- a cosine near 1 means the two species are
confounded (hard to fit independently).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from spectral_identifiability.identifiability import Similarity, spectral_similarity
from spectral_identifiability.lineshapes import add_peak

__all__ = [
    "Chromophore",
    "total_absorbance",
    "component_absorbances",
    "transmittance",
    "reflectance",
    "sensitivity_columns",
    "pair_identifiability",
    "condition_number",
    "design_matrix",
    "forward",
    "absorbance_from_reflectance",
    "absorbance_from_transmittance",
    "recover_concentrations_wls",
    "recover_concentrations_nls",
    "recover_concentrations_nwls",
    "cramer_rao_bound_noise",
    "jacobian",
    "fisher_information",
    "cramer_rao_bound",
    "validate_cramer_rao",
    "fisher_information_combined",
    "cramer_rao_bound_combined",
    "recover_concentrations_joint",
    "predicted_parameter_std",
    "validate_error_prediction",
    "recover_concentrations",
    "identifiability_under_noise",
]


@dataclass
class Chromophore:
    """An absorbing species: a concentration plus a peak-built spectrum.

    ``peaks`` is a list of keyword dicts passed straight to
    :func:`spectral_identifiability.lineshapes.add_peak`, e.g.::

        Chromophore(
            name="oxy",
            concentration=0.7,
            peaks=[{"center": 540, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0},
                   {"center": 576, "shape": "gaussian", "fwhm": 25, "amplitude": 0.9}],
        )

    The ``amplitude`` of each peak is read as the molar absorptivity (extinction)
    contribution at the peak center; ``concentration`` and ``pathlength`` then
    scale the absorptivity into absorbance.
    """

    name: str
    concentration: float
    peaks: list[dict[str, Any]] = field(default_factory=list)

    def molar_absorptivity(self, x: ArrayLike) -> NDArray[np.float64]:
        """Concentration-independent absorptivity spectrum eps(x) (sum of peaks)."""
        x = np.asarray(x, dtype=np.float64)
        eps = np.zeros_like(x)
        for peak in self.peaks:
            spec = dict(peak)
            center = spec.pop("center")
            eps = add_peak(eps, x, center, **spec)
        return eps

    def absorbance(self, x: ArrayLike, pathlength: float = 1.0) -> NDArray[np.float64]:
        """Beer-Lambert absorbance contribution of this chromophore alone."""
        return self.concentration * pathlength * self.molar_absorptivity(x)


def total_absorbance(
    x: ArrayLike,
    chromophores: list[Chromophore],
    pathlength: float = 1.0,
) -> NDArray[np.float64]:
    """Total Beer-Lambert absorbance summed over all chromophores."""
    x = np.asarray(x, dtype=np.float64)
    a = np.zeros_like(x)
    for chromophore in chromophores:
        a += chromophore.absorbance(x, pathlength)
    return a


def component_absorbances(
    x: ArrayLike,
    chromophores: list[Chromophore],
    pathlength: float = 1.0,
) -> NDArray[np.float64]:
    """Per-chromophore absorbance stacked as rows ``(n_chromophores, n_x)``."""
    return np.stack([c.absorbance(x, pathlength) for c in chromophores])


def transmittance(absorbance: ArrayLike) -> NDArray[np.float64]:
    """Beer-Lambert transmittance ``T = 10 ** (-A)`` in ``[0, 1]``."""
    return np.power(10.0, -np.asarray(absorbance, dtype=np.float64))


def reflectance(absorbance: ArrayLike, scattering: float = 1.0) -> NDArray[np.float64]:
    """Diffuse reflectance from absorbance via inverse Kubelka-Munk.

    For an optically thick (semi-infinite) diffuse scatterer the Kubelka-Munk
    remission function is ``F(R) = (1 - R) ** 2 / (2 R) = k / s``, with ``k`` the
    absorption coefficient and ``s`` the scattering coefficient. Taking ``k``
    proportional to the absorbance and ``s = scattering`` constant inverts to::

        R = 1 + (k/s) - sqrt((k/s) ** 2 + 2 (k/s))

    ``R`` is 1 where there is no absorption and decreases monotonically toward 0
    as absorbance grows. The map is nonlinear -- that nonlinearity is exactly
    what can make reflectance behave differently from absorbance for
    identifiability.

    Parameters
    ----------
    absorbance : array_like
        Absorbance spectrum (proportional to the absorption coefficient ``k``).
    scattering : float
        Scattering coefficient ``s`` (> 0). Larger values flatten the
        nonlinearity (reflectance becomes a more linear function of absorbance).
    """
    if scattering <= 0:
        raise ValueError("scattering must be positive")
    ks = np.asarray(absorbance, dtype=np.float64) / scattering
    return 1.0 + ks - np.sqrt(ks**2 + 2.0 * ks)


def _d_reflectance_d_absorbance(
    absorbance: NDArray[np.float64], scattering: float
) -> NDArray[np.float64]:
    """Derivative ``dR/dA`` of the inverse Kubelka-Munk reflectance.

    With ``u = A / s``: ``dR/dA = (1/s) * (1 - (u + 1) / sqrt(u ** 2 + 2u))``.
    The slope diverges as ``u -> 0``; that point is guarded and returned as 0.
    """
    u = np.asarray(absorbance, dtype=np.float64) / scattering
    root = np.sqrt(u**2 + 2.0 * u)
    safe = np.where(root > 0.0, root, np.nan)
    deriv = (1.0 / scattering) * (1.0 - (u + 1.0) / safe)
    return np.nan_to_num(deriv, nan=0.0)


def sensitivity_columns(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> NDArray[np.float64]:
    """Jacobian of an observable w.r.t. each concentration, as stacked rows.

    Row ``i`` is ``d(observable) / d(c_i)`` sampled over ``x``. For absorbance
    this is just ``pathlength * eps_i`` and is independent of the
    concentrations. For reflectance and transmittance it is the chain rule
    ``(d obs / dA) * (pathlength * eps_i)``, so the nonlinear factor reweights
    every column by position on the grid -- which is what can change
    identifiability between observables.

    Parameters
    ----------
    observable : {"absorbance", "reflectance", "transmittance"}

    Returns
    -------
    NDArray[np.float64]
        Array of shape ``(n_chromophores, n_x)``.
    """
    x = np.asarray(x, dtype=np.float64)
    eps = np.stack([pathlength * c.molar_absorptivity(x) for c in chromophores])
    if observable == "absorbance":
        return eps

    a = total_absorbance(x, chromophores, pathlength)
    if observable == "reflectance":
        factor = _d_reflectance_d_absorbance(a, scattering)
    elif observable == "transmittance":
        factor = -np.log(10.0) * np.power(10.0, -a)
    else:
        raise ValueError(f"unknown observable: {observable!r}")
    return factor * eps


def condition_number(columns: NDArray[np.float64]) -> float:
    """Condition number of the sensitivity Gram matrix ``columns @ columns.T``.

    Large values flag a near-degenerate fitting problem: small changes in the
    observable map to large, poorly determined changes in concentration.
    """
    gram = columns @ columns.T
    return float(np.linalg.cond(gram))


def pair_identifiability(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> tuple[Similarity, float]:
    """Identifiability of a *two*-chromophore mixture under one observable.

    Builds the two per-concentration sensitivity columns and compares them with
    :func:`spectral_identifiability.identifiability.spectral_similarity`. The columns are reduced
    to magnitude first (reflectance/transmittance sensitivities are signed),
    which leaves the cosine/overlap measures unchanged while satisfying that
    function's positivity requirement.

    Returns
    -------
    (Similarity, float)
        The similarity bundle (``.cosine`` near 1 == confounded == poorly
        identifiable) and the Gram condition number for the same columns.
    """
    if len(chromophores) != 2:
        raise ValueError("pair_identifiability expects exactly two chromophores")
    columns = sensitivity_columns(
        x, chromophores, observable, pathlength, scattering
    )
    sim = spectral_similarity(np.abs(columns[0]), np.abs(columns[1]), x)
    return sim, condition_number(columns)


# --------------------------------------------------------------------------- #
# Forward modelling and concentration recovery (for noise experiments)        #
# --------------------------------------------------------------------------- #


def design_matrix(
    x: ArrayLike,
    chromophores: list[Chromophore],
    pathlength: float = 1.0,
) -> NDArray[np.float64]:
    """Linear-unmixing design matrix ``D`` with columns ``pathlength * eps_i``.

    Shape ``(n_x, n_chromophores)``. Absorbance is ``D @ concentrations``, so
    least-squares against ``D`` recovers concentrations from an absorbance
    spectrum.
    """
    x = np.asarray(x, dtype=np.float64)
    return np.stack(
        [pathlength * c.molar_absorptivity(x) for c in chromophores], axis=1
    )


def forward(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> NDArray[np.float64]:
    """Clean (noise-free) observable produced by the mixture's true concentrations."""
    a = total_absorbance(x, chromophores, pathlength)
    if observable == "absorbance":
        return a
    if observable == "reflectance":
        return reflectance(a, scattering)
    if observable == "transmittance":
        return transmittance(a)
    raise ValueError(f"unknown observable: {observable!r}")


def absorbance_from_reflectance(
    r: ArrayLike, scattering: float = 1.0
) -> NDArray[np.float64]:
    """Invert Kubelka-Munk: recover absorbance from reflectance, ``A = s * F(R)``.

    ``F(R) = (1 - R) ** 2 / (2 R)`` is the Kubelka-Munk remission function. This
    is the inverse of :func:`reflectance`. It *amplifies* noise as ``R -> 0``
    (deep absorption), which is the key reason measuring in reflectance space can
    hurt concentration recovery even when its sensitivity geometry looks better.
    """
    r = np.clip(np.asarray(r, dtype=np.float64), 1e-6, 1.0)
    return scattering * (1.0 - r) ** 2 / (2.0 * r)


def absorbance_from_transmittance(t: ArrayLike) -> NDArray[np.float64]:
    """Invert Beer-Lambert transmittance: ``A = -log10(T)``."""
    t = np.clip(np.asarray(t, dtype=np.float64), 1e-12, None)
    return -np.log10(t)


def recover_concentrations(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observed: ArrayLike,
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
    method: str = "linear",
    noise=None,
) -> NDArray[np.float64]:
    """Least-squares estimate of concentrations from a (possibly noisy) observable.

    The chromophores supply only their *shapes* (molar absorptivities); their
    stored concentrations are ignored.

    Estimators (``method``):

    * ``"linear"`` (default) -- map the observable *back* to absorbance
      (identity / inverse-KM / inverse-Beer-Lambert) and linearly unmix against
      the design matrix. Fast, but for reflectance the back-mapping amplifies
      noise as ``R -> 0`` (see :func:`absorbance_from_reflectance`).
    * ``"wls"`` -- weighted linear least squares with inverse-variance weights
      (see :func:`recover_concentrations_wls`). Still a closed-form linear
      solve, but downweights the noise-amplified points, recovering most of what
      ``"nls"`` gets for reflectance.
    * ``"nls"`` -- nonlinear least squares *in the measurement space*: forward-
      model the observable from trial concentrations and fit
      ``observed``. Noise is never inverted, so for reflectance this is the
      statistically correct estimator and avoids the inversion blow-up.
    * ``"nwls"`` -- nonlinear *weighted* least squares (requires ``noise=``): NLS
      with inverse-variance weights from the noise model. The maximum-likelihood
      estimator for *heteroscedastic* noise (Poisson, proportional); reduces to
      ``"nls"`` for homoscedastic Gaussian noise.

    For ``"absorbance"`` the linear and nls methods coincide (linear forward map).
    """
    if method == "linear":
        return _recover_linear(
            x, chromophores, observed, observable, pathlength, scattering
        )
    if method == "wls":
        return recover_concentrations_wls(
            x, chromophores, observed, observable, "auto", pathlength, scattering
        )
    if method == "nls":
        return recover_concentrations_nls(
            x, chromophores, observed, observable, pathlength, scattering
        )
    if method == "nwls":
        if noise is None:
            raise ValueError("method='nwls' requires a noise model (noise=...)")
        return recover_concentrations_nwls(
            x, chromophores, observed, noise, observable, pathlength, scattering
        )
    raise ValueError(f"unknown method: {method!r}")


def _recover_linear(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observed: ArrayLike,
    observable: str,
    pathlength: float,
    scattering: float,
) -> NDArray[np.float64]:
    d = design_matrix(x, chromophores, pathlength)
    if observable == "absorbance":
        a = np.asarray(observed, dtype=np.float64)
    elif observable == "reflectance":
        a = absorbance_from_reflectance(observed, scattering)
    elif observable == "transmittance":
        a = absorbance_from_transmittance(observed)
    else:
        raise ValueError(f"unknown observable: {observable!r}")
    concentrations, *_ = np.linalg.lstsq(d, a, rcond=None)
    return concentrations


def recover_concentrations_wls(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observed: ArrayLike,
    observable: str = "absorbance",
    weights: ArrayLike | str = "auto",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> NDArray[np.float64]:
    """Weighted linear least-squares recovery (inverse-variance unmixing).

    Solves the weighted normal equations ``(D^T W D) c = D^T W a`` with ``W`` a
    diagonal of per-point weights. The optimal (minimum-variance / maximum-
    likelihood for Gaussian noise) choice is the **inverse variance** of each
    point's absorbance-space residual, ``w_k = 1 / var(a_k)``.

    This is the right fix for the reflectance inversion. Mapping ``R -> A`` with
    Kubelka-Munk turns uniform measurement noise into *heteroscedastic*
    absorbance noise: ``var(a_k) = (dA/dR)^2 * sigma_R^2``, which explodes as
    ``R -> 0``. Plain (unweighted) least squares trusts those blown-up points
    equally and is wrecked by them; inverse-variance weighting downweights them
    by ``w_k ∝ (dR/dA)^2``, recovering most of what nonlinear least squares gets
    -- while staying a closed-form linear solve.

    Parameters
    ----------
    weights : array_like or "auto"
        Per-point weights in absorbance space. ``"auto"`` uses uniform weights
        for absorbance/transmittance and the propagated ``(dR/dA)^2`` for
        reflectance (the inverse-variance weights, up to the unknown overall
        ``sigma_R`` scale, which cancels in the solution).
    """
    x = np.asarray(x, dtype=np.float64)
    d = design_matrix(x, chromophores, pathlength)
    if observable == "absorbance":
        a = np.asarray(observed, dtype=np.float64)
    elif observable == "reflectance":
        a = absorbance_from_reflectance(observed, scattering)
    elif observable == "transmittance":
        a = absorbance_from_transmittance(observed)
    else:
        raise ValueError(f"unknown observable: {observable!r}")

    if isinstance(weights, str):
        if weights != "auto":
            raise ValueError(f"unknown weights spec: {weights!r}")
        if observable == "reflectance":
            # Inverse-variance weight ∝ (dR/dA)^2. The derivative must be
            # evaluated at a *noise-decoupled* absorbance, NOT at the per-trial
            # inverted ``a``: weights correlated with the noise realization bias
            # the estimate (errors-in-variables). So take one reweighting step --
            # an unweighted fit gives a clean predicted spectrum, and the weights
            # come from that.
            c0, *_ = np.linalg.lstsq(d, a, rcond=None)
            clean_a = d @ c0
            w = _d_reflectance_d_absorbance(clean_a, scattering) ** 2
        else:
            w = np.ones_like(a)
    else:
        w = np.asarray(weights, dtype=np.float64)

    dtw = d.T * w  # (n_params, n_x)
    concentrations = np.linalg.solve(dtw @ d, dtw @ a)
    return concentrations


def recover_concentrations_nls(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observed: ArrayLike,
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
    x0: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Nonlinear least-squares recovery: fit the observable directly, no inversion.

    Minimizes ``|| forward(c) - observed ||^2`` over concentrations ``c`` with
    :func:`scipy.optimize.least_squares`. Because the residual is formed in the
    measurement space, additive measurement noise stays additive and well-behaved
    -- there is no ``1/R`` inversion to amplify it. The linear estimate is used as
    the starting guess unless ``x0`` is given.
    """
    x = np.asarray(x, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    d = design_matrix(x, chromophores, pathlength)

    def model(c: NDArray[np.float64]) -> NDArray[np.float64]:
        a = d @ c
        if observable == "absorbance":
            return a
        if observable == "reflectance":
            return reflectance(a, scattering)
        if observable == "transmittance":
            return transmittance(a)
        raise ValueError(f"unknown observable: {observable!r}")

    if x0 is None:
        x0 = _recover_linear(
            x, chromophores, observed, observable, pathlength, scattering
        )
    x0 = np.asarray(x0, dtype=np.float64)

    result = least_squares(lambda c: model(c) - observed, x0, method="lm")
    return result.x


def recover_concentrations_nwls(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observed: ArrayLike,
    noise,
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
    n_reweight: int = 2,
    x0: ArrayLike | None = None,
    space: str = "measurement",
) -> NDArray[np.float64]:
    """Nonlinear *weighted* least squares: NLS plus inverse-variance weights.

    Minimizes ``sum_k w_k (forward(c)_k - observed_k)^2`` where the weights
    ``w_k = 1 / noise.variance(forward(c))_k`` are the inverse per-point variance
    of the noise model (see :meth:`spectral_identifiability.noise.NoiseModel.variance`). This is
    the maximum-likelihood estimator for *heteroscedastic* noise -- Poisson (shot)
    or proportional noise, where the spread differs across wavelength -- so it
    reaches the Cramer-Rao bound where plain :func:`recover_concentrations_nls`
    (which weights every point equally) does not.

    For homoscedastic Gaussian noise the weights are uniform and NWLS coincides
    with NLS. The weights are evaluated at a *noise-decoupled* prediction (the
    current fit's clean spectrum, refreshed over ``n_reweight`` IRLS steps), not
    at the noisy data -- weighting on the data itself would bias the estimate
    (errors-in-variables), the same subtlety as in
    :func:`recover_concentrations_wls`.

    Parameters
    ----------
    space : {"measurement", "absorbance"}
        Which space the weighted residual is formed in. ``"measurement"``
        (default) fits in the *observable's own* space (e.g. reflectance) -- the
        noise stays where it physically is. ``"absorbance"`` first transforms the
        data to absorbance (inverse Kubelka-Munk for reflectance), propagates the
        noise variance through that inversion via the delta method
        ``var(A) = (dA/dR)^2 var(R)``, and fits the linear absorbance model with
        those weights. The two coincide for the ``"absorbance"`` observable;
        for ``"reflectance"`` they differ because the inversion makes the
        transformed noise non-Gaussian and biased (Jensen), which the diagonal
        weighting cannot fully correct.

    Raises ``NotImplementedError`` if the noise model has no diagonal variance
    (e.g. correlated :class:`spectral_identifiability.noise.BaselineDrift`).
    """
    x = np.asarray(x, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    d = design_matrix(x, chromophores, pathlength)

    if space == "absorbance" and observable == "reflectance":
        return _nwls_absorbance_space(d, observed, noise, scattering, n_reweight)
    if space not in ("measurement", "absorbance"):
        raise ValueError(f"unknown space: {space!r}")

    def model(c: NDArray[np.float64]) -> NDArray[np.float64]:
        a = d @ c
        if observable == "absorbance":
            return a
        if observable == "reflectance":
            return reflectance(a, scattering)
        if observable == "transmittance":
            return transmittance(a)
        raise ValueError(f"unknown observable: {observable!r}")

    if x0 is None:
        x0 = recover_concentrations_nls(
            x, chromophores, observed, observable, pathlength, scattering
        )
    c = np.asarray(x0, dtype=np.float64)

    for _ in range(max(1, n_reweight)):
        var = np.asarray(noise.variance(model(c)), dtype=np.float64)
        # Floor tiny/zero variances (e.g. shot noise where the signal is ~0).
        floor = np.max(var) * 1e-12 if np.max(var) > 0 else 1.0
        sqrt_w = 1.0 / np.sqrt(np.maximum(var, floor))
        result = least_squares(lambda cc: sqrt_w * (model(cc) - observed), c, method="lm")
        c = result.x
    return c


def _nwls_absorbance_space(
    d: NDArray[np.float64],
    observed_r: NDArray[np.float64],
    noise,
    scattering: float,
    n_reweight: int,
) -> NDArray[np.float64]:
    """Weighted fit in absorbance space: invert R->A, propagate variance, IRLS.

    Data is transformed once (``A_obs = KM^-1(R_obs)``); the absorbance model
    ``A(c) = D c`` is linear, so each IRLS step is a closed-form weighted solve.
    Weights are ``1 / var(A)`` with ``var(A) = (dA/dR)^2 var(R)`` evaluated at the
    *noise-decoupled* predicted reflectance (current fit), not at the noisy data.
    """
    a_obs = absorbance_from_reflectance(observed_r, scattering)
    c, *_ = np.linalg.lstsq(d, a_obs, rcond=None)
    for _ in range(max(1, n_reweight)):
        r_pred = reflectance(d @ c, scattering)
        var_r = np.asarray(noise.variance(r_pred), dtype=np.float64)
        drda = _d_reflectance_d_absorbance(d @ c, scattering)
        # var(A) = (dA/dR)^2 var(R) = var(R) / (dR/dA)^2; weight = 1/var(A).
        denom = np.maximum(drda**2, np.max(drda**2) * 1e-12)
        var_a = var_r / denom
        floor = np.max(var_a) * 1e-12 if np.max(var_a) > 0 else 1.0
        w = 1.0 / np.maximum(var_a, floor)
        dtw = d.T * w
        c = np.linalg.solve(dtw @ d, dtw @ a_obs)
    return c


def cramer_rao_bound_noise(
    x: ArrayLike,
    chromophores: list[Chromophore],
    noise,
    concentrations: ArrayLike | None = None,
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> NDArray[np.float64]:
    """Cramer-Rao bound for a (possibly heteroscedastic) noise model.

    Generalizes :func:`cramer_rao_bound` to a non-constant noise covariance:
    ``F = J^T Sigma^-1 J`` with ``Sigma = diag(noise.variance(clean))`` evaluated
    at the true concentrations' clean observable. This is the floor the NWLS /
    maximum-likelihood estimator attains; plain NLS (uniform weights) generally
    sits above it for heteroscedastic noise.
    """
    if concentrations is None:
        c = np.array([ch.concentration for ch in chromophores], dtype=np.float64)
    else:
        c = np.asarray(concentrations, dtype=np.float64)
    j = jacobian(x, chromophores, c, observable, pathlength, scattering)
    clean = forward(x, chromophores, observable, pathlength, scattering)
    var = np.asarray(noise.variance(clean), dtype=np.float64)
    floor = np.max(var) * 1e-12 if np.max(var) > 0 else 1.0
    inv_var = 1.0 / np.maximum(var, floor)
    fisher = (j.T * inv_var) @ j
    return np.sqrt(np.diag(np.linalg.inv(fisher)))


def predicted_parameter_std(
    x: ArrayLike,
    chromophores: list[Chromophore],
    sigma: float,
    pathlength: float = 1.0,
) -> NDArray[np.float64]:
    """SVD-predicted standard deviation of each recovered concentration.

    Linear least-squares theory: for ``A = D @ c`` with i.i.d. Gaussian noise of
    std ``sigma`` in *absorbance* space, the estimate covariance is
    ``sigma**2 * (D^T D)^-1``. Via the SVD ``D = U S V^T`` this is
    ``sigma**2 * V S^-2 V^T``, so the predicted std of concentration ``i`` is

        sigma * sqrt( sum_j  V[i, j]**2 / s_j**2 ).

    This is the theoretical curve to compare the empirical Monte-Carlo RMSE
    against (see :func:`validate_error_prediction`). It is exact for the
    ``"absorbance"`` observable; for reflectance/transmittance the nonlinearity
    makes it only a local (small-noise) approximation.
    """
    d = design_matrix(x, chromophores, pathlength)
    _, s, vt = np.linalg.svd(d, full_matrices=False)
    cov_diag = np.sum((vt.T / s**2) * vt.T, axis=1)  # diag(V S^-2 V^T)
    return sigma * np.sqrt(cov_diag)


def validate_error_prediction(
    x: ArrayLike,
    chromophores: list[Chromophore],
    sigma: float,
    n_trials: int = 2000,
    pathlength: float = 1.0,
    seed: int | None = 0,
) -> dict:
    """Check SVD-predicted concentration error against empirical Monte-Carlo RMSE.

    Adds i.i.d. Gaussian noise of std ``sigma`` to the *absorbance* observable,
    recovers concentrations linearly ``n_trials`` times, and compares the
    empirical std/RMSE to :func:`predicted_parameter_std`. Also reports the
    design-matrix condition number ``kappa = s_max / s_min`` and the
    *error-amplification factor* ``empirical_rmse / sigma`` -- which is ~1 for a
    well-conditioned (kappa ~ 1) separated-peak problem and grows with kappa.

    Returns a dict with ``predicted_std``, ``empirical_std``, ``empirical_rmse``,
    their ``ratio`` (empirical / predicted, should be ~1), ``condition_number``,
    and ``amplification`` (= empirical_rmse / sigma).
    """
    from spectral_identifiability.noise import GaussianNoise

    rep = identifiability_under_noise(
        x,
        chromophores,
        GaussianNoise(sigma),
        observable="absorbance",
        n_trials=n_trials,
        pathlength=pathlength,
        seed=seed,
    )
    predicted = predicted_parameter_std(x, chromophores, sigma, pathlength)
    empirical_rmse = rep["rmse"]
    d = design_matrix(x, chromophores, pathlength)
    _, s, _ = np.linalg.svd(d, full_matrices=False)
    return {
        "sigma": sigma,
        "predicted_std": predicted,
        "empirical_std": rep["std"],
        "empirical_rmse": empirical_rmse,
        "ratio": empirical_rmse / predicted,
        "condition_number": float(s.max() / s.min()),
        "amplification": empirical_rmse / sigma,
    }


# --------------------------------------------------------------------------- #
# Fisher information and the Cramer-Rao bound                                  #
# --------------------------------------------------------------------------- #


def jacobian(
    x: ArrayLike,
    chromophores: list[Chromophore],
    concentrations: ArrayLike | None = None,
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> NDArray[np.float64]:
    """Jacobian ``J[k, i] = d(observable_k) / d(c_i)`` of the forward model.

    The observable is ``g(a)`` with ``a = D @ c`` (``D`` = :func:`design_matrix`),
    so by the chain rule ``J = diag(g'(a)) @ D``:

    * absorbance    -- ``g = id``,            ``J = D`` (concentration-independent);
    * reflectance   -- ``g = R(.)``,          ``J = (dR/dA) * D``;
    * transmittance -- ``g = 10**(-a)``,      ``J = (-ln10 * 10**-a) * D``.

    Evaluated at ``concentrations`` (defaults to the chromophores' stored values).
    Shape ``(n_x, n_chromophores)``.
    """
    x = np.asarray(x, dtype=np.float64)
    d = design_matrix(x, chromophores, pathlength)
    if concentrations is None:
        c = np.array([ch.concentration for ch in chromophores], dtype=np.float64)
    else:
        c = np.asarray(concentrations, dtype=np.float64)
    a = d @ c
    if observable == "absorbance":
        gprime = np.ones_like(a)
    elif observable == "reflectance":
        gprime = _d_reflectance_d_absorbance(a, scattering)
    elif observable == "transmittance":
        gprime = -np.log(10.0) * np.power(10.0, -a)
    else:
        raise ValueError(f"unknown observable: {observable!r}")
    return gprime[:, None] * d


def fisher_information(
    x: ArrayLike,
    chromophores: list[Chromophore],
    sigma: float,
    concentrations: ArrayLike | None = None,
    observable: str = "absorbance",
    pathlength: float = 1.0,
    scattering: float = 1.0,
) -> NDArray[np.float64]:
    """Fisher information matrix ``F = J^T Sigma^-1 J`` of the concentrations.

    For Gaussian measurement noise of std ``sigma`` that is i.i.d. *in the
    measurement (observable) space*, the noise covariance is ``Sigma = sigma^2 I``
    and ``F = (1 / sigma^2) * J^T J`` with ``J`` from :func:`jacobian`. ``F`` has
    shape ``(n_chromophores, n_chromophores)``; its inverse is the best
    achievable estimate covariance (the Cramer-Rao bound).
    """
    j = jacobian(x, chromophores, concentrations, observable, pathlength, scattering)
    return (j.T @ j) / sigma**2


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

    ``CRB_i = sqrt( (F^-1)_ii )`` with ``F`` the :func:`fisher_information`. No
    unbiased estimator can do better than this; the maximum-likelihood estimator
    (here nonlinear least squares, :func:`recover_concentrations_nls`) attains it
    asymptotically / in the small-noise limit.

    For the ``"absorbance"`` observable ``J = D`` and this reduces *exactly* to
    :func:`predicted_parameter_std` -- i.e. the SVD prediction already *was* the
    Cramer-Rao bound for the linear case. For reflectance, ``F = J^T J / sigma^2``
    with ``J = (dR/dA) D``, so ``F`` uses precisely the inverse-variance weights
    of :func:`recover_concentrations_wls` -- which is why WLS approaches the bound.
    """
    f = fisher_information(
        x, chromophores, sigma, concentrations, observable, pathlength, scattering
    )
    return np.sqrt(np.diag(np.linalg.inv(f)))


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
    """Check that the NLS (maximum-likelihood) estimator attains the Cramer-Rao bound.

    Adds Gaussian noise of std ``sigma`` in the measurement space, recovers with
    nonlinear least squares ``n_trials`` times, and compares the empirical std to
    :func:`cramer_rao_bound`. The ``efficiency`` (CRB / empirical std) should be
    ~1 and never exceed 1 by more than sampling error -- an estimator beating the
    bound would signal a bug or bias.

    Returns ``crb``, ``empirical_std``, ``empirical_rmse``, ``efficiency``
    (= crb / empirical_std), and the ``fisher`` matrix.
    """
    from spectral_identifiability.noise import GaussianNoise

    rep = identifiability_under_noise(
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
    crb = cramer_rao_bound(
        x, chromophores, sigma, None, observable, pathlength, scattering
    )
    return {
        "observable": observable,
        "crb": crb,
        "empirical_std": rep["std"],
        "empirical_rmse": rep["rmse"],
        "efficiency": crb / rep["std"],
        "fisher": fisher_information(
            x, chromophores, sigma, None, observable, pathlength, scattering
        ),
    }


# --------------------------------------------------------------------------- #
# Multimodal (data-fusion) recovery: combine several observables in one fit    #
# --------------------------------------------------------------------------- #


def fisher_information_combined(
    x: ArrayLike,
    chromophores: list[Chromophore],
    channels: list[dict],
    concentrations: ArrayLike | None = None,
    pathlength: float = 1.0,
) -> NDArray[np.float64]:
    """Fisher information of the concentrations from *several* observables jointly.

    Information from statistically independent measurement channels **adds**:
    ``F_total = sum_m  J_m^T Sigma_m^-1 J_m``. Each channel ``m`` is a dict
    ``{"observable": ..., "sigma": ..., "scattering": ..., "x": ...}``
    (``scattering`` optional, default 1.0; ``x`` optional, defaults to the shared
    grid -- pass a sub-range to model a detector that only covers part of the
    spectrum). This additivity is the whole reason multimodality helps. Crucially,
    redundant channels (e.g. absorbance and reflectance, which both encode the
    same ``D c``) add little, whereas *complementary* channels -- ones whose
    Jacobians constrain different concentration directions, such as a blue-window
    and a red-window detector -- can rescue a direction neither sees alone.
    """
    if not channels:
        raise ValueError("need at least one channel")
    f = None
    for spec in channels:
        j = jacobian(
            spec.get("x", x),
            chromophores,
            concentrations,
            spec["observable"],
            pathlength,
            spec.get("scattering", 1.0),
        )
        contrib = (j.T @ j) / spec["sigma"] ** 2
        f = contrib if f is None else f + contrib
    return f


def cramer_rao_bound_combined(
    x: ArrayLike,
    chromophores: list[Chromophore],
    channels: list[dict],
    concentrations: ArrayLike | None = None,
    pathlength: float = 1.0,
) -> NDArray[np.float64]:
    """Cramer-Rao std bound for a joint fit over several observables.

    ``sqrt(diag(F_total^-1))`` with ``F_total`` from
    :func:`fisher_information_combined`. Never larger than the bound of any
    single channel, and typically smaller (see that function).
    """
    f = fisher_information_combined(x, chromophores, channels, concentrations, pathlength)
    return np.sqrt(np.diag(np.linalg.inv(f)))


def recover_concentrations_joint(
    x: ArrayLike,
    chromophores: list[Chromophore],
    observations: list[ArrayLike],
    channels: list[dict],
    pathlength: float = 1.0,
    x0: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Joint nonlinear least-squares recovery from several observables at once.

    Minimizes the stacked, noise-weighted residual
    ``sum_m || (g_m(D c) - observed_m) / sigma_m ||^2`` over concentrations
    ``c``, where ``g_m`` is the forward map of channel ``m``. The per-channel
    ``1/sigma_m`` weighting makes this the maximum-likelihood estimator for
    independent Gaussian noise, so it attains
    :func:`cramer_rao_bound_combined`.

    ``observations`` is a list of measured spectra parallel to ``channels``.
    """
    if len(observations) != len(channels):
        raise ValueError("observations and channels must have equal length")
    x = np.asarray(x, dtype=np.float64)
    # Each channel may carry its own grid; cache its design matrix.
    designs = [
        design_matrix(spec.get("x", x), chromophores, pathlength) for spec in channels
    ]

    def model_for(spec: dict, d: NDArray[np.float64], c: NDArray[np.float64]) -> NDArray[np.float64]:
        a = d @ c
        obs = spec["observable"]
        if obs == "absorbance":
            return a
        if obs == "reflectance":
            return reflectance(a, spec.get("scattering", 1.0))
        if obs == "transmittance":
            return transmittance(a)
        raise ValueError(f"unknown observable: {obs!r}")

    obs_arrays = [np.asarray(o, dtype=np.float64) for o in observations]

    def residual(c: NDArray[np.float64]) -> NDArray[np.float64]:
        parts = [
            (model_for(spec, d, c) - o) / spec["sigma"]
            for spec, d, o in zip(channels, designs, obs_arrays)
        ]
        return np.concatenate(parts)

    if x0 is None:
        x0 = np.ones(len(chromophores), dtype=np.float64)
    result = least_squares(residual, np.asarray(x0, dtype=np.float64), method="lm")
    return result.x


def identifiability_under_noise(
    x: ArrayLike,
    chromophores: list[Chromophore],
    noise,
    observable: str = "absorbance",
    n_trials: int = 200,
    pathlength: float = 1.0,
    scattering: float = 1.0,
    seed: int | None = 0,
    method: str = "linear",
) -> dict:
    """Monte-Carlo: how badly does measurement noise corrupt recovered concentrations?

    Builds the clean observable from the chromophores' true concentrations,
    adds noise (``noise.apply(y, rng)`` -- any :class:`spectral_identifiability.noise.NoiseModel`)
    in the *measurement* space, recovers the concentrations by
    :func:`recover_concentrations` (``method`` ``"linear"`` or ``"nls"``), and
    repeats ``n_trials`` times.

    Returns a dict with the per-component ``bias``, ``std`` and ``rmse`` of the
    recovered concentrations, plus the empirical correlation matrix ``corr`` of
    the estimates. For two confounded chromophores the off-diagonal of ``corr``
    is strongly **negative** -- noise pushes the fit to trade one concentration
    for the other -- which is the operational fingerprint of poor identifiability.
    """
    rng = np.random.default_rng(seed)
    true = np.array([c.concentration for c in chromophores], dtype=np.float64)
    clean = forward(x, chromophores, observable, pathlength, scattering)

    estimates = np.empty((n_trials, len(chromophores)), dtype=np.float64)
    for k in range(n_trials):
        noisy = noise.apply(clean, rng)
        estimates[k] = recover_concentrations(
            x, chromophores, noisy, observable, pathlength, scattering, method, noise
        )

    bias = estimates.mean(axis=0) - true
    std = estimates.std(axis=0, ddof=1)
    rmse = np.sqrt(np.mean((estimates - true) ** 2, axis=0))
    corr = (
        np.corrcoef(estimates, rowvar=False)
        if len(chromophores) > 1
        else np.ones((1, 1))
    )
    return {
        "observable": observable,
        "true": true,
        "estimates": estimates,
        "bias": bias,
        "std": std,
        "rmse": rmse,
        "corr": np.atleast_2d(corr),
    }
