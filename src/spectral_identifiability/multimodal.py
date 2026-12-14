"""General multi-sensor fusion for n chromophores with partial sensitivity.

The simple fusion (``*_combined`` / ``*_joint`` in :mod:`spectral_identifiability.error_bounds`
and :mod:`spectral_identifiability.estimators`) assumes every channel sees the *same*
chromophore spectra (one shared design matrix). Real
instruments don't: a **Raman** probe sees a species through sharp, well-separated
vibrational lines (intensity linear in concentration), a **DRS** (diffuse
reflectance) probe sees it through broad, overlapping electronic bands (nonlinear
Kubelka-Munk), and either probe may be **blind** to a given species altogether.

This module models that with a :class:`Sensor`: an explicit design matrix
``D`` of shape ``(n_points, n_chromophores)`` whose column ``i`` is how that
sensor responds to chromophore ``i`` (a **zero column** == blind to ``i``), plus a
link function (``"linear"`` or ``"reflectance"``) and a noise level. The
concentration vector ``c`` (length ``n``) is *shared* across all sensors -- it is
the same physical sample -- so a joint fit pools every sensor's information.

The key facts this exposes, which the clean blind-window demo could not:

* Fisher information **adds** across sensors: ``F = sum_m J_m^T Sigma_m^-1 J_m``.
* A species is **identifiable** iff the stacked design matrix (all sensors'
  columns) has full column rank ``n``. A species seen by *no* sensor has an
  all-zero column everywhere -> infinite CRB.
* But identifiability is not all-or-nothing per species: because the Fisher
  matrix couples species, a sensor that pins down species A precisely can sharpen
  species B *even if it never sees B* -- by removing the A/B ambiguity in a second
  sensor that sees both. (See ``demos/sensor_fusion_demo.py``.)

Everything is written for arbitrary ``n`` chromophores and arbitrary sensors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from spectral_identifiability.forward_model import (
    OBSERVABLES,
    Chromophore,
    design_matrix,
    observable_slope,
    observe,
)
from spectral_identifiability.lineshapes import sum_of_peaks

__all__ = [
    "Sensor",
    "build_design",
    "sensitivity_matrix",
    "is_identifiable",
    "sensor_forward",
    "sensor_jacobian",
    "fisher_total",
    "cramer_rao_bound_total",
    "mediation_decomposition",
    "mediation_decomposition_blocks",
    "recover_concentrations_sensors",
    "channels_as_sensors",
]

# Which forward-model observable each sensor link applies to the linear signal.
LINK_TO_OBSERVABLE = {
    "linear": "absorbance",
    "reflectance": "reflectance",
    "transmittance": "transmittance",
}

# A design column with norm below this is treated as all-zero: the sensor is blind
# to that chromophore.
BLIND_COLUMN_TOL = 1e-12

# Fisher eigenvalues below this fraction of the largest are treated as zero: the
# data carry no information along that eigen-direction.
NULL_EIGENVALUE_RTOL = 1e-10

# A species whose squared loading on a null eigen-direction exceeds this is
# unconstrained (infinite Cramer-Rao bound).
NULL_LOADING_TOL = 1e-12


@dataclass
class Sensor:
    """One measurement modality with explicit per-chromophore sensitivity.

    Parameters
    ----------
    name : str
        Label, e.g. ``"raman"`` or ``"drs"``.
    design : ndarray, shape (n_points, n_chromophores)
        Column ``i`` is this sensor's response spectrum to a unit concentration of
        chromophore ``i``. A zero column means the sensor is **blind** to ``i``.
    sigma : float
        Std of i.i.d. Gaussian measurement noise in this sensor's signal space.
    link : {"linear", "reflectance", "transmittance"}
        Forward map from the linear signal ``a = design @ c`` to the observable.
        ``"linear"`` suits Raman / fluorescence / absorbance; ``"reflectance"``
        applies Kubelka-Munk (for DRS); ``"transmittance"`` is ``10**-a``.
    scattering : float
        Kubelka-Munk scattering coefficient (only used when ``link='reflectance'``).
    """

    name: str
    design: NDArray[np.float64]
    sigma: float
    link: str = "linear"
    scattering: float = 1.0

    @property
    def n_chromophores(self) -> int:
        """Number of chromophores (columns of the design matrix)."""
        return self.design.shape[1]

    def sees(self, tol: float = BLIND_COLUMN_TOL) -> NDArray[np.bool_]:
        """Boolean array: which chromophores this sensor responds to (nonzero column)."""
        return np.linalg.norm(self.design, axis=0) > tol


def build_design(
    grid: ArrayLike, species_peaks: list[list[dict] | None]
) -> NDArray[np.float64]:
    """Build a sensor design matrix from per-species peak lists.

    ``species_peaks[i]`` is a list of peak dicts (``{"center", "shape", ...}``,
    same convention as :class:`spectral_identifiability.absorption.Chromophore`) describing how
    chromophore ``i`` appears in this sensor, or ``None`` if the sensor is blind to
    it (-> zero column). Returns shape ``(len(grid), len(species_peaks))``.
    """
    return np.stack([sum_of_peaks(grid, peaks or []) for peaks in species_peaks], axis=1)


def sensitivity_matrix(sensors: list[Sensor], tol: float = BLIND_COLUMN_TOL) -> NDArray[np.bool_]:
    """Boolean ``(n_sensors, n_chromophores)``: which sensor sees which species."""
    return np.stack([s.sees(tol) for s in sensors])


def is_identifiable(sensors: list[Sensor], tol: float | None = None) -> bool:
    """True iff the stacked design matrix has full column rank (all ``c`` recoverable)."""
    stacked = np.vstack([s.design for s in sensors])
    rank = np.linalg.matrix_rank(stacked, tol=tol)
    return bool(rank == stacked.shape[1])


def _observable(sensor: Sensor) -> str:
    """Forward-model observable matching the sensor's link function."""
    if sensor.link not in LINK_TO_OBSERVABLE:
        raise ValueError(f"unknown link: {sensor.link!r}")
    return LINK_TO_OBSERVABLE[sensor.link]


def sensor_forward(sensor: Sensor, c: ArrayLike) -> NDArray[np.float64]:
    """Clean observable this sensor produces for concentrations ``c``."""
    signal = sensor.design @ np.asarray(c, dtype=np.float64)
    return observe(signal, _observable(sensor), sensor.scattering)


def sensor_jacobian(sensor: Sensor, c: ArrayLike) -> NDArray[np.float64]:
    """Jacobian ``d(observable)/dc`` of one sensor at ``c`` (chain rule on the link)."""
    signal = sensor.design @ np.asarray(c, dtype=np.float64)
    slope = observable_slope(signal, _observable(sensor), sensor.scattering)
    return slope[:, None] * sensor.design


def fisher_total(sensors: list[Sensor], c: ArrayLike) -> NDArray[np.float64]:
    """Total Fisher information ``sum_m J_m^T J_m / sigma_m^2`` over all sensors.

    Information from independent sensors adds. Shape ``(n, n)`` where ``n`` is the
    number of chromophores. Off-diagonal terms couple species -- which is why one
    sensor can sharpen a species another sensor measures (cross-information).
    """
    c = np.asarray(c, dtype=np.float64)
    fisher = np.zeros((len(c), len(c)), dtype=np.float64)
    for sensor in sensors:
        jac = sensor_jacobian(sensor, c)
        fisher += (jac.T @ jac) / sensor.sigma**2
    return fisher


def cramer_rao_bound_total(
    sensors: list[Sensor], c: ArrayLike, rtol: float = NULL_EIGENVALUE_RTOL
) -> NDArray[np.float64]:
    """Per-species Cramer-Rao std bound for a joint fit over all sensors.

    Computes ``sqrt(diag(F^-1))`` via the eigendecomposition of the (symmetric,
    PSD) Fisher matrix, so a **rank-deficient** problem is handled honestly:
    species lying in a near-null eigen-direction (e.g. seen by no sensor) get
    ``inf`` rather than a misleading finite value. A finite CRB therefore means
    "this concentration is determinable, and here is its best possible std".
    """
    eigenvalues, eigenvectors = np.linalg.eigh(fisher_total(sensors, c))
    informative = eigenvalues > rtol * eigenvalues.max()
    variance = np.zeros(len(eigenvalues), dtype=np.float64)
    # Var(c_i) = sum_k V[i, k]^2 / lambda_k over the informative directions.
    for k in range(len(eigenvalues)):
        loading = eigenvectors[:, k] ** 2
        if informative[k]:
            variance += loading / eigenvalues[k]
        else:
            # Near-null direction: species loaded on it are unconstrained.
            variance = np.where(loading > NULL_LOADING_TOL, np.inf, variance)
    return np.sqrt(variance)


def mediation_decomposition(
    baseline: list[Sensor],
    added: list[Sensor],
    c: ArrayLike,
    target: int,
    mediator: int,
) -> dict:
    """Prove that adding a *mediator-only* sensor sharpens a *target* it never sees.

    Quantifies the indirect ("cross-information") rescue: when ``added`` sensors
    inject information only about chromophore ``mediator`` (their ``target``
    column is zero, so they contribute nothing to ``F_target,target`` or to the
    ``F_target,mediator`` coupling), the target's variance still drops -- entirely
    through the off-diagonal Fisher coupling between the two.

    For the 2x2 sub-block ``F = [[F_mm, F_mt], [F_mt, F_tt]]`` (m = mediator,
    t = target), the covariance is ``F^-1`` and a mediator-only addition ``r`` to
    ``F_mm`` gives the **exact identity**

        Delta Var(target) = Delta Var(mediator) * (F_mt / F_mm) ** 2,

    i.e. the target's improvement equals the mediator's improvement times the
    squared information-coupling coefficient ``rho = F_mt / F_mm``. If ``rho = 0``
    (no spectral overlap), the target cannot be rescued at all. This turns the
    "a blind sensor helps anyway" observation into a theorem.

    Returns a dict with the before/after Fisher matrices ``F0``/``F1`` and their
    delta, the coupling ``coupling`` (rho) and ``coupling_sq``, the realized
    ``dvar_mediator`` and ``dvar_target``, the ``predicted_dvar_target`` from the
    identity, their ``ratio`` (== 1 to machine precision when ``added`` is purely
    mediator-only), and the target CRB ``crb_target_before``/``after``.
    """
    c = np.asarray(c, dtype=np.float64)
    f0 = fisher_total(baseline, c)
    f1 = fisher_total(baseline + added, c)
    cov0 = np.linalg.inv(f0)
    cov1 = np.linalg.inv(f1)

    f_mm = f0[mediator, mediator]
    f_mt = f0[mediator, target]
    coupling = f_mt / f_mm

    dvar_m = cov0[mediator, mediator] - cov1[mediator, mediator]
    dvar_t = cov0[target, target] - cov1[target, target]
    predicted_dvar_t = dvar_m * coupling**2

    return {
        "F0": f0,
        "F1": f1,
        "delta_F": f1 - f0,
        "coupling": float(coupling),
        "coupling_sq": float(coupling**2),
        "dvar_mediator": float(dvar_m),
        "dvar_target": float(dvar_t),
        "predicted_dvar_target": float(predicted_dvar_t),
        "ratio": float(dvar_t / predicted_dvar_t) if predicted_dvar_t != 0 else float("nan"),
        "crb_target_before": float(np.sqrt(cov0[target, target])),
        "crb_target_after": float(np.sqrt(cov1[target, target])),
    }


def mediation_decomposition_blocks(
    baseline: list[Sensor],
    added: list[Sensor],
    c: ArrayLike,
    mediators: list[int],
    targets: list[int] | None = None,
) -> dict:
    """General-n mediation: how a mediator-only sensor's information reaches targets.

    Generalizes :func:`mediation_decomposition` from a single target/mediator to
    arbitrary index *sets*. When ``added`` injects Fisher information only into the
    ``mediators`` block (their non-mediator columns are zero), the covariance drop
    on the ``targets`` block is given **exactly** by the block identity

        Delta Cov(targets) = B @ Delta Cov(mediators) @ B^T,

    with the *baseline* regression-coupling matrix ``B = C_TM @ C_MM^-1`` (``C`` =
    ``F^-1`` of the baseline; ``C_TM`` the target-mediator cross-block). ``B`` is
    the matrix of regression coefficients of the target errors on the mediator
    errors and depends only on the baseline -- not on the added sensor. Derivation
    is the Woodbury/Schur-complement identity for a low-rank update confined to the
    mediator block. At ``len(mediators)==len(targets)==1`` this reduces to the
    scalar ``Delta Var = (F_mt/F_mm)^2 Delta Var`` of
    :func:`mediation_decomposition`.

    If ``C_TM = 0`` (targets baseline-uncorrelated with mediators) then ``B = 0``
    and there is no rescue, however much the mediators are pinned.

    Parameters
    ----------
    mediators, targets : list[int]
        Index sets. ``targets`` defaults to *all non-mediator* species.

    Returns a dict with the baseline/updated covariances restricted to the target
    block (``cov_targets_before``/``after``), the realized ``delta_cov_targets``,
    the ``predicted_delta_cov_targets`` from the identity, the coupling matrix
    ``B``, the max abs discrepancy ``max_abs_error``, the relative discrepancy
    ``rel_error``, and per-target CRB vectors ``crb_targets_before``/``after``.
    """
    c = np.asarray(c, dtype=np.float64)
    n = len(c)
    mediators = list(mediators)
    if targets is None:
        targets = [i for i in range(n) if i not in mediators]
    targets = list(targets)

    f0 = fisher_total(baseline, c)
    f1 = fisher_total(baseline + added, c)
    cov0 = np.linalg.inv(f0)
    cov1 = np.linalg.inv(f1)

    c_tm = cov0[np.ix_(targets, mediators)]
    c_mm = cov0[np.ix_(mediators, mediators)]
    b = c_tm @ np.linalg.inv(c_mm)

    dcov_mm = c_mm - cov1[np.ix_(mediators, mediators)]
    dcov_tt_actual = cov0[np.ix_(targets, targets)] - cov1[np.ix_(targets, targets)]
    dcov_tt_pred = b @ dcov_mm @ b.T

    scale = float(np.max(np.abs(dcov_tt_actual)))
    max_abs = float(np.max(np.abs(dcov_tt_actual - dcov_tt_pred)))
    return {
        "mediators": mediators,
        "targets": targets,
        "B": b,
        "cov_targets_before": cov0[np.ix_(targets, targets)],
        "cov_targets_after": cov1[np.ix_(targets, targets)],
        "delta_cov_targets": dcov_tt_actual,
        "predicted_delta_cov_targets": dcov_tt_pred,
        "max_abs_error": max_abs,
        "rel_error": max_abs / scale if scale > 0 else 0.0,
        "crb_targets_before": np.sqrt(np.diag(cov0[np.ix_(targets, targets)])),
        "crb_targets_after": np.sqrt(np.diag(cov1[np.ix_(targets, targets)])),
    }


def recover_concentrations_sensors(
    sensors: list[Sensor],
    observations: list[ArrayLike],
    x0: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Joint nonlinear least-squares recovery of shared ``c`` from all sensors.

    Minimizes the stacked, noise-weighted residual
    ``sum_m || (forward_m(c) - observed_m) / sigma_m ||^2``. The ``1/sigma_m``
    weighting makes this the maximum-likelihood estimator for independent Gaussian
    noise, so it attains :func:`cramer_rao_bound_total`. ``observations`` is
    parallel to ``sensors``.
    """
    if len(observations) != len(sensors):
        raise ValueError("observations and sensors must have equal length")
    observed = [np.asarray(o, dtype=np.float64) for o in observations]

    def stacked_residual(c: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.concatenate(
            [(sensor_forward(s, c) - o) / s.sigma for s, o in zip(sensors, observed)]
        )

    if x0 is None:
        x0 = np.ones(sensors[0].n_chromophores, dtype=np.float64)
    return least_squares(stacked_residual, np.asarray(x0, dtype=np.float64), method="lm").x


def channels_as_sensors(
    x: ArrayLike,
    chromophores: list[Chromophore],
    channels: list[dict],
    pathlength: float = 1.0,
) -> list[Sensor]:
    """Sensors that all see the same chromophores, one per channel dict.

    Each channel is ``{"observable", "sigma", "scattering" (default 1.0),
    "x" (default: the shared grid)}``. A sub-range ``x`` models a detector that
    covers only part of the spectrum.
    """
    observable_to_link = {obs: link for link, obs in LINK_TO_OBSERVABLE.items()}
    sensors = []
    for channel in channels:
        observable = channel["observable"]
        if observable not in OBSERVABLES:
            raise ValueError(f"unknown observable: {observable!r}")
        sensors.append(
            Sensor(
                name=observable,
                design=design_matrix(channel.get("x", x), chromophores, pathlength),
                sigma=channel["sigma"],
                link=observable_to_link[observable],
                scattering=channel.get("scattering", 1.0),
            )
        )
    return sensors
