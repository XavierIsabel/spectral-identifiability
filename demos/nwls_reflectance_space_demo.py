"""Demo: weight in reflectance space, not absorbance space (NWLS on DRS).

Run with::

    uv run python demos/nwls_reflectance_space_demo.py

When the measurement is diffuse reflectance, the noise physically lands on the
*reflectance* R. There are two places one could form the weighted fit:

* **absorbance space** (the ``"wls"`` method): first invert R -> A via
  Kubelka-Munk, then do weighted linear least squares. The inversion is nonlinear
  and blows noise up as R -> 0, and it turns simple noise into a messy,
  signal-correlated absorbance error -- so weighting there fights an already
  corrupted quantity.

* **reflectance space** (the ``"nwls"`` method): fit the forward model
  ``R(c) = KM(D c)`` directly and weight each point by ``1 / variance(R)`` from
  the noise model. Nothing is inverted; the weights describe the *actual*
  measurement noise.

Intuition (the user's): reflectance-space weighting should win. This demo
validates it against the Cramer-Rao bound for three noise types and two
scattering regimes. Result: ``nwls`` (reflectance space) ties or beats ``wls``
(absorbance space) everywhere, and for heteroscedastic noise it is the *only*
estimator that reaches the bound -- decisively so when the Kubelka-Munk
nonlinearity is strong (small ``s``).

A figure is saved to ``exports/nwls_reflectance_space.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from unknown.absorption import (
    Chromophore,
    cramer_rao_bound_noise,
    forward,
    recover_concentrations,
)
from unknown.noise import GaussianNoise, PoissonNoise, ProportionalNoise

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
X = np.linspace(400.0, 700.0, 600)
N_TRIALS = 800


def pair() -> list[Chromophore]:
    return [
        Chromophore("A", 1.0, [{"center": 540, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}]),
        Chromophore("B", 1.0, [{"center": 560, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}]),
    ]


def monte_carlo(noise, method, scattering, n_trials, seed):
    """Recovery RMSE with noise added in REFLECTANCE space (the physical channel)."""
    chs = pair()
    truth = np.array([1.0, 1.0])
    clean = forward(X, chs, "reflectance", scattering=scattering)
    rng = np.random.default_rng(seed)
    est = np.empty((n_trials, 2))
    for k in range(n_trials):
        noisy = noise.apply(clean, rng)
        est[k] = recover_concentrations(X, chs, noisy, "reflectance", 1.0, scattering, method, noise)
    return float(np.sqrt(np.mean((est - truth) ** 2, axis=0)).mean())


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regimes = {"s=0.6 (strong KM)": 0.6, "s=3.0 (mild KM)": 3.0}
    noises = {
        "Gaussian\n(homosced.)": GaussianNoise(0.02),
        "Proportional 5%\n(hetero.)": ProportionalNoise(0.05),
        "Poisson 3000\n(hetero.)": PoissonNoise(3000.0),
    }
    methods = ["wls", "nls", "nwls"]
    colors = {"wls": "#1f77b4", "nls": "#ff7f0e", "nwls": "#d62728"}

    results = {}
    for rname, s in regimes.items():
        print(f"== {rname} ==")
        print(f"  {'noise':<26} {'CRB':>9} {'wls(A)':>9} {'nls(R)':>9} {'nwls(R)':>9}")
        results[rname] = {}
        for nname, noise in noises.items():
            crb = cramer_rao_bound_noise(X, pair(), noise, None, "reflectance", 1.0, s).mean()
            eff = {}
            for m in methods:
                rmse = monte_carlo(noise, m, s, N_TRIALS, seed=1)
                eff[m] = crb / rmse
            results[rname][nname] = eff
            print(f"  {nname.replace(chr(10), ' '):<26} {crb:>9.4f} "
                  f"{eff['wls']:>9.3f} {eff['nls']:>9.3f} {eff['nwls']:>9.3f}")
        print()
    print("  values are efficiency = CRB / RMSE (~1 = optimal).")
    print("  wls weights in ABSORBANCE space (inverts R); nls/nwls in REFLECTANCE space.")

    # -------------------------------------------------------------- plotting
    fig, axes = plt.subplots(1, len(regimes), figsize=(13, 5.5), sharey=True)
    for ax, (rname, s) in zip(axes, regimes.items()):
        nlabels = list(noises)
        pos = np.arange(len(nlabels))
        w = 0.26
        for j, m in enumerate(methods):
            vals = [results[rname][n][m] for n in nlabels]
            label = {"wls": "wls (absorbance space)", "nls": "nls (reflectance, unweighted)",
                     "nwls": "nwls (reflectance, weighted)"}[m]
            ax.bar(pos + (j - 1) * w, vals, w, label=label, color=colors[m])
        ax.axhline(1.0, color="green", ls="--", lw=1.2)
        ax.set_xticks(pos)
        ax.set_xticklabels(nlabels, fontsize=8)
        ax.set_title(rname)
        ax.set_ylim(0, 1.15)
    axes[0].set_ylabel("efficiency = CRB / recovery RMSE")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Weight in reflectance space (nwls), not absorbance space (wls):\n"
                 "nwls reaches the Cramer-Rao bound; the gap is largest for strong KM + heteroscedastic noise")
    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "nwls_reflectance_space.png"
    fig.savefig(out, dpi=140)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
