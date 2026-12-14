"""Demo: NWLS vs NLS across noise types -- when does weighting matter?

Run with::

    uv run python demos/nwls_vs_nls_demo.py

NLS (nonlinear least squares) minimizes the *unweighted* residual
``|| forward(c) - observed ||^2`` -- it implicitly trusts every wavelength
equally. That is the maximum-likelihood estimator only when the noise is
**homoscedastic** (the same variance everywhere, like additive Gaussian).

NWLS (nonlinear *weighted* least squares) weights each point by ``1/variance``
from the noise model. For **heteroscedastic** noise -- proportional noise (spread
grows with the signal) or Poisson shot noise (variance = signal) -- the noisy
points must count less, and NWLS is the correct maximum-likelihood estimator.

We compare both estimators against the Cramer-Rao bound for three noise types.
Expectation, confirmed below:

* Gaussian (homoscedastic): NLS == NWLS, both attain the bound (efficiency ~1).
* Proportional & Poisson (heteroscedastic): NLS loses efficiency (it over-trusts
  noisy high-signal points); NWLS recovers it and reaches the bound.

A figure is saved to ``exports/nwls_vs_nls.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.absorption import (
    Chromophore,
    cramer_rao_bound_noise,
    forward,
    recover_concentrations,
)
from spectral_identifiability.noise import GaussianNoise, PoissonNoise, ProportionalNoise

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
X = np.linspace(400.0, 700.0, 600)
N_TRIALS = 800


def pair() -> list[Chromophore]:
    """Two overlapping chromophores (the regime where estimator choice matters)."""
    return [
        Chromophore("A", 1.0, [{"center": 540, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}]),
        Chromophore("B", 1.0, [{"center": 560, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}]),
    ]


def monte_carlo(noise, method, n_trials, seed, observable="absorbance"):
    """Mean recovery RMSE for one estimator under one noise model."""
    chs = pair()
    truth = np.array([1.0, 1.0])
    clean = forward(X, chs, observable)
    rng = np.random.default_rng(seed)
    est = np.empty((n_trials, 2))
    for k in range(n_trials):
        noisy = noise.apply(clean, rng)
        est[k] = recover_concentrations(X, chs, noisy, observable, 1.0, 1.0, method, noise)
    return float(np.sqrt(np.mean((est - truth) ** 2, axis=0)).mean())


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    noises = {
        "Gaussian\n(homoscedastic)": GaussianNoise(0.05),
        "Proportional 8%\n(heteroscedastic)": ProportionalNoise(0.08),
        "Poisson scale=2000\n(heteroscedastic)": PoissonNoise(2000.0),
    }

    print(f"{'noise':<28} {'CRB':>9} {'NLS':>9} {'NWLS':>9} {'NLS eff':>9} {'NWLS eff':>9}")
    print("-" * 78)
    labels, nls_eff, nwls_eff = [], [], []
    for name, noise in noises.items():
        crb = cramer_rao_bound_noise(X, pair(), noise, None, "absorbance").mean()
        rmse_nls = monte_carlo(noise, "nls", N_TRIALS, seed=1)
        rmse_nwls = monte_carlo(noise, "nwls", N_TRIALS, seed=1)
        labels.append(name)
        nls_eff.append(crb / rmse_nls)
        nwls_eff.append(crb / rmse_nwls)
        print(f"{name.replace(chr(10), ' '):<28} {crb:>9.4f} {rmse_nls:>9.4f} "
              f"{rmse_nwls:>9.4f} {crb / rmse_nls:>9.3f} {crb / rmse_nwls:>9.3f}")
    print("\n  efficiency = CRB / RMSE; ~1 = attains the bound (optimal).")
    print("  homoscedastic: NLS == NWLS. heteroscedastic: NWLS beats NLS.")

    # -------------------------------------------------------------- plotting
    fig, ax = plt.subplots(figsize=(9, 5.5))
    pos = np.arange(len(labels))
    w = 0.38
    ax.bar(pos - w / 2, nls_eff, w, label="NLS (unweighted)", color="#1f77b4")
    ax.bar(pos + w / 2, nwls_eff, w, label="NWLS (inverse-variance)", color="#d62728")
    ax.axhline(1.0, color="green", ls="--", lw=1.2, label="Cramer-Rao bound (optimal)")
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("efficiency = CRB / recovery RMSE")
    ax.set_ylim(0, 1.1)
    ax.set_title(
        "NLS and NWLS tie for homoscedastic noise;\n"
        "NWLS recovers the lost efficiency when noise is signal-dependent"
    )
    ax.legend()

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "nwls_vs_nls.png"
    fig.savefig(out, dpi=140)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
