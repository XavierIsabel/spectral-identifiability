"""Demo: NWLS in reflectance space vs NWLS in absorbance space -- which is best?

Run with::

    uv run python demos/nwls_reflectance_space_demo.py

Same estimator (nonlinear weighted least squares, proper inverse-variance
weights) on the *same* reflectance measurement -- only the **space the weighted
fit is formed in** differs:

* **reflectance space** (``space="measurement"``): fit ``R(c) = KM(D c)``
  directly and weight by ``1/var(R)`` from the noise model. Nothing is inverted;
  the noise stays Gaussian and diagonal where it physically lives.

* **absorbance space** (``space="absorbance"``): first invert ``R -> A`` via
  Kubelka-Munk, propagate the noise variance through that inversion
  (``var(A) = (dA/dR)^2 var(R)``, the delta method), then weight the linear
  absorbance fit by ``1/var(A)``. This is the *fair* absorbance-space NWLS -- it
  uses correct inverse-variance weights, so the only difference from the
  reflectance-space fit is the space itself.

Both use correct inverse-variance weights, so any gap is purely the cost of
working in a transformed space. Result below: reflectance-space NWLS reaches the
Cramer-Rao bound (efficiency ~1) for every noise type; absorbance-space NWLS
falls short and develops a **bias**, because the nonlinear inversion makes the
transformed noise non-Gaussian and biased (Jensen) -- which diagonal weighting
cannot undo. The two converge only in the mild-nonlinearity (large ``s``) limit.

A figure is saved to ``exports/nwls_reflectance_space.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.absorption import (
    Chromophore,
    cramer_rao_bound_noise,
    forward,
    recover_concentrations_nwls,
)
from spectral_identifiability.noise import GaussianNoise, PoissonNoise, ProportionalNoise

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
X = np.linspace(400.0, 700.0, 600)
N_TRIALS = 800


def pair() -> list[Chromophore]:
    return [
        Chromophore("A", 1.0, [{"center": 540, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}]),
        Chromophore("B", 1.0, [{"center": 560, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}]),
    ]


def monte_carlo(noise, space, scattering, n_trials, seed):
    """NWLS recovery RMSE and |bias| with noise added in reflectance space."""
    chs = pair()
    truth = np.array([1.0, 1.0])
    clean = forward(X, chs, "reflectance", scattering=scattering)
    rng = np.random.default_rng(seed)
    est = np.empty((n_trials, 2))
    for k in range(n_trials):
        noisy = noise.apply(clean, rng)
        est[k] = recover_concentrations_nwls(X, chs, noisy, noise, "reflectance",
                                             1.0, scattering, space=space)
    rmse = float(np.sqrt(np.mean((est - truth) ** 2, axis=0)).mean())
    bias = float(np.abs(est.mean(axis=0) - truth).mean())
    return rmse, bias


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regimes = {"s=0.6 (strong KM)": 0.6, "s=1.2 (moderate)": 1.2, "s=3.0 (mild)": 3.0}
    noises = {
        "Gaussian": GaussianNoise(0.03),
        "Proportional 8%": ProportionalNoise(0.08),
        "Poisson 1500": PoissonNoise(1500.0),
    }

    results = {}
    for rname, s in regimes.items():
        print(f"== {rname} ==")
        print(f"  {'noise':<18} {'CRB':>8} | {'refl eff':>9} {'refl bias':>10} | {'abs eff':>9} {'abs bias':>10}")
        results[rname] = {}
        for nname, noise in noises.items():
            crb = cramer_rao_bound_noise(X, pair(), noise, None, "reflectance", 1.0, s).mean()
            rmse_R, bias_R = monte_carlo(noise, "measurement", s, N_TRIALS, seed=1)
            rmse_A, bias_A = monte_carlo(noise, "absorbance", s, N_TRIALS, seed=1)
            results[rname][nname] = {"refl_eff": crb / rmse_R, "abs_eff": crb / rmse_A,
                                     "refl_bias": bias_R, "abs_bias": bias_A}
            print(f"  {nname:<18} {crb:>8.4f} | {crb / rmse_R:>9.3f} {bias_R:>10.4f} | "
                  f"{crb / rmse_A:>9.3f} {bias_A:>10.4f}")
        print()
    print("  efficiency = CRB / RMSE (~1 = optimal). Both use proper inverse-variance weights.")

    # -------------------------------------------------------------- plotting
    fig, axes = plt.subplots(1, len(regimes), figsize=(15, 5.2), sharey=True)
    for ax, (rname, s) in zip(axes, regimes.items()):
        nlabels = list(noises)
        pos = np.arange(len(nlabels))
        w = 0.38
        refl = [results[rname][n]["refl_eff"] for n in nlabels]
        absr = [results[rname][n]["abs_eff"] for n in nlabels]
        ax.bar(pos - w / 2, refl, w, label="NWLS in reflectance space", color="#d62728")
        ax.bar(pos + w / 2, absr, w, label="NWLS in absorbance space", color="#1f77b4")
        ax.axhline(1.0, color="green", ls="--", lw=1.2)
        ax.set_xticks(pos)
        ax.set_xticklabels(nlabels, fontsize=8, rotation=12, ha="right")
        ax.set_title(rname)
        ax.set_ylim(0, 1.15)
    axes[0].set_ylabel("efficiency = CRB / recovery RMSE")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("NWLS: reflectance space beats absorbance space, and the gap widens "
                 "as the Kubelka-Munk nonlinearity strengthens (smaller s)")
    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "nwls_reflectance_space.png"
    fig.savefig(out, dpi=140)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
