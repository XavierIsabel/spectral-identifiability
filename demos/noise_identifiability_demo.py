"""Demo: how measurement noise messes with chromophore identifiability.

Run with::

    uv run python demos/noise_identifiability_demo.py

Two chromophores in two regimes (well-separated vs overlapping peaks) are
measured as either *absorbance* or *reflectance*, corrupted with noise in the
measurement space, and their concentrations are recovered by linear unmixing.
Over many trials we report the recovery RMSE and the correlation between the two
recovered concentrations -- a strongly negative correlation is the fingerprint
of confounding (noise trades one concentration for the other).

Two studies:

1. Fixed noise level, the 2x2 grid {separated, overlapping} x {absorbance,
   reflectance}, for several noise *mechanisms*.
2. A scattering sweep: for the overlapping case in reflectance, how recovery
   RMSE depends on the Kubelka-Munk scattering coefficient ``s`` (which sets how
   nonlinear -- and how noise-amplifying on inversion -- the reflectance map is).

A figure is saved to ``exports/noise_identifiability.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.absorption import Chromophore, forward, identifiability_under_noise
from spectral_identifiability.noise import BaselineDrift, GaussianNoise, ProportionalNoise

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
SEED = 12345
N_TRIALS = 400


def make_pair(center_a: float, center_b: float) -> list[Chromophore]:
    """Two single-Gaussian-peak chromophores (equal width / strength)."""
    return [
        Chromophore(
            "A", 1.0, [{"center": center_a, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]
        ),
        Chromophore(
            "B", 1.0, [{"center": center_b, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]
        ),
    ]


def scaled_gaussian(
    x: np.ndarray, chromophores: list[Chromophore], observable: str, frac: float, scattering: float
) -> GaussianNoise:
    """Gaussian noise whose sigma is ``frac`` of the observable's dynamic range.

    Keeps the comparison between absorbance and reflectance roughly fair: each is
    hit by noise scaled to its own span rather than the same absolute number.
    """
    clean = forward(x, chromophores, observable, scattering=scattering)
    span = float(clean.max() - clean.min())
    return GaussianNoise(sigma=frac * span)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.linspace(400.0, 700.0, 600)
    scattering = 1.0
    frac = 0.03  # 3% of dynamic range

    regimes = {
        "separated": make_pair(470.0, 630.0),
        "overlapping": make_pair(540.0, 560.0),
    }

    # ---- Study 1: fixed Gaussian noise, both regimes, both observables ------
    print(f"Gaussian noise = {frac:.0%} of dynamic range, {N_TRIALS} trials\n")
    print(f"{'regime':<12} {'observable':<12} {'rmse(A)':>9} {'rmse(B)':>9} {'corr(A,B)':>10}")
    print("-" * 56)
    rmse_grid: dict[tuple[str, str], float] = {}
    for name, chromophores in regimes.items():
        for observable in ("absorbance", "reflectance"):
            noise = scaled_gaussian(x, chromophores, observable, frac, scattering)
            rep = identifiability_under_noise(
                x, chromophores, noise, observable, N_TRIALS, scattering=scattering, seed=SEED
            )
            rmse_grid[(name, observable)] = float(rep["rmse"].mean())
            print(
                f"{name:<12} {observable:<12} "
                f"{rep['rmse'][0]:>9.4f} {rep['rmse'][1]:>9.4f} {rep['corr'][0, 1]:>10.3f}"
            )

    # ---- Study 2: noise mechanism matters (overlapping, absorbance) --------
    print("\nnoise mechanism, overlapping case, absorbance:")
    overlap = regimes["overlapping"]
    clean_abs = forward(x, overlap, "absorbance")
    span = float(clean_abs.max() - clean_abs.min())
    mechanisms = {
        "gaussian 3%": GaussianNoise(0.03 * span),
        "proportional 5%": ProportionalNoise(0.05),
        "baseline drift": BaselineDrift(0.03 * span, order=2),
    }
    for label, noise in mechanisms.items():
        rep = identifiability_under_noise(
            x, overlap, noise, "absorbance", N_TRIALS, seed=SEED
        )
        print(
            f"  {label:<16} rmse={rep['rmse'].mean():.4f}  corr(A,B)={rep['corr'][0, 1]:>6.3f}"
        )

    # ---- Study 3: scattering sweep (overlapping, reflectance) --------------
    print("\nscattering sweep, overlapping case, reflectance:")
    scatterings = np.array([0.3, 0.5, 1.0, 2.0, 5.0, 10.0])
    sweep_rmse = []
    for s in scatterings:
        noise = scaled_gaussian(x, overlap, "reflectance", frac, s)
        rep = identifiability_under_noise(
            x, overlap, noise, "reflectance", N_TRIALS, scattering=float(s), seed=SEED
        )
        sweep_rmse.append(float(rep["rmse"].mean()))
        print(f"  s={s:>5.1f}  rmse={sweep_rmse[-1]:.4f}")

    # -------------------------------------------------------------- plotting
    fig, (ax_bar, ax_sweep) = plt.subplots(1, 2, figsize=(11, 4.5))

    labels = ["separated", "overlapping"]
    abs_vals = [rmse_grid[(n, "absorbance")] for n in labels]
    ref_vals = [rmse_grid[(n, "reflectance")] for n in labels]
    pos = np.arange(len(labels))
    w = 0.35
    ax_bar.bar(pos - w / 2, abs_vals, w, label="absorbance", color="#1f77b4")
    ax_bar.bar(pos + w / 2, ref_vals, w, label="reflectance", color="#d62728")
    ax_bar.set_xticks(pos)
    ax_bar.set_xticklabels(labels)
    ax_bar.set_ylabel("concentration recovery RMSE")
    ax_bar.set_title(f"Recovery error ({frac:.0%} noise)")
    ax_bar.legend()

    ax_sweep.plot(scatterings, sweep_rmse, "o-", color="#d62728")
    ax_sweep.set_xscale("log")
    ax_sweep.set_yscale("log")
    ax_sweep.set_xlabel("scattering coefficient s (log)")
    ax_sweep.set_ylabel("recovery RMSE")
    ax_sweep.set_title("Reflectance, overlapping peaks\nlarger s -> more linear -> less noise blow-up")
    ax_sweep.grid(alpha=0.3, which="both")

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "noise_identifiability.png"
    fig.savefig(out, dpi=140)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
