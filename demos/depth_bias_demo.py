"""Demo: heavy scattering gives a low-noise but FALSE concentration.

Run with::

    uv run python demos/depth_bias_demo.py

A two-layer sample: a thin surface layer (enriched in chromophore A, depleted in
B) over a bulk we actually care about (equal A and B). Diffuse reflectance is
surface-weighted, and the weighting depth is set by scattering ``s``. We sweep
``s``, recover the concentrations with the (wrong, homogeneous) model, and split
the error into:

* bias  -- recovered mean minus the true bulk: systematic, grows with ``s`` as
  sampling gets shallower and the surface dominates;
* std   -- random scatter from measurement noise: shrinks with ``s`` as the
  Kubelka-Munk inversion gets better conditioned (R stays away from 0).

The total error (RMSE) is U-shaped: too little scattering is noisy, too much is
biased. A figure is saved to ``exports/depth_bias.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.absorption import Chromophore, forward
from spectral_identifiability.layered import depth_bias_under_noise
from spectral_identifiability.noise import GaussianNoise

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
SEED = 2024
N_TRIALS = 500


def make_species() -> list[Chromophore]:
    """Two well-separated chromophores (peaks far apart -> no confounding).

    Stored concentrations are the BULK composition (the quantity of interest).
    """
    return [
        Chromophore("A", 1.0, [{"center": 470.0, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
        Chromophore("B", 1.0, [{"center": 630.0, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
    ]


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.linspace(400.0, 700.0, 600)
    species = make_species()
    c_bulk = np.array([s.concentration for s in species])
    c_surface = np.array([2.0, 0.2])  # surface enriched in A, depleted in B
    thickness = 0.12
    frac = 0.03  # Gaussian noise = 3% of the reflectance dynamic range

    # Stay above the s where the Kubelka-Munk inversion catastrophically blows up
    # (R -> 0); below that, noise alone dominates and swamps the bias story.
    scatterings = np.array([0.5, 0.8, 1.3, 2.1, 3.4, 5.5, 9.0, 15.0])

    print(f"bulk = {c_bulk}, surface = {c_surface}, layer thickness = {thickness}")
    print(f"{'s':>6} {'depth':>8} {'w_surf':>7} {'bias_A':>8} {'std_A':>8} {'rmse_A':>8}")
    print("-" * 50)

    bias_a, std_a, rmse_a, weights, depths = [], [], [], [], []
    for s in scatterings:
        # Noise scaled to this scattering's reflectance range (fair per regime).
        clean_r = forward(x, species, "reflectance", scattering=float(s))
        sigma = frac * float(clean_r.max() - clean_r.min())
        rep = depth_bias_under_noise(
            x,
            species,
            c_surface,
            thickness,
            GaussianNoise(sigma),
            observable="reflectance",
            n_trials=N_TRIALS,
            scattering=float(s),
            seed=SEED,
        )
        bias_a.append(float(rep["bias"][0]))
        std_a.append(float(rep["std"][0]))
        rmse_a.append(float(rep["rmse"][0]))
        weights.append(float(rep["surface_weight"]))
        depths.append(float(rep["sampling_depth"]))
        print(
            f"{s:>6.2f} {rep['sampling_depth']:>8.3f} {rep['surface_weight']:>7.2f} "
            f"{rep['bias'][0]:>8.3f} {rep['std'][0]:>8.3f} {rep['rmse'][0]:>8.3f}"
        )

    best = int(np.argmin(rmse_a))
    print(f"\nlowest total error at s = {scatterings[best]:.2f} (sweet spot)")

    # -------------------------------------------------------------- plotting
    fig, (ax_split, ax_total) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax_split.plot(scatterings, np.abs(bias_a), "o-", color="#d62728", label="|bias| (surface pull)")
    ax_split.plot(scatterings, std_a, "s-", color="#1f77b4", label="std (noise)")
    ax_split.set_xscale("log")
    ax_split.set_yscale("log")
    ax_split.set_xlabel("scattering coefficient s (log)")
    ax_split.set_ylabel("error in recovered [A] (log)")
    ax_split.set_title("Bias vs noise: opposite trends in s")
    ax_split.legend()
    ax_split.grid(alpha=0.3, which="both")

    ax_total.plot(scatterings, rmse_a, "o-", color="black")
    ax_total.axvline(scatterings[best], color="green", ls="--", lw=1, label="sweet spot")
    ax_total.set_xscale("log")
    ax_total.set_xlabel("scattering coefficient s (log)")
    ax_total.set_ylabel("total RMSE in recovered [A]")
    ax_total.set_title("Total error is U-shaped\n(noisy if too little s, false if too much)")
    ax_total.legend()
    ax_total.grid(alpha=0.3, which="both")

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "depth_bias.png"
    fig.savefig(out, dpi=140)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
