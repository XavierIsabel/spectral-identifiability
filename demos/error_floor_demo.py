"""Demo: homogeneous vs inhomogeneous media -- does the error hit a floor?

Run with::

    uv run python demos/error_floor_demo.py

We recover two concentrations from diffuse reflectance and sweep the measurement
noise level ``sigma`` down over several decades, for two samples:

* **homogeneous** -- the same composition throughout (surface == bulk);
* **inhomogeneous** -- a thin surface layer with a different composition over the
  bulk we actually care about.

The recovery model is homogeneous in both cases. For the homogeneous sample that
model is *correct*, so the only error is random and the RMSE falls as ``sigma``
-> 0 (you can measure the concentration arbitrarily well with enough SNR). For
the inhomogeneous sample the model is *wrong* (it ignores depth structure), so a
**systematic bias** remains no matter how small the noise: the RMSE flattens onto
a floor equal to that bias. More SNR cannot remove a modelling error.

This is the practical face of the "inverse crime": error you can drive to zero
(random) vs error you cannot (model mismatch). A figure is saved to
``exports/error_floor.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.absorption import Chromophore
from spectral_identifiability.layered import depth_bias_under_noise
from spectral_identifiability.noise import GaussianNoise

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
N_TRIALS = 800
SEED = 11


def make_species() -> list[Chromophore]:
    # Bulk composition (the quantity of interest) = stored concentrations.
    return [
        Chromophore("A", 1.0, [{"center": 470.0, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
        Chromophore("B", 1.0, [{"center": 630.0, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
    ]


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.linspace(400.0, 700.0, 600)
    scattering = 2.0
    thickness = 0.15

    samples = {
        "homogeneous": [1.0, 1.0],   # surface == bulk -> no depth contrast
        "inhomogeneous": [2.0, 0.3],  # surface enriched in A, depleted in B
    }
    sigmas = np.array([2e-1, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4])

    print(f"reflectance, s={scattering}, surface-layer thickness={thickness}")
    curves: dict[str, dict[str, list[float]]] = {}
    floors: dict[str, float] = {}
    for name, c_surface in samples.items():
        rmse_list, bias_list, std_list = [], [], []
        for sg in sigmas:
            rep = depth_bias_under_noise(
                x, make_species(), c_surface, thickness, GaussianNoise(float(sg)),
                observable="reflectance", n_trials=N_TRIALS, scattering=scattering, seed=SEED,
            )
            rmse_list.append(float(rep["rmse"].mean()))
            bias_list.append(float(np.abs(rep["bias"]).mean()))
            std_list.append(float(rep["std"].mean()))
        curves[name] = {"rmse": rmse_list, "bias": bias_list, "std": std_list}
        floors[name] = bias_list[-1]
        print(f"\n  {name}:  asymptotic |bias| floor = {floors[name]:.5f}")
        print(f"  {'sigma':>9} {'rmse':>10} {'|bias|':>10} {'std':>10}")
        for sg, r, b, s in zip(sigmas, rmse_list, bias_list, std_list):
            print(f"  {sg:>9.1e} {r:>10.5f} {b:>10.5f} {s:>10.5f}")

    # -------------------------------------------------------------- plotting
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"homogeneous": "#1f77b4", "inhomogeneous": "#d62728"}
    for name in samples:
        ax.plot(sigmas, curves[name]["rmse"], "o-", color=colors[name], label=f"{name}: RMSE")
    # Show the floor for the inhomogeneous case.
    ax.axhline(floors["inhomogeneous"], color="#d62728", ls=":", lw=1.2,
               label=f"bias floor ≈ {floors['inhomogeneous']:.3f}")
    ax.plot(sigmas, sigmas * curves["homogeneous"]["rmse"][0] / sigmas[0], "k--", lw=0.8,
            alpha=0.5, label="∝ σ (random-error slope)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()  # better SNR to the right
    ax.set_xlabel("measurement noise σ  (decreasing →)")
    ax.set_ylabel("concentration recovery RMSE")
    ax.set_title(
        "Homogeneous error → 0 with SNR; inhomogeneous error hits a floor\n"
        "(a model-mismatch bias that more SNR cannot remove)"
    )
    ax.legend()
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "error_floor.png"
    fig.savefig(out, dpi=140)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
