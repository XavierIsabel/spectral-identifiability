"""Demo: does SVD theory predict the empirical recovery error?

Run with::

    uv run python demos/error_prediction_demo.py

Linear least-squares theory says that for ``A = D @ c`` with i.i.d. Gaussian
noise of std ``sigma`` in absorbance space, the concentration-error covariance is
``sigma**2 * (D^T D)^-1``. The error-amplification factor is governed by the
condition number ``kappa = s_max / s_min`` of the design matrix:

* well-separated peaks  -> columns near-orthogonal -> kappa ~ 1
  -> 1% noise gives ~1% concentration error (amplification ~ 1.0);
* overlapping peaks      -> columns aligned -> kappa large
  -> the same 1% noise is amplified.

This demo (1) confirms the kappa ~ 1, amplification ~ 1.0 claim for separated
peaks at sigma = 1%, and (2) checks SVD-predicted std against Monte-Carlo RMSE
across a sweep of noise levels for both regimes. A figure is saved to
``exports/error_prediction.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability import (
    Chromophore,
    validate_error_prediction,
)

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
N_TRIALS = 4000


def make_pair(center_a: float, center_b: float) -> list[Chromophore]:
    return [
        Chromophore("A", 1.0, [{"center": center_a, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
        Chromophore("B", 1.0, [{"center": center_b, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
    ]


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.linspace(400.0, 700.0, 600)
    regimes = {
        "separated": make_pair(470.0, 630.0),
        "overlapping": make_pair(540.0, 560.0),
    }

    # ---- Claim check: 1% noise -> ~1.0x amplification for separated peaks ----
    print("CLAIM: separated peaks, sigma = 1% -> kappa ~ 1, amplification ~ 1.0\n")
    print(f"{'regime':<12} {'sigma':>7} {'kappa':>8} {'amplif.':>9} {'emp/pred':>9}")
    print("-" * 48)
    for name, chromophores in regimes.items():
        v = validate_error_prediction(x, chromophores, sigma=0.01, n_trials=N_TRIALS, seed=1)
        print(
            f"{name:<12} {v['sigma']:>7.3f} {v['condition_number']:>8.3f} "
            f"{v['amplification'].mean():>9.3f} {v['ratio'].mean():>9.3f}"
        )

    # ---- Validation sweep: predicted std vs empirical RMSE over sigma --------
    sigmas = np.array([0.002, 0.005, 0.01, 0.02, 0.05, 0.1])
    curves: dict[str, dict[str, list[float]]] = {}
    for name, chromophores in regimes.items():
        pred, emp = [], []
        for sg in sigmas:
            v = validate_error_prediction(x, chromophores, sigma=float(sg), n_trials=N_TRIALS, seed=1)
            pred.append(float(v["predicted_std"].mean()))
            emp.append(float(v["empirical_rmse"].mean()))
        curves[name] = {"pred": pred, "emp": emp}

    print("\nSVD-predicted std vs empirical RMSE (mean over A, B):")
    for name in regimes:
        print(f"  {name}:")
        for sg, p, e in zip(sigmas, curves[name]["pred"], curves[name]["emp"]):
            print(f"    sigma={sg:>6.3f}  predicted={p:.5f}  empirical={e:.5f}  ratio={e / p:.3f}")

    # -------------------------------------------------------------- plotting
    fig, (ax_fit, ax_amp) = plt.subplots(1, 2, figsize=(11, 4.5))

    colors = {"separated": "#1f77b4", "overlapping": "#d62728"}
    lo = min(sigmas.min(), min(min(c["pred"]) for c in curves.values()))
    hi = max(max(max(c["emp"]) for c in curves.values()), sigmas.max())
    ax_fit.plot([lo, hi], [lo, hi], "k:", lw=1, label="y = x (perfect)")
    for name in regimes:
        ax_fit.plot(
            curves[name]["pred"], curves[name]["emp"], "o-", color=colors[name], label=name
        )
    ax_fit.set_xscale("log")
    ax_fit.set_yscale("log")
    ax_fit.set_xlabel("SVD-predicted std")
    ax_fit.set_ylabel("empirical Monte-Carlo RMSE")
    ax_fit.set_title("Theory vs experiment\n(on the diagonal = SVD predicts error)")
    ax_fit.legend()
    ax_fit.grid(alpha=0.3, which="both")

    # amplification = RMSE / sigma vs sigma; flat lines = scale-free, height = kappa effect
    for name in regimes:
        amp = np.array(curves[name]["emp"]) / sigmas
        ax_amp.plot(sigmas, amp, "o-", color=colors[name], label=name)
    ax_amp.axhline(1.0, color="green", ls="--", lw=1, label="amplification = 1")
    ax_amp.set_xscale("log")
    ax_amp.set_xlabel("noise level sigma")
    ax_amp.set_ylabel("error amplification (RMSE / sigma)")
    ax_amp.set_title("Separated ~ 1.0 (kappa ~ 1); overlapping amplifies")
    ax_amp.legend()
    ax_amp.grid(alpha=0.3, which="both")

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "error_prediction.png"
    fig.savefig(out, dpi=140)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
