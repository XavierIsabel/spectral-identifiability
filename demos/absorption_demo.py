"""Demo: does reflectance help identify chromophore concentrations?

Run with::

    uv run python demos/absorption_demo.py

Two chromophores are placed in two regimes -- well-separated peaks and heavily
overlapping peaks. For each regime we compare how confounded the two
concentrations are when the observable is *absorbance* (a linear mix) versus
*reflectance* (a nonlinear Kubelka-Munk map of that mix).

Identifiability is the cosine similarity between the two concentration-
sensitivity columns (0 = separable, 1 = confounded), alongside the Gram
condition number. Results are printed and a figure is saved to ``exports/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.absorption import (
    Chromophore,
    pair_identifiability,
    reflectance,
    total_absorbance,
)

EXPORTS = Path(__file__).resolve().parent.parent / "exports"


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


def main() -> None:
    """Compare absorbance vs reflectance identifiability for two peak regimes."""
    import matplotlib

    matplotlib.use("Agg")  # headless: render straight to file
    import matplotlib.pyplot as plt

    x = np.linspace(400.0, 700.0, 600)
    pathlength = 1.0
    scattering = 1.0

    regimes = {
        "separated": make_pair(470.0, 630.0),
        "overlapping": make_pair(540.0, 560.0),
    }

    print(f"{'regime':<12} {'observable':<12} {'cosine':>8} {'cond':>12}")
    print("-" * 46)
    results: dict[str, dict[str, tuple[float, float]]] = {}
    for name, chromophores in regimes.items():
        results[name] = {}
        for observable in ("absorbance", "reflectance"):
            sim, cond = pair_identifiability(
                x, chromophores, observable, pathlength, scattering
            )
            results[name][observable] = (sim.cosine, cond)
            print(f"{name:<12} {observable:<12} {sim.cosine:>8.4f} {cond:>12.2f}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for col, (name, chromophores) in enumerate(regimes.items()):
        a = total_absorbance(x, chromophores, pathlength)
        r = reflectance(a, scattering)

        ax_a = axes[0, col]
        for c in chromophores:
            ax_a.plot(x, c.absorbance(x, pathlength), "--", lw=1.0, label=c.name)
        ax_a.plot(x, a, "k", lw=1.5, label="total")
        ax_a.set_title(
            f"{name}: absorbance (cos={results[name]['absorbance'][0]:.3f})"
        )
        ax_a.set_ylabel("absorbance")
        ax_a.legend(fontsize=8)

        ax_r = axes[1, col]
        ax_r.plot(x, r, "C3", lw=1.5)
        ax_r.set_title(
            f"{name}: reflectance (cos={results[name]['reflectance'][0]:.3f})"
        )
        ax_r.set_xlabel("wavelength (nm)")
        ax_r.set_ylabel("reflectance")

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "absorption_reflectance.png"
    fig.savefig(out, dpi=140)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
