"""Demo: the SVD geometry behind identifiability, and the Cramer-Rao bound.

Run with::

    uv run python demos/svd_geometry_demo.py

Recovering two concentrations from a spectrum means writing the measured
absorbance as a weighted sum of the two chromophore columns of the design matrix
``D``. How hard that is depends entirely on the *geometry* of those two columns:

* perpendicular columns  -> one unique decomposition          -> easy   (kappa ~ 1)
* near-parallel columns  -> many near-identical decompositions -> hard   (kappa >> 1)

The SVD ``D = U S V^T`` exposes this: the singular values ``s1 >= s2`` measure how
strongly each independent direction is constrained, and the condition number
``kappa = s1 / s2`` is how lopsided that is. The estimate covariance is
``sigma^2 V S^-2 V^T`` -- the ``1/s2^2`` term is what blows up the error in the
distinguishing direction when the columns align.

This demo visualizes, for separated vs overlapping peaks:

1. the two design-matrix columns as vectors in "feature space" (projected to 2D
   via their own SVD), annotated with the angle between them, s1, s2 and kappa;
2. the Cramer-Rao efficiency (CRB / empirical std) of the linear, WLS and NLS
   estimators on reflectance -- showing NLS attains the bound and plain linear
   falls short.

A figure is saved to ``exports/svd_geometry.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.absorption import (
    Chromophore,
    cramer_rao_bound,
    design_matrix,
    identifiability_under_noise,
)
from spectral_identifiability.noise import GaussianNoise

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
SIGMA = 0.01
N_TRIALS = 3000


def make_pair(center_a: float, center_b: float) -> list[Chromophore]:
    return [
        Chromophore("A", 1.0, [{"center": center_a, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
        Chromophore("B", 1.0, [{"center": center_b, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
    ]


def column_geometry(d: np.ndarray) -> dict:
    """Singular values, condition number, and the angle between D's two columns."""
    _, s, _ = np.linalg.svd(d, full_matrices=False)
    a, b = d[:, 0], d[:, 1]
    cos_angle = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return {
        "s1": float(s[0]),
        "s2": float(s[1]),
        "kappa": float(s[0] / s[1]),
        "angle_deg": float(np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))),
    }


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.linspace(400.0, 700.0, 600)
    regimes = {
        "separated": make_pair(470.0, 630.0),
        "overlapping": make_pair(540.0, 560.0),
    }
    scattering = 0.6

    print(f"{'regime':<12} {'angle(deg)':>11} {'s1':>9} {'s2':>9} {'kappa':>8}")
    print("-" * 52)
    geoms = {}
    for name, chs in regimes.items():
        g = column_geometry(design_matrix(x, chs))
        geoms[name] = g
        print(f"{name:<12} {g['angle_deg']:>11.2f} {g['s1']:>9.3f} {g['s2']:>9.3f} {g['kappa']:>8.3f}")

    print(f"\nCramer-Rao efficiency (CRB / empirical std), reflectance, s={scattering}, sigma={SIGMA:.0%}:")
    eff = {}
    for name, chs in regimes.items():
        crb = cramer_rao_bound(x, chs, SIGMA, observable="reflectance", scattering=scattering).mean()
        eff[name] = {}
        for method in ("linear", "wls", "nls"):
            r = identifiability_under_noise(
                x, chs, GaussianNoise(SIGMA), "reflectance", N_TRIALS,
                scattering=scattering, seed=3, method=method,
            )
            eff[name][method] = crb / r["std"].mean()
        print(f"  {name:<12} linear={eff[name]['linear']:.3f}  "
              f"wls={eff[name]['wls']:.3f}  nls={eff[name]['nls']:.3f}")

    # -------------------------------------------------------------- plotting
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = {"separated": "#1f77b4", "overlapping": "#d62728"}

    # Panels 1-2: the two columns as vectors. Project each (600-dim) column onto a
    # shared 2D plane (the span of the two columns) so the angle is faithful.
    for ax, (name, chs) in zip(axes[:2], regimes.items()):
        d = design_matrix(x, chs)
        # Orthonormal basis for the column span via QR -> faithful 2D coordinates.
        # coords = q.T @ d equals R (upper-triangular); flip rows to a positive
        # diagonal so the arrows fall in the upper-right quadrant (QR sign is
        # otherwise arbitrary and can point col A off-screen to the left).
        q, r = np.linalg.qr(d)
        signs = np.sign(np.diag(r))
        signs[signs == 0] = 1.0
        coords = (signs[:, None] * r)  # (2, 2): each column's coords in the plane
        g = geoms[name]
        col_colors = ("#1f77b4", "#ff7f0e")
        for (lbl, col), c in zip(zip(("A", "B"), coords.T), col_colors):
            ax.annotate(
                "", xy=(col[0], col[1]), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", lw=2.5, color=c),
            )
            ax.text(col[0] * 1.08, col[1] * 1.08, f"col {lbl}", fontsize=11, color=c)
        lim = np.abs(coords).max() * 1.3
        ax.set_xlim(-lim * 0.25, lim)
        ax.set_ylim(-lim * 0.25, lim)
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.set_aspect("equal")
        ax.set_title(
            f"{name}: columns of D\n"
            f"angle={g['angle_deg']:.1f}°,  s1={g['s1']:.2f}, s2={g['s2']:.2f},  "
            f"kappa={g['kappa']:.2f}",
            color=colors[name],
        )
        ax.set_xlabel("feature axis 1")
        ax.set_ylabel("feature axis 2")

    # Panel 3: Cramer-Rao efficiency bars per estimator.
    ax = axes[2]
    methods = ["linear", "wls", "nls"]
    pos = np.arange(len(methods))
    w = 0.35
    for j, name in enumerate(regimes):
        vals = [eff[name][m] for m in methods]
        ax.bar(pos + (j - 0.5) * w, vals, w, label=name, color=colors[name])
    ax.axhline(1.0, color="green", ls="--", lw=1.2, label="CRB (optimal)")
    ax.set_xticks(pos)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("efficiency = CRB / empirical std")
    ax.set_title(f"Reflectance, s={scattering}: who reaches the bound?")
    ax.legend(fontsize=8)

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "svd_geometry.png"
    fig.savefig(out, dpi=140)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
