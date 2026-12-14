"""Demo: Lorentzian vs Gaussian at the same center, and how alike they are.

Run with::

    uv run python demos/identifiability_demo.py

Builds a Lorentzian and a Gaussian peak sharing the same center and FWHM,
prints a battery of similarity / identifiability measures, and saves an
overlay plot (linear + log-tail inset) to ``exports/identifiability.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.identifiability import spectral_similarity
from spectral_identifiability.lineshapes import gaussian, lorentzian

CENTER = 750.0  # nm
FWHM = 12.0  # nm
EXPORTS = Path(__file__).resolve().parent.parent / "exports"


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")  # headless: render straight to file
    import matplotlib.pyplot as plt

    # Wide grid (many FWHM each side) so the heavy Lorentzian tails are
    # captured -- truncating them would understate how different the shapes are.
    x = np.linspace(CENTER - 25 * FWHM, CENTER + 25 * FWHM, 20001)
    # Same center & FWHM is the fairest, hardest test: the shapes agree on
    # position and width, so any remaining difference is core-vs-tail character.
    # Area-normalized (no amplitude) so the comparison is about shape, not height.
    lor = lorentzian(x, CENTER, FWHM)
    gau = gaussian(x, CENTER, FWHM)
    sim = spectral_similarity(lor, gau, x)

    print(f"Lorentzian vs Gaussian @ center={CENTER:.0f} nm, FWHM={FWHM:.0f} nm")
    print(f"  grid: {x.size} pts over [{x.min():.0f}, {x.max():.0f}] nm\n")
    print(sim.summary())
    print(
        "\ninterpretation: cosine ~ "
        f"{sim.cosine:.2f} -> the two shapes share most of their signal-space "
        "direction, so distinguishing them requires high SNR in the tails "
        "(where they differ most)."
    )

    fig, (ax, axlog) = plt.subplots(1, 2, figsize=(11, 4.5))

    # peak-height-normalized so the core comparison is on equal footing
    ax.plot(x, lor / lor.max(), color="#d62728", lw=1.4, label="Lorentzian")
    ax.plot(x, gau / gau.max(), color="#1f77b4", lw=1.4, label="Gaussian")
    ax.fill_between(
        x,
        np.minimum(lor / lor.max(), gau / gau.max()),
        color="#999999",
        alpha=0.25,
        label="shared",
    )
    ax.set_xlim(CENTER - 4 * FWHM, CENTER + 4 * FWHM)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Intensity (peak-normalized)")
    ax.set_title(f"Same center & FWHM  (cosine = {sim.cosine:.3f})")
    ax.legend()

    # log scale exposes the tail divergence that drives identifiability
    axlog.semilogy(x, lor / lor.max(), color="#d62728", lw=1.4, label="Lorentzian")
    axlog.semilogy(x, gau / gau.max(), color="#1f77b4", lw=1.4, label="Gaussian")
    axlog.set_xlim(CENTER - 20 * FWHM, CENTER + 20 * FWHM)
    axlog.set_ylim(1e-6, 2.0)
    axlog.set_xlabel("Wavelength (nm)")
    axlog.set_ylabel("Intensity (log)")
    axlog.set_title("Tails: where the shapes diverge")
    axlog.legend()

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "identifiability.png"
    fig.savefig(out, dpi=130)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
