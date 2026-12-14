"""Demo: how similarity / identifiability responds to shape, position, width.

Run with::

    uv run python demos/comparison_demo.py

Three families of comparison, all on one shared grid:

1. **Shape**  -- Gaussian vs Lorentzian at the *same* center & FWHM.
2. **Position** -- Gaussian vs Gaussian, *same* FWHM, centers pulled apart.
3. **Width** -- Gaussian vs Gaussian, *same* center, FWHM ratio increased.

Prints a table of the similarity measures for each case and saves a summary
plot (similarity vs separation, similarity vs width ratio) to
``exports/comparison.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.identifiability import spectral_similarity
from spectral_identifiability.lineshapes import gaussian, lorentzian

CENTER = 750.0  # nm
FWHM = 12.0  # nm
EXPORTS = Path(__file__).resolve().parent.parent / "exports"

# Wide, fine grid: covers many FWHM each side so heavy Lorentzian tails and
# well-separated peaks are both captured without truncation artifacts.
X = np.linspace(CENTER - 40 * FWHM, CENTER + 40 * FWHM, 40001)

_HEADER = (
    f"{'case':<34}{'cosine':>9}{'pearson':>9}"
    f"{'bhatt.':>9}{'overlap':>9}{'hellinger':>11}{'rms':>8}"
)


def _row(label: str, a: np.ndarray, b: np.ndarray) -> str:
    s = spectral_similarity(a, b, X)
    return (
        f"{label:<34}{s.cosine:>9.4f}{s.pearson:>9.4f}{s.bhattacharyya:>9.4f}"
        f"{s.overlap_area:>9.4f}{s.hellinger:>11.4f}{s.rms_difference:>8.4f}"
    )


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gau0 = gaussian(X, CENTER, FWHM)

    # --- 1. shape: Gaussian vs Lorentzian, same center & FWHM ---
    print("1. SHAPE  --  Gaussian vs Lorentzian, same center & FWHM")
    print(_HEADER)
    print(_row(f"G vs L  (c={CENTER:.0f}, FWHM={FWHM:.0f})", gau0, lorentzian(X, CENTER, FWHM)))

    # --- 2. position: Gaussian vs Gaussian, same FWHM, shifted center ---
    print("\n2. POSITION  --  Gaussian vs Gaussian, same FWHM, centers apart")
    print(_HEADER)
    offsets = [0.25, 0.5, 1.0, 2.0, 4.0]  # in units of FWHM
    pos_sims = []
    for d in offsets:
        b = gaussian(X, CENTER + d * FWHM, FWHM)
        pos_sims.append(spectral_similarity(gau0, b, X))
        print(_row(f"G vs G  (dc = {d:>4.2f} FWHM = {d * FWHM:>5.1f} nm)", gau0, b))

    # --- 3. width: Gaussian vs Gaussian, same center, different FWHM ---
    print("\n3. WIDTH  --  Gaussian vs Gaussian, same center, FWHM ratio")
    print(_HEADER)
    ratios = [1.5, 2.0, 3.0, 5.0, 10.0]
    wid_sims = []
    for r in ratios:
        b = gaussian(X, CENTER, FWHM * r)
        wid_sims.append(spectral_similarity(gau0, b, X))
        print(_row(f"G vs G  (FWHM ratio = {r:>4.1f}x)", gau0, b))

    # ---------------------------------------------------------------- plot
    fig, (axp, axw) = plt.subplots(1, 2, figsize=(11, 4.5))

    axp.plot(offsets, [s.cosine for s in pos_sims], "o-", label="cosine")
    axp.plot(offsets, [s.overlap_area for s in pos_sims], "s-", label="overlap area")
    axp.plot(offsets, [s.bhattacharyya for s in pos_sims], "^-", label="Bhattacharyya")
    axp.set_xlabel("center separation (FWHM)")
    axp.set_ylabel("similarity")
    axp.set_title("Position: same FWHM, shifted center")
    axp.set_ylim(-0.05, 1.05)
    axp.legend()
    axp.grid(alpha=0.3)

    # For two equal-shape Gaussians cosine == Bhattacharyya exactly, so draw
    # Bhattacharyya first (solid) and cosine on top (dashed) so both are visible.
    axw.plot(ratios, [s.bhattacharyya for s in wid_sims], "^-", label="Bhattacharyya")
    axw.plot(ratios, [s.overlap_area for s in wid_sims], "s-", label="overlap area")
    axw.plot(
        ratios,
        [s.cosine for s in wid_sims],
        "o--",
        color="k",
        lw=1.2,
        label="cosine (= Bhattacharyya here)",
    )
    axw.set_xlabel("FWHM ratio (wide / narrow)")
    axw.set_ylabel("similarity")
    axw.set_title("Width: same center, different FWHM")
    axw.set_ylim(-0.05, 1.05)
    axw.legend()
    axw.grid(alpha=0.3)

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "comparison.png"
    fig.savefig(out, dpi=130)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
