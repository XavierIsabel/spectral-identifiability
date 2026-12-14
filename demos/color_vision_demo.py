"""Demo: human color vision IS multi-sensor fusion with overlapping DRS-like channels.

Run with::

    uv run python demos/color_vision_demo.py

The eye has three cone types -- S, M, L -- with broad, heavily **overlapping**
spectral sensitivities (M and L peak only ~25 nm apart). That is exactly "several
DRS sensors covering overlapping ranges". This demo models the cones in the same
Fisher/CRB framework as the rest of the toolkit and recovers the famous facts of
color science as identifiability results.

One crucial twist vs our DRS demos: a cone does **not** return a spectrum, it
returns a single scalar -- the integral ``r_k = ∫ cone_k(λ) · stimulus(λ) dλ``.
So each cone is a *one-number* sensor (design row length n, output length 1).
Three cones give three numbers, so only a **3-dimensional projection** of the
incoming spectrum is recoverable. Consequences, all reproduced below:

* n ≤ 3 distinguishable pigments -> identifiable (3 numbers pin down 3 unknowns);
* n = 4 -> rank-deficient -> **metamerism**: physically different spectra produce
  identical cone responses, indistinguishable to the eye (CRB -> ∞);
* the heavy M/L overlap makes the "red-green" direction the worst-conditioned --
  the most fragile axis, and losing the L cone (dichromacy) collapses it: this is
  why red-green color blindness is by far the most common.

A figure is saved to ``exports/color_vision.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.multimodal import Sensor, cramer_rao_bound_total

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
LAM = np.linspace(400.0, 700.0, 600)
DLAM = LAM[1] - LAM[0]
SIGMA = 0.01


def _gauss(center, fwhm, amp=1.0):
    sigma = fwhm / 2.3548
    return amp * np.exp(-0.5 * ((LAM - center) / sigma) ** 2)


# Cone sensitivities (Gaussian approximations). S well separated; M & L overlap.
CONES = {"S": _gauss(445, 80), "M": _gauss(540, 110), "L": _gauss(565, 110)}


def chromo(center, fwhm=40.0):
    return _gauss(center, fwhm)


def cone_design(centers, cone_set=("S", "M", "L")):
    """(n_cones x n_chromo) matrix: entry = integral cone_k * chromophore_i."""
    cols = [chromo(c) for c in centers]
    return np.array([[np.sum(CONES[k] * col) * DLAM for col in cols] for k in cone_set])


def cone_sensors(centers, cone_set=("S", "M", "L"), sigma=SIGMA):
    d = cone_design(centers, cone_set)
    return [Sensor(name, d[i : i + 1, :], sigma, "linear") for i, name in enumerate(cone_set)]


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # CRB vs number of pigments (evenly spaced across the visible band).
    print("identifiability vs number of distinguishable pigments (3 cones):")
    print(f"{'n':>3} {'rank':>5} {'mean CRB':>12}")
    ns = [1, 2, 3, 4, 5]
    crb_means, ranks = [], []
    for n in ns:
        centers = np.linspace(450, 650, n)
        d = cone_design(centers)
        crb = cramer_rao_bound_total(cone_sensors(centers), np.ones(n))
        ranks.append(int(np.linalg.matrix_rank(d)))
        finite = crb[np.isfinite(crb)]
        crb_means.append(float(finite.mean()) if finite.size else np.inf)
        shown = f"{crb_means[-1]:12.3f}" if np.isfinite(crb_means[-1]) else f"{'inf':>12}"
        print(f"{n:>3} {ranks[-1]:>5} {shown}   {'identifiable' if ranks[-1] == n else 'METAMERIC'}")

    # A concrete metamer at n = 4.
    centers4 = np.array([450.0, 520.0, 580.0, 640.0])
    d4 = cone_design(centers4)
    _, sv, vt = np.linalg.svd(d4)
    null = vt[-1]
    c_a = np.ones(4)
    c_b = c_a + 0.5 * null / np.abs(null).max()
    resp_a, resp_b = d4 @ c_a, d4 @ c_b
    print("\nmetamer at n=4 (different pigment mixes, identical to the eye):")
    print(f"  pigments A = {np.round(c_a, 3)}")
    print(f"  pigments B = {np.round(c_b, 3)}  (differ by {np.abs(c_a - c_b).max():.2f})")
    print(f"  S,M,L response A = {np.round(resp_a, 4)}")
    print(f"  S,M,L response B = {np.round(resp_b, 4)}  (differ by {np.abs(resp_a - resp_b).max():.1e})")

    # Red-green: two close pigments (M/L regime) vs a separated blue.
    rg_cond = np.linalg.cond(cone_design([460, 550, 570]))
    bgr_cond = np.linalg.cond(cone_design([460, 540, 620]))
    print(f"\ncondition number: well-spread B/G/R = {bgr_cond:.1f};  red-green-close = {rg_cond:.1f}")

    # Trichromat vs dichromat (lose L cone) for blue/green/red pigments.
    centers3 = [460.0, 540.0, 620.0]
    crb_tri = cramer_rao_bound_total(cone_sensors(centers3), np.ones(3))
    crb_di = cramer_rao_bound_total(cone_sensors(centers3, cone_set=("S", "M")), np.ones(3))
    print(f"trichromat (S,M,L) CRB = {np.round(crb_tri, 3)}")
    print(f"dichromat  (S,M)   CRB = {[f'{x:.2g}' for x in crb_di]}  (red-green axis lost)")

    # -------------------------------------------------------------- plotting
    fig, (ax_cone, ax_meta, ax_crb) = plt.subplots(1, 3, figsize=(16, 5.2))

    for name, col, color in zip(CONES, CONES.values(), ("#1f77b4", "#2ca02c", "#d62728")):
        ax_cone.fill_between(LAM, col, alpha=0.3, color=color)
        ax_cone.plot(LAM, col, color=color, label=f"{name} cone")
    ax_cone.set_xlabel("wavelength (nm)")
    ax_cone.set_ylabel("sensitivity")
    ax_cone.set_title("3 cones = 3 broad OVERLAPPING channels\n(M & L peak ~25 nm apart)")
    ax_cone.legend()

    # Metamer: the two different pigment-mix spectra that look identical.
    spec_a = sum(c_a[i] * chromo(centers4[i]) for i in range(4))
    spec_b = sum(c_b[i] * chromo(centers4[i]) for i in range(4))
    ax_meta.plot(LAM, spec_a, color="#9467bd", lw=1.5, label="pigment mix A")
    ax_meta.plot(LAM, spec_b, color="#ff7f0e", lw=1.5, ls="--", label="pigment mix B")
    ax_meta.set_xlabel("wavelength (nm)")
    ax_meta.set_ylabel("stimulus spectrum")
    ax_meta.set_title(
        f"n=4 metamer: different spectra,\nIDENTICAL (S,M,L)=({resp_a[0]:.2f},{resp_a[1]:.2f},{resp_a[2]:.2f})"
    )
    ax_meta.legend()

    crb_plot = [c if np.isfinite(c) else np.nan for c in crb_means]
    ax_crb.semilogy(ns, crb_plot, "o-", color="black")
    for n, r in zip(ns, ranks):
        if r < n:
            ax_crb.annotate("∞\nmetameric", (n, max(c for c in crb_plot if np.isfinite(c)) * 5),
                            ha="center", color="red", fontsize=9)
    ax_crb.axvline(3, color="green", ls="--", lw=1, label="3 cones → 3-D limit")
    ax_crb.set_xlabel("number of distinguishable pigments n")
    ax_crb.set_ylabel("mean Cramer-Rao std (log)")
    ax_crb.set_title("Identifiable up to n=3;\nn≥4 → rank-deficient → metamerism")
    ax_crb.set_xticks(ns)
    ax_crb.legend()

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "color_vision.png"
    fig.savefig(out, dpi=140)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
