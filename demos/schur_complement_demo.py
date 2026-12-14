r"""Demo: what a SCHUR COMPLEMENT actually is, as a picture.

Run with::

    uv run python demos/schur_complement_demo.py

The mediation theorem rests on one idea: the *effective* information you have
about a chromophore, after accounting for the fact that its neighbour is also
unknown. That "effective information" is the Schur complement. This demo makes it
something you can see.

Set-up for the geometry panels: two chromophores M (mediator) and T (target)
with overlapping Gaussian bands, linear absorbance, white noise sigma. The 2x2
Fisher matrix is ``F = DᵀD / sigma²`` and the covariance is ``C = F⁻¹``. Write

    F = [[F_MM, F_MT],          C = [[C_MM, C_MT],
         [F_MT, F_TT]]               [C_MT, C_TT]].

THE TWO WIDTHS (this is the whole point):

* **Conditional** width of T = ``1/sqrt(F_TT)``. How well you'd know T *if M were
  handed to you exactly*. Geometrically the **vertical slice** of the error
  ellipse straight through the centre (M pinned at its mean).

* **Marginal** width of T = ``sqrt(C_TT)``. How well you actually know T when M is
  also unknown. Geometrically the **shadow** (projection) the tilted ellipse
  casts on the T axis.

The marginal is always wider, and the gap is paid for entirely by the tilt of
the ellipse = the coupling F_MT. The Schur complement is the bridge:

    C_TT = 1 / (F_TT - F_TM F_MM⁻¹ F_MT)
              \________ effective information about T ________/
                       = the Schur complement of F_MM.

It keeps the fraction ``1 - rho²`` of the raw information F_TT, where
``rho = F_MT / sqrt(F_MM F_TT)``; the variance inflates by ``1/(1 - rho²)`` --
the classic collinearity blow-up.

Panel 3 (n = 3 chromophores, real sensors) does two things asked for:

1. **Verifies** the Schur complement reproduces the library CRB bars: for every
   parameter, ``1/sqrt(Schur_i)`` equals ``cramer_rao_bound_total`` (full-matrix
   inverse) to ~1e-18.
2. **Decomposes** each parameter's identifiability gain into two EXACTLY additive
   parts. With S_i = F_ii - penalty_i and penalty_i = F_iR F_RR⁻¹ F_Ri (R = the
   other species), adding a selective sensor gives

       Delta S_i = (Delta F_ii)        +  (penalty drop)
                    direct witness          confounder pinning

   A Raman that sees only chromophore 0 sharpens 0 by **direct witness** (its own
   F_ii rises) and sharpens its overlapping neighbour purely by **confounder
   pinning** (F_ii unchanged; the penalty shrinks because the confounder is now
   nailed) -- the mediation theorem, per parameter.

A figure is saved to ``exports/schur_complement.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.multimodal import (
    Sensor,
    build_design,
    cramer_rao_bound_total,
    fisher_total,
)

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
WL = np.linspace(400.0, 700.0, 600)
WR = np.linspace(800.0, 2000.0, 600)
SIGMA = 0.02
FWHM = 45.0
K = 1.0  # ellipse drawn at 1 sigma


def col(center: float, fwhm: float = FWHM) -> list[dict]:
    return [{"center": center, "shape": "gaussian", "fwhm": fwhm, "amplitude": 1.0}]


def lcol(center: float, fwhm: float = 15.0) -> list[dict]:
    return [{"center": center, "shape": "lorentzian", "fwhm": fwhm, "amplitude": 1.0}]


# ----------------------------------------------------------------- 2x2 geometry
def fisher2(separation: float) -> np.ndarray:
    """2x2 Fisher for M@(550-sep/2), T@(550+sep/2), linear absorbance."""
    d = build_design(WL, [col(550.0 - separation / 2), col(550.0 + separation / 2)])
    return d.T @ d / SIGMA**2


def summarize2(f: np.ndarray) -> dict:
    f_mm, f_tt, f_mt = f[0, 0], f[1, 1], f[0, 1]
    schur = f_tt - f_mt**2 / f_mm  # effective information about T
    c = np.linalg.inv(f)
    rho = f_mt / np.sqrt(f_mm * f_tt)
    return {
        "F": f,
        "C": c,
        "raw_info": f_tt,
        "schur": schur,
        "rho": rho,
        "cond_std": 1.0 / np.sqrt(f_tt),  # slice  (M known)
        "marg_std": np.sqrt(c[1, 1]),  # shadow (M unknown)
        "frac_kept": schur / f_tt,  # == 1 - rho**2
        "inflation": np.sqrt(f_tt / schur),  # == 1/sqrt(1 - rho**2)
    }


def ellipse_points(c: np.ndarray, k: float, n: int = 400) -> np.ndarray:
    vals, vecs = np.linalg.eigh(c)
    t = np.linspace(0.0, 2.0 * np.pi, n)
    unit = np.column_stack([np.cos(t), np.sin(t)])
    return k * (unit * np.sqrt(vals)) @ vecs.T


# ------------------------------------------- n-parameter Schur / decomposition
def schur_info(f: np.ndarray, i: int) -> float:
    """Effective information about parameter i: F_ii - F_iR F_RR⁻¹ F_Ri."""
    rest = [j for j in range(f.shape[0]) if j != i]
    return float(f[i, i] - f[i, rest] @ np.linalg.inv(f[np.ix_(rest, rest)]) @ f[rest, i])


def penalty(f: np.ndarray, i: int) -> float:
    """Information about i lost to its unknown confounders: F_iR F_RR⁻¹ F_Ri."""
    rest = [j for j in range(f.shape[0]) if j != i]
    return float(f[i, rest] @ np.linalg.inv(f[np.ix_(rest, rest)]) @ f[rest, i])


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ====================== geometry (panels 1 & 2) ==========================
    s = summarize2(fisher2(separation=35.0))
    print("Representative overlap (peak separation 35 nm):")
    print(f"  coupling rho = {s['rho']:.4f}")
    print(f"  raw info F_TT = {s['raw_info']:.1f}  ->  effective (Schur) = {s['schur']:.1f}"
          f"  ( {s['frac_kept']:.3f} = 1 - rho² )")
    print(f"  conditional std (slice,  M known)   = {s['cond_std']:.5f} = 1/sqrt(F_TT)")
    print(f"  marginal    std (shadow, M unknown) = {s['marg_std']:.5f} = sqrt(C_TT)")
    print(f"  CRB inflation = {s['inflation']:.3f} = 1/sqrt(1 - rho²)")

    seps = np.linspace(2.0, 200.0, 80)
    rho, frac_kept, inflation = [], [], []
    for sep in seps:
        ss = summarize2(fisher2(sep))
        rho.append(ss["rho"])
        frac_kept.append(ss["frac_kept"])
        inflation.append(ss["inflation"])
    rho = np.array(rho)
    frac_kept = np.array(frac_kept)
    inflation = np.array(inflation)

    # ============= n=3 verification + decomposition (panel 3) ================
    # DRS sees all three; 0 and 1 overlap strongly, 2 is separated.
    drs = Sensor("drs", build_design(WL, [col(540, 38), col(556, 38), col(480, 38)]),
                 SIGMA, "reflectance", 1.0)
    # A Raman that DIRECTLY sees only chromophore 0 (the strong confounder of 1).
    raman0 = Sensor("raman", build_design(WR, [lcol(1200), None, None]), SIGMA, "linear")
    c3 = np.ones(3)
    f0 = fisher_total([drs], c3)
    f1 = fisher_total([drs, raman0], c3)

    # (1) Schur reproduces the library CRB bars?
    crb_lib0 = cramer_rao_bound_total([drs], c3)
    crb_lib1 = cramer_rao_bound_total([drs, raman0], c3)
    crb_schur0 = np.array([1.0 / np.sqrt(schur_info(f0, i)) for i in range(3)])
    crb_schur1 = np.array([1.0 / np.sqrt(schur_info(f1, i)) for i in range(3)])
    err = max(np.max(np.abs(crb_schur0 - crb_lib0)), np.max(np.abs(crb_schur1 - crb_lib1)))
    print("\nn=3  Schur CRB vs library cramer_rao_bound_total:")
    for i in range(3):
        print(f"  C{i}: baseline schur {crb_schur0[i]:.6f} / lib {crb_lib0[i]:.6f}   "
              f"fused schur {crb_schur1[i]:.6f} / lib {crb_lib1[i]:.6f}")
    print(f"  max |Schur - library| = {err:.1e}  (they are the same computation)")

    # (2) decompose each parameter's identifiability gain.
    base = np.array([schur_info(f0, i) for i in range(3)])
    direct = np.array([f1[i, i] - f0[i, i] for i in range(3)])  # Delta F_ii
    pinning = np.array([penalty(f0, i) - penalty(f1, i) for i in range(3)])  # penalty drop
    total = np.array([schur_info(f1, i) for i in range(3)])
    print("\ndecomposition of identifiability (information = 1/CRB²):")
    for i in range(3):
        print(f"  C{i}: baseline {base[i]:8.0f}  + direct-witness {direct[i]:8.0f}"
              f"  + confounder-pinning {pinning[i]:8.0f}  = {total[i]:8.0f}"
              f"   (resid {total[i] - (base[i] + direct[i] + pinning[i]):.1e})")

    # ============================== plotting =================================
    fig, (ax_e, ax_s, ax_d) = plt.subplots(1, 3, figsize=(19.5, 5.7))

    # --- Panel 1: the ellipse, slice vs shadow ---
    pts = ellipse_points(s["C"], K)
    ax_e.plot(pts[:, 0], pts[:, 1], color="#1f77b4", lw=2, label=f"{K:.0f}σ error ellipse")
    ax_e.scatter([0], [0], color="k", s=20, zorder=5)
    ax_e.axhline(0, color="gray", lw=0.6)
    ax_e.axvline(0, color="gray", lw=0.6)
    cond = s["cond_std"] * K
    ax_e.plot([0, 0], [-cond, cond], color="#2ca02c", lw=4, solid_capstyle="round",
              label=f"conditional (slice, M known): {s['cond_std']:.4f}")
    marg = s["marg_std"] * K
    x_off = pts[:, 0].max() * 1.18
    ax_e.plot([x_off, x_off], [-marg, marg], color="#d62728", lw=4, solid_capstyle="round",
              label=f"marginal (shadow, M unknown): {s['marg_std']:.4f}")
    for yy in (-marg, marg):
        ax_e.plot([0, x_off], [yy, yy], color="#d62728", lw=0.7, ls=":")
    ax_e.set_xlabel("error in M  (mediator)")
    ax_e.set_ylabel("error in T  (target)")
    ax_e.set_title("Schur complement = the slice; full variance = the shadow\n"
                   f"tilt (coupling rho = {s['rho']:.2f}) makes shadow > slice")
    ax_e.legend(loc="upper left", fontsize=8)
    ax_e.set_aspect("equal")

    # --- Panel 2: sweep ---
    ax_s.plot(rho, frac_kept, color="#1f77b4", lw=2,
              label="effective / raw info = Schur/F_TT = 1 - rho²")
    ax_s.set_xlabel("coupling  rho = F_MT / sqrt(F_MM F_TT)")
    ax_s.set_ylabel("fraction of information kept", color="#1f77b4")
    ax_s.tick_params(axis="y", labelcolor="#1f77b4")
    ax_s.set_ylim(0, 1.05)
    ax2 = ax_s.twinx()
    ax2.plot(rho, inflation, color="#d62728", lw=2, ls="--",
             label="CRB inflation = 1/sqrt(1 - rho²)")
    ax2.set_ylabel("target CRB inflation factor", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(1, min(inflation.max() * 1.1, 12))
    ax_s.axvline(s["rho"], color="gray", ls=":", lw=1)
    ax_s.set_title("More coupling -> Schur keeps less (1 - rho²),\n"
                   "target CRB blows up (1/sqrt(1 - rho²))")
    lines = ax_s.get_lines()[:1] + ax2.get_lines()
    ax_s.legend(lines, [ln.get_label() for ln in lines], loc="center left", fontsize=8)

    # --- Panel 3: per-parameter identifiability decomposition (n=3) ---
    scale = 1e5
    x = np.arange(3)
    b0 = base / scale
    bd = direct / scale
    bp = pinning / scale
    ax_d.bar(x, b0, color="#b0b0b0", label="baseline (DRS only)")
    ax_d.bar(x, bd, bottom=b0, color="#1f77b4", label="+ direct-witness  (Δ F_ii)")
    ax_d.bar(x, bp, bottom=b0 + bd, color="#ff7f0e", label="+ confounder-pinning  (penalty drop)")
    for i in range(3):
        ax_d.text(i, (b0 + bd + bp)[i] + 0.03,
                  f"CRB\n{crb_lib0[i]:.4f}\n→ {crb_lib1[i]:.4f}",
                  ha="center", va="bottom", fontsize=8)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(["C0\n(Raman sees)", "C1\n(overlaps C0)", "C2\n(separated)"])
    ax_d.set_ylabel("identifiability  =  1 / CRB²   (×10⁵)")
    ax_d.set_ylim(0, (b0 + bd + bp).max() * 1.32)
    ax_d.set_title("Each parameter's identifiability, decomposed\n"
                   f"(Schur ≡ library CRB, max Δ {err:.0e})")
    ax_d.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "schur_complement.png"
    fig.savefig(out, dpi=125)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
