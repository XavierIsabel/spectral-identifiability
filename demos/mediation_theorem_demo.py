"""Demo: the indirect-rescue MEDIATION THEOREM, proven with a figure.

Run with::

    uv run python demos/mediation_theorem_demo.py

In sensor_fusion_demo, a Raman sensor that sees only chromophore A nonetheless
sharpened B -- a "cross-information" rescue. This demo proves *why*, exactly.

For two chromophores the Fisher matrix is 2x2,
``F = [[F_AA, F_AB], [F_AB, F_BB]]``, and its inverse (the covariance bound) has
``Var(B) = F_AA / (F_AA F_BB - F_AB^2)``. A sensor that sees only A adds ``r`` to
``F_AA`` alone -- nothing to ``F_AB`` or ``F_BB`` (its B-column is zero). Working
the algebra, the resulting variance drops obey the EXACT identity

    Delta Var(B) = Delta Var(A) * (F_AB / F_BB) ** 2

i.e. B's improvement = A's improvement times the squared information-coupling
coefficient ``rho = F_AB / F_BB``. The whole rescue flows through the single
off-diagonal element. If ``rho = 0`` (no spectral overlap) the rescue vanishes:
pinning A cannot help an uncoupled B.

Two panels:
1. The Fisher matrix of the DRS (overlapping A/B), with the off-diagonal -- the
   coupling -- highlighted as the conduit.
2. A sweep over A/B peak separation (hence over ``rho``): predicted vs actual
   ``Delta Var(B)`` land on the y=x line across the whole range -- the theorem.

A figure is saved to ``exports/mediation_theorem.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.multimodal import (
    Sensor,
    build_design,
    mediation_decomposition,
)

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
W_DRS = np.linspace(400.0, 700.0, 400)
W_RAM = np.linspace(800.0, 2000.0, 400)
C = np.array([1.0, 1.0])


def drs(center_a, center_b) -> Sensor:
    """DRS seeing A and B as Gaussian bands at the given centers (overlap knob)."""
    d = build_design(W_DRS, [
        [{"center": center_a, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}],
        [{"center": center_b, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}]])
    return Sensor("drs", d, 0.02, "reflectance", 1.0)


def raman_a_only() -> Sensor:
    """Raman that sees ONLY chromophore A (B column is zero)."""
    d = build_design(W_RAM, [
        [{"center": 1200, "shape": "lorentzian", "fwhm": 15, "amplitude": 1.0}], None])
    return Sensor("raman", d, 0.02, "linear")


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The canonical left-panel case: strongly overlapping A@540, B@560.
    base = [drs(540, 560)]
    add = [raman_a_only()]
    m = mediation_decomposition(base, add, C, target=1, mediator=0)
    print("Canonical case (DRS A@540,B@560  +  Raman A-only):")
    print(f"  Fisher F (DRS) =\n{m['F0']}")
    print(f"  coupling rho = F_AB/F_BB = {m['coupling']:.4f}   rho^2 = {m['coupling_sq']:.4f}")
    print(f"  Raman adds to F: off-diag delta = {m['delta_F'][0, 1]:.2e}, "
          f"B-B delta = {m['delta_F'][1, 1]:.2e}  (both ~0: it only touches F_AA)")
    print(f"  Delta Var(A) = {m['dvar_mediator']:.4e}")
    print(f"  Delta Var(B) actual    = {m['dvar_target']:.4e}")
    print(f"  Delta Var(B) predicted = {m['predicted_dvar_target']:.4e}   "
          f"[= Delta Var(A) * rho^2]")
    print(f"  ratio actual/predicted = {m['ratio']:.10f}")
    print(f"  CRB_B: {m['crb_target_before']:.5f} -> {m['crb_target_after']:.5f}")

    # Sweep peak separation -> sweeps the coupling rho.
    seps = np.linspace(10.0, 160.0, 16)
    actual, predicted, rhos = [], [], []
    for sep in seps:
        md = mediation_decomposition([drs(550 - sep / 2, 550 + sep / 2)], [raman_a_only()],
                                     C, target=1, mediator=0)
        actual.append(md["dvar_target"])
        predicted.append(md["predicted_dvar_target"])
        rhos.append(md["coupling"])
    actual = np.array(actual)
    predicted = np.array(predicted)
    # Normalize the residual by the overall scale (max |actual|), not point-wise:
    # at large separation rho -> 0 so both go to ~0 and a point-wise ratio explodes.
    scale = float(np.max(np.abs(actual)))
    max_rel_err = float(np.max(np.abs(actual - predicted)) / scale)
    print(f"\nsweep over A/B separation: max residual / scale = {max_rel_err:.2e}")

    # -------------------------------------------------------------- plotting
    fig, (ax_f, ax_proof) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Panel 1: Fisher matrix heatmap, off-diagonal highlighted.
    f0 = m["F0"]
    im = ax_f.imshow(f0, cmap="Blues")
    for i in range(2):
        for j in range(2):
            lbl = ["F_AA", "F_AB", "F_AB", "F_BB"][i * 2 + j]
            color = "red" if i != j else "black"
            ax_f.text(j, i, f"{lbl}\n{f0[i, j]:.0f}", ha="center", va="center",
                      color=color, fontsize=11, fontweight="bold" if i != j else "normal")
    ax_f.set_xticks([0, 1])
    ax_f.set_xticklabels(["A", "B"])
    ax_f.set_yticks([0, 1])
    ax_f.set_yticklabels(["A", "B"])
    ax_f.set_title(f"Fisher matrix of the DRS\ncoupling rho = F_AB/F_BB = {m['coupling']:.3f}\n"
                   "(red entry is the conduit for the rescue)")
    fig.colorbar(im, ax=ax_f, fraction=0.046)

    # Panel 2: predicted vs actual Delta Var(B) over the sweep -> y=x.
    lo = min(actual.min(), predicted.min())
    hi = max(actual.max(), predicted.max())
    ax_proof.plot([lo, hi], [lo, hi], "k:", lw=1, label="y = x (exact)")
    sc = ax_proof.scatter(predicted, actual, c=rhos, cmap="viridis", s=70, zorder=3)
    ax_proof.set_xscale("log")
    ax_proof.set_yscale("log")
    ax_proof.set_xlabel("predicted  Delta Var(B) = Delta Var(A) * rho^2")
    ax_proof.set_ylabel("actual  Delta Var(B)")
    ax_proof.set_title("Mediation theorem holds across all couplings\n"
                       f"(max residual / scale = {max_rel_err:.1e})")
    cb = fig.colorbar(sc, ax=ax_proof, fraction=0.046)
    cb.set_label("coupling rho = F_AB/F_BB")
    ax_proof.legend()

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "mediation_theorem.png"
    fig.savefig(out, dpi=130)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
