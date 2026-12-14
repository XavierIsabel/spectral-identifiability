"""Demo: the general-n mediation theorem (block Schur complement).

Run with::

    uv run python demos/mediation_blocks_demo.py

mediation_theorem_demo proved the two-chromophore case:
``Delta Var(B) = Delta Var(A) * (F_AB/F_BB)^2``. This demo proves the
arbitrary-n generalization. When an added sensor injects Fisher information only
into a *set* of mediator species M (its columns for the other species are zero),
the covariance drop on the target set T is given **exactly** by the block
identity

    Delta Cov(T) = B @ Delta Cov(M) @ B^T,   B = C_TM @ C_MM^-1,

where ``C = F^-1`` is the *baseline* covariance and ``B`` is the matrix of
regression coefficients of the target errors on the mediator errors. ``B``
depends only on the baseline, not on the added sensor -- it is the fixed
"conduit" through which any mediator information reaches the targets. If
``C_TM = 0`` (targets baseline-uncorrelated with mediators) then ``B = 0`` and no
amount of mediator information helps.

Setup: n=4 chromophores measured by an all-seeing DRS with overlapping bands; we
add a Raman that sees only species {0,1} (mediators) and watch the variances of
{2,3} (targets) drop -- entirely through ``B``.

Panels:
1. The baseline coupling matrix ``B`` (targets x mediators) as a heatmap -- the
   conduit.
2. Predicted vs actual entries of ``Delta Cov(T)`` on the y=x line.

A figure is saved to ``exports/mediation_blocks.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.multimodal import Sensor, build_design, mediation_decomposition_blocks

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
WD = np.linspace(400.0, 700.0, 500)
WR = np.linspace(800.0, 2000.0, 500)


def col(ctr, shape="gaussian", fwhm=25):
    return [{"center": ctr, "shape": shape, "fwhm": fwhm, "amplitude": 1.0}]


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # n=4 DRS with overlapping bands; Raman sees only mediators {0,1}.
    drs = Sensor("drs", build_design(WD, [col(520), col(545), col(560), col(585)]),
                 0.02, "reflectance", 1.0)
    ram = Sensor("ram", build_design(WR, [col(1100, "lorentzian", 15),
                                          col(1300, "lorentzian", 15), None, None]),
                 0.02, "linear")
    c = np.ones(4)
    mediators, targets = [0, 1], [2, 3]
    m = mediation_decomposition_blocks([drs], [ram], c, mediators, targets)

    print(f"n=4; mediators M={mediators} (Raman sees these), targets T={targets} (it does NOT)")
    print(f"\ncoupling B = C_TM C_MM^-1 (baseline only) =\n{np.round(m['B'], 4)}")
    print(f"\nDelta Cov(T) actual =\n{m['delta_cov_targets']}")
    print(f"\nDelta Cov(T) predicted (B dCov(M) B^T) =\n{m['predicted_delta_cov_targets']}")
    print(f"\nmax abs error = {m['max_abs_error']:.2e}   relative = {m['rel_error']:.2e}")
    print(f"\nCRB targets: {np.round(m['crb_targets_before'], 5)} -> "
          f"{np.round(m['crb_targets_after'], 5)}  (both improved via B, though Raman is blind to them)")

    # ----- a "no rescue" control: targets uncoupled from mediators ----------
    # Separate the spectra so targets do not overlap the mediators at all.
    drs_sep = Sensor("drs", build_design(WD, [col(430, fwhm=18), col(470, fwhm=18),
                                              col(630, fwhm=18), col(670, fwhm=18)]),
                     0.02, "reflectance", 1.0)
    m_sep = mediation_decomposition_blocks([drs_sep], [ram], c, mediators, targets)
    print(f"\nControl (targets spectrally separated from mediators):")
    print(f"  ||B|| = {np.linalg.norm(m_sep['B']):.2e}  -> Delta Var(T) "
          f"= {np.round(np.diag(m_sep['delta_cov_targets']), 8)} (no rescue)")

    # -------------------------------------------------------------- plotting
    fig, (ax_b, ax_proof) = plt.subplots(1, 2, figsize=(12, 5))

    im = ax_b.imshow(m["B"], cmap="RdBu", vmin=-np.abs(m["B"]).max(), vmax=np.abs(m["B"]).max())
    for i in range(len(targets)):
        for j in range(len(mediators)):
            ax_b.text(j, i, f"{m['B'][i, j]:.3f}", ha="center", va="center", fontsize=11)
    ax_b.set_xticks(range(len(mediators)))
    ax_b.set_xticklabels([f"M{j}=C{mediators[j]}" for j in range(len(mediators))])
    ax_b.set_yticks(range(len(targets)))
    ax_b.set_yticklabels([f"T{i}=C{targets[i]}" for i in range(len(targets))])
    ax_b.set_title("Baseline coupling B = C_TM C_MM^-1\n"
                   "(the conduit; rescue = B dCov(M) B^T)")
    fig.colorbar(im, ax=ax_b, fraction=0.046)

    act = m["delta_cov_targets"].ravel()
    pred = m["predicted_delta_cov_targets"].ravel()
    lim = max(np.abs(act).max(), np.abs(pred).max()) * 1.1
    ax_proof.plot([-lim, lim], [-lim, lim], "k:", lw=1, label="y = x (exact)")
    ax_proof.scatter(pred, act, s=90, color="#d62728", zorder=3)
    ax_proof.set_xlabel("predicted  Delta Cov(T) entries  [B dCov(M) B^T]")
    ax_proof.set_ylabel("actual  Delta Cov(T) entries")
    ax_proof.set_title(f"General-n mediation theorem (n=4)\nmax rel error {m['rel_error']:.1e}")
    ax_proof.legend()
    ax_proof.grid(alpha=0.3)

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "mediation_blocks.png"
    fig.savefig(out, dpi=130)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
