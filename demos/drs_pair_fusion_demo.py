"""Demo: fusing TWO DRS sensors -- when does the second one actually help?

Run with::

    uv run python demos/drs_pair_fusion_demo.py

The Raman+DRS demo fused two *different contrast mechanisms*. Here both sensors
are DRS -- same nonlinear Kubelka-Munk link, same two overlapping chromophores
(A @ 540 nm, B @ 560 nm). When does a second DRS beat merely collecting more
photons?

The deciding fact is linear-algebraic. Each DRS contributes Fisher information
``F_m = D_m^T diag(w_m) D_m`` where the columns of ``D_m`` are the chromophore
*band shapes that sensor sees* and ``w_m = (dR/dA)^2`` is its wavelength
weighting. Fusion adds: ``F = F_1 + F_2``. Two facts fall out, and the second
one is the surprise that this demo exists to show:

* **Identical sensors are pure redundancy.** Same ``D``, same ``w`` -> the column
  *space* is unchanged, so fusion only averages noise: CRB drops by exactly
  1/sqrt(2) and the A/B condition number ``kappa`` is **unchanged**.

* **Amplitude differences do NOT help.** Scaling a chromophore's peak height
  rescales a column but does not *rotate* it -- the A/B overlap angle is set by
  the band *shapes* (centers, widths), not their heights. So a sensor that is
  "more sensitive to A" and another "more sensitive to B" still share the same
  confounded column directions: ``kappa`` barely moves and CRB stays ~1/sqrt(2)
  (even slightly worse, since you spend dynamic range unevenly).

* **What breaks the confounding is different band GEOMETRY.** A second DRS that
  sees the chromophores through *different* shapes -- wider bands, shifted
  apparent centers, or (best) a window where the two peaks are well separated --
  rotates its columns, lowering ``kappa`` toward 1 and pushing CRB well below the
  1/sqrt(2) noise-averaging line. A sensor that resolves what the other confounds
  is genuinely complementary.

We tabulate these cases and sweep the second sensor's peak separation. A figure
is saved to ``exports/drs_pair_fusion.png``.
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
W = np.linspace(400.0, 700.0, 400)
SIG = 0.02
C = np.array([1.0, 1.0])


def drs(center_a=540.0, center_b=560.0, amp_a=1.0, amp_b=1.0, fwhm=25.0, scattering=1.0) -> Sensor:
    """A DRS sensor seeing chromophore A and B with the given band geometry."""
    design = build_design(W, [
        [{"center": center_a, "shape": "gaussian", "fwhm": fwhm, "amplitude": amp_a}],
        [{"center": center_b, "shape": "gaussian", "fwhm": fwhm, "amplitude": amp_b}]])
    return Sensor("drs", design, SIG, "reflectance", scattering)


def kappa(sensors: list[Sensor]) -> float:
    ev = np.linalg.eigvalsh(fisher_total(sensors, C))
    return float(ev.max() / ev.min())


def mean_crb(sensors: list[Sensor]) -> float:
    return float(cramer_rao_bound_total(sensors, C).mean())


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    single = drs()
    base = mean_crb([single])
    k_single = kappa([single])

    cases = {
        "single DRS": [single],
        "identical twin\n(pure redundancy)": [drs(), drs()],
        "amplitude diff\n(A-heavy & B-heavy)": [drs(amp_a=1.6, amp_b=0.4), drs(amp_a=0.4, amp_b=1.6)],
        "different scattering\n(s=1.0 & 0.1)": [drs(scattering=1.0), drs(scattering=0.1)],
        "different widths\n(25 & 60 nm)": [drs(fwhm=25), drs(fwhm=60)],
        "sensor2 resolves them\n(470 & 630)": [drs(540, 560), drs(470, 630)],
    }

    print(f"{'case':<32} {'CRB':>9} {'kappa':>7} {'vs single':>10}")
    print("-" * 62)
    labels, ratios, kappas = [], [], []
    for name, sensors in cases.items():
        crb = mean_crb(sensors)
        k = kappa(sensors)
        labels.append(name)
        ratios.append(crb / base)
        kappas.append(k)
        print(f"{name.replace(chr(10), ' '):<32} {crb:>9.4f} {k:>7.2f} {crb / base:>10.3f}")
    print(f"\n  1/sqrt(2) = {1 / np.sqrt(2):.3f} (pure noise averaging); single-DRS kappa = {k_single:.2f}")

    # Sweep: second sensor's peak separation (centered on 550), sensor1 fixed at 540/560.
    seps = np.linspace(20.0, 220.0, 21)  # nm between sensor2's two peaks
    sweep_ratio, sweep_kappa = [], []
    for sep in seps:
        pair = [drs(540, 560), drs(550 - sep / 2, 550 + sep / 2)]
        sweep_ratio.append(mean_crb(pair) / base)
        sweep_kappa.append(kappa(pair))

    print("\nsecond-sensor peak-separation sweep (sensor1 fixed at 540/560 = 20 nm apart):")
    for sep, r, k in zip(seps[::4], sweep_ratio[::4], sweep_kappa[::4]):
        print(f"  sep={sep:6.1f} nm  CRB/single={r:.3f}  kappa={k:.2f}")

    # -------------------------------------------------------------- plotting
    fig, (ax_bar, ax_sweep) = plt.subplots(1, 2, figsize=(13, 5.5))

    pos = np.arange(len(labels))
    colors = ["#7f7f7f", "#7f7f7f", "#ff7f0e", "#ff7f0e", "#1f77b4", "#1f77b4"]
    ax_bar.bar(pos, ratios, color=colors)
    ax_bar.axhline(1 / np.sqrt(2), color="green", ls="--", lw=1.2, label="1/√2 (noise averaging only)")
    ax_bar.axhline(1.0, color="gray", ls=":", lw=1, label="single DRS")
    ax_bar.set_xticks(pos)
    ax_bar.set_xticklabels(labels, fontsize=6.5, rotation=20, ha="right")
    ax_bar.set_ylabel("combined CRB / single-DRS CRB")
    ax_bar.set_title("Amplitude/scattering tweaks ≈ redundant (orange);\ndifferent band geometry is complementary (blue)")
    ax_bar.legend(fontsize=8)

    ax2 = ax_sweep.twinx()
    ln1 = ax_sweep.plot(seps, sweep_ratio, "o-", color="#1f77b4", label="CRB / single")
    ln2 = ax2.plot(seps, sweep_kappa, "s-", color="#d62728", label="condition number κ")
    ax_sweep.axhline(1 / np.sqrt(2), color="green", ls="--", lw=1.2)
    ax_sweep.axvline(20, color="gray", ls=":", lw=1)
    ax_sweep.set_xlabel("second sensor's peak separation (nm)")
    ax_sweep.set_ylabel("CRB / single-DRS CRB", color="#1f77b4")
    ax2.set_ylabel("condition number κ", color="#d62728")
    ax_sweep.set_title("As sensor2 separates the peaks, κ → 1 and CRB\nfalls far below the noise-averaging floor")
    lns = ln1 + ln2
    ax_sweep.legend(lns, [el.get_label() for el in lns], fontsize=8, loc="center right")

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "drs_pair_fusion.png"
    fig.savefig(out, dpi=140)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
