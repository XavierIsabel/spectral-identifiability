"""Demo: does multimodality (data fusion) rescue concentration error bars?

Run with::

    uv run python demos/multimodal_fusion_demo.py

Two well-separated chromophores (A @ 470 nm, B @ 630 nm) are measured by two
*partial* detectors:

* channel A -- a "blue" detector covering 400-550 nm (sees A's peak, not B's);
* channel B -- a "red"  detector covering 550-700 nm (sees B's peak, not A's).

We compare three setups -- **A alone**, **B alone**, **Combined (both)** -- by
their Cramer-Rao bound and by empirical Monte-Carlo recovery. Information from
independent channels adds (``F_total = F_A + F_B``), so the combined fit can
constrain a concentration that neither channel can see by itself.

A second pair (absorbance + reflectance of the *full* spectrum) is included as a
contrast: those two channels are **redundant** (reflectance re-encodes the same
``D c`` as absorbance), so fusing them barely helps -- showing it is
*complementarity*, not the number of modalities, that rescues error bars.

A figure is saved to ``exports/multimodal_fusion.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from unknown.absorption import (
    Chromophore,
    cramer_rao_bound_combined,
    forward,
    recover_concentrations_joint,
)

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
SIGMA = 0.02
N_TRIALS = 600


def make_species() -> list[Chromophore]:
    return [
        Chromophore("A", 1.0, [{"center": 470.0, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
        Chromophore("B", 1.0, [{"center": 630.0, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
    ]


def monte_carlo(species, channels, n_trials, seed):
    """Recover concentrations n_trials times from noisy channels; return RMSE per species."""
    rng = np.random.default_rng(seed)
    truth = np.array([s.concentration for s in species])
    cleans = [forward(ch.get("x"), species, ch["observable"], scattering=ch.get("scattering", 1.0))
              for ch in channels]
    est = np.empty((n_trials, len(species)))
    for k in range(n_trials):
        noisy = [c + rng.normal(0, ch["sigma"], size=c.shape) for c, ch in zip(cleans, channels)]
        est[k] = recover_concentrations_joint(channels[0]["x"], species, noisy, channels)
    rmse = np.sqrt(np.mean((est - truth) ** 2, axis=0))
    std = est.std(axis=0, ddof=1)
    return rmse, std


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    species = make_species()
    x_blue = np.linspace(400.0, 550.0, 300)
    x_red = np.linspace(550.0, 700.0, 300)

    ch_blue = {"observable": "absorbance", "sigma": SIGMA, "x": x_blue}
    ch_red = {"observable": "absorbance", "sigma": SIGMA, "x": x_red}

    setups = {
        "A alone (blue)": [ch_blue],
        "B alone (red)": [ch_red],
        "Combined": [ch_blue, ch_red],
    }

    print("Complementary detectors (separated peaks A@470, B@630):")
    print(f"{'setup':<18} {'CRB_A':>10} {'CRB_B':>10} {'rmse_A':>10} {'rmse_B':>10}")
    print("-" * 62)
    results = {}
    for name, channels in setups.items():
        crb = cramer_rao_bound_combined(channels[0]["x"], species, channels)
        rmse, _ = monte_carlo(species, channels, N_TRIALS, seed=7)
        results[name] = {"crb": crb, "rmse": rmse}
        print(f"{name:<18} {crb[0]:>10.4f} {crb[1]:>10.4f} {rmse[0]:>10.4f} {rmse[1]:>10.4f}")

    # Contrast: redundant channels (full-spectrum absorbance + reflectance).
    x_full = np.linspace(400.0, 700.0, 600)
    s = 0.6
    refl_clean = forward(x_full, species, "reflectance", scattering=s)
    sig_refl = SIGMA * float(refl_clean.max() - refl_clean.min()) / (
        float(forward(x_full, species, "absorbance").max()) or 1.0
    )
    red_setups = {
        "abs only": [{"observable": "absorbance", "sigma": SIGMA, "x": x_full}],
        "refl only": [{"observable": "reflectance", "sigma": SIGMA, "x": x_full, "scattering": s}],
        "abs+refl": [
            {"observable": "absorbance", "sigma": SIGMA, "x": x_full},
            {"observable": "reflectance", "sigma": SIGMA, "x": x_full, "scattering": s},
        ],
    }
    print("\nRedundant channels (full-spectrum absorbance + reflectance):")
    red_crb = {}
    for name, channels in red_setups.items():
        crb = cramer_rao_bound_combined(x_full, species, channels)
        red_crb[name] = float(crb.mean())
        print(f"  {name:<10} mean CRB = {crb.mean():.5f}")
    print(f"  -> abs+refl / abs = {red_crb['abs+refl'] / red_crb['abs only']:.3f} "
          f"(near 1.0 = redundant; complementary would be << 1)")

    # -------------------------------------------------------------- plotting
    fig, (ax_comp, ax_red) = plt.subplots(1, 2, figsize=(12, 5))

    names = list(setups)
    xpos = np.arange(len(names))
    w = 0.35
    crb_A = [results[n]["crb"][0] for n in names]
    crb_B = [results[n]["crb"][1] for n in names]
    ax_comp.bar(xpos - w / 2, crb_A, w, label="A error (CRB)", color="#1f77b4")
    ax_comp.bar(xpos + w / 2, crb_B, w, label="B error (CRB)", color="#ff7f0e")
    ax_comp.set_yscale("log")
    ax_comp.set_xticks(xpos)
    ax_comp.set_xticklabels(names)
    ax_comp.set_ylabel("Cramer-Rao std bound (log)")
    ax_comp.set_title(
        "Complementary detectors rescue the blind component\n"
        "each channel is blind to one chromophore; fusion sees both"
    )
    ax_comp.legend()

    rnames = list(red_setups)
    ax_red.bar(rnames, [red_crb[n] for n in rnames], color=["#1f77b4", "#d62728", "#2ca02c"])
    ax_red.set_ylabel("mean Cramer-Rao std bound")
    ax_red.set_title(
        "Redundant channels barely help\n"
        "abs + refl encode the same D c -> fusion ~ best single"
    )

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "multimodal_fusion.png"
    fig.savefig(out, dpi=140)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
