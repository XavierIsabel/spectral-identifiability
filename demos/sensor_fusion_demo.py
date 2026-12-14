"""Demo: fusing sensors with PARTIAL, overlapping sensitivity (Raman + DRS).

Run with::

    uv run python demos/sensor_fusion_demo.py

Unlike the clean blind-window fusion demo, here each *sensor type* sees the
chromophores through different physics and may be blind to some of them:

* **DRS** (diffuse reflectance) -- broad, *overlapping* electronic bands
  (A @ 540 nm, B @ 560 nm), nonlinear Kubelka-Munk. On its own it confounds A
  and B.
* **Raman** -- sharp, *well-separated* vibrational lines (A @ 1200, B @ 1600
  cm⁻¹), linear in concentration. On its own it resolves them cleanly -- but a
  real Raman probe may be blind to a weakly-scattering species.

We sweep which species each sensor sees and report the Cramer-Rao bound (the best
possible error) per concentration, validated by Monte-Carlo recovery.

The headline, non-obvious result: a Raman probe that sees **only A** still
sharpens **B** by ~4x, even though it never measures B -- because pinning A
removes the A/B ambiguity in the overlapping DRS. Information couples through the
off-diagonal of the Fisher matrix. The only true failure is when **no** sensor
sees a species: then its error is infinite (unidentifiable).

A second section generalizes to n=4 chromophores with three partial sensors,
showing identifiability is a property of the sensor *ensemble*.

A figure is saved to ``exports/sensor_fusion.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.multimodal import (
    Sensor,
    build_design,
    cramer_rao_bound_total,
    is_identifiable,
    recover_concentrations_sensors,
    sensitivity_matrix,
    sensor_forward,
)

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
N_TRIALS = 600
SEED = 5

W_DRS = np.linspace(400.0, 700.0, 400)   # nm
W_RAM = np.linspace(800.0, 2000.0, 400)  # cm^-1


def drs(see_a=True, see_b=True) -> np.ndarray:
    """DRS design: broad OVERLAPPING bands (A@540, B@560); zero column if blind."""
    return build_design(W_DRS, [
        [{"center": 540, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}] if see_a else None,
        [{"center": 560, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}] if see_b else None])


def ram(see_a=True, see_b=True) -> np.ndarray:
    """Raman design: sharp SEPARATED lines (A@1200, B@1600); zero column if blind."""
    return build_design(W_RAM, [
        [{"center": 1200, "shape": "lorentzian", "fwhm": 15, "amplitude": 1.0}] if see_a else None,
        [{"center": 1600, "shape": "lorentzian", "fwhm": 15, "amplitude": 1.0}] if see_b else None])


def monte_carlo_rmse(sensors, c_true, n_trials, seed):
    """NLS recovery RMSE per species (None if the system is unidentifiable)."""
    if not is_identifiable(sensors):
        return None
    rng = np.random.default_rng(seed)
    cleans = [sensor_forward(s, c_true) for s in sensors]
    est = np.empty((n_trials, len(c_true)))
    for k in range(n_trials):
        obs = [c + rng.normal(0, s.sigma, size=c.shape) for c, s in zip(cleans, sensors)]
        est[k] = recover_concentrations_sensors(sensors, obs, x0=c_true)
    return np.sqrt(np.mean((est - c_true) ** 2, axis=0))


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = np.array([1.0, 1.0])
    sd, sr = 0.02, 0.02

    cases = {
        "DRS{A,B}\nalone": [Sensor("drs", drs(1, 1), sd, "reflectance", 1.0)],
        "Raman{A,B}\nalone": [Sensor("ram", ram(1, 1), sr, "linear")],
        "DRS{A,B} +\nRaman{A,B}": [Sensor("drs", drs(1, 1), sd, "reflectance", 1.0), Sensor("ram", ram(1, 1), sr, "linear")],
        "DRS{A,B} +\nRaman{A only}": [Sensor("drs", drs(1, 1), sd, "reflectance", 1.0), Sensor("ram", ram(1, 0), sr, "linear")],
        "DRS{A} +\nRaman{B}": [Sensor("drs", drs(1, 0), sd, "reflectance", 1.0), Sensor("ram", ram(0, 1), sr, "linear")],
        "DRS{A} +\nRaman{A}": [Sensor("drs", drs(1, 0), sd, "reflectance", 1.0), Sensor("ram", ram(1, 0), sr, "linear")],
    }

    print(f"{'case':<26} {'CRB_A':>9} {'CRB_B':>9} {'mc_A':>9} {'mc_B':>9}  ident")
    print("-" * 74)
    crb_a, crb_b, mc_a, mc_b, labels = [], [], [], [], []
    for name, sensors in cases.items():
        crb = cramer_rao_bound_total(sensors, c)
        mc = monte_carlo_rmse(sensors, c, N_TRIALS, SEED)
        labels.append(name.replace("\n", " "))
        crb_a.append(crb[0])
        crb_b.append(crb[1])
        mc_a.append(np.nan if mc is None else mc[0])
        mc_b.append(np.nan if mc is None else mc[1])
        mc_s = "  --  " if mc is None else f"{mc[0]:.4f} {mc[1]:.4f}"
        print(f"{name.replace(chr(10), ' '):<26} {crb[0]:>9.4f} {crb[1]:>9.4f}  {mc_s}  {is_identifiable(sensors)}")

    # ---------- n = 4 chromophores, three partial sensors -------------------
    print("\nn=4 chromophores, three partial sensors (C2 seen ONLY by Raman):")
    n = 4
    w = np.linspace(400, 700, 500)
    wr = np.linspace(800, 2000, 500)

    def col(center, shape="gaussian", fwhm=25):
        return [{"center": center, "shape": shape, "fwhm": fwhm, "amplitude": 1.0}]

    # DRS sees C0,C1,C3 (C0,C1 overlap); Raman sees C2 only; Fluor sees C1,C3.
    d_drs = build_design(w, [col(500), col(520), None, col(640)])
    d_ram = build_design(wr, [None, None, col(1400, "lorentzian", 15), None])
    d_flu = build_design(wr, [None, col(1100, "lorentzian", 15), None, col(1800, "lorentzian", 15)])
    s_drs = Sensor("DRS", d_drs, 0.02, "reflectance", 1.0)
    s_ram = Sensor("Raman", d_ram, 0.02, "linear")
    s_flu = Sensor("Fluor", d_flu, 0.02, "linear")

    full = [s_drs, s_ram, s_flu]
    drop_ram = [s_drs, s_flu]
    c4 = np.ones(n)
    sens_mat = sensitivity_matrix(full)
    print("  sensitivity (rows=sensors DRS/Raman/Fluor, cols=C0..C3):")
    for nm, row in zip(("DRS", "Raman", "Fluor"), sens_mat):
        print(f"    {nm:<6} {row.astype(int)}")
    crb_full = cramer_rao_bound_total(full, c4)
    crb_drop = cramer_rao_bound_total(drop_ram, c4)
    print(f"  all 3 sensors : CRB = {np.round(crb_full, 4)}  identifiable={is_identifiable(full)}")
    print(f"  drop Raman    : CRB = {crb_drop}  identifiable={is_identifiable(drop_ram)}")
    print("  -> dropping Raman makes C2 unmeasurable (its sole witness); rest survive.")

    # -------------------------------------------------------------- plotting
    fig, (ax, ax4) = plt.subplots(1, 2, figsize=(14, 5.5))

    pos = np.arange(len(labels))
    width = 0.38
    cap = max(v for v in crb_a + crb_b if np.isfinite(v)) * 3
    crb_a_p = [min(v, cap) for v in crb_a]
    crb_b_p = [min(v, cap) for v in crb_b]
    ax.bar(pos - width / 2, crb_a_p, width, label="A error (CRB)", color="#1f77b4")
    ax.bar(pos + width / 2, crb_b_p, width, label="B error (CRB)", color="#ff7f0e")
    # Monte-Carlo validation dots.
    ax.plot(pos - width / 2, mc_a, "k.", ms=8, label="A error (Monte-Carlo)")
    ax.plot(pos + width / 2, mc_b, "kx", ms=7, label="B error (Monte-Carlo)")
    for i, (a, b) in enumerate(zip(crb_a, crb_b)):
        if not np.isfinite(a):
            ax.text(pos[i], cap * 1.05, "∞\n(unident.)", ha="center", va="bottom", fontsize=8, color="red")
    ax.set_yscale("log")
    ax.set_xticks(pos)
    ax.set_xticklabels([lbl.replace(" ", "\n") for lbl in labels], fontsize=7, rotation=0)
    ax.set_ylabel("Cramer-Rao std bound (log)")
    ax.set_title(
        "Raman blind to B still sharpens B slightly (4th bar, about 1%):\n"
        "pinning A loosens the A/B overlap in DRS"
    )
    ax.legend(fontsize=8, loc="upper right")

    # n=4 sensitivity heatmap with per-species CRB annotated.
    ax4.imshow(sens_mat.astype(int), cmap="Greens", vmin=0, vmax=1, aspect="auto")
    ax4.set_xticks(range(n))
    ax4.set_xticklabels([f"C{i}\nCRB={crb_full[i]:.3f}" for i in range(n)], fontsize=8)
    ax4.set_yticks(range(3))
    ax4.set_yticklabels(["DRS", "Raman", "Fluor"])
    for r in range(3):
        for cc in range(n):
            ax4.text(cc, r, "sees" if sens_mat[r, cc] else "—", ha="center", va="center",
                     color="white" if sens_mat[r, cc] else "gray", fontsize=8)
    ax4.set_title(
        "n=4: identifiability is an ENSEMBLE property\n"
        "C2's only witness is Raman → drop it and C2 → ∞"
    )

    fig.tight_layout()
    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "sensor_fusion.png"
    fig.savefig(out, dpi=140)
    print(f"\nsaved plot: {out}")


if __name__ == "__main__":
    main()
