"""Demo: build a synthetic near-infrared emission/absorption spectrum.

Run with::

    uv run python demos/spectrum_demo.py

Stacks a few line shapes over the 600-900 nm window and saves the plot to
``exports/spectrum.png``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectral_identifiability.lineshapes import add_peak

EXPORTS = Path(__file__).resolve().parent.parent / "exports"


def build_demo_spectrum(
    x: np.ndarray,
) -> np.ndarray:
    """Stack a handful of peaks onto a flat baseline to make a test spectrum.

    Each peak exercises a different line-shape path in :mod:`spectral_identifiability.lineshapes`.
    Centers (nm) and widths are arbitrary but spread across the 600-900 nm grid.
    """
    y = np.zeros_like(x)

    # Sharp lifetime-broadened line -> pure Lorentzian.
    y = add_peak(y, x, 660.0, shape="lorentzian", fwhm=10.0, amplitude=1.0)

    # Doppler/instrument-broadened line -> pure Gaussian.
    y = add_peak(y, x, 720.0, shape="gaussian", fwhm=12.0, amplitude=1.0)

    # Cheap Lorentzian/Gaussian mix -> pseudo-Voigt.
    y = add_peak(y, x, 780.0, shape="pseudo_voigt", fwhm=14.0, eta=0.5, amplitude=1.0)

    # True convolution of independent Doppler + lifetime widths -> Voigt.
    y = add_peak(y, x, 840.0, shape="voigt", fwhm_gauss=10.0, fwhm_lorentz=6.0, amplitude=1.0)

    return y


def main() -> None:
    """Build a 600-900 nm demo spectrum and plot it to a PNG."""
    import matplotlib

    matplotlib.use("Agg")  # headless: render straight to file
    import matplotlib.pyplot as plt

    # Wavelength grid: 600-900 nm, fine enough to resolve the sharpest line.
    x = np.linspace(600.0, 900.0, 3000)
    y = build_demo_spectrum(x)

    print(f"Spectrum over [{x.min():.0f}, {x.max():.0f}] nm, {x.size} points")
    print(f"  peak intensity  : {y.max():.4f} at {x[y.argmax()]:.1f} nm")
    print(f"  integrated area : {np.trapezoid(y, x):.4f}")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(x, y, color="#1f77b4", lw=1.3)
    ax.fill_between(x, y, color="#1f77b4", alpha=0.12)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Intensity (arb. units)")
    ax.set_title("Synthetic spectrum (Lorentzian + Gaussian + pseudo-Voigt + Voigt)")
    ax.set_xlim(x.min(), x.max())
    ax.margins(y=0.05)
    fig.tight_layout()

    EXPORTS.mkdir(exist_ok=True)
    out = EXPORTS / "spectrum.png"
    fig.savefig(out, dpi=130)
    print(f"  saved plot      : {out}")


if __name__ == "__main__":
    main()
