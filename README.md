# When colours overlap, how much can you still tell apart?

`spectral-identifiability`

![Overlap tilts the two spectra toward each other, and only the right estimator still reaches the theoretical limit](docs/figures/svd_geometry.png)

Two molecules absorb light at almost the same colours. How well can you still tell how much of each is there? This small research toolkit answers with two independent methods that must agree. Thousands of simulated noisy measurements on one side, the closed-form limit from the geometry of the problem (Cramér–Rao) on the other.

- Overlap tilts two spectra from 90° to 66° apart, and plain unmixing then reaches only 54–59% of the limit.
- The right estimator reaches 98–101% of it.
- Two sensors that are each blind to one molecule can measure both when fitted together.

126 tests check the physics, not just that the code runs.

## The question

A sample holds several chromophores (molecules that absorb light, such as the two forms of hemoglobin). Each one leaves a peak in the measured spectrum, and the peak height scales with its concentration. When two peaks overlap, the spectrum can look almost the same for different mixes, so noise makes it hard to tell how much of each is there.

This toolkit measures that loss. It asks how the recovery error depends on what you measure, how noisy the measurement is, which estimator you use and how many sensors you combine. Every answer is checked two ways. A Monte-Carlo run simulates thousands of noisy measurements and recovers the concentrations. A closed-form prediction gives the error expected from the geometry of the problem. The two must agree.

Three terms come up below.

- **Absorbance** is the log of how much light a thin sample absorbs. It is linear in concentration (Beer-Lambert law).
- **Diffuse reflectance** is the light that comes back from a scattering sample, such as tissue. It is a nonlinear function of concentration (Kubelka-Munk model), with a scattering coefficient `s`.
- **Cramér–Rao bound (CRB)** is the smallest error any unbiased estimator can reach for a given measurement. Efficiency is the CRB divided by the actual error. An efficiency of 1 means the estimator is as good as it can be.

## What it shows

All results come from synthetic spectra. Two Gaussian peaks of the same width (25 nm FWHM) are either separated (470 and 630 nm) or overlapping (540 and 560 nm).

**1. Overlap and the choice of observable both cost accuracy.**

![Recovery error for absorbance and reflectance, and its dependence on scattering](docs/figures/noise_identifiability.png)

With linear unmixing and noise at 3% of each signal's range (400 trials), overlap raises the error from 0.0049 to 0.0070 in absorbance and from 0.022 to 0.034 in reflectance. The two recovered concentrations also become anti-correlated (about −0.4 in absorbance), so noise trades one for the other. In reflectance the error grows as scattering drops, from 0.016 at `s = 10` to 0.063 at `s = 0.5`, and the inversion breaks down at `s = 0.3`.

**2. The geometry predicts the error, and the right estimator reaches the bound.**

![Column geometry of the design matrix and estimator efficiency against the Cramér–Rao bound](docs/figures/svd_geometry.png)

Each chromophore's spectrum is a vector. Overlap tilts the two vectors from 90° to 66° apart, and the condition number rises from 1.00 to 1.55. In reflectance (`s = 0.6`, 1% noise, 3000 trials), plain unmixing after converting to absorbance reaches only 54–59% of the bound. Weighted unmixing and a nonlinear fit in reflectance space both reach 98–101%.

**3. When noise depends on the signal, the fit must be weighted.**

![Efficiency of unweighted and weighted nonlinear least squares for three noise types](docs/figures/nwls_vs_nls.png)

For the overlapping pair in absorbance, the unweighted fit (NLS) reaches the bound under constant Gaussian noise (efficiency 1.00). Under noise proportional to the signal (8%) it drops to 0.49, and under Poisson noise to 0.91. Weighting each point by the inverse of its noise variance (NWLS) brings both back to 0.98–1.04.

**4. Combining sensors helps only when they see different things.**

![Cramér–Rao bound for two blind detectors alone and combined, and for redundant channels](docs/figures/multimodal_fusion.png)

Two detectors each cover half the spectrum, so each is blind to one chromophore. Alone, the bound for the unseen one is about 10¹⁰, which means it cannot be measured. Fitted jointly, both concentrations reach 0.0033. Adding reflectance to absorbance over the same range changes the mean bound only from 0.00326 to 0.00315, because both encode the same information.

## Start here

The four demos above, in story order. Each prints a results table and writes a PNG to `exports/`.

```bash
uv run python demos/noise_identifiability_demo.py   # 1. overlap and observable
uv run python demos/svd_geometry_demo.py            # 2. geometry and the Cramér–Rao bound
uv run python demos/nwls_vs_nls_demo.py             # 3. weighting for signal-dependent noise
uv run python demos/multimodal_fusion_demo.py       # 4. combining sensors
```

The other 14 demos cover line shapes, similarity measures, depth-layered samples, Raman plus reflectance fusion over n chromophores, and an exact formula for how a sensor blind to one chromophore still sharpens another through their overlap (`mediation_theorem_demo.py`, `schur_complement_demo.py`).

## Install and run

Requires Python 3.12 and [uv](https://github.com/astral-sh/uv).

```bash
uv sync                                        # install dependencies into .venv/
uv run pytest                                  # 126 tests
uv run python demos/svd_geometry_demo.py       # run one demo
```

The same pipeline from Python.

```python
import numpy as np
import spectral_identifiability as si

x = np.linspace(400, 700, 600)
a = si.Chromophore("A", 1.0, [{"center": 540, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}])
b = si.Chromophore("B", 1.0, [{"center": 560, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}])

rep = si.identifiability_under_noise(
    x, [a, b], si.GaussianNoise(0.01), observable="reflectance",
    scattering=0.6, method="nls",
)
print(rep["rmse"], rep["corr"])
```

## Scope

This is an exploration on synthetic data. It has not been applied to or validated on real measurements. The forward models are textbook ones (Beer-Lambert, Kubelka-Munk, a two-layer depth model), and the chromophores are idealized peaks.

It was written in 2026 with AI coding agents (Claude Code). The tests check physical relationships rather than only that the code runs. Examples are limits, monotonic trends, and Monte-Carlo errors that match the closed-form predictions within 10%.

## Structure

```
src/spectral_identifiability/
  lineshapes.py        Gaussian, Lorentzian, pseudo-Voigt and Voigt peaks
  identifiability.py   similarity measures; how confounded two concentrations are
  forward_model.py     chromophores, Beer-Lambert, Kubelka-Munk, design matrix, Jacobian
  estimators.py        linear, weighted and nonlinear least-squares recovery
  error_bounds.py      SVD error prediction, Fisher information, Cramér–Rao bounds
  monte_carlo.py       noise experiments that check those predictions
  noise.py             noise models (Gaussian, proportional, Poisson, baseline drift)
  layered.py           two-layer samples and the bias of a flat model
  multimodal.py        fusion of several sensors over n chromophores
  absorption.py        old import path, re-exports the names above
demos/                 18 scripts, each writes a figure to exports/
tests/                 pytest suite
docs/figures/          the figures used in this README
```

See [CLAUDE.md](CLAUDE.md) for the architecture and conventions.

## License

MIT. See [LICENSE](LICENSE).
