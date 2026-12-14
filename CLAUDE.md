# spectral-identifiability

## What this is

A research toolkit for studying the **identifiability of chromophore concentrations**
from spectral measurements: given a mixture of light-absorbing species whose
absorption peaks may overlap, how reliably can their individual concentrations be
recovered — and how does that change with the observable (absorbance vs diffuse
reflectance), measurement noise, the recovery estimator, and the sample's depth
structure? The code lets you build synthetic spectra, forward-model them, recover
concentrations, and measure the recovery error against ground truth via
Monte-Carlo and closed-form (SVD) predictions. An exploration on synthetic data; not validated on real measurements.

## Tech stack

- Python 3.12
- uv for environment & dependency management
- numpy + scipy (`scipy.optimize.least_squares`, `scipy.special.wofz`) for the math
- matplotlib for demo figures
- pytest for testing
- ruff for linting & formatting (line length 100)

## Commands

```bash
uv sync                                          # install deps into .venv
uv run pytest                                    # run all tests
uv run pytest tests/test_absorption.py           # run one test file
uv run python demos/absorption_demo.py           # run a demo (writes PNG to exports/)
uv run ruff check src/ tests/ demos/             # lint
uv run ruff format src/ tests/ demos/            # format
```

## Project structure

```
spectral-identifiability/
├── src/spectral_identifiability/              # importable library code (src-layout)
│   ├── __init__.py           # top-level re-exports; `import spectral_identifiability` exposes everything
│   ├── lineshapes.py         # Gaussian/Lorentzian/pseudo-Voigt/Voigt peak generators
│   ├── identifiability.py    # spectral_similarity; pair_identifiability, condition_number
│   ├── forward_model.py      # Chromophore, Beer-Lambert, Kubelka-Munk, design matrix, Jacobian
│   ├── estimators.py         # recover_concentrations (linear/wls/nls/nwls), joint fit
│   ├── error_bounds.py       # SVD prediction, Fisher information, Cramer-Rao bounds
│   ├── monte_carlo.py        # identifiability_under_noise, validate_* checks
│   ├── absorption.py         # backward-compatible re-exports of the old module
│   ├── noise.py              # pluggable measurement-noise models (NoiseModel protocol)
│   ├── layered.py            # depth-layered samples; surface-weighting bias
│   └── multimodal.py         # Sensor fusion: n chromophores, partial/overlapping sensitivity
├── demos/                    # 18 runnable scripts; each saves a figure into exports/
├── exports/                  # generated figures (gitignored)
├── tests/                    # pytest suite (144 tests; pythonpath=["src"])
└── pyproject.toml            # metadata, dev deps, ruff & pytest config
```

## Architecture

The package is a **pipeline**, each module one stage, composing left to right:

```
lineshapes → chromophore spectra → absorbance → observable (+noise) → recover → score
```

1. **`lineshapes`** builds peak shapes ε(λ). FWHM-parameterized; `amplitude=None`
   means unit-area, otherwise `amplitude` is the peak height.
2. **`forward_model.Chromophore`** bundles a concentration with a list of peak dicts
   (each forwarded to `lineshapes.add_peak`). Beer-Lambert gives total absorbance
   `A(λ) = Σ cᵢ·ℓ·εᵢ(λ)` — **linear** in concentration. `reflectance()` maps
   absorbance → diffuse reflectance via Kubelka-Munk (**nonlinear**, knob = the
   `scattering` coefficient `s`).
3. **`noise`** corrupts any spectrum: a `NoiseModel` is anything with
   `apply(y, rng) -> ndarray` and `variance(y) -> ndarray` (the per-point noise
   variance, used for inverse-variance weighting). Built-ins: `GaussianNoise`,
   `ProportionalNoise`, `PoissonNoise`, `BaselineDrift` (correlated — `variance`
   raises), `CompositeNoise`.
4. **Recovery** (`recover_concentrations`, `method=`): `"linear"` (invert the
   observable to absorbance, then OLS unmix), `"wls"` (inverse-variance weighted —
   the right fix for the reflectance R→0 noise blow-up), `"nls"` (nonlinear least
   squares fit in measurement space, no inversion — the gold standard for
   homoscedastic noise), `"nwls"` (nonlinear *weighted* LS; needs `noise=`; the
   MLE for heteroscedastic Poisson/proportional noise — reaches the CRB where
   NLS doesn't).
5. **Scoring**: `identifiability_under_noise` (Monte-Carlo RMSE/bias/corr vs
   ground truth), `predicted_parameter_std` + `validate_error_prediction` (SVD
   theory σ·√diag((DᵀD)⁻¹), validated against Monte-Carlo), `pair_identifiability`
   (noise-free cosine geometry), and `fisher_information`/`cramer_rao_bound`/
   `validate_cramer_rao` (the optimal-estimator floor F = JᵀΣ⁻¹J; NLS attains it
   for s≳1, and CRB ≡ the SVD prediction in the linear absorbance case).
   `layered.depth_bias_under_noise` adds a two-layer sample to expose
   **systematic** (surface-weighting) bias the flat model can't.
6. **Data fusion** (same-spectra channels): `fisher_information_combined`/
   `cramer_rao_bound_combined`/`recover_concentrations_joint` fit several
   observables (or partial-spectrum detectors, via a per-channel `"x"`) jointly.
   Information adds, so fusion rescues a concentration no single channel sees --
   but only for *complementary* channels; redundant ones (absorbance +
   reflectance encode the same `D c`) add nothing.
7. **General sensor fusion** (`multimodal.py`): a `Sensor` carries its own design
   matrix `D` (a **zero column = blind to that chromophore**), a link
   (`"linear"` for Raman/absorbance, `"reflectance"` for DRS) and noise.
   `fisher_total`/`cramer_rao_bound_total`/`recover_concentrations_sensors` fuse
   arbitrary sensors over **n** chromophores. Identifiability is an *ensemble*
   property (stacked `D` full column rank → `is_identifiable`); a species seen by
   no sensor gets infinite CRB. Cross-information: a sensor blind to B can still
   sharpen B by pinning A and breaking an A/B overlap in another sensor (Fisher
   off-diagonal coupling). `mediation_decomposition` **proves** this exactly: for
   two chromophores, adding a mediator-only sensor gives
   `ΔVar(target) = ΔVar(mediator)·(F_AB/F_BB)²` to machine precision — the rescue
   flows entirely through the off-diagonal; zero overlap ⇒ zero rescue.
   `mediation_decomposition_blocks` is the general-n form: for mediator/target
   index *sets*, `ΔCov(T) = B·ΔCov(M)·Bᵀ` with `B = C_TM·C_MM⁻¹` (baseline
   regression coupling, Schur/Woodbury) — exact, and reduces to the scalar at n=2.

## Key patterns

- **src-layout**: importable code only under `src/spectral_identifiability/`; never put demos there.
  Add runtime deps with `uv add <pkg>`, dev deps with `uv add --dev <pkg>`.
- **Top-level re-exports**: add any new public name to `src/spectral_identifiability/__init__.py`'s
  imports *and* its `__all__` so `import spectral_identifiability as si; si.X` works.
- **Chromophore peaks are dicts**, e.g.
  `{"center": 540, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}` —
  `center` is popped, the rest is passed to `lineshapes.add_peak`.
- **Observables** are the string set `{"absorbance", "reflectance", "transmittance"}`;
  every forward/recover/score function dispatches on it and raises `ValueError`
  on anything else.
- **Ground truth is required for accuracy metrics**: RMSE/bias need a planted true
  value (recovery/closure test); only corr and condition number are truth-free.
  Beware the *inverse crime* — generating and recovering with the same model hides
  model-mismatch error (which is exactly why `layered.py` generates from a richer
  two-layer truth than the homogeneous recovery model).
- **Demos** set `matplotlib.use("Agg")`, write a PNG into `exports/`, and print a
  results table; seeds are fixed for reproducibility.
- **Tests** mirror modules (`test_<module>.py`), live in `tests/`, and assert
  physics relationships (monotonicity, limits, theory-vs-empirical ratios ~1),
  not just "runs without error".

## What still needs work

- [ ] `transmittance` observable is wired through recovery but has no dedicated demo.
- [ ] WLS auto-weights use a single reweighting step; full IRLS iteration is a
      possible refinement. WLS only approaches the Cramer-Rao bound for s≳1
      (mild inversion); at small s use NLS.
- [ ] Depth model is two-layer / band-averaged `μₐ`; a continuous depth profile
      with wavelength-dependent penetration is a natural extension.
- [ ] No SNR-vs-recovery sweep demo combining all three estimators on one axis
      (`error_floor_demo.py` sweeps SNR but for the homogeneous/inhomogeneous
      contrast, using only the linear estimator).
- Note: under reflectance the *linear* estimator has a tiny second-order
  (Jensen) bias floor (~4e-4) from the nonlinear inversion; use `nls` to remove
  it. This is ~1000x below the depth-mismatch floor in `error_floor_demo.py`.

