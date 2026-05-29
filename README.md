# unknown

A research toolkit for studying the **identifiability of chromophore
concentrations** from spectral measurements. Given a mixture of light-absorbing
species whose absorption peaks may overlap, it asks: how reliably can the
individual concentrations be recovered, and how does that depend on the
observable (absorbance vs diffuse reflectance), measurement noise, the choice of
estimator, the sample's depth structure, and fusion of multiple sensors?

It builds synthetic spectra from line shapes, forward-models them to an
observable, adds pluggable noise, recovers concentrations (linear / weighted /
nonlinear least squares), and scores the recovery error against ground truth via
Monte-Carlo and closed-form (SVD / Fisher / Cramér–Rao) predictions. It also
fuses heterogeneous sensors (e.g. Raman + diffuse reflectance) over n
chromophores, including sensors that are blind to some species.

## Getting Started

### Prerequisites

- Python 3.12
- [uv](https://github.com/astral-sh/uv) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)

### Installation

```bash
uv sync
```

Installs all dependencies (numpy, scipy, matplotlib, plus dev tools) into a
local `.venv/`.

### Development

```bash
uv run pytest                            # run the test suite (123 tests)
uv run python demos/absorption_demo.py   # run a demo; writes a PNG to exports/
uv run ruff check src/ tests/ demos/     # lint
uv run ruff format src/ tests/ demos/    # format
```

Quick taste from the Python API:

```python
import numpy as np
import unknown

x = np.linspace(400, 700, 600)
a = unknown.Chromophore("A", 1.0, [{"center": 540, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}])
b = unknown.Chromophore("B", 1.0, [{"center": 560, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}])

rep = unknown.identifiability_under_noise(
    x, [a, b], unknown.GaussianNoise(0.01), observable="reflectance",
    scattering=0.6, method="nls",
)
print(rep["rmse"], rep["corr"])
```

## Project Structure

```
core-code/
├── src/unknown/          # importable library (lineshapes, absorption, noise, layered, ...)
├── demos/                # runnable example scripts; each saves a figure to exports/
├── exports/              # generated figures (gitignored)
├── tests/                # pytest suite
└── pyproject.toml        # project config & dependencies
```

See [CLAUDE.md](CLAUDE.md) for the architecture, module-by-module breakdown, and
conventions.

## Contributing

- Importable code lives under `src/unknown/` (src-layout). Add runtime deps with
  `uv add <pkg>`, dev deps with `uv add --dev <pkg>`.
- New public names must be re-exported from `src/unknown/__init__.py`.
- Tests mirror modules (`tests/test_<module>.py`) and assert physics
  relationships, not just that code runs. Run `uv run pytest` before submitting.

## License

No license specified yet.
