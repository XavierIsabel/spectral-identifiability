import numpy as np
import pytest

from spectral_identifiability.lineshapes import add_peak, gaussian, lorentzian, pseudo_voigt, voigt


@pytest.fixture
def grid():
    # Dense, wide grid so numerical area integration is accurate.
    return np.linspace(-200.0, 200.0, 400_001)


def _fwhm_from_curve(x, y):
    """Measure FWHM directly off a sampled curve."""
    half = y.max() / 2.0
    above = np.where(y >= half)[0]
    return x[above[-1]] - x[above[0]]


@pytest.mark.parametrize("shape", ["gaussian", "lorentzian"])
def test_unit_area_normalization(grid, shape):
    fn = {"gaussian": gaussian, "lorentzian": lorentzian}[shape]
    y = fn(grid, center=0.0, fwhm=5.0)
    area = np.trapezoid(y, grid)
    # Lorentzian heavy tails lose ~0.2% of area past the finite grid; that is
    # physics, not a normalization error -- so allow a looser tolerance there.
    tol = 1e-3 if shape == "gaussian" else 1e-2
    assert area == pytest.approx(1.0, rel=tol)


@pytest.mark.parametrize("fn", [gaussian, lorentzian])
def test_amplitude_sets_peak_height(grid, fn):
    y = fn(grid, center=10.0, fwhm=3.0, amplitude=2.5)
    assert y.max() == pytest.approx(2.5, rel=1e-4)
    assert grid[np.argmax(y)] == pytest.approx(10.0, abs=1e-2)


@pytest.mark.parametrize("fn", [gaussian, lorentzian])
def test_fwhm_is_respected(grid, fn):
    y = fn(grid, center=0.0, fwhm=8.0, amplitude=1.0)
    assert _fwhm_from_curve(grid, y) == pytest.approx(8.0, rel=2e-3)


def test_pseudo_voigt_limits_match_pure_shapes(grid):
    g = gaussian(grid, 0.0, 6.0)
    lo = lorentzian(grid, 0.0, 6.0)
    np.testing.assert_allclose(pseudo_voigt(grid, 0.0, 6.0, eta=0.0), g, atol=1e-12)
    np.testing.assert_allclose(pseudo_voigt(grid, 0.0, 6.0, eta=1.0), lo, atol=1e-12)


def test_pseudo_voigt_unit_area(grid):
    y = pseudo_voigt(grid, 0.0, 5.0, eta=0.3)
    # eta-weighted Lorentzian tail loss -> looser tolerance (see area test note).
    assert np.trapezoid(y, grid) == pytest.approx(1.0, rel=5e-3)


def test_voigt_unit_area_and_amplitude(grid):
    y = voigt(grid, 0.0, fwhm_gauss=4.0, fwhm_lorentz=3.0)
    # Voigt inherits the Lorentzian tail loss -> looser tolerance.
    assert np.trapezoid(y, grid) == pytest.approx(1.0, rel=5e-3)
    y2 = voigt(grid, 0.0, fwhm_gauss=4.0, fwhm_lorentz=3.0, amplitude=2.0)
    assert y2.max() == pytest.approx(2.0, rel=1e-3)


def test_voigt_reduces_to_gaussian(grid):
    # Tiny Lorentzian width -> essentially a Gaussian.
    y = voigt(grid, 0.0, fwhm_gauss=6.0, fwhm_lorentz=1e-6)
    np.testing.assert_allclose(y, gaussian(grid, 0.0, 6.0), atol=1e-4)


def test_voigt_reduces_to_lorentzian(grid):
    y = voigt(grid, 0.0, fwhm_gauss=0.0, fwhm_lorentz=6.0)
    np.testing.assert_allclose(y, lorentzian(grid, 0.0, 6.0), atol=1e-9)


def test_add_peak_stacks_and_does_not_mutate(grid):
    y0 = np.zeros_like(grid)
    y = add_peak(y0, grid, 50.0, shape="voigt", fwhm_gauss=2.0, fwhm_lorentz=1.0, amplitude=1.0)
    y = add_peak(y, grid, -50.0, shape="lorentzian", fwhm=4.0, amplitude=0.5)
    assert np.all(y0 == 0.0)  # original untouched
    assert y[np.argmax(np.abs(grid - 50.0) < 1e-3)] >= 0.0
    assert y.max() == pytest.approx(1.0, rel=1e-2)  # tallest peak


def test_invalid_inputs():
    x = np.linspace(0, 10, 11)
    with pytest.raises(ValueError):
        gaussian(x, 5.0, fwhm=0.0)
    with pytest.raises(ValueError):
        pseudo_voigt(x, 5.0, 1.0, eta=1.5)
    with pytest.raises(ValueError):
        voigt(x, 5.0, fwhm_gauss=0.0, fwhm_lorentz=0.0)
    with pytest.raises(ValueError):
        add_peak(x, x, 5.0, shape="nope", fwhm=1.0)
