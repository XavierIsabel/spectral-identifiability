"""Tests for spectral similarity / identifiability measures."""

from __future__ import annotations

import numpy as np
import pytest

from spectral_identifiability.identifiability import Similarity, spectral_similarity
from spectral_identifiability.lineshapes import gaussian, lorentzian


@pytest.fixture
def grid() -> np.ndarray:
    # wide grid so heavy Lorentzian tails are captured
    return np.linspace(450.0, 1050.0, 20001)


def _lor_gau(grid: np.ndarray, center: float = 750.0, fwhm: float = 12.0):
    """Lorentzian & Gaussian at the same center/FWHM, plus their similarity."""
    lor = lorentzian(grid, center, fwhm)
    gau = gaussian(grid, center, fwhm)
    return lor, gau, spectral_similarity(lor, gau, grid)


def test_identical_spectra_are_maximally_similar(grid: np.ndarray) -> None:
    g = gaussian(grid, 750.0, 12.0)
    sim = spectral_similarity(g, g, grid)
    assert sim.cosine == pytest.approx(1.0)
    assert sim.pearson == pytest.approx(1.0)
    assert sim.bhattacharyya == pytest.approx(1.0, abs=1e-6)
    assert sim.overlap_area == pytest.approx(1.0, abs=1e-6)
    assert sim.hellinger == pytest.approx(0.0, abs=1e-3)
    assert sim.rms_difference == pytest.approx(0.0, abs=1e-12)


def test_all_measures_in_unit_range(grid: np.ndarray) -> None:
    _, _, sim = _lor_gau(grid)
    for name in ("cosine", "pearson", "bhattacharyya", "overlap_area", "hellinger"):
        val = getattr(sim, name)
        assert 0.0 <= val <= 1.0, f"{name} out of [0,1]: {val}"
    assert sim.rms_difference >= 0.0


def test_lorentzian_gaussian_similar_but_not_identical(grid: np.ndarray) -> None:
    lor, gau, sim = _lor_gau(grid)
    # same center & FWHM -> high overlap, but the tails keep them apart
    assert 0.9 < sim.cosine < 1.0
    assert sim.bhattacharyya < 1.0
    assert sim.overlap_area < 1.0
    assert sim.hellinger > 0.0
    # peaks are at the requested center
    assert grid[lor.argmax()] == pytest.approx(750.0, abs=1.0)
    assert grid[gau.argmax()] == pytest.approx(750.0, abs=1.0)


def test_hellinger_consistent_with_bhattacharyya(grid: np.ndarray) -> None:
    _, _, sim = _lor_gau(grid)
    assert sim.hellinger == pytest.approx(np.sqrt(1.0 - sim.bhattacharyya))


def test_separated_peaks_less_similar_than_cocentered(grid: np.ndarray) -> None:
    _, _, same = _lor_gau(grid)
    far = spectral_similarity(
        lorentzian(grid, 700.0, 12.0),
        gaussian(grid, 800.0, 12.0),
        grid,
    )
    assert far.cosine < same.cosine
    assert far.overlap_area < same.overlap_area


def test_cosine_invariant_to_scaling(grid: np.ndarray) -> None:
    lor = lorentzian(grid, 750.0, 12.0)
    gau = gaussian(grid, 750.0, 12.0)
    base = spectral_similarity(lor, gau, grid)
    scaled = spectral_similarity(5.0 * lor, 0.3 * gau, grid)
    assert scaled.cosine == pytest.approx(base.cosine)
    assert scaled.bhattacharyya == pytest.approx(base.bhattacharyya)


def test_shape_mismatch_raises(grid: np.ndarray) -> None:
    with pytest.raises(ValueError):
        spectral_similarity(grid, grid[:-1])


def test_zero_spectrum_raises(grid: np.ndarray) -> None:
    with pytest.raises(ValueError):
        spectral_similarity(np.zeros_like(grid), gaussian(grid, 750.0, 12.0), grid)


def test_summary_is_string(grid: np.ndarray) -> None:
    _, _, sim = _lor_gau(grid)
    assert isinstance(sim, Similarity)
    assert "cosine" in sim.summary()
