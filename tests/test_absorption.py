"""Tests for the absorption / reflectance module."""

from __future__ import annotations

import numpy as np

from spectral_identifiability.absorption import (
    Chromophore,
    component_absorbances,
    condition_number,
    pair_identifiability,
    reflectance,
    sensitivity_columns,
    total_absorbance,
    transmittance,
)


def _pair(center_a, center_b):
    return [
        Chromophore("A", 1.0, [{"center": center_a, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
        Chromophore("B", 1.0, [{"center": center_b, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
    ]


def test_absorbance_scales_with_concentration():
    x = np.linspace(400, 700, 200)
    base = Chromophore("A", 1.0, [{"center": 550, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}])
    doubled = Chromophore("A", 2.0, [{"center": 550, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}])
    assert np.allclose(2.0 * base.absorbance(x), doubled.absorbance(x))


def test_absorbance_scales_with_pathlength():
    x = np.linspace(400, 700, 200)
    c = Chromophore("A", 1.0, [{"center": 550, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}])
    assert np.allclose(3.0 * c.absorbance(x, 1.0), c.absorbance(x, 3.0))


def test_total_is_sum_of_components():
    x = np.linspace(400, 700, 200)
    chs = _pair(470, 630)
    comps = component_absorbances(x, chs)
    assert np.allclose(comps.sum(axis=0), total_absorbance(x, chs))


def test_reflectance_in_unit_interval_and_monotone():
    x = np.linspace(400, 700, 200)
    a = total_absorbance(x, _pair(470, 630))
    r = reflectance(a)
    assert np.all(r >= 0.0) and np.all(r <= 1.0)
    # Higher absorbance -> lower reflectance.
    order = np.argsort(a)
    assert np.all(np.diff(r[order]) <= 1e-12)


def test_reflectance_is_one_without_absorption():
    assert np.isclose(reflectance(np.array([0.0]))[0], 1.0)


def test_reflectance_rejects_nonpositive_scattering():
    import pytest

    with pytest.raises(ValueError):
        reflectance(np.array([1.0]), scattering=0.0)


def test_transmittance_bounds():
    a = np.array([0.0, 1.0, 3.0])
    t = transmittance(a)
    assert np.isclose(t[0], 1.0)
    assert np.all((t > 0.0) & (t <= 1.0))


def test_absorbance_sensitivity_is_concentration_independent():
    x = np.linspace(400, 700, 200)
    chs = _pair(540, 560)
    cols1 = sensitivity_columns(x, chs, "absorbance")
    chs[0].concentration = 5.0
    cols2 = sensitivity_columns(x, chs, "absorbance")
    assert np.allclose(cols1, cols2)


def test_separated_peaks_more_identifiable_than_overlapping():
    x = np.linspace(400, 700, 600)
    sep_sim, sep_cond = pair_identifiability(x, _pair(470, 630), "absorbance")
    ovl_sim, ovl_cond = pair_identifiability(x, _pair(540, 560), "absorbance")
    # Lower cosine and lower condition number == more identifiable.
    assert sep_sim.cosine < ovl_sim.cosine
    assert sep_cond < ovl_cond


def test_pair_identifiability_requires_two():
    import pytest

    x = np.linspace(400, 700, 200)
    one = [Chromophore("A", 1.0, [{"center": 550, "shape": "gaussian", "fwhm": 25.0}])]
    with pytest.raises(ValueError):
        pair_identifiability(x, one)


def test_condition_number_at_least_one():
    x = np.linspace(400, 700, 200)
    cols = sensitivity_columns(x, _pair(470, 630), "absorbance")
    assert condition_number(cols) >= 1.0 - 1e-9


def test_unknown_observable_raises():
    import pytest

    x = np.linspace(400, 700, 200)
    with pytest.raises(ValueError):
        sensitivity_columns(x, _pair(470, 630), "nonsense")
