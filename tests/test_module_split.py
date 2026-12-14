"""Tests for the seams introduced when absorption.py was split into modules."""

from __future__ import annotations

import numpy as np
import pytest

import spectral_identifiability as si
from spectral_identifiability import absorption
from spectral_identifiability.estimators import recover_concentrations, recover_with_design
from spectral_identifiability.forward_model import (
    Chromophore,
    design_matrix,
    forward,
    jacobian,
    observable_slope,
    observe,
    reflectance_slope,
    sensitivity_columns,
    to_absorbance,
)
from spectral_identifiability.lineshapes import add_peak, sum_of_peaks
from spectral_identifiability.multimodal import Sensor, channels_as_sensors, sensor_forward
from spectral_identifiability.noise import GaussianNoise, corrupt, floored_variance

X = np.linspace(450.0, 650.0, 201)
OBSERVABLES = ["absorbance", "reflectance", "transmittance"]


def _pair() -> list[Chromophore]:
    return [
        Chromophore("A", 0.6, [{"center": 530, "shape": "gaussian", "fwhm": 30.0, "amplitude": 1.0}]),
        Chromophore("B", 0.4, [{"center": 560, "shape": "lorentzian", "fwhm": 25.0, "amplitude": 0.8}]),
    ]


def test_old_absorption_path_reexports_the_same_objects():
    for name in absorption.__all__:
        assert getattr(absorption, name) is getattr(si, name)


def test_sum_of_peaks_matches_stacked_add_peak():
    peaks = [
        {"center": 520, "shape": "gaussian", "fwhm": 20.0, "amplitude": 1.0},
        {"center": 580, "shape": "voigt", "fwhm_gauss": 10.0, "fwhm_lorentz": 5.0},
    ]
    expected = add_peak(np.zeros_like(X), X, 520, shape="gaussian", fwhm=20.0, amplitude=1.0)
    expected = add_peak(expected, X, 580, shape="voigt", fwhm_gauss=10.0, fwhm_lorentz=5.0)
    assert np.array_equal(sum_of_peaks(X, peaks), expected)
    assert np.array_equal(sum_of_peaks(X, []), np.zeros_like(X))


@pytest.mark.parametrize("observable", OBSERVABLES)
def test_to_absorbance_inverts_observe(observable):
    absorbance = np.linspace(0.01, 2.0, 50)
    assert np.allclose(to_absorbance(observe(absorbance, observable, 2.0), observable, 2.0), absorbance)


@pytest.mark.parametrize("observable", OBSERVABLES)
def test_observable_slope_matches_finite_difference(observable):
    absorbance = np.linspace(0.05, 2.0, 50)
    step = 1e-6
    numeric = (
        observe(absorbance + step, observable, 1.5) - observe(absorbance - step, observable, 1.5)
    ) / (2 * step)
    assert np.allclose(observable_slope(absorbance, observable, 1.5), numeric, rtol=1e-5)


def test_reflectance_slope_is_zero_where_nothing_absorbs():
    assert reflectance_slope(np.array([0.0]))[0] == 0.0


def test_unknown_observable_raises_everywhere():
    for call in (
        lambda: observe(np.ones(3), "fluorescence"),
        lambda: observable_slope(np.ones(3), "fluorescence"),
        lambda: to_absorbance(np.ones(3), "fluorescence"),
    ):
        with pytest.raises(ValueError, match="unknown observable"):
            call()


@pytest.mark.parametrize("observable", OBSERVABLES)
def test_sensitivity_columns_are_the_transposed_jacobian(observable):
    chs = _pair()
    assert np.array_equal(
        sensitivity_columns(X, chs, observable, 1.2, 2.0), jacobian(X, chs, None, observable, 1.2, 2.0).T
    )


@pytest.mark.parametrize("method", ["linear", "wls", "nls"])
def test_recover_with_design_equals_recover_concentrations(method):
    chs = _pair()
    noisy = corrupt(forward(X, chs, "reflectance"), GaussianNoise(0.005), seed=1)
    design = design_matrix(X, chs)
    assert np.array_equal(
        recover_with_design(design, noisy, "reflectance", 1.0, method, None),
        recover_concentrations(X, chs, noisy, "reflectance", method=method),
    )


def test_channels_as_sensors_reproduce_the_forward_model():
    chs = _pair()
    channels = [
        {"observable": "absorbance", "sigma": 0.01},
        {"observable": "reflectance", "sigma": 0.02, "scattering": 3.0},
        {"observable": "transmittance", "sigma": 0.01, "x": X[:100]},
    ]
    sensors = channels_as_sensors(X, chs, channels)
    assert all(isinstance(s, Sensor) for s in sensors)
    c = np.array([ch.concentration for ch in chs])
    for sensor, channel in zip(sensors, channels):
        grid = channel.get("x", X)
        expected = forward(grid, chs, channel["observable"], 1.0, channel.get("scattering", 1.0))
        assert np.allclose(sensor_forward(sensor, c), expected)
    with pytest.raises(ValueError):
        channels_as_sensors(X, chs, [{"observable": "fluorescence", "sigma": 1.0}])


def test_floored_variance_keeps_weights_finite():
    floored = floored_variance(np.array([0.0, 1e-30, 2.0]))
    assert np.all(floored > 0) and floored[2] == 2.0
    assert np.array_equal(floored_variance(np.zeros(3)), np.ones(3))
