"""Tests for concentration recovery and noise-driven identifiability."""

from __future__ import annotations

import numpy as np

from spectral_identifiability.absorption import (
    Chromophore,
    absorbance_from_reflectance,
    design_matrix,
    forward,
    identifiability_under_noise,
    recover_concentrations,
    total_absorbance,
)
from spectral_identifiability.noise import GaussianNoise


def _pair(center_a, center_b, ca=1.0, cb=1.0):
    return [
        Chromophore("A", ca, [{"center": center_a, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
        Chromophore("B", cb, [{"center": center_b, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
    ]


def test_design_matrix_shape():
    x = np.linspace(400, 700, 300)
    d = design_matrix(x, _pair(470, 630))
    assert d.shape == (300, 2)


def test_reflectance_inversion_round_trips():
    x = np.linspace(400, 700, 300)
    a = total_absorbance(x, _pair(470, 630))
    r = forward(x, _pair(470, 630), "reflectance", scattering=2.0)
    assert np.allclose(absorbance_from_reflectance(r, scattering=2.0), a, atol=1e-6)


def test_noise_free_recovery_absorbance():
    x = np.linspace(400, 700, 400)
    chs = _pair(540, 560, ca=0.7, cb=1.3)
    obs = forward(x, chs, "absorbance")
    rec = recover_concentrations(x, chs, obs, "absorbance")
    assert np.allclose(rec, [0.7, 1.3], atol=1e-6)


def test_noise_free_recovery_reflectance():
    x = np.linspace(400, 700, 400)
    chs = _pair(470, 630, ca=0.4, cb=0.9)
    obs = forward(x, chs, "reflectance", scattering=1.5)
    rec = recover_concentrations(x, chs, obs, "reflectance", scattering=1.5)
    assert np.allclose(rec, [0.4, 0.9], atol=1e-4)


def test_more_noise_means_more_error():
    x = np.linspace(400, 700, 400)
    chs = _pair(540, 560)
    lo = identifiability_under_noise(x, chs, GaussianNoise(0.01), "absorbance", n_trials=200, seed=0)
    hi = identifiability_under_noise(x, chs, GaussianNoise(0.05), "absorbance", n_trials=200, seed=0)
    assert hi["rmse"].mean() > lo["rmse"].mean()


def test_overlap_harms_recovery_more_than_separation():
    x = np.linspace(400, 700, 400)
    noise = GaussianNoise(0.02)
    sep = identifiability_under_noise(x, _pair(470, 630), noise, "absorbance", n_trials=300, seed=0)
    ovl = identifiability_under_noise(x, _pair(540, 560), noise, "absorbance", n_trials=300, seed=0)
    assert ovl["rmse"].mean() > sep["rmse"].mean()
    # Confounding shows up as anti-correlated recovered concentrations.
    assert ovl["corr"][0, 1] < sep["corr"][0, 1]


def test_report_keys_and_shapes():
    x = np.linspace(400, 700, 300)
    rep = identifiability_under_noise(x, _pair(540, 560), GaussianNoise(0.02), "absorbance", n_trials=50, seed=0)
    assert rep["estimates"].shape == (50, 2)
    assert rep["rmse"].shape == (2,)
    assert rep["corr"].shape == (2, 2)
