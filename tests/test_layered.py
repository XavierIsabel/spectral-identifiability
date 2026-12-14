"""Tests for the depth-layered (surface-weighting) model."""

from __future__ import annotations

import numpy as np

from spectral_identifiability.absorption import Chromophore
from spectral_identifiability.layered import (
    depth_bias_under_noise,
    effective_concentrations,
    sampling_depth,
    surface_weight,
)
from spectral_identifiability.noise import GaussianNoise


def _species(ca=1.0, cb=1.0):
    return [
        Chromophore("A", ca, [{"center": 470.0, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
        Chromophore("B", cb, [{"center": 630.0, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
    ]


def test_sampling_depth_decreases_with_scattering():
    assert sampling_depth(0.5, 1.0) > sampling_depth(8.0, 1.0)


def test_sampling_depth_infinite_when_no_attenuation():
    assert sampling_depth(0.0, 0.0) == float("inf")


def test_surface_weight_in_unit_interval():
    for s in (0.1, 1.0, 10.0):
        w = surface_weight(0.3, s, 1.0)
        assert 0.0 <= w <= 1.0


def test_surface_weight_grows_with_scattering():
    lo = surface_weight(0.3, 0.5, 1.0)
    hi = surface_weight(0.3, 8.0, 1.0)
    assert hi > lo


def test_surface_weight_limits():
    assert surface_weight(0.0, 5.0, 1.0) == 0.0  # vanishing layer
    assert surface_weight(1e6, 5.0, 1.0) > 0.999  # essentially all surface


def test_effective_concentration_is_a_blend():
    c_surf = np.array([2.0, 0.0])
    c_bulk = np.array([1.0, 1.0])
    eff = effective_concentrations(c_surf, c_bulk, 0.3, 4.0, 1.0)
    # Each component lies between bulk and surface.
    assert 1.0 <= eff[0] <= 2.0
    assert 0.0 <= eff[1] <= 1.0


def test_no_depth_contrast_means_no_bias():
    x = np.linspace(400, 700, 400)
    species = _species(1.0, 1.0)
    rep = depth_bias_under_noise(
        x, species, [1.0, 1.0], thickness=0.3, noise=GaussianNoise(0.0),
        observable="reflectance", n_trials=20, scattering=4.0, seed=0,
    )
    assert np.allclose(rep["bias"], 0.0, atol=1e-6)


def test_recovered_mean_tracks_effective_concentration():
    x = np.linspace(400, 700, 400)
    species = _species(1.0, 1.0)
    c_surface = [2.0, 0.2]
    rep = depth_bias_under_noise(
        x, species, c_surface, thickness=0.25, noise=GaussianNoise(0.0),
        observable="reflectance", n_trials=10, scattering=4.0, seed=0,
    )
    assert np.allclose(rep["recovered_mean"], rep["c_eff"], atol=1e-4)


def test_bias_grows_with_scattering():
    x = np.linspace(400, 700, 400)
    species = _species(1.0, 1.0)
    c_surface = [2.0, 0.2]
    lo = depth_bias_under_noise(
        x, species, c_surface, 0.25, GaussianNoise(0.0), "reflectance", 10, scattering=0.5, seed=0,
    )
    hi = depth_bias_under_noise(
        x, species, c_surface, 0.25, GaussianNoise(0.0), "reflectance", 10, scattering=16.0, seed=0,
    )
    assert abs(hi["bias"][0]) > abs(lo["bias"][0])


def test_report_keys_and_shapes():
    x = np.linspace(400, 700, 300)
    rep = depth_bias_under_noise(
        x, _species(), [2.0, 0.2], 0.25, GaussianNoise(0.01), "reflectance", 30, scattering=2.0, seed=0,
    )
    for key in ("bias", "std", "rmse", "c_eff", "recovered_mean"):
        assert rep[key].shape == (2,)
    assert rep["estimates"].shape == (30, 2)


def test_inhomogeneous_error_has_a_floor_homogeneous_does_not():
    # The headline of error_floor_demo: with a depth-contrasted (inhomogeneous)
    # sample the recovered RMSE floors onto the model-mismatch bias as noise -> 0,
    # while a homogeneous sample's RMSE keeps shrinking with the noise.
    import numpy as np

    from spectral_identifiability.noise import GaussianNoise

    x = np.linspace(400, 700, 600)
    tiny = 1e-4
    homo = depth_bias_under_noise(
        x, _species(), [1.0, 1.0], thickness=0.15, noise=GaussianNoise(tiny),
        observable="reflectance", n_trials=400, scattering=2.0, seed=11,
    )
    inhomo = depth_bias_under_noise(
        x, _species(), [2.0, 0.3], thickness=0.15, noise=GaussianNoise(tiny),
        observable="reflectance", n_trials=400, scattering=2.0, seed=11,
    )
    # Inhomogeneous: RMSE is dominated by bias (a floor), not by the tiny noise.
    assert inhomo["rmse"].mean() > 100 * tiny
    assert np.allclose(inhomo["rmse"], np.abs(inhomo["bias"]), rtol=0.05)
    # And it sits far above the homogeneous error at the same (tiny) noise.
    assert inhomo["rmse"].mean() > 50 * homo["rmse"].mean()
