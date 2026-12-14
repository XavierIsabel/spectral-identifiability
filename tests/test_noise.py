"""Tests for the noise models."""

from __future__ import annotations

import numpy as np

from spectral_identifiability.noise import (
    BaselineDrift,
    CompositeNoise,
    GaussianNoise,
    NoiseModel,
    PoissonNoise,
    ProportionalNoise,
    as_rng,
    corrupt,
)


def test_seed_is_reproducible():
    y = np.ones(500)
    a = corrupt(y, GaussianNoise(0.1), seed=7)
    b = corrupt(y, GaussianNoise(0.1), seed=7)
    assert np.allclose(a, b)


def test_different_seeds_differ():
    y = np.ones(500)
    a = corrupt(y, GaussianNoise(0.1), seed=1)
    b = corrupt(y, GaussianNoise(0.1), seed=2)
    assert not np.allclose(a, b)


def test_gaussian_recovers_sigma():
    y = np.zeros(200_000)
    out = corrupt(y, GaussianNoise(0.25), seed=0)
    assert abs(out.std() - 0.25) < 0.01
    assert abs(out.mean()) < 0.01


def test_gaussian_preserves_shape():
    y = np.linspace(0, 1, 333)
    assert corrupt(y, GaussianNoise(0.05), seed=0).shape == y.shape


def test_proportional_scales_with_signal():
    rng_seed = 0
    big = corrupt(np.full(100_000, 10.0), ProportionalNoise(0.1), seed=rng_seed)
    small = corrupt(np.full(100_000, 1.0), ProportionalNoise(0.1), seed=rng_seed)
    # Absolute spread should be ~10x larger for the 10x larger signal.
    assert big.std() > 5.0 * small.std()


def test_proportional_leaves_zero_untouched():
    y = np.zeros(50)
    assert np.allclose(corrupt(y, ProportionalNoise(0.5), seed=3), 0.0)


def test_poisson_is_nonnegative_and_clips_negatives():
    y = np.linspace(-1.0, 5.0, 1000)
    out = corrupt(y, PoissonNoise(scale=100.0), seed=0)
    assert np.all(out >= 0.0)


def test_poisson_higher_scale_lowers_relative_noise():
    y = np.full(100_000, 2.0)
    lo = corrupt(y, PoissonNoise(scale=10.0), seed=0)
    hi = corrupt(y, PoissonNoise(scale=1000.0), seed=0)
    assert hi.std() < lo.std()


def test_baseline_drift_amplitude_bound():
    y = np.zeros(400)
    out = corrupt(y, BaselineDrift(amplitude=0.2, order=3), seed=0)
    assert np.max(np.abs(out)) <= 0.2 + 1e-9


def test_composite_applies_all():
    y = np.zeros(100_000)
    composite = CompositeNoise([GaussianNoise(0.1), GaussianNoise(0.1)])
    out = corrupt(y, composite, seed=0)
    # Two independent N(0,0.1) in sequence -> variance adds -> sigma ~ sqrt(2)*0.1.
    assert abs(out.std() - np.sqrt(2) * 0.1) < 0.01


def test_as_rng_passthrough():
    g = np.random.default_rng(0)
    assert as_rng(g) is g


def test_models_satisfy_protocol():
    for model in (GaussianNoise(0.1), ProportionalNoise(0.1), PoissonNoise(10.0), BaselineDrift(0.1)):
        assert isinstance(model, NoiseModel)


# ---- per-point variance (for NWLS weighting) --------------------------------


def test_gaussian_variance_is_constant():
    y = np.linspace(0, 5, 100)
    v = GaussianNoise(0.3).variance(y)
    assert np.allclose(v, 0.3**2)


def test_proportional_variance_scales_as_signal_squared():
    y = np.array([1.0, 2.0, 4.0])
    v = ProportionalNoise(0.1).variance(y)
    assert np.allclose(v, (0.1 * y) ** 2)


def test_poisson_variance_is_signal_over_scale():
    y = np.array([0.0, 1.0, 5.0])
    v = PoissonNoise(scale=100.0).variance(y)
    assert np.allclose(v, y / 100.0)


def test_variance_matches_empirical_spread():
    # The declared variance must match the actual sampled spread of apply().
    rng = np.random.default_rng(0)
    y = np.full(200_000, 3.0)
    for model in (GaussianNoise(0.2), ProportionalNoise(0.1), PoissonNoise(500.0)):
        sample = model.apply(y, rng)
        assert np.isclose(sample.var(), model.variance(y)[0], rtol=0.05)


def test_composite_variance_adds():
    y = np.full(50, 2.0)
    comp = CompositeNoise([GaussianNoise(0.1), GaussianNoise(0.2)])
    assert np.allclose(comp.variance(y), 0.1**2 + 0.2**2)


def test_baseline_drift_variance_not_implemented():
    import pytest

    with pytest.raises(NotImplementedError):
        BaselineDrift(0.1).variance(np.zeros(10))
