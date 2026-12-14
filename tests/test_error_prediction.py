"""Tests for SVD error prediction and nonlinear least-squares recovery."""

from __future__ import annotations

import numpy as np

from spectral_identifiability.absorption import (
    Chromophore,
    cramer_rao_bound,
    cramer_rao_bound_combined,
    fisher_information,
    fisher_information_combined,
    forward,
    identifiability_under_noise,
    jacobian,
    predicted_parameter_std,
    recover_concentrations,
    recover_concentrations_joint,
    recover_concentrations_nls,
    recover_concentrations_wls,
    validate_cramer_rao,
    validate_error_prediction,
)
from spectral_identifiability.noise import GaussianNoise


def _pair(center_a, center_b, ca=1.0, cb=1.0):
    return [
        Chromophore("A", ca, [{"center": center_a, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
        Chromophore("B", cb, [{"center": center_b, "shape": "gaussian", "fwhm": 25.0, "amplitude": 1.0}]),
    ]


# ---- nonlinear least squares ------------------------------------------------


def test_nls_noise_free_recovery_absorbance():
    x = np.linspace(400, 700, 400)
    chs = _pair(540, 560, ca=0.7, cb=1.3)
    obs = forward(x, chs, "absorbance")
    rec = recover_concentrations_nls(x, chs, obs, "absorbance")
    assert np.allclose(rec, [0.7, 1.3], atol=1e-5)


def test_nls_noise_free_recovery_reflectance():
    x = np.linspace(400, 700, 400)
    chs = _pair(470, 630, ca=0.4, cb=0.9)
    obs = forward(x, chs, "reflectance", scattering=1.5)
    rec = recover_concentrations_nls(x, chs, obs, "reflectance", scattering=1.5)
    assert np.allclose(rec, [0.4, 0.9], atol=1e-4)


def test_linear_and_nls_agree_for_absorbance():
    # Absorbance forward map is linear, so both estimators must coincide.
    x = np.linspace(400, 700, 400)
    chs = _pair(540, 560, ca=0.6, cb=1.1)
    obs = forward(x, chs, "absorbance")
    lin = recover_concentrations(x, chs, obs, "absorbance", method="linear")
    nls = recover_concentrations(x, chs, obs, "absorbance", method="nls")
    assert np.allclose(lin, nls, atol=1e-6)


def test_nls_beats_linear_on_noisy_reflectance():
    # In reflectance space, fitting forward (nls) should not invert/amplify noise,
    # so its recovery RMSE should be no worse (typically better) than linear.
    x = np.linspace(400, 700, 400)
    chs = _pair(540, 560)
    from spectral_identifiability.absorption import identifiability_under_noise

    noise = GaussianNoise(0.01)
    lin = identifiability_under_noise(x, chs, noise, "reflectance", 200, scattering=0.6, seed=0, method="linear")
    nls = identifiability_under_noise(x, chs, noise, "reflectance", 200, scattering=0.6, seed=0, method="nls")
    assert nls["rmse"].mean() <= lin["rmse"].mean() * 1.05


def test_wls_noise_free_recovery_reflectance():
    x = np.linspace(400, 700, 400)
    chs = _pair(470, 630, ca=0.4, cb=0.9)
    obs = forward(x, chs, "reflectance", scattering=1.5)
    rec = recover_concentrations_wls(x, chs, obs, "reflectance", scattering=1.5)
    assert np.allclose(rec, [0.4, 0.9], atol=1e-4)


def test_wls_equals_ols_for_absorbance():
    # Uniform-variance absorbance -> auto weights are uniform -> WLS == OLS.
    x = np.linspace(400, 700, 400)
    chs = _pair(540, 560, ca=0.6, cb=1.1)
    obs = forward(x, chs, "absorbance")
    ols = recover_concentrations(x, chs, obs, "absorbance", method="linear")
    wls = recover_concentrations(x, chs, obs, "absorbance", method="wls")
    assert np.allclose(ols, wls, atol=1e-8)


def test_wls_beats_plain_linear_on_noisy_reflectance():
    # Inverse-variance weighting downweights the R->0 blow-up: WLS should sit
    # clearly between plain linear (worst) and nls (best).
    x = np.linspace(400, 700, 400)
    chs = _pair(540, 560)
    noise = GaussianNoise(0.01)
    lin = identifiability_under_noise(x, chs, noise, "reflectance", 300, scattering=0.6, seed=0, method="linear")
    wls = identifiability_under_noise(x, chs, noise, "reflectance", 300, scattering=0.6, seed=0, method="wls")
    nls = identifiability_under_noise(x, chs, noise, "reflectance", 300, scattering=0.6, seed=0, method="nls")
    assert wls["rmse"].mean() < 0.8 * lin["rmse"].mean()
    assert nls["rmse"].mean() <= wls["rmse"].mean() * 1.05


def test_unknown_method_raises():
    import pytest

    x = np.linspace(400, 700, 200)
    chs = _pair(470, 630)
    obs = forward(x, chs, "absorbance")
    with pytest.raises(ValueError):
        recover_concentrations(x, chs, obs, "absorbance", method="bogus")


# ---- SVD error prediction ---------------------------------------------------


def test_predicted_std_scales_linearly_with_sigma():
    x = np.linspace(400, 700, 400)
    chs = _pair(470, 630)
    p1 = predicted_parameter_std(x, chs, sigma=0.01)
    p2 = predicted_parameter_std(x, chs, sigma=0.02)
    assert np.allclose(p2, 2.0 * p1)


def test_separated_peaks_condition_number_near_one():
    x = np.linspace(400, 700, 600)
    v = validate_error_prediction(x, _pair(470, 630), sigma=0.01, n_trials=200, seed=0)
    assert v["condition_number"] < 1.05


def test_separated_amplification_matches_svd_not_unity():
    # Subtle point: with kappa ~ 1 the noise is not *amplified* relative to the
    # best achievable, but the per-concentration error is still far below sigma
    # because the fit averages noise over the whole grid. So the empirical
    # amplification (RMSE / sigma) equals the SVD prediction (predicted_std /
    # sigma), NOT 1.0 -- and that ratio is what kappa ~ 1 guarantees is minimal.
    x = np.linspace(400, 700, 600)
    v = validate_error_prediction(x, _pair(470, 630), sigma=0.01, n_trials=4000, seed=1)
    svd_amplification = v["predicted_std"] / v["sigma"]
    assert np.allclose(v["amplification"], svd_amplification, rtol=0.1)


def test_overlap_has_larger_condition_number_and_amplification():
    x = np.linspace(400, 700, 600)
    sep = validate_error_prediction(x, _pair(470, 630), sigma=0.01, n_trials=2000, seed=1)
    ovl = validate_error_prediction(x, _pair(540, 560), sigma=0.01, n_trials=2000, seed=1)
    assert ovl["condition_number"] > sep["condition_number"]
    assert ovl["amplification"].mean() > sep["amplification"].mean()


def test_empirical_matches_predicted_within_a_few_percent():
    # The core validation: Monte-Carlo RMSE should track SVD theory closely.
    x = np.linspace(400, 700, 600)
    for chs in (_pair(470, 630), _pair(540, 560)):
        v = validate_error_prediction(x, chs, sigma=0.01, n_trials=4000, seed=1)
        assert np.all(np.abs(v["ratio"] - 1.0) < 0.1)


# ---- Fisher information / Cramer-Rao bound ----------------------------------


def test_jacobian_absorbance_is_design_matrix():
    # For absorbance the forward map is linear, so J == D, independent of c.
    x = np.linspace(400, 700, 300)
    chs = _pair(540, 560)
    from spectral_identifiability.absorption import design_matrix

    assert np.allclose(jacobian(x, chs, observable="absorbance"), design_matrix(x, chs))


def test_crb_equals_svd_prediction_for_absorbance():
    # The Cramer-Rao bound must coincide with the SVD prediction in the linear case.
    x = np.linspace(400, 700, 600)
    for chs in (_pair(470, 630), _pair(540, 560)):
        crb = cramer_rao_bound(x, chs, sigma=0.01, observable="absorbance")
        svd = predicted_parameter_std(x, chs, sigma=0.01)
        assert np.allclose(crb, svd)


def test_separated_columns_are_orthogonal_kappa_one():
    # The SVD-geometry claim made visual in svd_geometry_demo: well-separated
    # peaks give orthogonal design columns (90 deg) and condition number 1.
    from spectral_identifiability.absorption import condition_number, design_matrix

    x = np.linspace(400, 700, 600)
    d = design_matrix(x, _pair(470, 630))
    a, b = d[:, 0], d[:, 1]
    cos_angle = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    assert abs(cos_angle) < 1e-3  # ~90 degrees
    # condition_number works on rows; columns here are orthogonal either way.
    _, s, _ = np.linalg.svd(d, full_matrices=False)
    assert abs(s[0] / s[1] - 1.0) < 1e-3
    assert condition_number(d.T) >= 1.0 - 1e-9


def test_overlap_columns_not_orthogonal_kappa_above_one():
    x = np.linspace(400, 700, 600)
    from spectral_identifiability.absorption import design_matrix

    d = design_matrix(x, _pair(540, 560))
    a, b = d[:, 0], d[:, 1]
    cos_angle = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    assert cos_angle > 0.1  # columns clearly aligned
    _, s, _ = np.linalg.svd(d, full_matrices=False)
    assert s[0] / s[1] > 1.1


def test_fisher_is_symmetric_positive_definite():
    x = np.linspace(400, 700, 300)
    f = fisher_information(x, _pair(540, 560), sigma=0.01, observable="reflectance", scattering=1.0)
    assert np.allclose(f, f.T)
    assert np.all(np.linalg.eigvalsh(f) > 0)


def test_nls_attains_cramer_rao_bound_reflectance():
    # The MLE (nls) should reach the bound where the problem is well-posed (s>=1).
    x = np.linspace(400, 700, 600)
    v = validate_cramer_rao(x, _pair(540, 560), sigma=0.01, observable="reflectance",
                            n_trials=4000, scattering=2.0, seed=3)
    # efficiency = CRB / empirical_std; ~1, and cannot meaningfully exceed 1.
    assert np.all(np.abs(v["efficiency"] - 1.0) < 0.1)


def test_no_estimator_beats_the_bound():
    # CRB is a floor: every estimator's empirical std must be >= CRB (within noise).
    x = np.linspace(400, 700, 600)
    chs = _pair(540, 560)
    crb = cramer_rao_bound(x, chs, 0.01, observable="reflectance", scattering=2.0).mean()
    for method in ("linear", "wls", "nls"):
        r = identifiability_under_noise(x, chs, GaussianNoise(0.01), "reflectance",
                                        2000, scattering=2.0, seed=3, method=method)
        assert r["std"].mean() >= crb * 0.95


# ---- multimodal data fusion -------------------------------------------------


def test_combined_fisher_is_sum_of_channels():
    x = np.linspace(400, 700, 400)
    chs = _pair(540, 560)
    f_abs = fisher_information(x, chs, 0.02, observable="absorbance")
    f_refl = fisher_information(x, chs, 0.03, observable="reflectance", scattering=0.8)
    channels = [
        {"observable": "absorbance", "sigma": 0.02},
        {"observable": "reflectance", "sigma": 0.03, "scattering": 0.8},
    ]
    assert np.allclose(fisher_information_combined(x, chs, channels), f_abs + f_refl)


def test_combined_crb_never_worse_than_single():
    x = np.linspace(400, 700, 400)
    chs = _pair(540, 560)
    crb_abs = cramer_rao_bound(x, chs, 0.02, observable="absorbance")
    channels = [
        {"observable": "absorbance", "sigma": 0.02},
        {"observable": "reflectance", "sigma": 0.02, "scattering": 0.8},
    ]
    crb_comb = cramer_rao_bound_combined(x, chs, channels)
    assert np.all(crb_comb <= crb_abs + 1e-12)


def test_complementary_windows_rescue_blind_component():
    # Each partial detector is blind to one separated peak (huge CRB); together
    # both concentrations become well-determined.
    chs = _pair(470, 630)
    x_blue = np.linspace(400, 550, 300)
    x_red = np.linspace(550, 700, 300)
    crb_blue = cramer_rao_bound_combined(x_blue, chs, [{"observable": "absorbance", "sigma": 0.02, "x": x_blue}])
    crb_comb = cramer_rao_bound_combined(
        x_blue, chs,
        [{"observable": "absorbance", "sigma": 0.02, "x": x_blue},
         {"observable": "absorbance", "sigma": 0.02, "x": x_red}],
    )
    assert crb_blue[1] > 100.0            # blue detector cannot see B
    assert np.all(crb_comb < 0.05)        # fusion sees both


def test_joint_recovery_noise_free():
    chs = _pair(470, 630, ca=0.6, cb=1.2)
    x_blue = np.linspace(400, 550, 300)
    x_red = np.linspace(550, 700, 300)
    channels = [
        {"observable": "absorbance", "sigma": 0.02, "x": x_blue},
        {"observable": "absorbance", "sigma": 0.02, "x": x_red},
    ]
    obs = [forward(ch["x"], chs, ch["observable"]) for ch in channels]
    rec = recover_concentrations_joint(x_blue, chs, obs, channels)
    assert np.allclose(rec, [0.6, 1.2], atol=1e-6)


def test_joint_recovery_length_mismatch_raises():
    import pytest

    x = np.linspace(400, 700, 200)
    chs = _pair(470, 630)
    with pytest.raises(ValueError):
        recover_concentrations_joint(x, chs, [forward(x, chs, "absorbance")], [])


# ---- nonlinear weighted least squares (NWLS) --------------------------------


def test_nwls_equals_nls_for_homoscedastic_gaussian():
    # Uniform variance -> uniform weights -> NWLS coincides with NLS.
    from spectral_identifiability.absorption import recover_concentrations_nwls

    x = np.linspace(400, 700, 400)
    chs = _pair(540, 560, ca=0.7, cb=1.3)
    obs = forward(x, chs, "absorbance")
    nls = recover_concentrations_nls(x, chs, obs, "absorbance")
    nwls = recover_concentrations_nwls(x, chs, obs, GaussianNoise(0.02), "absorbance")
    assert np.allclose(nls, nwls, atol=1e-6)


def test_nwls_noise_free_recovery():
    from spectral_identifiability.absorption import recover_concentrations_nwls
    from spectral_identifiability.noise import ProportionalNoise

    x = np.linspace(400, 700, 400)
    chs = _pair(540, 560, ca=0.6, cb=1.1)
    obs = forward(x, chs, "absorbance")
    rec = recover_concentrations_nwls(x, chs, obs, ProportionalNoise(0.05), "absorbance")
    assert np.allclose(rec, [0.6, 1.1], atol=1e-4)


def test_nwls_beats_nls_for_heteroscedastic_noise():
    # Proportional noise is heteroscedastic -> NWLS (inverse-variance) should
    # recover concentrations more accurately than unweighted NLS.
    from spectral_identifiability.noise import ProportionalNoise

    x = np.linspace(400, 700, 600)
    chs = _pair(540, 560)
    noise = ProportionalNoise(0.08)
    nls = identifiability_under_noise(x, chs, noise, "absorbance", 600, seed=1, method="nls")
    nwls = identifiability_under_noise(x, chs, noise, "absorbance", 600, seed=1, method="nwls")
    assert nwls["rmse"].mean() < 0.9 * nls["rmse"].mean()


def test_nwls_attains_the_heteroscedastic_cramer_rao_bound():
    from spectral_identifiability.absorption import cramer_rao_bound_noise
    from spectral_identifiability.noise import PoissonNoise

    x = np.linspace(400, 700, 600)
    chs = _pair(540, 560)
    noise = PoissonNoise(2000.0)
    crb = cramer_rao_bound_noise(x, chs, noise, None, "absorbance").mean()
    nwls = identifiability_under_noise(x, chs, noise, "absorbance", 800, seed=1, method="nwls")
    eff = crb / nwls["rmse"].mean()
    assert 0.9 < eff < 1.1            # NWLS reaches the bound
    nls = identifiability_under_noise(x, chs, noise, "absorbance", 800, seed=1, method="nls")
    assert crb / nls["rmse"].mean() < eff   # NLS is less efficient


def test_nwls_requires_noise_in_dispatch():
    import pytest

    x = np.linspace(400, 700, 200)
    chs = _pair(540, 560)
    obs = forward(x, chs, "absorbance")
    with pytest.raises(ValueError):
        recover_concentrations(x, chs, obs, "absorbance", method="nwls")


def test_reflectance_space_nwls_beats_absorbance_space_wls_heteroscedastic():
    # User's intuition: for reflectance with signal-dependent noise, weighting in
    # REFLECTANCE space (nwls, no inversion) beats weighting in ABSORBANCE space
    # (wls, which inverts R->A and amplifies/correlates the noise first).
    from spectral_identifiability.noise import ProportionalNoise

    x = np.linspace(400, 700, 600)
    chs = _pair(540, 560)
    noise = ProportionalNoise(0.05)
    s = 0.6
    wls = identifiability_under_noise(x, chs, noise, "reflectance", 600, scattering=s, seed=1, method="wls")
    nwls = identifiability_under_noise(x, chs, noise, "reflectance", 600, scattering=s, seed=1, method="nwls")
    assert nwls["rmse"].mean() < 0.7 * wls["rmse"].mean()


def test_reflectance_space_nwls_attains_bound_under_heteroscedastic_noise():
    from spectral_identifiability.absorption import cramer_rao_bound_noise
    from spectral_identifiability.noise import ProportionalNoise

    x = np.linspace(400, 700, 600)
    chs = _pair(540, 560)
    noise = ProportionalNoise(0.05)
    s = 0.6
    crb = cramer_rao_bound_noise(x, chs, noise, None, "reflectance", 1.0, s).mean()
    nwls = identifiability_under_noise(x, chs, noise, "reflectance", 800, scattering=s, seed=1, method="nwls")
    assert 0.9 < crb / nwls["rmse"].mean() < 1.1


def test_nwls_reflectance_space_beats_absorbance_space():
    # The real comparison: SAME weighted estimator (nwls), reflectance space vs
    # absorbance space. Reflectance space (no inversion) reaches the CRB; the
    # absorbance-space version is biased and less efficient because the R->A
    # inversion makes the propagated noise non-Gaussian.
    from spectral_identifiability.absorption import cramer_rao_bound_noise, recover_concentrations_nwls
    from spectral_identifiability.noise import GaussianNoise

    x = np.linspace(400, 700, 600)
    chs = _pair(540, 560)
    noise = GaussianNoise(0.03)
    s = 0.6
    truth = np.array([1.0, 1.0])
    clean = forward(x, chs, "reflectance", scattering=s)
    rng = np.random.default_rng(1)
    est_R = np.empty((400, 2))
    est_A = np.empty((400, 2))
    for k in range(400):
        noisy = noise.apply(clean, rng)
        est_R[k] = recover_concentrations_nwls(x, chs, noisy, noise, "reflectance", 1.0, s, space="measurement")
        est_A[k] = recover_concentrations_nwls(x, chs, noisy, noise, "reflectance", 1.0, s, space="absorbance")
    crb = cramer_rao_bound_noise(x, chs, noise, None, "reflectance", 1.0, s).mean()
    rmse_R = np.sqrt(np.mean((est_R - truth) ** 2, axis=0)).mean()
    rmse_A = np.sqrt(np.mean((est_A - truth) ** 2, axis=0)).mean()
    assert 0.9 < crb / rmse_R < 1.1            # reflectance space attains the bound
    assert rmse_A > 1.5 * rmse_R               # absorbance space is markedly worse
    assert np.abs(est_A.mean(0) - truth).mean() > np.abs(est_R.mean(0) - truth).mean()


def test_nwls_spaces_agree_for_absorbance_observable():
    # For an absorbance measurement there is no inversion, so both spaces coincide.
    from spectral_identifiability.absorption import recover_concentrations_nwls
    from spectral_identifiability.noise import GaussianNoise

    x = np.linspace(400, 700, 400)
    chs = _pair(540, 560, ca=0.7, cb=1.2)
    obs = forward(x, chs, "absorbance")
    a = recover_concentrations_nwls(x, chs, obs, GaussianNoise(0.02), "absorbance", space="measurement")
    b = recover_concentrations_nwls(x, chs, obs, GaussianNoise(0.02), "absorbance", space="absorbance")
    assert np.allclose(a, b, atol=1e-6)
