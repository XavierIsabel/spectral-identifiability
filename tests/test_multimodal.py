"""Tests for general multi-sensor fusion (unknown.multimodal)."""

from __future__ import annotations

import numpy as np

from unknown.multimodal import (
    Sensor,
    build_design,
    cramer_rao_bound_total,
    fisher_total,
    is_identifiable,
    recover_concentrations_sensors,
    sensitivity_matrix,
    sensor_forward,
)

W_DRS = np.linspace(400, 700, 300)
W_RAM = np.linspace(800, 2000, 300)


def _drs(see_a=True, see_b=True):
    return build_design(W_DRS, [
        [{"center": 540, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}] if see_a else None,
        [{"center": 560, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}] if see_b else None])


def _ram(see_a=True, see_b=True):
    return build_design(W_RAM, [
        [{"center": 1200, "shape": "lorentzian", "fwhm": 15, "amplitude": 1.0}] if see_a else None,
        [{"center": 1600, "shape": "lorentzian", "fwhm": 15, "amplitude": 1.0}] if see_b else None])


def test_build_design_zero_column_for_blind_species():
    d = _drs(see_a=True, see_b=False)
    assert d.shape == (300, 2)
    assert np.allclose(d[:, 1], 0.0)       # blind to B -> zero column
    assert np.linalg.norm(d[:, 0]) > 0     # sees A


def test_sensor_sees_flags():
    s = Sensor("drs", _drs(1, 0), 0.02, "reflectance", 1.0)
    assert list(s.sees()) == [True, False]


def test_sensitivity_matrix_shape_and_content():
    sensors = [Sensor("drs", _drs(1, 1), 0.02, "reflectance"), Sensor("ram", _ram(1, 0), 0.02, "linear")]
    m = sensitivity_matrix(sensors)
    assert m.shape == (2, 2)
    assert m[0].tolist() == [True, True]
    assert m[1].tolist() == [True, False]


def test_single_overlapping_drs_is_identifiable_but_a_blind_pair_is_not():
    assert is_identifiable([Sensor("drs", _drs(1, 1), 0.02, "reflectance")])
    # Two sensors that both see only A -> B unconstrained -> not identifiable.
    sensors = [Sensor("drs", _drs(1, 0), 0.02, "reflectance"), Sensor("ram", _ram(1, 0), 0.02, "linear")]
    assert not is_identifiable(sensors)


def test_unseen_species_has_infinite_crb():
    sensors = [Sensor("drs", _drs(1, 0), 0.02, "reflectance"), Sensor("ram", _ram(1, 0), 0.02, "linear")]
    crb = cramer_rao_bound_total(sensors, np.array([1.0, 1.0]))
    assert np.isfinite(crb[0])
    assert np.isinf(crb[1])


def test_fisher_adds_across_sensors():
    c = np.array([1.0, 1.0])
    s1 = Sensor("drs", _drs(1, 1), 0.02, "reflectance", 1.0)
    s2 = Sensor("ram", _ram(1, 1), 0.02, "linear")
    f_both = fisher_total([s1, s2], c)
    f_sum = fisher_total([s1], c) + fisher_total([s2], c)
    assert np.allclose(f_both, f_sum)


def test_fusion_never_worse_than_either_sensor():
    c = np.array([1.0, 1.0])
    s1 = Sensor("drs", _drs(1, 1), 0.02, "reflectance", 1.0)
    s2 = Sensor("ram", _ram(1, 1), 0.02, "linear")
    crb1 = cramer_rao_bound_total([s1], c)
    crb_both = cramer_rao_bound_total([s1, s2], c)
    assert np.all(crb_both <= crb1 + 1e-12)


def test_blind_raman_still_sharpens_the_species_it_cannot_see():
    # The headline: a Raman that sees ONLY A sharpens B vs DRS-alone, because it
    # removes the A/B ambiguity in the overlapping DRS (cross-information).
    c = np.array([1.0, 1.0])
    drs_alone = cramer_rao_bound_total([Sensor("drs", _drs(1, 1), 0.02, "reflectance", 1.0)], c)
    drs_plus_ramA = cramer_rao_bound_total(
        [Sensor("drs", _drs(1, 1), 0.02, "reflectance", 1.0), Sensor("ram", _ram(1, 0), 0.02, "linear")], c
    )
    assert drs_plus_ramA[1] < drs_alone[1]   # B improved even though Raman is blind to B


def test_joint_recovery_attains_crb_and_is_unbiased():
    c_true = np.array([0.7, 1.3])
    sensors = [Sensor("drs", _drs(1, 1), 0.02, "reflectance", 1.0), Sensor("ram", _ram(1, 1), 0.02, "linear")]
    rng = np.random.default_rng(0)
    cleans = [sensor_forward(s, c_true) for s in sensors]
    est = np.array([
        recover_concentrations_sensors(
            sensors, [c + rng.normal(0, s.sigma, size=c.shape) for c, s in zip(cleans, sensors)], x0=c_true
        )
        for _ in range(800)
    ])
    crb = cramer_rao_bound_total(sensors, c_true)
    assert np.allclose(est.mean(axis=0), c_true, atol=0.005)         # unbiased
    assert np.allclose(est.std(axis=0), crb, rtol=0.15)              # attains the bound


def test_n_chromophores_ensemble_identifiability():
    # n=4: a species whose ONLY witness is one sensor becomes unidentifiable if
    # that sensor is dropped, while the rest stay finite.
    w, wr = np.linspace(400, 700, 400), np.linspace(800, 2000, 400)

    def col(center, shape="gaussian", fwhm=25):
        return [{"center": center, "shape": shape, "fwhm": fwhm, "amplitude": 1.0}]

    drs = Sensor("DRS", build_design(w, [col(500), col(520), None, col(640)]), 0.02, "reflectance", 1.0)
    ram = Sensor("Raman", build_design(wr, [None, None, col(1400, "lorentzian", 15), None]), 0.02, "linear")
    flu = Sensor("Fluor", build_design(wr, [None, col(1100, "lorentzian", 15), None, col(1800, "lorentzian", 15)]), 0.02, "linear")
    c4 = np.ones(4)
    assert is_identifiable([drs, ram, flu])
    crb_full = cramer_rao_bound_total([drs, ram, flu], c4)
    assert np.all(np.isfinite(crb_full))
    crb_drop = cramer_rao_bound_total([drs, flu], c4)
    assert np.isinf(crb_drop[2])                 # C2's sole witness was Raman
    assert np.all(np.isfinite(crb_drop[[0, 1, 3]]))
    assert not is_identifiable([drs, flu])


# ---- two DRS sensors: redundancy vs geometric complementarity ---------------


def _drs_band(center_a, center_b, amp_a=1.0, amp_b=1.0, fwhm=25.0, scattering=1.0):
    from unknown.multimodal import Sensor

    w = np.linspace(400, 700, 400)
    d = build_design(w, [
        [{"center": center_a, "shape": "gaussian", "fwhm": fwhm, "amplitude": amp_a}],
        [{"center": center_b, "shape": "gaussian", "fwhm": fwhm, "amplitude": amp_b}]])
    return Sensor("drs", d, 0.02, "reflectance", scattering)


def test_identical_drs_twins_are_pure_noise_averaging():
    # Same band geometry -> column space unchanged -> CRB drops by exactly 1/sqrt(2)
    # and the condition number (A/B confounding) is unchanged.
    c = np.array([1.0, 1.0])
    one = _drs_band(540, 560)
    base = cramer_rao_bound_total([one], c).mean()
    twin = cramer_rao_bound_total([one, _drs_band(540, 560)], c).mean()
    assert np.isclose(twin / base, 1 / np.sqrt(2), rtol=1e-3)
    k1 = np.linalg.cond(fisher_total([one], c))
    k2 = np.linalg.cond(fisher_total([one, _drs_band(540, 560)], c))
    assert np.isclose(k1, k2, rtol=1e-6)


def test_amplitude_difference_does_not_break_confounding():
    # Scaling peak heights rescales columns but does not rotate them: the A/B
    # condition number stays ~unchanged and CRB does NOT beat 1/sqrt(2).
    c = np.array([1.0, 1.0])
    base = cramer_rao_bound_total([_drs_band(540, 560)], c).mean()
    pair = [_drs_band(540, 560, amp_a=1.6, amp_b=0.4), _drs_band(540, 560, amp_a=0.4, amp_b=1.6)]
    assert cramer_rao_bound_total(pair, c).mean() / base >= 1 / np.sqrt(2) - 1e-3


def test_different_band_geometry_is_genuinely_complementary():
    # A second DRS that RESOLVES the peaks (well-separated centers) rotates its
    # columns: condition number falls toward 1 and CRB drops well below 1/sqrt(2).
    c = np.array([1.0, 1.0])
    confounded = _drs_band(540, 560)
    base = cramer_rao_bound_total([confounded], c).mean()
    pair = [confounded, _drs_band(470, 630)]
    assert cramer_rao_bound_total(pair, c).mean() / base < 1 / np.sqrt(2)
    k_single = np.linalg.cond(fisher_total([confounded], c))
    k_pair = np.linalg.cond(fisher_total(pair, c))
    assert k_pair < k_single
