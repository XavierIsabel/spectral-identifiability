"""Tests for general multi-sensor fusion (spectral_identifiability.multimodal)."""

from __future__ import annotations

import numpy as np

from spectral_identifiability.multimodal import (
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
    from spectral_identifiability.multimodal import Sensor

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


# ---- color vision: cones as overlapping one-number sensors -------------------


def _cone_setup():
    """Returns (lam, dlam, cones dict) for the cone model."""
    lam = np.linspace(400, 700, 600)
    dlam = lam[1] - lam[0]

    def g(center, fwhm):
        sig = fwhm / 2.3548
        return np.exp(-0.5 * ((lam - center) / sig) ** 2)

    return lam, dlam, {"S": g(445, 80), "M": g(540, 110), "L": g(565, 110)}, g


def _cone_sensors(centers, cone_set=("S", "M", "L"), sigma=0.01):
    lam, dlam, cones, g = _cone_setup()
    cols = [g(c, 40) for c in centers]
    d = np.array([[np.sum(cones[k] * col) * dlam for col in cols] for k in cone_set])
    return [Sensor(k, d[i : i + 1, :], sigma, "linear") for i, k in enumerate(cone_set)], d


def test_three_cones_identify_three_pigments_but_not_four():
    # 3 scalar (integrating) sensors -> a 3-D projection -> n<=3 identifiable.
    s3, d3 = _cone_sensors([460, 540, 620])
    assert np.linalg.matrix_rank(d3) == 3
    assert np.all(np.isfinite(cramer_rao_bound_total(s3, np.ones(3))))

    s4, d4 = _cone_sensors([450, 520, 580, 640])
    assert np.linalg.matrix_rank(d4) == 3          # rank capped at #cones
    crb4 = cramer_rao_bound_total(s4, np.ones(4))
    assert np.any(np.isinf(crb4))                  # metamerism: a direction is unconstrained


def test_metamer_exists_for_four_pigments():
    # Two different pigment mixes produce identical cone responses.
    _, d4 = _cone_sensors([450, 520, 580, 640])
    _, _, vt = np.linalg.svd(d4)
    null = vt[-1]
    c_a = np.ones(4)
    c_b = c_a + 0.5 * null / np.abs(null).max()
    assert np.abs(c_a - c_b).max() > 0.1           # genuinely different pigments
    assert np.allclose(d4 @ c_a, d4 @ c_b, atol=1e-9)  # identical to the eye


def test_red_green_overlap_is_worst_conditioned():
    # Two pigments in the M/L overlap region are far harder than well-spread ones.
    _, d_spread = _cone_sensors([460, 540, 620])
    _, d_rg = _cone_sensors([460, 550, 570])
    assert np.linalg.cond(d_rg) > 2 * np.linalg.cond(d_spread)


def test_dichromat_loses_the_red_green_axis():
    # Drop the L cone: red and green pigments become unidentifiable.
    tri, _ = _cone_sensors([460, 540, 620], cone_set=("S", "M", "L"))
    di, _ = _cone_sensors([460, 540, 620], cone_set=("S", "M"))
    assert np.all(np.isfinite(cramer_rao_bound_total(tri, np.ones(3))))
    assert np.any(np.isinf(cramer_rao_bound_total(di, np.ones(3))))


# ---- mediation theorem: indirect rescue via Fisher off-diagonal -------------


def test_mediation_theorem_exact_for_two_chromophores():
    # THEOREM: adding a mediator(A)-only sensor improves the target(B) by exactly
    # dVar(B) = dVar(A) * (F_AB/F_BB)^2.  Exact to machine precision because the
    # 2x2 Fisher inverse is closed-form and the added sensor is purely A.
    from spectral_identifiability.multimodal import Sensor, build_design, mediation_decomposition

    w_drs = np.linspace(400, 700, 400)
    w_ram = np.linspace(800, 2000, 400)
    drs = build_design(w_drs, [
        [{"center": 540, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}],
        [{"center": 560, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}]])
    ram_a = build_design(w_ram, [
        [{"center": 1200, "shape": "lorentzian", "fwhm": 15, "amplitude": 1.0}], None])
    base = [Sensor("drs", drs, 0.02, "reflectance", 1.0)]
    add = [Sensor("ram", ram_a, 0.02, "linear")]
    m = mediation_decomposition(base, add, np.array([1.0, 1.0]), target=1, mediator=0)

    # The mediator-only sensor must touch ONLY the A-A Fisher entry.
    assert abs(m["delta_F"][0, 1]) < 1e-6
    assert abs(m["delta_F"][1, 1]) < 1e-6
    assert m["delta_F"][0, 0] > 0
    # The identity holds to machine precision.
    assert abs(m["ratio"] - 1.0) < 1e-9
    # And B genuinely improved (it was confounded, now sharpened).
    assert m["crb_target_after"] < m["crb_target_before"]
    assert m["dvar_target"] > 0


def test_no_coupling_means_no_rescue():
    # If the two chromophores do NOT overlap in the DRS (orthogonal columns),
    # F_AB = 0, so pinning A cannot help B at all: dVar(B) = 0.
    from spectral_identifiability.multimodal import Sensor, build_design, mediation_decomposition

    w_drs = np.linspace(400, 700, 400)
    w_ram = np.linspace(800, 2000, 400)
    drs_sep = build_design(w_drs, [
        [{"center": 460, "shape": "gaussian", "fwhm": 20, "amplitude": 1.0}],
        [{"center": 640, "shape": "gaussian", "fwhm": 20, "amplitude": 1.0}]])
    ram_a = build_design(w_ram, [
        [{"center": 1200, "shape": "lorentzian", "fwhm": 15, "amplitude": 1.0}], None])
    base = [Sensor("drs", drs_sep, 0.02, "reflectance", 1.0)]
    add = [Sensor("ram", ram_a, 0.02, "linear")]
    m = mediation_decomposition(base, add, np.array([1.0, 1.0]), target=1, mediator=0)
    assert abs(m["coupling"]) < 1e-3          # no spectral overlap -> no coupling
    assert abs(m["dvar_target"]) < 1e-6 * abs(m["dvar_mediator"]) + 1e-12  # B not rescued


# ---- general-n mediation (block Schur complement) ---------------------------


def _mb_setup():
    w = np.linspace(400, 700, 500)
    wr = np.linspace(800, 2000, 500)

    def col(ctr, sh="gaussian", fw=25):
        return [{"center": ctr, "shape": sh, "fwhm": fw, "amplitude": 1.0}]

    drs = Sensor("drs", build_design(w, [col(520), col(545), col(560), col(585)]),
                 0.02, "reflectance", 1.0)
    ram = Sensor("ram", build_design(wr, [col(1100, "lorentzian", 15),
                                          col(1300, "lorentzian", 15), None, None]),
                 0.02, "linear")
    return drs, ram


def test_block_mediation_identity_exact_n4():
    # Delta Cov(T) == B Delta Cov(M) B^T to machine precision, for the FULL block.
    from spectral_identifiability.multimodal import mediation_decomposition_blocks

    drs, ram = _mb_setup()
    m = mediation_decomposition_blocks([drs], [ram], np.ones(4), mediators=[0, 1], targets=[2, 3])
    assert m["rel_error"] < 1e-9
    assert np.allclose(m["delta_cov_targets"], m["predicted_delta_cov_targets"], atol=1e-12)
    # Both targets are genuinely rescued though the Raman never sees them.
    assert np.all(m["crb_targets_after"] < m["crb_targets_before"])


def test_block_reduces_to_scalar_at_n2():
    # len(M)==len(T)==1 must reproduce mediation_decomposition exactly.
    from spectral_identifiability.multimodal import (
        build_design,
        mediation_decomposition,
        mediation_decomposition_blocks,
    )

    wd = np.linspace(400, 700, 400)
    wr = np.linspace(800, 2000, 400)
    drs = Sensor("drs", build_design(wd, [
        [{"center": 540, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}],
        [{"center": 560, "shape": "gaussian", "fwhm": 25, "amplitude": 1.0}]]), 0.02, "reflectance", 1.0)
    ram = Sensor("ram", build_design(wr, [
        [{"center": 1200, "shape": "lorentzian", "fwhm": 15, "amplitude": 1.0}], None]), 0.02, "linear")
    c = np.array([1.0, 1.0])
    scal = mediation_decomposition([drs], [ram], c, target=1, mediator=0)
    blk = mediation_decomposition_blocks([drs], [ram], c, mediators=[0], targets=[1])
    assert np.isclose(scal["dvar_target"], blk["delta_cov_targets"][0, 0], rtol=1e-9)
    # scalar coupling rho == the single entry of B (up to the C vs F sign convention).
    assert np.isclose(abs(scal["coupling"]), abs(blk["B"][0, 0]), rtol=1e-6)


def test_block_no_coupling_no_rescue():
    # Targets spectrally separated from mediators -> B ~ 0 -> no rescue.
    from spectral_identifiability.multimodal import build_design, mediation_decomposition_blocks

    w = np.linspace(400, 700, 500)
    wr = np.linspace(800, 2000, 500)

    def col(ctr, fw=18):
        return [{"center": ctr, "shape": "gaussian", "fwhm": fw, "amplitude": 1.0}]

    drs = Sensor("drs", build_design(w, [col(430), col(470), col(630), col(670)]),
                 0.02, "reflectance", 1.0)
    ram = Sensor("ram", build_design(wr, [
        [{"center": 1100, "shape": "lorentzian", "fwhm": 15, "amplitude": 1.0}],
        [{"center": 1300, "shape": "lorentzian", "fwhm": 15, "amplitude": 1.0}], None, None]),
        0.02, "linear")
    m = mediation_decomposition_blocks([drs], [ram], np.ones(4), mediators=[0, 1], targets=[2, 3])
    assert np.linalg.norm(m["B"]) < 0.05
    assert np.max(np.abs(np.diag(m["delta_cov_targets"]))) < 1e-6
