"""spectral_identifiability -- spectral line shapes, absorption/reflectance, and identifiability.

A small toolkit for asking how *identifiable* chromophore concentrations are from
a spectral measurement, and how that changes with peak overlap, observable
(absorbance vs reflectance), measurement noise, and sample depth structure.

Submodules:

* :mod:`spectral_identifiability.lineshapes` -- Gaussian / Lorentzian / (pseudo-)Voigt peaks.
* :mod:`spectral_identifiability.identifiability` -- similarity measures between two spectra.
* :mod:`spectral_identifiability.absorption` -- chromophores, Beer-Lambert absorbance,
  Kubelka-Munk reflectance, concentration recovery (linear & nonlinear), and
  SVD-based error prediction.
* :mod:`spectral_identifiability.noise` -- pluggable measurement-noise models.
* :mod:`spectral_identifiability.layered` -- depth-layered samples and surface-weighting bias.
"""

from __future__ import annotations

from spectral_identifiability.absorption import (
    Chromophore,
    absorbance_from_reflectance,
    absorbance_from_transmittance,
    component_absorbances,
    condition_number,
    cramer_rao_bound,
    cramer_rao_bound_combined,
    design_matrix,
    fisher_information,
    fisher_information_combined,
    forward,
    identifiability_under_noise,
    jacobian,
    pair_identifiability,
    predicted_parameter_std,
    cramer_rao_bound_noise,
    recover_concentrations,
    recover_concentrations_joint,
    recover_concentrations_nls,
    recover_concentrations_nwls,
    recover_concentrations_wls,
    validate_cramer_rao,
    reflectance,
    sensitivity_columns,
    total_absorbance,
    transmittance,
    validate_error_prediction,
)
from spectral_identifiability.identifiability import Similarity, spectral_similarity
from spectral_identifiability.layered import (
    depth_bias_under_noise,
    effective_concentrations,
    sampling_depth,
    surface_weight,
)
from spectral_identifiability.lineshapes import add_peak, gaussian, lorentzian, pseudo_voigt, voigt
from spectral_identifiability.multimodal import (
    Sensor,
    build_design,
    cramer_rao_bound_total,
    fisher_total,
    is_identifiable,
    mediation_decomposition,
    mediation_decomposition_blocks,
    recover_concentrations_sensors,
    sensitivity_matrix,
    sensor_forward,
    sensor_jacobian,
)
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

__all__ = [
    # lineshapes
    "gaussian",
    "lorentzian",
    "pseudo_voigt",
    "voigt",
    "add_peak",
    # identifiability
    "Similarity",
    "spectral_similarity",
    # absorption / reflectance
    "Chromophore",
    "total_absorbance",
    "component_absorbances",
    "transmittance",
    "reflectance",
    "sensitivity_columns",
    "pair_identifiability",
    "condition_number",
    "design_matrix",
    "forward",
    "absorbance_from_reflectance",
    "absorbance_from_transmittance",
    "recover_concentrations",
    "recover_concentrations_wls",
    "recover_concentrations_nls",
    "recover_concentrations_nwls",
    "cramer_rao_bound_noise",
    "identifiability_under_noise",
    "predicted_parameter_std",
    "validate_error_prediction",
    "jacobian",
    "fisher_information",
    "cramer_rao_bound",
    "validate_cramer_rao",
    "fisher_information_combined",
    "cramer_rao_bound_combined",
    "recover_concentrations_joint",
    # noise
    "NoiseModel",
    "GaussianNoise",
    "ProportionalNoise",
    "PoissonNoise",
    "BaselineDrift",
    "CompositeNoise",
    "as_rng",
    "corrupt",
    # layered / depth bias
    "sampling_depth",
    "surface_weight",
    "effective_concentrations",
    "depth_bias_under_noise",
    # multimodal sensor fusion
    "Sensor",
    "build_design",
    "sensitivity_matrix",
    "is_identifiable",
    "sensor_forward",
    "sensor_jacobian",
    "fisher_total",
    "cramer_rao_bound_total",
    "mediation_decomposition",
    "mediation_decomposition_blocks",
    "recover_concentrations_sensors",
]
