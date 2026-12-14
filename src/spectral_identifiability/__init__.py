"""spectral_identifiability -- spectral line shapes, absorption/reflectance, and identifiability.

A small toolkit for asking how *identifiable* chromophore concentrations are from
a spectral measurement, and how that changes with peak overlap, observable
(absorbance vs reflectance), measurement noise, and sample depth structure.

Submodules:

* :mod:`spectral_identifiability.lineshapes` -- Gaussian / Lorentzian / (pseudo-)Voigt peaks.
* :mod:`spectral_identifiability.identifiability` -- similarity between two spectra, and
  how confounded two concentrations are (sensitivity cosine, condition number).
* :mod:`spectral_identifiability.forward_model` -- chromophores, Beer-Lambert absorbance,
  Kubelka-Munk reflectance, design matrix and Jacobian.
* :mod:`spectral_identifiability.estimators` -- linear, weighted and nonlinear
  least-squares concentration recovery.
* :mod:`spectral_identifiability.error_bounds` -- SVD error prediction, Fisher
  information, Cramer-Rao bounds.
* :mod:`spectral_identifiability.monte_carlo` -- noise experiments that test those bounds.
* :mod:`spectral_identifiability.noise` -- pluggable measurement-noise models.
* :mod:`spectral_identifiability.layered` -- depth-layered samples and surface-weighting bias.
* :mod:`spectral_identifiability.multimodal` -- several sensors with partial sensitivity.

(:mod:`spectral_identifiability.absorption` keeps the old import path working.)
"""

from __future__ import annotations

from spectral_identifiability.error_bounds import (
    cramer_rao_bound,
    cramer_rao_bound_combined,
    cramer_rao_bound_noise,
    fisher_information,
    fisher_information_combined,
    predicted_parameter_std,
)
from spectral_identifiability.estimators import (
    recover_concentrations,
    recover_concentrations_joint,
    recover_concentrations_nls,
    recover_concentrations_nwls,
    recover_concentrations_wls,
)
from spectral_identifiability.forward_model import (
    Chromophore,
    absorbance_from_reflectance,
    absorbance_from_transmittance,
    component_absorbances,
    design_matrix,
    forward,
    jacobian,
    reflectance,
    sensitivity_columns,
    total_absorbance,
    transmittance,
)
from spectral_identifiability.identifiability import (
    Similarity,
    condition_number,
    pair_identifiability,
    spectral_similarity,
)
from spectral_identifiability.layered import (
    depth_bias_under_noise,
    effective_concentrations,
    sampling_depth,
    surface_weight,
)
from spectral_identifiability.lineshapes import add_peak, gaussian, lorentzian, pseudo_voigt, voigt
from spectral_identifiability.monte_carlo import (
    identifiability_under_noise,
    validate_cramer_rao,
    validate_error_prediction,
)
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
