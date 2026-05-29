"""unknown -- spectral line shapes, absorption/reflectance, and identifiability.

A small toolkit for asking how *identifiable* chromophore concentrations are from
a spectral measurement, and how that changes with peak overlap, observable
(absorbance vs reflectance), measurement noise, and sample depth structure.

Submodules:

* :mod:`unknown.lineshapes` -- Gaussian / Lorentzian / (pseudo-)Voigt peaks.
* :mod:`unknown.identifiability` -- similarity measures between two spectra.
* :mod:`unknown.absorption` -- chromophores, Beer-Lambert absorbance,
  Kubelka-Munk reflectance, concentration recovery (linear & nonlinear), and
  SVD-based error prediction.
* :mod:`unknown.noise` -- pluggable measurement-noise models.
* :mod:`unknown.layered` -- depth-layered samples and surface-weighting bias.
"""

from __future__ import annotations

from unknown.absorption import (
    Chromophore,
    absorbance_from_reflectance,
    absorbance_from_transmittance,
    component_absorbances,
    condition_number,
    design_matrix,
    forward,
    identifiability_under_noise,
    pair_identifiability,
    predicted_parameter_std,
    recover_concentrations,
    recover_concentrations_nls,
    recover_concentrations_wls,
    reflectance,
    sensitivity_columns,
    total_absorbance,
    transmittance,
    validate_error_prediction,
)
from unknown.identifiability import Similarity, spectral_similarity
from unknown.layered import (
    depth_bias_under_noise,
    effective_concentrations,
    sampling_depth,
    surface_weight,
)
from unknown.lineshapes import add_peak, gaussian, lorentzian, pseudo_voigt, voigt
from unknown.noise import (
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
    "identifiability_under_noise",
    "predicted_parameter_std",
    "validate_error_prediction",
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
]
