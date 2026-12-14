"""Backward-compatible import path for the absorption toolkit.

The code that lived here is now split by concern:

* :mod:`spectral_identifiability.forward_model` -- chromophores, Beer-Lambert
  absorbance, Kubelka-Munk reflectance, the design matrix and Jacobian;
* :mod:`spectral_identifiability.estimators` -- linear / weighted / nonlinear
  least-squares concentration recovery;
* :mod:`spectral_identifiability.error_bounds` -- SVD error prediction, Fisher
  information and Cramer-Rao bounds;
* :mod:`spectral_identifiability.monte_carlo` -- noise experiments that check
  those predictions;
* :mod:`spectral_identifiability.identifiability` -- sensitivity-column
  similarity and condition number.

Every name that ``spectral_identifiability.absorption`` exported before is still
importable from here.
"""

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
from spectral_identifiability.identifiability import condition_number, pair_identifiability
from spectral_identifiability.monte_carlo import (
    identifiability_under_noise,
    validate_cramer_rao,
    validate_error_prediction,
)

__all__ = [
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
    "recover_concentrations_wls",
    "recover_concentrations_nls",
    "recover_concentrations_nwls",
    "cramer_rao_bound_noise",
    "jacobian",
    "fisher_information",
    "cramer_rao_bound",
    "validate_cramer_rao",
    "fisher_information_combined",
    "cramer_rao_bound_combined",
    "recover_concentrations_joint",
    "predicted_parameter_std",
    "validate_error_prediction",
    "recover_concentrations",
    "identifiability_under_noise",
]
