import numpy as np
from typing import Dict, Tuple, Optional
# ============================================================
# Compute catalytic activity descriptors from adsorption
# energy grids using thermodynamic scaling relations.
#
# Returns:
#   - COOH activity descriptor
#   - CO poisoning resistance descriptor
#   - HER selectivity descriptor
# ============================================================

def catalytic_objectives(
    grids: Dict[Tuple[str, str], np.ndarray],
    *,
    key_cooh=('COOH', 'ontop_COOH'),
    key_co=('CO', 'ontop'),
    key_h=('H', 'fcc'),
    T_COOH=1.0,
    T_CO=1.0,
    T_H=1.0,
    lambda_H=0.5,
    mask: Optional[np.ndarray] = None,
):

    deltaG_COOH_opt = 0.0
    deltaG_CO_opt   = -0.155  # Au
    deltaG_H_opt    = 0.0
    # Convert ads energy to Gibbs free energy using the ZPE correction
    Gcooh = grids[key_cooh] + 0.27
    Gco   = -grids[key_co] - 0.15
    Gh    = grids[key_h] + 0.13

    if mask is None:
        mask = np.ones_like(Gcooh, dtype=bool)
    m = mask.astype(bool)

    c_COOH = np.abs(Gcooh - deltaG_COOH_opt)
    c_CO   = np.abs(Gco - deltaG_CO_opt)
    c_H    = np.abs(Gh - deltaG_H_opt)

    r_COOH = np.exp(-c_COOH / T_COOH)
    r_CO   = np.exp(-c_CO / T_CO)
    r_HER  = lambda_H * np.exp(c_H/T_H)

    results = {
        "R_COOH": float(r_COOH[m].mean()),
        "R_CO":   float(r_CO[m].mean()),
        "R_HER":  float(r_HER[m].mean()),
        "G_COOH": float(Gcooh.mean()),
        "G_CO":   float(Gco.mean()),
        "G_HER":  float(Gh.mean()),
    }
    return results


# ============================================================
# Compute alloy price relative to Au reference
# from elemental composition.
# ============================================================
def composition_price(comps, elements):
    element_price = { 
      "Ag": 128.70,
      "Au": 11032.65,
      "Cu": 0.995,
      "Pd": 3698.27,
      "Pt": 4098.35}
    element_dict = dict(zip(elements, comps))
    return sum([element_price[_element]*element_dict[_element] for _element in elements])/element_price["Au"]/np.sum(comps)    