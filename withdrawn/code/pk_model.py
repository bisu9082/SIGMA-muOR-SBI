"""
pk_model.py
===========
1-compartment pharmacokinetic (PK) model for opioid analgesics.

Provides time-varying drug concentration [L](t) to replace the constant-
concentration assumption in the original MOR desensitisation ODE model.

Dosing regimens
---------------
  IV bolus    : C(t) = (Dose / Vd) * exp(-ke * t)
  IV infusion : C(t) = (R0 / ke*Vd) * (1 - exp(-ke*t))  [steady-state infusion R0]
  Oral (1-cmp): C(t) = (F*D*ka / Vd*(ka-ke)) * (exp(-ke*t) - exp(-ka*t))
  Multiple-dose IV bolus: superposition of bolus doses at fixed intervals

References for PK parameters
-----------------------------
  Morphine    : Lotsch et al. (2002) Clin Pharmacokinet 41:31
  Fentanyl    : Mather (1983) Clin Pharmacokinet 8:422
  Sufentanil  : Bovill et al. (1984) Anesthesiology 61:502
  Oliceridine : FDA label (NDA 210730), 2020
  Oxycodone   : Poyhia et al. (1992) Br J Clin Pharmacol 33:617
  Hydromorphone: Parab et al. (1988) J Pain Symptom Manage 3:25
  Buprenorphine: Bullingham et al. (1982) Br J Clin Pharmacol 13:467
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Callable


# ---------------------------------------------------------------------------
# PK parameter library (human adult, 70 kg reference)
# ---------------------------------------------------------------------------

@dataclass
class PKParams:
    """1-compartment PK parameter set for a single compound."""
    name           : str
    t_half_h       : float          # elimination half-life [h]
    Vd_L_kg        : float          # volume of distribution [L/kg]
    bioavailability: float = 1.0    # F (oral/transdermal; 1.0 for IV)
    ka_h           : Optional[float] = None  # absorption rate [h⁻¹] (oral only)
    weight_kg      : float = 70.0   # body weight [kg]
    route          : str   = "iv"   # "iv_bolus" | "iv_infusion" | "oral"

    @property
    def ke(self) -> float:
        """Elimination rate constant [s⁻¹]."""
        return np.log(2) / (self.t_half_h * 3600)

    @property
    def Vd(self) -> float:
        """Volume of distribution [L]."""
        return self.Vd_L_kg * self.weight_kg


# Curated PK library (IV bolus unless noted)
PK_LIBRARY: dict[str, PKParams] = {
    "morphine": PKParams(
        name="morphine", t_half_h=2.0, Vd_L_kg=3.5, route="iv_bolus"
    ),
    "fentanyl": PKParams(
        name="fentanyl", t_half_h=3.5, Vd_L_kg=4.0, route="iv_bolus"
    ),
    "sufentanil": PKParams(
        name="sufentanil", t_half_h=2.5, Vd_L_kg=2.9, route="iv_bolus"
    ),
    "oliceridine": PKParams(
        name="oliceridine", t_half_h=1.3, Vd_L_kg=0.87, route="iv_bolus"
    ),
    "oxycodone": PKParams(
        name="oxycodone", t_half_h=3.5, Vd_L_kg=2.6,
        bioavailability=0.87, ka_h=1.5, route="oral"
    ),
    "hydromorphone": PKParams(
        name="hydromorphone", t_half_h=2.5, Vd_L_kg=4.0, route="iv_bolus"
    ),
    "buprenorphine": PKParams(
        name="buprenorphine", t_half_h=28.0, Vd_L_kg=2.8,
        bioavailability=0.52, ka_h=0.3, route="oral"
    ),
    "methadone": PKParams(
        name="methadone", t_half_h=24.0, Vd_L_kg=4.8,
        bioavailability=0.80, ka_h=0.5, route="oral"
    ),
    "cebranopadol": PKParams(
        name="cebranopadol", t_half_h=9.0, Vd_L_kg=3.2,
        bioavailability=0.65, ka_h=1.0, route="oral"
    ),
    # Lab compounds – no clinical PK; use constant [L]
    "damgo"     : None,
    "enkephalin": None,
    "herkinorin": None,
    "pzm21"     : None,
}


# ---------------------------------------------------------------------------
# Concentration-time functions
# ---------------------------------------------------------------------------

def make_L_constant(EC50_nM: float) -> Callable[[float], float]:
    """
    Returns a constant [L](t) = EC50_nM (original model assumption).
    Used for in vitro / lab compounds without clinical PK data.
    """
    def L_func(t):
        return EC50_nM
    return L_func


def make_L_iv_bolus(
    dose_mg: float,
    pk: PKParams,
    MW_g_mol: float,
) -> Callable[[float], float]:
    """
    Single IV bolus dosing.

    C(t) = (Dose_nmol / Vd_L) * exp(-ke * t)   [nM]

    Parameters
    ----------
    dose_mg   : dose in mg
    pk        : PKParams object
    MW_g_mol  : molecular weight [g/mol]
    """
    dose_nmol = (dose_mg / MW_g_mol) * 1e9   # mg → nmol
    C0_nM     = dose_nmol / pk.Vd             # [nM]
    ke        = pk.ke                         # [s⁻¹]

    def L_func(t):
        return C0_nM * np.exp(-ke * float(t))
    return L_func


def make_L_iv_infusion(
    rate_mg_h: float,
    pk: PKParams,
    MW_g_mol: float,
) -> Callable[[float], float]:
    """
    Constant-rate IV infusion.

    C(t) = (R0_nM_s / ke) * (1 - exp(-ke * t))
    """
    rate_nmol_s = (rate_mg_h / MW_g_mol) * 1e9 / 3600
    R0_nM_s     = rate_nmol_s / pk.Vd
    ke          = pk.ke

    def L_func(t):
        return (R0_nM_s / ke) * (1.0 - np.exp(-ke * float(t)))
    return L_func


def make_L_oral(
    dose_mg: float,
    pk: PKParams,
    MW_g_mol: float,
) -> Callable[[float], float]:
    """
    Single oral dose – 1-compartment first-order absorption.

    C(t) = (F * D_nmol * ka) / (Vd * (ka - ke)) * (exp(-ke*t) - exp(-ka*t))
    """
    if pk.ka_h is None:
        raise ValueError(f"ka_h not defined for {pk.name}")

    D_nmol = (dose_mg / MW_g_mol) * 1e9
    ka     = pk.ka_h / 3600   # [s⁻¹]
    ke     = pk.ke
    F      = pk.bioavailability

    if abs(ka - ke) < 1e-12:
        ka += 1e-10   # avoid division by zero (flip-flop edge case)

    A = (F * D_nmol * ka) / (pk.Vd * (ka - ke))

    def L_func(t):
        t = float(t)
        return A * (np.exp(-ke * t) - np.exp(-ka * t))
    return L_func


def make_L_multiple_dose_iv(
    dose_mg: float,
    pk: PKParams,
    MW_g_mol: float,
    interval_h: float = 4.0,
    n_doses: int = 18,          # 72h / 4h = 18 doses
) -> Callable[[float], float]:
    """
    Multiple IV bolus doses (superposition principle).

    interval_h : dosing interval [h]
    n_doses    : total number of doses
    """
    dose_nmol = (dose_mg / MW_g_mol) * 1e9
    C0        = dose_nmol / pk.Vd    # [nM] per dose
    ke        = pk.ke
    interval_s = interval_h * 3600
    dose_times = np.arange(n_doses) * interval_s   # [s]

    def L_func(t):
        t = float(t)
        total = 0.0
        for td in dose_times:
            if t >= td:
                total += C0 * np.exp(-ke * (t - td))
        return total
    return L_func


# ---------------------------------------------------------------------------
# Factory: build L_func from compound name + dosing spec
# ---------------------------------------------------------------------------

# Molecular weights [g/mol] for key opioids
MW_LIBRARY: dict[str, float] = {
    "morphine"     : 285.34,
    "fentanyl"     : 336.47,
    "sufentanil"   : 386.55,
    "oliceridine"  : 398.50,
    "oxycodone"    : 315.37,
    "hydromorphone": 285.34,
    "buprenorphine": 467.64,
    "methadone"    : 309.45,
    "cebranopadol" : 414.54,
    # Lab compounds – no MW needed for constant [L]
    "damgo"        : 514.62,
    "enkephalin"   : 555.62,
    "herkinorin"   : 578.66,
    "pzm21"        : 426.58,
}


def build_L_func(
    compound_name : str,
    EC50_G_nM     : float,
    dose_mg       : Optional[float] = None,
    regimen       : str = "constant",
    interval_h    : float = 4.0,
    n_doses       : int   = 18,
    rate_mg_h     : Optional[float] = None,
) -> Callable[[float], float]:
    """
    Convenience factory for building [L](t) functions.

    Parameters
    ----------
    compound_name : str    key in PK_LIBRARY
    EC50_G_nM     : float  fallback concentration (constant regimen)
    dose_mg       : float  dose in mg (required for non-constant regimens)
    regimen       : str    "constant" | "iv_bolus" | "iv_multi" | "iv_infusion" | "oral"
    interval_h    : float  dosing interval for multi-dose [h]
    n_doses       : int    number of doses for multi-dose
    rate_mg_h     : float  infusion rate [mg/h] for iv_infusion regimen

    Returns
    -------
    L_func : callable  L_func(t) → [L] in nM
    """
    name = compound_name.lower()

    if regimen == "constant" or PK_LIBRARY.get(name) is None:
        return make_L_constant(EC50_G_nM)

    pk = PK_LIBRARY[name]
    MW = MW_LIBRARY.get(name, 300.0)

    if regimen == "iv_bolus":
        return make_L_iv_bolus(dose_mg, pk, MW)
    elif regimen == "iv_multi":
        return make_L_multiple_dose_iv(dose_mg, pk, MW, interval_h, n_doses)
    elif regimen == "iv_infusion":
        return make_L_iv_infusion(rate_mg_h, pk, MW)
    elif regimen == "oral":
        return make_L_oral(dose_mg, pk, MW)
    else:
        raise ValueError(f"Unknown regimen: {regimen}")
