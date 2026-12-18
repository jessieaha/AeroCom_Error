"""Dry sea-salt mass for the IFS models.  [2026-12-17]

IFS expresses sea-salt emission, mass mixing ratio and particle radii at 80 % relative humidity (Remy et al. 2019, GMD 12, 4627,
Sect. 2.3 and Table 1); all other models report dry mass.

Used [2026-12-17]: the growth that IFS itself uses in its optics, CAMEO D1.6 (Tokaya and Segers 2024), Table 3, after Tang et al. (1997).
Sea salt is 0.503 below 40 % RH and 1 at 80 % RH. These numbers are RADIUS ratios: the report puts r(RH) in its mixing rule, and its sulfate
value of 1.485 at 80 % is the diameter growth of ammonium sulfate (the mass more than doubles). The mass ratio therefore is

    m80 / m_dry = (rho80 / rho_dry) / 0.503^3 = (1183 / 2165) / 0.1273 = 4.29      (rho80: Remy et al. 2019, Table 1)

which reproduces the factor of 4.3 that Remy et al. prescribe. Read as a mass ratio, 0.503 would give 1.99 and contradict both.
NaCl with a constant kappa of 1.28 gives 3.36 (used until 2026-12-17): Tang's solution data hold more water at 80 % than one kappa.

    kappa-Koehler (Petters and Kreidenweis 2007):  m / m_dry = 1 + (rho_w / rho_s) * kappa * RH / (1 - RH)

Burden, emission, dry, wet and total deposition and surface concentration get the same factor, so the lifetime and the removal rates
do not change. AOD does not change. MEC rises by the factor. The correction is made when a table is read; the stored files stay as
delivered. All three IFS versions are treated. For CY42R1 the case is weaker (its MEC is 2.3 as reported, inside the range of the
other models), so the sensitivity also lists it uncorrected.

Sensitivity runs: environment IFS_SS_FACTOR (a number; 1 = as reported) and IFS_SS_MODELS (regular expression).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

KAPPA_NACL, RHO_NACL, KAPPA_SS, RHO_SS, RH_IFS, FACTOR_REMY = 1.28, 2.165, 1.1, 2.17, 0.80, 4.3
RHO80 = 1.183                                    # g cm-3, IFS sea salt at 80 % RH (Remy et al. 2019, Table 1)
# CAMEO D1.6, Table 3: radius growth relative to the default mass mixing ratio (sea salt: 80 % RH; sulfate: dry)
RH_TAB = [0, 10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 95]
TABLE3 = {"sea salt": [.503, .503, .503, .503, .724, .782, .838, .905, 1, 1.072, 1.188, 1.447],
          "sulfate": [1, 1, 1, 1, 1.169, 1.22, 1.282, 1.363, 1.485, 1.581, 1.732, 2.085]}
MODELS = os.environ.get("IFS_SS_MODELS", "ECMWF-IFS")
MASS = ["loadss", "emiss", "dryss", "wetss", "depss", "sconcss", "loadss_mmr", "burden_SS", "emi_SS", "load_ss", "emi_ss", "dep_ss"]


def volume_growth(rh, kappa=KAPPA_NACL):
    """Wet / dry volume at relative humidity rh (0-1)."""
    return 1 + kappa * np.asarray(rh, float) / (1 - np.asarray(rh, float))


def mass_growth(rh, kappa=KAPPA_NACL, rho=RHO_NACL):
    """Wet / dry mass at relative humidity rh (0-1); rho = dry density [g cm-3]."""
    return 1 + (volume_growth(rh, kappa) - 1) / rho


def table3_radius(rh, species="sea salt"):
    """Radius relative to the default IFS state at relative humidity rh (0-1); linear between the tabulated points."""
    return np.interp(np.asarray(rh, float) * 100, RH_TAB, TABLE3[species])


def ifs_mass_growth(rho_dry=RHO_NACL, rho80=RHO80):
    """IFS sea-salt mass at 80 % RH / dry mass, from the radius growth of Table 3 and the IFS density at 80 % RH."""
    return rho80 / rho_dry * float(table3_radius(RH_IFS) / table3_radius(0.0)) ** 3


# FACTOR = float(os.environ.get("IFS_SS_FACTOR", mass_growth(RH_IFS)))      # [2026-12-17, old] constant kappa of NaCl, 3.36
FACTOR = float(os.environ.get("IFS_SS_FACTOR", ifs_mass_growth()))


def to_dry(t: pd.DataFrame, model: str = "model", factor: float | None = None) -> pd.DataFrame:
    """Copy of t with the sea-salt masses of the IFS rows as dry mass. A second call on the same table is refused."""
    if t.attrs.get("ifs_dry"):
        raise ValueError("IFS sea salt is already dry in this table")
    t, k = t.copy(), t[model].astype(str).str.contains(MODELS).to_numpy()
    for c in (c for c in MASS if c in t):
        t[c] = t[c].astype(float).where(~k, t[c].astype(float) / (FACTOR if factor is None else factor))
    t.attrs["ifs_dry"] = True
    return t


if __name__ == "__main__":
    for lab, v in (("CAMEO Table 3, radius (used)", ifs_mass_growth()), ("Table 3 read as mass", 1 / .503), ("NaCl, kappa 1.28", mass_growth(.8)), ("sea salt, kappa 1.1", mass_growth(.8, KAPPA_SS, RHO_SS)), ("Remy et al. 2019", FACTOR_REMY)):
        print(f"{lab:30s} wet / dry mass {v:.2f}")
    print("diameter growth NaCl", round(float(volume_growth(.8)) ** (1 / 3), 2), "| kappa that gives 4.3:", round((FACTOR_REMY - 1) * RHO_NACL * .2 / .8, 2))
