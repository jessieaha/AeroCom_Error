"""Wavelength pair of the Angstrom exponent in the sea-salt chain.  [2026-12-16]

SPEXone measures about 385-770 nm, so AE 550-865 nm rests on an extrapolated value. The chain therefore uses
AE 440-550 nm, which every instrument and model covers; ICON only has 440-670 nm. The photometer reference is
brought to the same pair. AE_PAIR=550-865 in the environment gives the earlier chain back, SS_OUT another folder.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("SS_OUT", ROOT / "figure" / "seasalt_constraint"))
PAIR = os.environ.get("AE_PAIR", "440-550")
# absolute error of the share relation (leave-one-out, mean of six boxes). 550-865: 0.07 from the 13 models that also
# report a fine mode; over all 19 models it is 0.10. 440-550: 0.13 over the 19 models the relation is fitted to.
_S_F = {"440-550": 0.13, "550-865": 0.07}
_SLOPE = {"440-550": 0.51, "550-865": 0.53}          # |d share / d AE| over AeroCom, for the stated uncertainty


def use(pair: str) -> None:
    global PAIR
    assert pair in _S_F, pair
    PAIR = pair


def new() -> bool:
    return PAIR == "440-550"


def s_f() -> float:
    return _S_F[PAIR]


def slope() -> float:
    return _SLOPE[PAIR]


def ang(a, b, la, lb):
    return -np.log(a / b) / np.log(la / lb)


def model(s: pd.DataFrame) -> pd.Series:
    """AE of a table of seasonal means, from the mean AODs; ICON from its archived exponent."""
    nan = pd.Series(np.nan, s.index)
    if new():
        ae = ang(s["od440aer"], s["od550aer"], 440, 550) if "od440aer" in s else nan
        fill = s.get("ANG_440nm_670nm_f", nan)
    else:
        a865 = ang(s["od550aer"], s.get("od865aer", nan), 550, 865)
        ae = a865.where(np.isfinite(a865), ang(s["od550aer"], s.get("od870aer", nan), 550, 870))
        fill = s.get("ANG_550nm_865nm_f", nan)
    return ae.where(np.isfinite(ae), fill)


def atom(p):
    """AE of ATom columns (profiles, or their sums)."""
    return ang(p.AOD440, p.AOD, 440, 550) if new() else ang(p.AOD, p.AOD870, 550, 870)


def sat_var(sat: str) -> str:
    return "AE_440_550" if new() else {"SPEXone": "AE_550_865", "POLDER": "AE_550_870"}[sat]


def second(sat: str) -> int:
    """The wavelength used next to 550 nm."""
    return 440 if new() else {"SPEXone": 865, "POLDER": 870}[sat]


# AE 440-550 from AE 440-870, fitted to the 95 ATom columns 62-8S (scatter 0.08). AERONET daily means with AOD440 > 0.2
# give values 0.05-0.06 lower for AE 0.3-0.9, which would change the share by 0.03.
ATOM_CONVERSION = (1.064, 0.106)


def photometer(t: pd.DataFrame, a440_870: pd.Series, direct: bool = False) -> pd.Series:
    """Reference AE of sun photometers at the pair of the chain.

    Default for 440-550: the well measured AE 440-870 converted with ATOM_CONVERSION. The direct value is too noisy over
    clean ocean: at AOD 0.05 an error of 0.015 dominates it, and ship days scatter by 0.6-0.8 around the converted value.
    ``direct=True`` (obs_validation.py, all sites and higher AOD) takes the measured spectrum instead."""
    if new() and not direct:
        return ATOM_CONVERSION[0] * a440_870 + ATOM_CONVERSION[1]
    return _direct(t, a440_870)


def _direct(t: pd.DataFrame, a440_870: pd.Series) -> pd.Series:
    """Reference AE. 440-550: quadratic fit of ln AOD against ln wavelength through 440, 500, 675 and 870 nm
    (a straight 440-500 slope would carry the full 0.01 AOD noise), evaluated at 440 and 550 nm."""
    if not new():
        return a440_870
    lam = np.array([440.0, 500.0, 675.0, 870.0])
    Y = np.column_stack([np.log(t[f"AOD_{int(w)}nm"].where(lambda v: v > 0)) if f"AOD_{int(w)}nm" in t else np.full(len(t), np.nan) for w in lam])
    x, out, ok = np.log(lam / 550), np.full(len(t), np.nan), np.isfinite(Y)
    at = lambda w: np.array([1, np.log(w / 550), np.log(w / 550) ** 2])  # noqa: E731
    for pat in np.unique(ok, axis=0):
        if pat[0] and pat.sum() >= 3:
            k = (ok == pat).all(1)
            X = np.column_stack([np.ones(pat.sum()), x[pat], x[pat] ** 2])
            c = np.linalg.lstsq(X, Y[k][:, pat].T, rcond=None)[0]
            out[k] = -(at(440) - at(550)) @ c / np.log(440 / 550)
    return pd.Series(out, t.index)
