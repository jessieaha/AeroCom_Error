"""Harmonized (homogenized) satellite values for the sea-salt chain.  [2026-12-16]

A satellite sees a box only where and when it retrieves. py/obs_homogenize.py fits, over the
members of an ensemble, sampled mean = a * full mean + b, so full mean = (raw - b) / a.

Which fit is used
  SPEXone  AOD and AE_550_865 from pd2024 (251 members, r2 >= 0.97), also for icon2025,
           which has no fit of its own.
  POLDER   AOD from pd2010 (221 members, r2 >= 0.98) for pd2010 and AeroCom. The fits over the
           5-14 AeroCom models are not used (r2 0.04-0.96).
  POLDER   AE_440_550 from pd2010 (r2 >= 0.958 in the study boxes; ATOM_PAC_S has 0.93 and stays raw).
           With the earlier pair AE_550_870 it stayed raw: pd2010 has no 870 nm output.
Caveat: a and b carry the spatial pattern of the ensemble they were fitted on.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

import ae_pair as ap

ROOT = Path(__file__).resolve().parents[1]
REGIONAL = ROOT / "Data" / "PPE_regional" / "obs_regional.parquet"
POLYGONS = ROOT / "Data" / "cache" / "dashboard" / "polygons"
FIT_FROM = {"SPEXone": "pd2024", "POLDER": "pd2010"}
# AE_PAIR = {"SPEXone": "AE_550_865", "POLDER": "AE_550_870"}  # [2026-12-16, old] now ae_pair.sat_var
MIN_R2 = 0.95


@lru_cache(maxsize=1)
def coefficients() -> pd.DataFrame:
    """a and b per (region, obs, quantity); fits with r2 below MIN_R2 are dropped."""
    files = [REGIONAL, *sorted(POLYGONS.glob("ATOM_*_obs.parquet"))]
    t = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    parts = []
    for obs, fit_set in FIT_FROM.items():
        for quantity, var in (("AOD", "AOD"), ("AE", ap.sat_var(obs))):
            k = (t["ppe_id"] == fit_set) & (t["variable"] == var) & (t["r2"] >= MIN_R2)
            parts.append(t.loc[k, ["region", "a", "b", "r2"]].assign(obs=obs, quantity=quantity))
    out = pd.concat(parts, ignore_index=True)
    return out.drop_duplicates(["region", "obs", "quantity"]).set_index(["region", "obs", "quantity"])


def harmonize(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``frame`` (columns region, obs, AOD, AE) with harmonized AOD and AE.

    The raw values stay in AOD_raw and AE_raw. A value without a usable fit is left as it is.
    """
    c = coefficients()
    out = frame.copy()
    for q in ("AOD", "AE"):
        key = pd.MultiIndex.from_arrays([out["region"], out["obs"], [q] * len(out)])
        fit = c.reindex(key)
        a, b = fit["a"].fillna(1.0).to_numpy(), fit["b"].fillna(0.0).to_numpy()
        out[f"{q}_raw"] = out[q]
        out[q] = (out[q].to_numpy() - b) / a
    return out
