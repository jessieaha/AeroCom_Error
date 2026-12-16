"""ATom aircraft profiles for the dashboard (page /atom).  [2026-12-16]

Everything comes from four small parquet/JSON tables that are read once and kept in memory (about 3 MB). No NetCDF is
opened, so these endpoints do not need the data lock. Knows nothing about HTTP.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import regions as reg

ROOT = Path(__file__).resolve().parent.parent
ATOM_DIR = ROOT / "Data" / "ATom"
POLYGON_DIR = ROOT / "Data" / "cache" / "dashboard" / "polygons"
CAMPAIGNS = {"ATom-1": "2016-07/2016-08", "ATom-2": "2017-01/2017-02", "ATom-3": "2017-09/2017-10", "ATom-4": "2018-04/2018-05"}
CORRIDORS = ("ATOM_PAC_S", "ATOM_PAC_N", "ATOM_ATL_S", "ATOM_ATL_N")
SEA_SALT_BOXES = ("SAO_SOND", "SPO_DJF", "SIO_DJF", "SSPO_AMJ", "STPO_AMJ", "STPO_W_AMJ")
MAP_COLUMNS = ("AOD", "AOD_SS", "B_SS", "sconc", "RH_ss", "AE", "f_SS", "MEC_SS")
MIN_MODEL_PROFILES = 3
N_BOOTSTRAP = 1000


class UnknownRegionError(ValueError):
    """The region name is not one of the ATom page."""


@lru_cache(maxsize=1)
def profiles() -> pd.DataFrame:
    """One row per profile with burden in mg m-2 and the campaign name."""
    frame = pd.read_parquet(ATOM_DIR / "atom_profile_columns.parquet")
    year = pd.to_datetime(frame["time"]).dt.year
    later = pd.to_datetime(frame["time"]).dt.month >= 7
    frame["campaign"] = np.select([year == 2016, (year == 2017) & ~later, year == 2017], ["ATom-1", "ATom-2", "ATom-3"], "ATom-4")
    frame["B_SS"] = frame["B_SS"] * 1e3
    with np.errstate(divide="ignore", invalid="ignore"):
        frame["AE"] = -np.log(frame["AOD"] / frame["AOD870"]) / np.log(550 / 870)
        frame["f_SS"] = frame["AOD_SS"] / frame["AOD"]
        frame["MEC_SS"] = frame["AOD_SS"] / frame["B_SS"] * 1e3
    return frame.replace([np.inf, -np.inf], np.nan)


@lru_cache(maxsize=1)
def layers() -> pd.DataFrame:
    return pd.read_parquet(ATOM_DIR / "atom_profile_layers.parquet")


@lru_cache(maxsize=1)
def models() -> pd.DataFrame:
    """AeroCom models at the profile positions and months (95 profiles, ocean 62-8 S)."""
    return pd.read_parquet(ATOM_DIR / "aerocom_at_atom.parquet", columns=["model", "p", "od550aer", "od550ss", "loadss"])


@lru_cache(maxsize=16)
def corridor_ring(name: str) -> list[list[float]]:
    return json.loads((POLYGON_DIR / f"{name}.json").read_text())["ring"]


def _clean(value: float) -> float | None:
    return float(f"{value:.4g}") if value is not None and math.isfinite(value) else None


def _mask(frame: pd.DataFrame, campaigns: list[str], region: str, ocean_only: bool) -> np.ndarray:
    keep = frame["full"].to_numpy(copy=True)
    if campaigns:
        keep &= frame["campaign"].isin(campaigns).to_numpy()
    if ocean_only:
        keep &= frame["ocean"].to_numpy()
    if region == "all":
        return keep
    lon, lat = frame["lon"].to_numpy(), frame["lat"].to_numpy()
    if region in CORRIDORS:
        return keep & reg.ring_contains(lon, lat, corridor_ring(region))
    if region in SEA_SALT_BOXES:
        return keep & reg.points_in_region(lon, lat, region)
    raise UnknownRegionError(f"unknown region {region!r}")


def options() -> dict:
    boxes = [{"name": n, "ring": corridor_ring(n)} for n in CORRIDORS]
    for name in SEA_SALT_BOXES:
        (west, east), (south, north) = reg.REGIONS[name]["lon_range"], reg.REGIONS[name]["lat_range"]
        boxes.append({"name": name, "ring": [[west, south], [east, south], [east, north], [west, north]]})
    return {"campaigns": CAMPAIGNS, "regions": boxes, "columns": list(MAP_COLUMNS)}


def points() -> list[dict]:
    """All profiles for the map. Profiles without a usable column keep their position only."""
    frame = profiles()
    rows = []
    for row in frame.itertuples():
        values = {c: _clean(getattr(row, c)) if row.full else None for c in MAP_COLUMNS}
        rows.append({"p": int(row.Index), "time": f"{row.time:%Y-%m-%d %H:%M}", "lat": round(row.lat, 3), "lon": round((row.lon + 180) % 360 - 180, 3),
                     "campaign": row.campaign, "usable": bool(row.full), "ocean": bool(row.ocean), **values})
    return rows


def _vertical(index: pd.Index) -> list[dict]:
    part = layers().loc[layers()["p"].isin(index)]
    grouped = part.groupby("alt")
    quantiles = grouped["ss_mass"].quantile([0.25, 0.5, 0.75]).unstack()
    means = grouped[["ss_mass", "rh", "ext", "ext_ss"]].mean()
    return [{"alt": float(alt), "n": int(grouped["ss_mass"].count()[alt]), "ss_p25": _clean(quantiles.loc[alt, 0.25]), "ss_p50": _clean(quantiles.loc[alt, 0.5]),
             "ss_p75": _clean(quantiles.loc[alt, 0.75]), **{k: _clean(means.loc[alt, k]) for k in means}} for alt in means.index]


def profile(p: int) -> dict:
    """One profile by its number."""
    frame = profiles()
    if p not in frame.index:
        raise KeyError(f"no ATom profile {p}")
    row = frame.loc[p]
    return {"p": p, "time": f"{row.time:%Y-%m-%d %H:%M}", "campaign": row.campaign, "lat": round(float(row.lat), 2), "lon": round(float(row.lon), 2),
            "layers": _vertical(pd.Index([p]))}


def selection(campaigns: list[str], region: str, ocean_only: bool) -> dict:
    """Means, ratios with 95 % range over flight days, mean profile, and the models at the same profiles."""
    frame = profiles()
    part = frame.loc[_mask(frame, campaigns, region, ocean_only)]
    result: dict = {"n": len(part), "flight_days": int(part["date"].nunique()), "stats": {}, "layers": [], "models": []}
    if part.empty:
        return result
    days = part.groupby("date")[["AOD", "AOD870", "AOD_SS", "B_SS"]].agg(["sum"]).droplevel(1, axis=1).to_numpy()
    size = part.groupby("date").size().to_numpy()
    draw = np.random.default_rng(0).integers(0, len(days), (N_BOOTSTRAP, len(days)))
    sums, count = np.vstack([days.sum(0), days[draw].sum(1)]), np.concatenate([[size.sum()], size[draw].sum(1)])
    values = {"AOD": sums[:, 0] / count, "AOD_SS": sums[:, 2] / count, "B_SS": sums[:, 3] / count, "f_SS": sums[:, 2] / sums[:, 0],
              "MEC_SS": sums[:, 2] / sums[:, 3] * 1e3, "AE": -np.log(sums[:, 0] / sums[:, 1]) / np.log(550 / 870)}
    for name, v in values.items():
        enough = len(days) >= 3
        low, high = np.nanpercentile(v[1:], [2.5, 97.5]) if enough else (np.nan, np.nan)
        result["stats"][name] = {"value": _clean(v[0]), "low": _clean(low), "high": _clean(high)}
    result["layers"] = _vertical(part.index)
    at = models().loc[models()["p"].isin(part.index)].dropna()
    for name, g in at.groupby("model"):
        share = g["od550ss"].sum() / g["od550aer"].sum()
        if len(g) < MIN_MODEL_PROFILES or share < 0.1:     # same reporting check as py/atom_marine.py
            continue
        seen = part.loc[g["p"]]
        result["models"].append({"model": name, "n": len(g), "AOD": _clean(g["od550aer"].mean()), "B_SS": _clean(g["loadss"].mean() * 1e6), "f_SS": _clean(share),
                                 "MEC_SS": _clean(g["od550ss"].sum() / g["loadss"].sum() / 1e3), "B_ratio": _clean(g["loadss"].mean() * 1e6 / seen["B_SS"].mean())})
    result["models"].sort(key=lambda m: m["B_SS"])
    result["model_profiles"] = int(at["p"].nunique())
    return result
