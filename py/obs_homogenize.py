"""Observation means and Zhong-style homogenisation for any set of regions.

[AUDIT 2026-11 Step 3] Shared by ``dashboard/aggregate_box.py`` (one drawn
polygon) and the pipeline (``python py/obs_homogenize.py`` for every
registry region -> ``Data/PPE_regional/obs_regional.parquet`` and
``obs_sampled.parquet``).

Pairings (period of the model run):
  pd2024, icon2025 -> SPEXone regridded (1 deg bins)
  pd2010, AeroCom  -> POLDER-GRASP 2010 (3-hourly collocation file)

Homogenisation (Zhong et al. 2022 SM Method 1; 2023 Methods): across members
or models, regress the value sampled at the observation pixels on the full
regional seasonal mean, sampled = a * regional + b, and map the observed mean
back: homogenized = (obs - b) / a.

Sampling used here:
  ECHAM PPEs: monthly-mean model fields at the obs pixels (``ppe_io.sample_at_obs``),
              only pixels where that obs variable is valid.
  AeroCom:    the model columns of the 3-hourly POLDER collocation file
              (16 models; closer to the papers' collocation).
  ICON:       none (native grid, no gridded ensemble; audit #25), raw obs only.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import PPE_set as cfg
import ppe_io
import regions as reg

log = logging.getLogger("obs_homogenize")

OBS_REGIONAL = cfg.REGIONAL_DIR / "obs_regional.parquet"
OBS_SAMPLED = cfg.REGIONAL_DIR / "obs_sampled.parquet"
OBS_MONTHLY = cfg.REGIONAL_DIR / "obs_monthly.parquet"  # [2026-11-23] monthly cycle
PAIRINGS = (("pd2024", "SPEXone"), ("icon2025", "SPEXone"), ("pd2010", "POLDER"), ("AeroCom", "POLDER"))
# Retrieval uncertainty used for the obs bands (Zhong 2022 SM2; Zhong 2023 Methods).
# (homogenised variable, obs column, model column in the seasonal table)
HOMOG_VARS = (
    ("AOD", "AOD_550", "od550aer"),
    ("AAOD", "AAOD_550", "abs550aer"),
    ("SSA", "SSA", "SSA"),
    ("AE_440_550", "AE_440_550", "AE_440_550"),
    ("AE_550_865", "AE_550_865", "AE_550_865"),
    ("AE_550_870", "AE_550_870", "AE_550_870"),  # POLDER and AeroCom only
)
OBS_UNCERTAINTY = {"AOD": ("rel", 0.10), "AAOD": ("rel", 0.27), "SSA": ("abs", 0.022),
                   "AE_440_550": ("abs", 0.22), "AE_550_865": ("abs", 0.22), "AE_550_870": ("abs", 0.22)}

_POLDER = {}


def _polder_cached() -> pd.DataFrame:
    if "df" not in _POLDER:
        _POLDER["df"] = ppe_io.load_polder()
    return _POLDER["df"]


def _aerocom_collocated_sampled(region: str, period, model_names: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """AeroCom values at POLDER pixels from the 3-hourly collocation file.

    Returns ``{variable: {model: cos-lat mean}}`` over rows of the region and
    season where the POLDER value of that variable passed the quality filter.
    """
    import pyarrow.parquet as pq

    names = pq.read_schema(ppe_io.POLDER_PATH).names
    obs = _polder_cached()
    sub = ppe_io.obs_in_region(obs, region, period)
    out: Dict[str, Dict[str, float]] = {}
    if sub.empty:
        return out
    cols_needed = [c for c in names if any(c.endswith("_" + m) for m in model_names)]
    if not cols_needed:
        return out
    model_tab = pd.read_parquet(ppe_io.POLDER_PATH, columns=cols_needed).loc[sub.index]
    w = np.cos(np.deg2rad(sub["latitude"].to_numpy(float)))
    for var, obs_col, _model_col in HOMOG_VARS:
        valid = sub[obs_col].notna().to_numpy() if obs_col in sub.columns else np.zeros(len(sub), bool)
        res = {}
        for m in model_names:
            a550 = model_tab.get(f"AOD_550_{m}")
            with np.errstate(divide="ignore", invalid="ignore"):
                if var == "AOD":
                    v = a550
                elif var == "AAOD":
                    v = model_tab.get(f"AAOD_550_{m}")
                elif var == "SSA":
                    ab = model_tab.get(f"AAOD_550_{m}")
                    v = None if ab is None or a550 is None else 1.0 - ab / a550
                elif var == "AE_440_550":
                    a440 = model_tab.get(f"AOD_440_{m}")
                    v = None if a440 is None or a550 is None else -np.log(a550 / a440) / np.log(550 / 440)
                elif var == "AE_550_870":
                    a870 = model_tab.get(f"AOD_870_{m}")
                    v = None if a870 is None or a550 is None else -np.log(a550 / a870) / np.log(550 / 870)
                else:  # POLDER has no 865 nm
                    v = None
            if v is None:
                continue
            vals = np.asarray(v, dtype=float)
            ok = valid & np.isfinite(vals)
            if ok.sum() >= 3:
                res[m] = float(np.average(vals[ok], weights=w[ok]))
        if res:
            out[var] = res
    return out


def build(region_names: Sequence[str], seasonal: pd.DataFrame,
          region_defs: Optional[Dict[str, dict]] = None) -> tuple:
    """Raw / homogenised obs rows and per-member sampled values.

    ``seasonal`` holds the seasonal model rows (columns ppe_id, model, region
    and the model columns of ``HOMOG_VARS``) for every source to pair.
    ``region_defs`` adds unregistered regions (a drawn polygon) to the registry.
    """
    if region_defs:
        reg.REGIONS.update(region_defs)  # obs_in_region / points_in_region read the registry
    obs_rows, sampled_rows = [], []
    cache = {}
    for pid, obs_name in PAIRINGS:
        if pid == "AeroCom":
            period = cfg.get_run("pd2010")["period"]
            key = ("POLDER", None)
        else:
            period = cfg.get_run(pid)["period"]
            key = (obs_name, tuple(ppe_io.ppe_year_months(pid)) if obs_name == "SPEXone" else None)
        if key not in cache:
            try:
                cache[key] = (ppe_io.load_spexone(list(key[1])) if obs_name == "SPEXone"
                              else _polder_cached())
            except Exception as exc:
                print(f"{obs_name} load failed: {exc}")
                cache[key] = pd.DataFrame()
        obs = cache[key]
        if obs.empty:
            continue
        for name in region_names:
            obs_rows_r, sampled_rows_r = _one_region(name, pid, obs_name, obs, period, seasonal)
            obs_rows.extend(obs_rows_r)
            sampled_rows.extend(sampled_rows_r)
        ppe_io.clear_gridded_cache()
    try:
        obs_rows.extend(gpcp_rows(region_names))
    except Exception as exc:  # GPCP is optional for the plots
        print(f"GPCP failed: {exc}")
    return pd.DataFrame(obs_rows), pd.DataFrame(sampled_rows)


# [AUDIT 2026-11 #30] Homogenisation divides by the fitted slope a. With
# AeroCom (12-14 models) some fits have R2 ~ 0.01 and a ~ 0.05, which turns
# POLDER AE 0.98 into 7.6. The homogenised value is only used when the slope is
# significantly positive (two-sided t-test, p < SLOPE_P_MAX); a, b, R2 and p are
# always written. ``ppe_io.homogenize`` (notebooks) is unchanged.
SLOPE_P_MAX = 0.05


def _slope_p(res: dict) -> float:
    from scipy import stats
    x, y = np.asarray(res.get("x", []), float), np.asarray(res.get("y", []), float)
    if len(x) < 4 or not np.isfinite(res.get("a", np.nan)):
        return np.nan
    fit = stats.linregress(x, y)
    return float(fit.pvalue)


def _one_region(name, pid, obs_name, obs, period, seasonal):
    obs_rows, sampled_rows = [], []
    if True:  # (indent kept from the single-region version)
        means = ppe_io.obs_region_means(obs, [name], period)[name]
        sub = ppe_io.obs_in_region(obs, name, period)
        seas = seasonal.loc[(seasonal["ppe_id"] == pid) & (seasonal["region"] == name)]
        if pid == "AeroCom":
            sampled_all = _aerocom_collocated_sampled(name, period, seas["model"].astype(str).tolist())
        for var, obs_col, model_col in HOMOG_VARS:
            raw = means.get(obs_col, np.nan)
            n_obs = int(sub[obs_col].notna().sum()) if obs_col in sub.columns else 0
            row = dict(region=name, ppe_id=pid, obs=obs_name, variable=var, obs_col=obs_col,
                       raw_mean=raw, n_obs=n_obs, homogenized=np.nan, a=np.nan, b=np.nan,
                       r2=np.nan, n_models=0, method="")
            if model_col not in seas.columns or not np.isfinite(raw):
                row["method"] = "no model column" if model_col not in seas.columns else "no obs"
                obs_rows.append(row)
                continue
            regional = pd.Series(seas[model_col].to_numpy(float), index=seas["model"].astype(str))
            if pid == "icon2025":
                # native grid: no gridded ensemble to sample (audit #25)
                row["method"] = "raw only (ICON native grid, no sampling)"
                obs_rows.append(row)
                for m, v in regional.items():
                    sampled_rows.append(dict(region=name, ppe_id=pid, obs=obs_name, variable=var,
                                             model=m, regional=v, sampled=np.nan, obs_raw=raw))
                continue
            if pid == "AeroCom":
                sampled = pd.Series(sampled_all.get(var, {}), dtype=float)
                method = "3-hourly POLDER collocation file"
            else:
                try:
                    sampled = ppe_io.sample_at_obs(pid, sub, var if var in ppe_io._SAMPLE_RECIPES else "AE")
                except Exception as exc:
                    print(f"{pid} {var} sampling failed: {exc}")
                    sampled = pd.Series(dtype=float)
                sampled.index = [str(i).split(":", 1)[-1] for i in sampled.index]
                method = "monthly-mean model at obs pixels"
            res = ppe_io.homogenize(regional, sampled, raw)
            p_slope = _slope_p(res)
            usable = (not res["skipped"]) and np.isfinite(p_slope) and p_slope < SLOPE_P_MAX and res["a"] > 0
            row.update(homogenized=res["homogenized"] if usable else np.nan,
                       a=res["a"], b=res["b"], r2=res["r2"], n_models=res["n_models"], p_slope=p_slope,
                       method=(method if usable else
                               f"{method}: too few pairs" if res["skipped"] else
                               f"{method}: slope not significant (p={p_slope:.2g}, a={res['a']:.3g}); raw used"))
            obs_rows.append(row)
            for m, v in regional.items():
                sampled_rows.append(dict(region=name, ppe_id=pid, obs=obs_name, variable=var, model=m,
                                         regional=v, sampled=float(sampled.get(m, np.nan)), obs_raw=raw))
    for row in obs_rows:
        kind, val = OBS_UNCERTAINTY.get(row["variable"], ("abs", np.nan))
        row["obs_unc"] = val * abs(row["raw_mean"]) if kind == "rel" else val
        row["period"] = f"{period[0]}..{period[1]}"
    return obs_rows, sampled_rows




# ---------------------------------------------------------------------------
# GPCP precipitation (observed Pr for the 1/tau = a*Pr + b*AE + c plane)
# ---------------------------------------------------------------------------
def gpcp_rows(region_names: Sequence[str]) -> List[dict]:
    """Seasonal GPCP V3.3 regional mean (mm/day) per region and pairing period.

    Same weights as the model tables (``weights_from_defs``: ring or box,
    Natural Earth land/sea, cos-lat). Only season months with a GPCP file are
    averaged; ``n_months`` / ``missing`` say which.
    """
    import ppe_precip_gpcp as gp
    import regional_aggregates as ra

    gdir = cfg.PROJECT_ROOT / "Data" / "Prec"
    rows = []
    for pid, _obs in PAIRINGS:
        run = cfg.get_run("pd2010" if pid == "AeroCom" else pid)
        da, missing_all = gp.load_gpcp_months(gdir, run["year_months"])
        if da is None:
            continue
        w = ra.weights_from_defs(da.isel(time=0, drop=True), {n: reg.REGIONS[n] for n in region_names})
        for name in region_names:
            months = set(reg.REGIONS[name]["season_months"])
            sel = [i for i, t in enumerate(pd.to_datetime(da.time.values)) if t.month in months]
            want = [f"{y}-{m:02d}" for y, m in run["year_months"] if m in months]
            miss = [k for k in want if k in missing_all]
            vals = []
            for i in sel:
                field = np.asarray(da.isel(time=i).transpose("lat", "lon").values, float)
                ww = np.asarray(w.sel(region=name).values, float)
                ok = np.isfinite(field) & (ww > 0)
                if ok.any():
                    vals.append(float((field[ok] * ww[ok]).sum() / ww[ok].sum()))
            rows.append(dict(region=name, ppe_id=pid, obs="GPCP", variable="precip", obs_col="precip",
                             raw_mean=float(np.mean(vals)) if vals else np.nan, n_obs=len(vals),
                             homogenized=np.nan, a=np.nan, b=np.nan, r2=np.nan, n_models=0,
                             method=f"GPCP V3.3 monthly; {len(vals)} season months"
                                    + (f"; missing {','.join(miss)}" if miss else ""),
                             obs_unc=0.09 * float(np.mean(vals)) if vals else np.nan,  # 9 % (Zhong 2022/2023)
                             period=f"{run['period'][0]}..{run['period'][1]}"))
    return rows


# ---------------------------------------------------------------------------
# Monthly regional obs means (calendar month within each pairing's period)
# ---------------------------------------------------------------------------
MONTHLY_COLS = ("AOD_550", "AAOD_550", "SSA", "AE_440_550", "AE_550_865", "AE_550_870")
MONTHLY_NAME = {"AOD_550": "AOD", "AAOD_550": "AAOD"}


def monthly_rows(region_names: Sequence[str], region_defs: Optional[Dict[str, dict]] = None) -> pd.DataFrame:
    """Raw (not homogenised) cos-lat weighted monthly means inside each region,
    all months of the pairing period (not only the season), plus GPCP.

    Columns: region, ppe_id (pairing), obs, year, month, variable, mean, n.
    """
    import ppe_precip_gpcp as gp
    import regional_aggregates as ra

    if region_defs:
        reg.REGIONS.update(region_defs)
    rows = []
    cache = {}
    for pid, obs_name in PAIRINGS:
        run = cfg.get_run("pd2010" if pid == "AeroCom" else pid)
        t0, t1 = pd.Timestamp(run["period"][0]), pd.Timestamp(run["period"][1]) + pd.Timedelta(days=1)
        key = (obs_name, tuple(run["year_months"]) if obs_name == "SPEXone" else None)
        if key not in cache:
            try:
                cache[key] = (ppe_io.load_spexone(list(key[1])) if obs_name == "SPEXone" else _polder_cached())
            except Exception as exc:
                print(f"{obs_name} load failed: {exc}")
                cache[key] = pd.DataFrame()
        obs = cache[key]
        if obs.empty:
            continue
        obs = obs.loc[(obs["date"] >= t0) & (obs["date"] < t1)]
        for name in region_names:
            inside = reg.points_in_region(obs["lon360"].to_numpy(), obs["latitude"].to_numpy(), name)
            sub = obs.loc[inside]
            for (y, m), g in sub.groupby([sub["date"].dt.year, sub["date"].dt.month]):
                for col in MONTHLY_COLS:
                    if col in g.columns:
                        rows.append(dict(region=name, ppe_id=pid, obs=obs_name, year=int(y), month=int(m),
                                         variable=MONTHLY_NAME.get(col, col), mean=ppe_io.weighted_mean(g, col),
                                         n=int(g[col].notna().sum())))
        # GPCP for the same period
        da, _missing = gp.load_gpcp_months(cfg.PROJECT_ROOT / "Data" / "Prec", run["year_months"])
        if da is not None:
            w = ra.weights_from_defs(da.isel(time=0, drop=True), {n: reg.REGIONS[n] for n in region_names})
            for i, t in enumerate(pd.to_datetime(da.time.values)):
                field = np.asarray(da.isel(time=i).transpose("lat", "lon").values, float)
                for name in region_names:
                    ww = np.asarray(w.sel(region=name).values, float)
                    ok = np.isfinite(field) & (ww > 0)
                    if ok.any():
                        rows.append(dict(region=name, ppe_id=pid, obs="GPCP", year=t.year, month=t.month,
                                         variable="precip", mean=float((field[ok] * ww[ok]).sum() / ww[ok].sum()),
                                         n=int(ok.sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pipeline entry: every registry region
# ---------------------------------------------------------------------------
def pipeline_seasonal() -> pd.DataFrame:
    """Seasonal model rows of all sources, from the pipeline tables."""
    frames = []
    for path in (cfg.REGIONAL_SEASONAL, cfg.REGIONAL_DIR / "icon2025_regional_seasonal.parquet",
                 # [2026-11-24 storage, old] cfg.PROJECT_ROOT / "tables" / "aerocom_regional_seasonal.parquet"):
                 cfg.PROJECT_ROOT / "Data" / "tables" / "aerocom_regional_seasonal.parquet"):
        if path.is_file():
            df = pd.read_parquet(path)
            if "ppe_id" not in df.columns:
                df["ppe_id"] = "AeroCom"
            frames.append(df)
        else:
            log.warning("missing %s", path)
    return pd.concat(frames, ignore_index=True, sort=False)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--regions", nargs="+", default=None,
                   help="default: every registry region except global")
    p.add_argument("--monthly-only", action="store_true", help="only write obs_monthly.parquet")
    args = p.parse_args(argv)
    names = args.regions or [n for n in reg.REGIONS if n != "global"]
    mon = monthly_rows(names)
    mon.to_parquet(OBS_MONTHLY, index=False)
    log.info("wrote %s (%d rows)", OBS_MONTHLY, len(mon))
    if args.monthly_only:
        return 0
    seasonal = pipeline_seasonal()
    obs_df, sampled_df = build(names, seasonal)
    obs_df.to_parquet(OBS_REGIONAL, index=False)
    sampled_df.to_parquet(OBS_SAMPLED, index=False)
    log.info("wrote %s (%d rows), %s (%d rows)", OBS_REGIONAL, len(obs_df), OBS_SAMPLED, len(sampled_df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
