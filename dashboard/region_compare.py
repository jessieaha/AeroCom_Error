"""One-region model-vs-observation comparison for the interactive /compare page.

[2026-11-23] Data for three linked charts, drawn in the browser with hover:

* heatmap  rows = variables, columns = each PPE ensemble (median of members)
           and every AeroCom model individually; cell = relative bias against
           the paired observation (homogenised when the fit is valid, else raw)
* monthly  per variable: PPE median and 16-84 % band per calendar month, each
           AeroCom model as its own line, monthly observations (raw)
* scatter  per variable: monthly observation (x) vs monthly model (y)

Pairings as everywhere else: pd2024 / icon2025 with SPEXone, pd2010 / AeroCom
with POLDER-GRASP 2010, precipitation with GPCP V3.3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import PPE_set as cfg
import ppe_io
import regions as reg
from dashboard import obsplots as op
from dashboard.polygons import monthly_path, read_polygon, slugify

ROOT = cfg.PROJECT_ROOT
# [2026-11-24 storage, old] AEROCOM_MONTHLY = ROOT / "tables" / "aerocom_regional_monthly.parquet"
AEROCOM_MONTHLY = ROOT / "Data" / "tables" / "aerocom_regional_monthly.parquet"
OBS_MONTHLY = cfg.REGIONAL_DIR / "obs_monthly.parquet"
PPE_SOURCES = ("pd2024", "icon2025", "pd2010")
NAME = {"pd2024": "ECHAM 2024-25", "icon2025": "ICON 2024-25", "pd2010": "ECHAM 2010", "AeroCom": "AeroCom 2010"}


def _variables(ae_pair: str, precip_col: str) -> List[dict]:
    """(key, label, model column, obs variable in obs_regional / obs_monthly)."""
    return [
        dict(key="AOD", label="AOD 550 nm", model_col="od550aer", obs_var="AOD", obs_monthly="AOD"),
        dict(key="AAOD", label="AAOD 550 nm", model_col="abs550aer", obs_var="AAOD", obs_monthly="AAOD"),
        dict(key="SSA", label="SSA 550 nm", model_col="SSA", obs_var="SSA", obs_monthly="SSA"),
        dict(key="AE", label=op.AE_PAIRS[ae_pair][0], model_col=ae_pair,
             obs_var=op.AE_PAIRS[ae_pair][1], obs_monthly=op.AE_PAIRS[ae_pair][1]),
        dict(key="Pr", label="Precipitation [mm/day]", model_col=precip_col, obs_var="precip", obs_monthly="precip"),
    ]


def _f(x) -> Optional[float]:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _monthly_frames(region: str):
    """(model monthly rows incl. AeroCom, obs monthly rows) for one region."""
    drawn = op._drawn(region)
    if drawn:
        slug = slugify(region)
        mod = pd.read_parquet(monthly_path(slug))
        p = monthly_path(slug).with_name(f"{slug}_obs_monthly.parquet")
        obs = pd.read_parquet(p) if p.is_file() else pd.DataFrame()
    else:
        parts = []
        for path in (cfg.REGIONAL_MONTHLY, cfg.REGIONAL_DIR / "icon2025_regional_monthly.parquet", AEROCOM_MONTHLY):
            if path.is_file():
                t = pd.read_parquet(path)
                t = t.loc[t["region"] == region]
                if path == AEROCOM_MONTHLY:
                    t = t.assign(ppe_id="AeroCom")
                parts.append(t)
        mod = pd.concat(parts, ignore_index=True, sort=False) if parts else pd.DataFrame()
        obs = pd.read_parquet(OBS_MONTHLY) if OBS_MONTHLY.is_file() else pd.DataFrame()
        if not obs.empty:
            obs = obs.loc[obs["region"] == region]
    if not mod.empty:
        mod = ppe_io.add_lifetime_drivers(ppe_io.add_budget_columns(mod))  # precip_acc etc.
        mod["month"] = pd.to_datetime(mod["time"]).dt.month
        mod["model"] = mod["model"].astype(str)
    return mod, obs


def payload(region: str, ae_pair: str = "AE_440_550", precip_col: str = "precip_acc") -> dict:
    if ae_pair not in op.AE_PAIRS:
        raise ValueError(f"AE pair must be one of {list(op.AE_PAIRS)}")
    if precip_col not in op.PRECIP_COLS:
        raise ValueError(f"precip must be one of {list(op.PRECIP_COLS)}")
    seas, obs, _samp, notes = op.load_seasonal([region])
    if seas.empty:
        raise ValueError(f"no seasonal tables for {region}")
    cfg_r = reg.REGIONS.get(region, {})
    variables = _variables(ae_pair, precip_col)
    aero_models = sorted(seas.loc[seas["ppe_id"] == "AeroCom", "model"].astype(str).unique())
    numbers = {m: i for i, m in enumerate(aero_models, start=1)}

    # ---------------- heatmap
    columns = [dict(id=p, label=NAME[p], kind="ppe", obs=op.PAIR[p]) for p in PPE_SOURCES] + [
        dict(id=f"AeroCom:{m}", label=f"{numbers[m]}", name=m, kind="aerocom", obs="POLDER") for m in aero_models]
    cells = []
    for v in variables:
        for c in columns:
            pid = c["id"].split(":")[0]
            sub = seas.loc[(seas["ppe_id"] == pid) & (seas["region"] == region)]
            if c["kind"] == "aerocom":
                sub = sub.loc[sub["model"].astype(str) == c["name"]]
            vals = sub[v["model_col"]].to_numpy(float) if v["model_col"] in sub.columns else np.array([])
            vals = vals[np.isfinite(vals)]
            o = op._obs_value(obs, region, pid, v["obs_var"]) if v["obs_var"] else {"raw": np.nan, "homog": np.nan, "unc": np.nan, "obs": "", "method": ""}
            used = o["homog"] if np.isfinite(o["homog"]) else o["raw"]
            cell = dict(var=v["key"], col=c["id"], n=int(len(vals)), obs=o["obs"] or ("GPCP" if v["key"] == "Pr" else op.PAIR[pid]),
                        obs_raw=_f(o["raw"]), obs_homog=_f(o["homog"]), obs_unc=_f(o["unc"]),
                        obs_used="homogenised" if np.isfinite(o["homog"]) else ("raw" if np.isfinite(o["raw"]) else None),
                        method=o.get("method", ""))
            if len(vals):
                q = np.percentile(vals, [16, 50, 84])
                cell.update(value=_f(q[1]), q16=_f(q[0]), q84=_f(q[2]))
                if np.isfinite(used) and used != 0:
                    cell["bias_pct"] = _f(100.0 * (q[1] - used) / abs(used))
                    if np.isfinite(o["unc"]):
                        cell["within_pct"] = _f(100.0 * np.mean(np.abs(vals - used) <= o["unc"]))
            cells.append(cell)

    # ---------------- monthly + scatter data
    mod, obs_m = _monthly_frames(region)
    monthly = {}
    for v in variables:
        entry = {"ppe": {}, "aerocom": {}, "obs": {}}
        col = v["model_col"]
        if not mod.empty and col in mod.columns:
            for pid in PPE_SOURCES:
                sub = mod.loc[mod["ppe_id"] == pid]
                if sub.empty or sub[col].notna().sum() == 0:
                    continue
                g = sub.groupby("month")[col]
                q = g.quantile([0.16, 0.5, 0.84]).unstack()
                entry["ppe"][pid] = {int(m): [_f(q.loc[m, 0.16]), _f(q.loc[m, 0.5]), _f(q.loc[m, 0.84])] for m in q.index}
            sub = mod.loc[mod["ppe_id"] == "AeroCom"]
            for m_name, g in sub.groupby("model"):
                s = g.groupby("month")[col].mean()
                if s.notna().any():
                    entry["aerocom"][m_name] = {int(k): _f(x) for k, x in s.items()}
        if not obs_m.empty and v["obs_monthly"]:
            for pid in ("pd2024", "icon2025", "pd2010"):
                o = obs_m.loc[(obs_m["ppe_id"] == pid) & (obs_m["variable"] == v["obs_monthly"])]
                if not o.empty:
                    entry["obs"][pid] = {"obs": str(o["obs"].iloc[0]),
                                         "months": {int(r.month): [_f(r["mean"]), int(r["n"]), int(r.year)]
                                                    for _, r in o.iterrows()}}
        monthly[v["key"]] = entry
    if mod.empty:
        notes.append("no monthly tables for this region")
    if not AEROCOM_MONTHLY.is_file():
        notes.append("AeroCom monthly table not built yet (jobs/monthly_tables.sbatch)")
    if obs_m.empty:
        notes.append("monthly observation table not built yet")
    return dict(
        region=region, surface=cfg_r.get("surface_type", ""), season_months=list(cfg_r.get("season_months", [])),
        ae_pair=ae_pair, precip_col=precip_col, variables=[{k: v[k] for k in ("key", "label")} for v in variables],
        columns=columns, cells=cells, monthly=monthly, aerocom_numbers=numbers,
        names=NAME, notes=notes,
    )
