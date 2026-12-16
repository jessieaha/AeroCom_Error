"""Full regional aggregate for one drawn polygon.

[AUDIT 2026-11 Step 3] Rewritten so a drawn region goes through the same code
as the registry boxes in ``py/``:

* ECHAM pd2024 / pd2010: ``regional_aggregates.weights_from_defs`` (polygon
  ring + Natural Earth land/sea + cos-lat area) and ``regional_columns``
  (quality filter, per-cell MEC/MAC/SSA/AE).
* ICON-HAM icon2025: ``icon_regional._one_member`` (native R2B4 cells,
  spherical-triangle areas, ``_ratios``, precip in mm/day), last 12 months.
* AeroCom AP3 2010: ``regional_aggregates.build_aerocom_monthly``.
* Seasons: ``regional_aggregates.seasonal_from_monthly`` with the polygon's
  ``season_months``.
* Observations: SPEXone (paired with pd2024, icon2025) and POLDER-GRASP
  (paired with pd2010, AeroCom) through ``ppe_io``; homogenised as in Zhong
  et al. 2022 SM1 (sampled = a * regional + b across members; (obs - b) / a).

Outputs in ``dashboard/cache/polygons/``: ``{slug}_monthly.parquet``,
``{slug}_seasonal.parquet``, ``{slug}_obs.parquet``, ``{slug}_sampled.parquet``.
The original module is kept, commented out, at the end of this file.
"""

from __future__ import annotations

import json
import os
import pickle
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import polars as pl

import PPE_set as cfg
import ppe_io
import regions as reg
import regional_aggregates as ra
from regional_aggregates import ens_label, regional_columns

from dashboard import nc_reader
from dashboard.polygons import (monthly_path, obs_path, read_polygon, sampled_path,
                                seasonal_path, status_path)

ECHAM = ("pd2024", "pd2010")
ALL_SOURCES = ("pd2024", "pd2010", "icon2025", "aerocom")


def _write_status(slug: str, **fields) -> None:
    path = status_path(slug)
    current = {}
    if path.is_file():
        current = json.loads(path.read_text())
    current.update(fields)
    path.write_text(json.dumps(current, indent=2, default=str))


def region_def(spec: dict) -> Dict[str, dict]:
    """``{name: definition}`` in the ``regions.REGIONS`` layout, with the ring."""
    b = reg.ring_bounds(spec["ring"])
    return {spec["name"]: dict(
        surface_type=spec.get("surface_type", "all"),
        lon_range=(b["lon0"], b["lon1"]),
        lat_range=(b["lat0"], b["lat1"]),
        season_months=tuple(spec.get("season_months") or range(1, 13)),
        edge_weighted=False,
        species=tuple(spec.get("species") or ("bb", "ss", "du", "total", "marine")),
        role="source",
        ring=spec["ring"],
        origin="dashboard",
        unregistered=True,  # tables live in dashboard/cache/polygons, not the pipeline tables
        color="#ff00aa",
        note="drawn polygon",
    )}


def _frame_from_columns(ppe_id: str, ens, times, columns: dict, region: str) -> pd.DataFrame:
    ens = np.asarray(ens).astype(int)
    times = pd.to_datetime(times)
    n_e, n_t = len(ens), len(times)
    e_i = np.repeat(np.arange(n_e), n_t)
    t_i = np.tile(np.arange(n_t), n_e)
    df = pd.DataFrame({
        "ppe_id": ppe_id,
        "ens": ens[e_i],
        "model": [ens_label(int(e)) for e in ens[e_i]],
        "experiment": "PD",  # same label as the pipeline tables
        "region": region,
        "time": times[t_i],
    })
    for name, arr in columns.items():
        df[name] = np.asarray(arr)[:, :, 0].reshape(-1).astype(np.float32)
    return df


def aggregate_echam(ppe_id: str, defs: Dict[str, dict]) -> pd.DataFrame:
    ds = nc_reader.open_available(ppe_id)  # burden scale applied in load_group_dataset
    try:
        template = ds["od550aer"].isel(ens=0, time=0, drop=True)
        weights = ra.weights_from_defs(template, defs)
        columns = regional_columns(ds, weights, quality="ppe")
        name = next(iter(defs))
        return _frame_from_columns(ppe_id, ds["ens"].values, ds["time"].values, columns, name)
    finally:
        ds.close()


def aggregate_icon(defs: Dict[str, dict], workers: int = 4) -> pd.DataFrame:
    """ICON through ``icon_regional._one_member`` with polygon cell weights."""
    import xarray as xr
    import icon_regional as ir

    root = ir._icon_root()
    # name, rcfg = next(iter(defs.items()))  # [2026-12-16, old] one polygon per pass over the files
    sample = root / "TAU_2D_550nm" / "ens_000_PD_TAU_2D_550nm.nc"
    with xr.open_dataset(sample) as ds:
        lon = np.degrees(np.asarray(ds["clon"].values, dtype=float)) % 360.0
        lat = np.degrees(np.asarray(ds["clat"].values, dtype=float))
        blo = np.asarray(ds["clon_bnds"].values, dtype=float)
        bla = np.asarray(ds["clat_bnds"].values, dtype=float)
        time = np.asarray(ds["time"].values)
    area = ir._spherical_excess(blo, bla)
    area = np.where(np.isfinite(area) & (area > 0), area, 0.0)
    weights, land = {}, None
    for name, rcfg in defs.items():  # [2026-12-16] all polygons in one pass
        mask = reg.ring_contains(lon, lat, rcfg["ring"])
        surface = rcfg.get("surface_type", "all")
        if surface in ("land", "ocean"):
            land = np.asarray(ir._land_mask(lon, lat), dtype=bool) if land is None else land
            mask &= land if surface == "land" else ~land
        weights[name] = np.where(mask, area, 0.0)
        if weights[name].sum() <= 0:
            raise ValueError(f"{name}: polygon holds no ICON cells for surface {surface}")
    # bundle = {  # [2026-12-16, old] month of the stamp; the stamp is the END of the mean, so every month was one late
    #     "weights": {name: weight},
    #     "months": np.array([int(t) // 100 % 100 for t in time], dtype=int),
    #     "years": np.array([int(t) // 10000 for t in time], dtype=int),
    # }
    years, months = ir.icon_year_month(time)  # [2026-12-16] same correction as py/icon_regional.py (2026-12-07)
    bundle = {"weights": weights, "months": months, "years": years}
    members = ir.member_ids(root)
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as handle:
        pickle.dump(bundle, handle, protocol=4)
        bundle_path = handle.name
    try:
        tasks = [(m, str(root), bundle_path) for m in members]
        rows: List[dict] = []
        if workers <= 1:
            for task in tasks:
                rows.extend(ir._one_member(task))
        else:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for part in pool.map(ir._one_member, tasks, chunksize=2):
                    rows.extend(part)
    finally:
        os.unlink(bundle_path)
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        raise RuntimeError("ICON produced no rows")
    return ir.keep_last_months(monthly, ir.ICON_N_MONTHS)


def aggregate_aerocom(defs: Dict[str, dict]) -> pd.DataFrame:
    return ra.build_aerocom_monthly(defs, quality="ppe")


# [AUDIT 2026-11] observation step lives in py/obs_homogenize.py (shared with the pipeline)
import obs_homogenize  # noqa: E402


def aggregate_obs(defs: Dict[str, dict], seasonal: pd.DataFrame) -> tuple:
    return obs_homogenize.build(list(defs), seasonal, region_defs=defs)


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    if "time" in work.columns:
        work["time"] = pd.to_datetime(work["time"]).astype("datetime64[ms]")
    pl.from_pandas(work).write_parquet(path)


def run(slug: str, sources: Sequence[str] = ALL_SOURCES, with_obs: bool = True) -> Path:
    spec = read_polygon(slug)
    defs = region_def(spec)
    name = spec["name"]
    bounds = nc_reader.polygon_bounds(spec["ring"])
    outs = dict(monthly=str(monthly_path(slug)), seasonal=str(seasonal_path(slug)),
                obs=str(obs_path(slug)), sampled=str(sampled_path(slug)))
    _write_status(slug, state="running", message="starting", sources=list(sources),
                  season_months=list(defs[name]["season_months"]),
                  lon_min=bounds["lon_min"], lon_max=bounds["lon_max"],
                  lat_min=bounds["lat_min"], lat_max=bounds["lat_max"], **outs)
    for k, v in outs.items():
        print(f"{k} -> {v}")
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    frames, errors = [], {}
    for src in sources:
        _write_status(slug, message=f"aggregating {src}")
        try:
            if src in ECHAM:
                frames.append(aggregate_echam(src, defs))
            elif src == "icon2025":
                frames.append(aggregate_icon(defs, workers=workers))
            elif src == "aerocom":
                frames.append(aggregate_aerocom(defs))
            else:
                raise KeyError(src)
        except Exception as exc:
            errors[src] = str(exc)
            print(f"{src} failed: {exc}")
    if not frames:
        _write_status(slug, state="failed", message="no source produced a table", errors=errors)
        raise RuntimeError("no source produced a table")
    monthly = pd.concat(frames, ignore_index=True, sort=False)
    seasonal = ra.seasonal_from_monthly(monthly, seasons={name: defs[name]["season_months"]})
    seasonal = ppe_io.add_budget_columns(seasonal)
    monthly = ppe_io.add_budget_columns(monthly)
    _write_parquet(monthly, Path(outs["monthly"]))
    _write_parquet(seasonal, Path(outs["seasonal"]))
    n_obs = 0
    if with_obs:
        _write_status(slug, message="observations and homogenisation")
        try:
            obs_df, sampled_df = aggregate_obs(defs, seasonal)
            _write_parquet(obs_df, Path(outs["obs"]))
            _write_parquet(sampled_df, Path(outs["sampled"]))
            # [2026-11-23] monthly obs for the /compare monthly cycle
            mon_obs = obs_homogenize.monthly_rows(list(defs), region_defs=defs)
            _write_parquet(mon_obs, Path(outs["monthly"]).with_name(f"{slug}_obs_monthly.parquet"))
            n_obs = len(obs_df)
        except Exception as exc:
            errors["obs"] = str(exc)
            print(f"obs failed: {exc}")
    counts = seasonal.groupby("ppe_id").size().to_dict()
    _write_status(slug, state="done", message="tables ready", errors=errors,
                  rows_per_source={str(k): int(v) for k, v in counts.items()},
                  n_rows_monthly=int(len(monthly)), n_rows=int(len(seasonal)), n_obs_rows=n_obs, **outs)
    print(f"done: {counts}; errors: {errors}")
    return Path(outs["seasonal"])


if __name__ == "__main__":
    import sys
    slug = sys.argv[1]
    srcs = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ALL_SOURCES
    try:
        run(slug, srcs)
    except Exception as exc:
        _write_status(slug, state="failed", message=str(exc))
        raise


# ===========================================================================
# [AUDIT 2026-11 Step 3, old] original module, kept for reference
# ===========================================================================
# """Full regional aggregate for one drawn polygon.
#
# ECHAM uses netCDF4 chunked reads into the same ``regional_columns`` path as
# the seasonal tables. ICON walks members one file at a time on the native grid.
# Results land in ``dashboard/cache/polygons`` as Polars-written parquet.
# """
#
# from __future__ import annotations
#
# import json
# from pathlib import Path
# from typing import Sequence
#
# import numpy as np
# import pandas as pd
# import polars as pl
#
# import ppe_io
# from regional_aggregates import ens_label, regional_columns
#
# from dashboard import data as D
# from dashboard import nc_reader
# from dashboard.polygons import monthly_path, polygon_path, read_polygon, seasonal_path, status_path
#
# ECHAM = ("pd2024", "pd2010")
#
#
# def _write_status(slug: str, **fields) -> None:
#     path = status_path(slug)
#     current = {}
#     if path.is_file():
#         current = json.loads(path.read_text())
#     current.update(fields)
#     path.write_text(json.dumps(current, indent=2))
#
#
# def _frame_from_columns(ppe_id: str, ens, times, columns: dict, region: str) -> pd.DataFrame:
#     ens = np.asarray(ens).astype(int)
#     times = pd.to_datetime(times)
#     n_e, n_t = len(ens), len(times)
#     e_i = np.repeat(np.arange(n_e), n_t)
#     t_i = np.tile(np.arange(n_t), n_e)
#     df = pd.DataFrame({
#         "ppe_id": ppe_id,
#         "ens": ens[e_i],
#         "model": [ens_label(int(e)) for e in ens[e_i]],
#         "experiment": ppe_id,
#         "region": region,
#         "time": times[t_i],
#     })
#     for name, arr in columns.items():
#         df[name] = np.asarray(arr)[:, :, 0].reshape(-1).astype(np.float32)
#     return df
#
#
# def aggregate_echam(ppe_id: str, spec: dict) -> pd.DataFrame:
#     ds = nc_reader.open_available(ppe_id)
#     try:
#         template = ds["od550aer"].isel(ens=0, time=0, drop=True)
#         weights = D.region_weights_polygon(template, spec["ring"], spec["surface_type"])
#         weights = weights.expand_dims(region=[spec["name"]])
#         columns = regional_columns(ds, weights, quality="ppe")
#         return _frame_from_columns(
#             ppe_id, ds["ens"].values, ds["time"].values, columns, spec["name"],
#         )
#     finally:
#         ds.close()
#
#
# def aggregate_icon(spec: dict) -> pd.DataFrame:
#     from dashboard import iconmap
#     import icon_regional as ir
#
#     root = iconmap._root()
#     members = iconmap.member_ids()
#     weights = iconmap._cell_weights(spec["ring"], spec["surface_type"])
#     icon_vars = [name for name in ir.EXTENSIVE if name in ir.ICON_VARS]
#     sample = ir._open_field(root, f"{members[0]:03d}", "TAU_2D_550nm")
#     if sample is None:
#         raise FileNotFoundError("ICON optical sample missing")
#     _, time = sample
#     months = [int(t) // 100 % 100 for t in time]
#     when = pd.to_datetime([f"{int(t):08d}" for t in time])
#     rows = []
#     for member in members:
#         row = {
#             "ppe_id": "icon2025",
#             "ens": member,
#             "model": str(member),
#             "experiment": "icon2025",
#             "region": spec["name"],
#         }
#         series = {}
#         for var in icon_vars:
#             folder = ir.ICON_VARS[var]
#             opened = ir._open_field(root, f"{member:03d}", folder)
#             if opened is None:
#                 series[var] = [np.nan] * len(when)
#                 continue
#             data, _ = opened
#             values = []
#             for i in range(data.shape[0]):
#                 mean, _std, _n = _wmean(data[i], weights)
#                 values.append(mean)
#             series[var] = values
#         for i, stamp in enumerate(when):
#             item = dict(row)
#             item["time"] = stamp
#             item["month"] = months[i]
#             for var, values in series.items():
#                 item[var] = values[i]
#             rows.append(item)
#     return pd.DataFrame(rows)
#
#
# def _wmean(values, weights) -> tuple:
#     from dashboard.annual import spatial_mean_std
#     return spatial_mean_std(values, weights)
#
#
# def _seasonal(monthly: pd.DataFrame) -> pd.DataFrame:
#     work = monthly.copy()
#     work["time"] = pd.to_datetime(work["time"])
#     value_cols = [c for c in work.columns if c not in
#                   ("ppe_id", "ens", "model", "experiment", "region", "time", "month")]
#     grouped = work.groupby(["ppe_id", "ens", "model", "experiment", "region"], sort=False)
#     out = grouped[value_cols].mean(numeric_only=True)
#     out["n_months"] = grouped.size()
#     return out.reset_index()
#
#
# def _write_parquet(df: pd.DataFrame, path: Path) -> None:
#     path.parent.mkdir(parents=True, exist_ok=True)
#     work = df.copy()
#     if "time" in work.columns:
#         work["time"] = pd.to_datetime(work["time"]).astype("datetime64[ms]")
#     pl.from_pandas(work).write_parquet(path)
#
#
# def run(slug: str, ppe_ids: Sequence[str] = ("pd2024", "pd2010", "icon2025")) -> Path:
#     spec = read_polygon(slug)
#     bounds = nc_reader.polygon_bounds(spec["ring"])
#     monthly_out = monthly_path(slug)
#     seasonal_out = seasonal_path(slug)
#     _write_status(
#         slug, state="running", message="starting", ppe_ids=list(ppe_ids),
#         lon_min=bounds["lon_min"], lon_max=bounds["lon_max"],
#         lat_min=bounds["lat_min"], lat_max=bounds["lat_max"],
#         monthly=str(monthly_out), seasonal=str(seasonal_out),
#     )
#     print(
#         f"polygon lon [{bounds['lon_min']:.3f}, {bounds['lon_max']:.3f}]  "
#         f"lat [{bounds['lat_min']:.3f}, {bounds['lat_max']:.3f}]"
#     )
#     print(f"monthly -> {monthly_out}")
#     print(f"seasonal -> {seasonal_out}")
#     frames = []
#     for ppe_id in ppe_ids:
#         _write_status(slug, state="running", message=f"aggregating {ppe_id}")
#         try:
#             if ppe_id == "icon2025":
#                 frames.append(aggregate_icon(spec))
#             elif ppe_id in ECHAM:
#                 frames.append(aggregate_echam(ppe_id, spec))
#             else:
#                 raise KeyError(ppe_id)
#         except Exception as exc:
#             _write_status(slug, state="running", message=f"{ppe_id} failed: {exc}")
#             print(f"{ppe_id} failed: {exc}")
#             continue
#     if not frames:
#         _write_status(slug, state="failed", message="no ensemble produced a table")
#         raise RuntimeError("no ensemble produced a table")
#     monthly = pd.concat(frames, ignore_index=True)
#     seasonal = ppe_io.add_budget_columns(_seasonal(monthly))
#     monthly = ppe_io.add_budget_columns(monthly)
#     _write_parquet(monthly, monthly_out)
#     _write_parquet(seasonal, seasonal_out)
#     _write_status(
#         slug, state="done", message="monthly and seasonal tables ready",
#         monthly=str(monthly_out), seasonal=str(seasonal_out),
#         lon_min=bounds["lon_min"], lon_max=bounds["lon_max"],
#         lat_min=bounds["lat_min"], lat_max=bounds["lat_max"],
#         n_rows_monthly=int(len(monthly)), n_rows=int(len(seasonal)),
#     )
#     print(f"wrote {monthly_out} ({len(monthly)} rows)")
#     print(f"wrote {seasonal_out} ({len(seasonal)} rows)")
#     return seasonal_out
#
#
# if __name__ == "__main__":
#     import sys
#     slug = sys.argv[1]
#     try:
#         run(slug)
#     except Exception as exc:
#         _write_status(slug, state="failed", message=str(exc))
#         raise
