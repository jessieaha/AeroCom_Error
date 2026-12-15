"""Process the extra AeroCom AP3 2010 fields (docs/SEASALT_CONSTRAINT_PLAN.md 6.7).

Input : Data/AP3_raw_extra/ (jobs/download_seasalt_inputs.sbatch), monthly 2010
Output: Data/AP3_processed_monthly/<var>/<model>_<var>_processed.nc, same layout as the
        existing variables, for
          od550lt1aer od550lt1ss od550aerh2o sconcss sconcso4 (kg m-3)
        and from the 3-D mmrss:
          ssfrac_ft     share of the sea-salt column above p/ps = 0.8 (about 2 km)
          loadss_mmr    column integral of mmrss (kg m-2), a check against loadss
        Data/tables/aerocom_extra_regional_monthly.parquet (ocean boxes, same weights as
        the pipeline tables)

Not used: GEOS-Chem sconc* (kg kg-1, no air density in the archive); ec550dryaer (layer or
surface extinction, not a column).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import aerocom_data
import regional_aggregates as ra
import regions as reg

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "Data" / "AP3_raw_extra", ROOT / "Data" / "AP3_processed_monthly"
TABLE = ROOT / "Data" / "tables" / "aerocom_extra_regional_monthly.parquet"
VARS2D = ["od550lt1aer", "od550lt1ss", "od550aerh2o", "sconcss", "sconcso4"]
DIAG = ["ssfrac_ft", "loadss_mmr"]
SIGMA_FT = 0.8
G = 9.80665
T2010 = pd.date_range("2010-01-01", periods=12, freq="MS")


def month_axis(raw, name):
    """First-of-month 2010 stamps; the decoded months are checked where units decode."""
    if raw.sizes.get("time") != 12:
        raise ValueError(f"{name}: {raw.sizes.get('time')} time steps")
    try:
        dec = xr.decode_cf(raw[["time"]])["time"].values
        mon = [int(getattr(t, "month", pd.Timestamp(t).month if not hasattr(t, "month") else 0)) for t in dec]
        # mid- or start-of-month stamps give 1..12; end-of-month stamps give 2..12,1
        if mon not in ([*range(1, 13)], [*range(2, 13), 1]):
            print(f"  note {name}: decoded months {mon}; file order Jan-Dec assumed")
    except Exception as exc:
        print(f"  note {name}: time not decodable ({type(exc).__name__}); file order Jan-Dec assumed")
    return T2010


def save(da, model, var, units):
    da = da.astype("float32")
    da.attrs = {"units": units}
    ds = aerocom_data.normalize_longitude(da.to_dataset(name=var)).sortby("lat")
    p = OUT / var / f"{model}_{var}_processed.nc"
    p.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(p, encoding={var: {"zlib": True, "complevel": 4}})


def clean(da):
    return da.where(np.isfinite(da) & (da >= 0) & (da < 1e10))


def to_std(raw, var):
    ren = {d: s for s in ("lat", "lon") for d in raw[var].dims if d.lower() in (s, {"lat": "latitude", "lon": "longitude"}[s]) and d != s}
    return raw.rename(ren)


def process_2d(path, model, var):
    with xr.open_dataset(path, decode_times=False) as raw:
        u = str(raw[var].attrs.get("units", ""))
        raw = to_std(raw, var)
        da = clean(raw[var].squeeze().load())
        da = da.assign_coords(time=month_axis(raw, path.name))
    units = "1"
    if var.startswith("sconc"):
        if u == "ug m-3":
            da = da * 1e-9
        elif u != "kg m-3":
            print(f"  skip {model}/{var}: units '{u}'")
            return
        units = "kg m-3"
    save(da, model, var, units)


def pressure(raw, da):
    """Mid-level pressure (Pa) broadcastable to da, and surface pressure. Returns (p, ps, note)."""
    v = raw.variables
    lev = [d for d in da.dims if d not in ("time", "lat", "lon")][0]

    def lv(x):
        return xr.DataArray(np.asarray(x, float), dims=lev)
    if "hyam" in v and "hybm" in v:
        a, b = np.asarray(v["hyam"]), np.asarray(v["hybm"])
        a = a * float(np.ravel(v["p0"])[0]) if "p0" in v else a
    elif "ap" in v and "b" in v:
        a, b = np.asarray(v["ap"]), np.asarray(v["b"])
    elif "a" in v and "b" in v:
        a, b = np.asarray(v["a"]), np.asarray(v["b"])
    else:                                   # nominal hybrid levels: hPa (max ~1000) or sigma (max ~1)
        x = np.asarray(v[lev], float)
        scale = 1e5 if x.max() < 2 else 100.0
        if not 900 < x.max() * scale / 100 < 1050:
            raise ValueError(f"levels not a pressure axis: {x.max()}")
        return lv(x * scale), xr.DataArray(1.0e5), "nominal lev"
    ps = raw["ps"].load() if "ps" in raw else xr.DataArray(1.0e5)
    if "time" in ps.dims:
        ps = ps.assign_coords(time=da.time)
    # GEOS-i33p2 labels hyam in hPa with p0 = 1 Pa: top mid-level 1.5 -> 0.015 hPa
    p = lv(a) + lv(b) * ps
    return p, ps, "hybrid, " + ("ps" if "ps" in raw else "ps = 1000 hPa")


def process_mmr(path, model):
    with xr.open_dataset(path, decode_times=False) as raw:
        raw = to_std(raw, "mmrss")
        q = clean(raw["mmrss"].load()).assign_coords(time=month_axis(raw, path.name))
        lev = [d for d in q.dims if d not in ("time", "lat", "lon")][0]
        q = q.drop_vars(lev, errors="ignore")
        p, ps, note = pressure(raw.drop_vars("lat_bnds", errors="ignore"), q)
    p = p.drop_vars(lev, errors="ignore") if hasattr(p, "drop_vars") else p
    s = (p / ps)
    s = s.broadcast_like(q) if s.ndim > 1 else s
    s = s.transpose(*[d for d in q.dims if d in s.dims])
    ax = s.dims.index(lev)
    sv, qv = np.asarray(s.values, float), np.asarray(q.values, float)
    mean_lev = sv.mean(axis=tuple(i for i in range(sv.ndim) if i != ax))
    if mean_lev[0] < mean_lev[-1]:          # order from the surface up
        sv = np.flip(sv, ax)
        qv = np.flip(qv, q.dims.index(lev))
    sv, qv = np.moveaxis(sv, ax, 0), np.moveaxis(qv, q.dims.index(lev), 0)
    if sv.ndim == 1:
        sv = sv.reshape(-1, 1, 1, 1)
    if not np.all(np.diff(sv, axis=0) < 0):
        raise ValueError("pressure not monotonic")
    edge = np.concatenate([np.ones_like(sv[:1]), 0.5 * (sv[1:] + sv[:-1]), np.zeros_like(sv[:1])])
    ds_ = edge[:-1] - edge[1:]
    ft = np.clip(np.minimum(edge[:-1], SIGMA_FT) - edge[1:], 0, None)
    qv = np.nan_to_num(qv)
    col, cft = (qv * ds_).sum(0), (qv * ft).sum(0)
    coords = {d: q[d] for d in ("time", "lat", "lon")}
    mk = lambda x: xr.DataArray(x, dims=("time", "lat", "lon"), coords=coords)
    psv = ps.transpose("time", "lat", "lon").values if ps.ndim == 3 else float(ps)
    save(mk(np.where(col > 0, cft / np.where(col > 0, col, 1), np.nan)), model, "ssfrac_ft", "1")
    save(mk(col * psv / G), model, "loadss_mmr", "kg m-2")
    print(f"  {model}: {note}, {qv.shape[0]} levels")


def regional():
    names = [n for n, c in reg.REGIONS.items() if c.get("surface_type") == "ocean"]
    defs = {n: reg.REGIONS[n] for n in names}
    frames = []
    for var in VARS2D + DIAG:
        for f in sorted((OUT / var).glob("*_processed.nc")):
            with xr.open_dataset(f) as ds:
                da = ds[var].load()
            w = ra.weights_from_defs(da.isel(time=0, drop=True), defs)
            m = ra.regional_means(da.expand_dims(ens=[0]), w)[0]
            t = pd.DataFrame(m, columns=names)
            t["time"] = T2010
            t = t.melt("time", var_name="region", value_name="value")
            t["model"], t["variable"] = f.name.replace(f"_{var}_processed.nc", ""), var
            frames.append(t)
    r = pd.concat(frames, ignore_index=True)
    r = r.pivot_table(index=["model", "region", "time"], columns="variable", values="value").reset_index()
    r.columns.name = None
    r.to_parquet(TABLE, index=False)
    print("written", TABLE, r.shape)
    print(r.groupby("model")[[c for c in VARS2D + DIAG if c in r]].count().gt(0).sum().to_string())
    # mmr column against the model's own loadss
    p = pd.read_parquet(ROOT / "Data/tables/aerocom_regional_monthly.parquet")[["model", "region", "time", "loadss"]]
    c = r[["model", "region", "time", "loadss_mmr"]].merge(p, on=["model", "region", "time"]).dropna()
    print("loadss_mmr / loadss, median per model")
    print((c.loadss_mmr / c.loadss).groupby(c.model).median().round(3).to_string())


def main():
    for f in sorted(RAW.glob("*/*/renamed/*.nc")):
        model = f.parts[-3]
        var = next((v for v in VARS2D + ["mmrss"] if re.search(f"_{v}_", f.name)), None)
        if var is None:
            continue
        try:
            process_mmr(f, model) if var == "mmrss" else process_2d(f, model, var)
        except Exception as exc:
            print(f"  FAILED {model}/{var}: {type(exc).__name__}: {exc}")
    regional()


if __name__ == "__main__":
    main()
