"""Profiles, rain and cloud of the AeroCom AP3 2010 models over the ocean boxes.  [2026-12-17]

For docs/SEASALT_CONSTRAINT_PLAN.md section 16 (what constrains the lifetime). Uses each model's own fields.
Input : Data/AP3_raw_extra/ (jobs/ap3_lifetime_files.txt and jobs/ap3_extra_files.txt), monthly 2010
Output: Data/tables/aerocom_lifetime_2d.parquet        model, region, time: pr prc clt lwp ps loadlt1ss loadlt25ss u10m*
        Data/tables/aerocom_lifetime_profiles.parquet  model, region, time, var, level from the surface up: sigma, dsigma, value
              var: mmrss mmrso4 clw hus ta, and ss_clw / so4_clw (product of the aerosol and the cloud water, averaged after multiplying)
        Data/tables/aerocom_lifetime_regional_monthly.parquet   one row per model, region, month with the derived numbers below
The profile is averaged over the box first. The derived shares are therefore mass-weighted.
Heights: standard atmosphere, z = 44331 m (1 - sigma^0.1903), the pressure altitude, as in an aircraft.
Derived, for x = ss, so4
  col_x    column [kg m-2], check against the model's load      H_x   column below 13 km / (surface air density * lowest-level mmr) [m]
  z_x      mass-weighted height [m]                             lo_x / hi_x   share below 1 km / above 2 km
  r_x      mmr at 2-3 km / mmr at 0-1 km                        cw_x  mass-weighted cloud water met by the aerosol [g kg-1]
  cwv      water vapour column [kg m-2]                         lts   theta(700 hPa) - theta(lowest level) [K], lower-tropospheric stability
The IFS models have no 3-D fields here; their loadlt* are made dry by the reader (ifs_dry.to_dry), not here.
Run on a compute node: PYTHONPATH=py:. python py/ap3_lifetime_vars.py  (one core, 12 GB)
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import aerocom_data as ad
import ap3_extra_vars as ax
import regional_aggregates as ra
import regions as reg

ROOT = ax.ROOT
RAW = Path(os.environ.get("AP3_RAW", ax.RAW))
TAB = Path(os.environ.get("AP3_TABLES", ROOT / "Data" / "tables"))
V2 = {"pr": "pr", "precip": "pr", "prc": "prc", "clt": "clt", "lwp": "lwp", "ps": "ps", "loadlt1ss": "loadlt1ss", "loadlt25ss": "loadlt25ss"}
V3 = {"mmrss": "mmrss", "mmrso4": "mmrso4", "clw": "clw", "hus": "hus", "ta": "ta", "temp": "ta"}
S_TOP = (1 - 13000 / 44331.0) ** (1 / .1903)
# temperature and humidity left out: GFDL stores ta upside down; TM5 and EC-Earth3 levels do not fit their mid-layer pressure (too warm aloft,
# water vapour 20 % above the other models)
BAD_LEVELS = "GFDL|TM5|EC-Earth"
SKIP = "CTRL-v3|MATRIX"
NAMES = [n for n, c in reg.REGIONS.items() if c.get("surface_type") == "ocean"]
DEFS = {n: reg.REGIONS[n] for n in NAMES}
_W: dict = {}


def weights(da):
    k = (da.lat.size, da.lon.size, float(da.lat[0]), float(da.lon[0]))
    if k not in _W:
        _W[k] = ra.weights_from_defs(da, DEFS)
    return _W[k]


def box_mean(da):
    """(extra, time, lat, lon) -> array (extra, time, region)."""
    return np.asarray(ra.regional_means(da, weights(da.isel(ens=0, time=0, drop=True))))


def read(path, var):
    with xr.open_dataset(path, decode_times=False) as raw:
        raw = ax.to_std(raw, var)
        if not {"lat", "lon"} <= set(raw[var].dims):
            raise ValueError(f"no lat/lon grid: {raw[var].dims}")
        da = ax.clean(raw[var].load()).assign_coords(time=ax.month_axis(raw, path.name))
        lev = [d for d in da.dims if d not in ("time", "lat", "lon")]
        std = lambda x: ad.normalize_longitude(x.to_dataset(name="x")).sortby("lat")["x"] if "lon" in x.dims else x      # noqa: E731  box masks use 0-360
        if not lev:
            return std(da), None, None
        nominal = np.asarray(raw[lev[0]], float) if lev[0] in raw.variables else np.zeros(1)
        if nominal.max() > 2e3:                             # INCA (pres) and GISS (lev) give nominal pressure in Pa; GISS also stores it in b
            p, ps, note = xr.DataArray(nominal, dims=lev[0]), xr.DataArray(nominal.max() / 0.9965 if "pres" in lev else 1.0e5), "nominal pressure"
        else:
            p, ps, note = ax.pressure(raw.drop_vars("lat_bnds", errors="ignore"), da)
    s = p / ps
    return std(da), (std(s), note), lev[0]


def two_d(path, model, var, out):
    da, lev, dim = read(path, var)
    if lev is not None:                                     # a "Column" file that holds the profile: SALSA cloud fraction
        print(f"  skip {model}/{var}: has levels {dim}")
        return None
    lat = np.cos(np.deg2rad(da.lat))
    gm = float(da.weighted(lat).mean())
    f = 1.0
    if out == "clt" and gm > 1.5:
        f = 0.01
    if out == "pr" and not 2.3 < gm * 86400 < 3.8:            # IFS CY42R1 and SALSA2.0: unit unknown, a global mean of 2000 and 1400 mm per day
        print(f"  skip {model}/{var}: global mean {gm * 86400:.4g} mm per day")
        return None
    print(f"  {model[:34]:34s} {out:10s} global mean {gm * f * (86400 if out in ('pr', 'prc') else 1):.4g}" + (f"  (scaled by {f})" if f != 1 else ""))
    v = box_mean(da.transpose("time", "lat", "lon").expand_dims(ens=[0]))[0] * f
    return pd.DataFrame(v, columns=NAMES, index=ax.T2010).rename_axis("time").reset_index().melt("time", var_name="region", value_name="value").assign(model=model, variable=out)


def three_d(files, model):
    """Box-mean profiles, from the surface up."""
    rows, keep, sig = [], {}, None
    for var, path in files.items():
        da, (s, note), lev = read(path, var)
        name = V3[var]
        da = da.drop_vars(lev, errors="ignore").transpose(lev, "time", "lat", "lon")
        s = s.drop_vars(lev, errors="ignore")
        if s.ndim > 1:
            s = s.transpose(lev, "time", "lat", "lon").assign_coords(time=da.time)
            sv = box_mean(s.rename({lev: "ens"}))
        else:
            sv = np.repeat(np.asarray(s, float)[:, None, None], 12, 1).repeat(len(NAMES), 2)
        if sv[0].mean() < sv[-1].mean():
            sv, da = sv[::-1], da.isel({lev: slice(None, None, -1)})
        if not np.all(np.diff(sv, axis=0) < 0):
            raise ValueError("levels not monotonic")
        q = da.rename({lev: "ens"})
        keep[name] = None
        fields = {name: q}
        if name in ("mmrss", "mmrso4"):
            keep[name] = q
        if name == "clw":
            for a, b in (("mmrss", "ss_clw"), ("mmrso4", "so4_clw")):
                if keep.get(a) is not None and keep[a].shape == q.shape:
                    fields[b] = keep[a].fillna(0).copy(data=np.nan_to_num(keep[a].values) * np.nan_to_num(q.values))
        edge = np.concatenate([np.ones_like(sv[:1]), .5 * (sv[1:] + sv[:-1]), np.zeros_like(sv[:1])])
        d = edge[:-1] - edge[1:]
        for k, f in fields.items():
            m = box_mean(f)
            L, T, R = np.meshgrid(np.arange(len(sv)), np.arange(12), np.arange(len(NAMES)), indexing="ij")
            rows.append(pd.DataFrame(dict(model=model, region=np.array(NAMES)[R.ravel()], time=ax.T2010[T.ravel()], var=k, level=L.ravel(), sigma=sv.ravel(), dsigma=d.ravel(), value=m.ravel())))
        if sig is None:
            sig = note
            print(f"  {model[:34]:34s} {note}, {len(sv)} levels, lowest sigma {sv[0].mean():.4f}")
    return rows


def height(s):
    return 44331.0 * (1 - np.clip(s, 1e-6, 1) ** 0.1903)


def derive(P, D):
    ps = D["ps"] if "ps" in D else pd.Series(dtype=float)
    out = []
    for (m, r, t), g in P.groupby(["model", "region", "time"]):
        w = {k: x.sort_values("level") for k, x in g.groupby("var")}
        p0 = ps.get((m, r, t), np.nan)
        p0 = 101300.0 if not np.isfinite(p0) or p0 < 8e4 else p0
        d = dict(model=m, region=r, time=t)
        if re.search(BAD_LEVELS, m):
            w = {k: v for k, v in w.items() if k not in ("ta", "hus")}
        T0 = w["ta"].value.iloc[0] if "ta" in w else 288.0
        for k, x in (("mmrss", "ss"), ("mmrso4", "so4")):
            if k not in w:
                continue
            q, s, ds = (w[k][c].to_numpy(float) for c in ("value", "sigma", "dsigma"))
            col = (q * ds).sum()
            ds = np.where(s >= S_TOP, ds, 0.0)               # shape below 13 km, as ATom: the stratosphere holds much sulfate in some models
            e = np.r_[1.0, 1 - np.cumsum(w[k].dsigma.to_numpy(float))].clip(S_TOP, 1)
            M, z = q * ds, height(s)
            part = lambda lo, hi: np.clip(np.minimum(e[:-1], lo) - np.maximum(e[1:], hi), 0, None)      # noqa: E731  sigma layer lo > hi
            s1, s2, s3 = ((1 - h / 44331.0) ** (1 / .1903) for h in (1000.0, 2000.0, 3000.0))
            tot = M.sum()
            if not tot > 0:
                continue
            d[f"col_{x}"], d[f"top_{x}"] = col * p0 / ax.G, 1 - tot / col
            d[f"H_{x}"] = tot * p0 / ax.G / (q[0] * p0 / 287.05 / T0)
            d[f"z_{x}"] = (M * z).sum() / tot
            d[f"lo_{x}"], d[f"hi_{x}"] = (q * part(1.0, s1)).sum() / tot, (q * part(s2, S_TOP)).sum() / tot
            d[f"r_{x}"] = ((q * part(s2, s3)).sum() / part(s2, s3).sum()) / ((q * part(1.0, s1)).sum() / part(1.0, s1).sum())
            c = f"{x}_clw"
            if c in w:
                d[f"cw_{x}"] = (w[c].value.to_numpy(float) * ds).sum() / tot * 1e3
        if "hus" in w:
            d["cwv"] = (w["hus"].value * w["hus"].dsigma).sum() * p0 / ax.G
        if "clw" in w:
            d["cwp3d"] = (w["clw"].value * w["clw"].dsigma).sum() * p0 / ax.G
        if "ta" in w:
            s, v = w["ta"].sigma.to_numpy(float) * p0, w["ta"].value.to_numpy(float)
            th = v * (1e5 / s) ** .2857
            d["lts"] = np.interp(-7e4, -s, th) - th[0]
        out.append(d)
    return pd.DataFrame(out)


def main():
    todo2, todo3 = [], {}
    for f in sorted(RAW.glob("AEROCOM*/*/renamed/*_2010_monthly.nc")):
        model = f.parts[-3]
        m = re.search(r"_([a-z0-9]+)_(Column|Surface|ModelLevel)_2010_monthly\.nc$", f.name)
        if not m or re.search(SKIP, model):
            continue
        if m[1] in V2 and not (m[1] == "clt" and m[2] == "ModelLevel"):
            todo2.append((f, model, m[1]))
        elif m[1] in V3 and m[2] == "ModelLevel":
            todo3.setdefault(model, {})[m[1]] = f
    F = []
    for f, model, var in todo2:
        try:
            x = two_d(f, model, var, V2[var])
            F += [x] if x is not None else []
        except Exception as e:
            print(f"  FAILED {model}/{var}: {type(e).__name__}: {e}")
    D = pd.concat(F).pivot_table(index=["model", "region", "time"], columns="variable", values="value")
    D.columns.name = None
    rows = []
    for model, fs in todo3.items():
        fs = {k: fs[k] for k in ("mmrss", "mmrso4", "clw", "hus", "ta", "temp") if k in fs}
        for k in [k for k in fs if not k.startswith("mmr") and k != "clw"] + [None]:
            one = {k: fs[k]} if k else {a: b for a, b in fs.items() if a.startswith("mmr") or a == "clw"}
            if not one:
                continue
            try:
                rows += three_d(one, model)
            except Exception as e:
                print(f"  FAILED {model}/{list(one)}: {type(e).__name__}: {e}")
    P = pd.concat(rows, ignore_index=True)
    P.astype({"value": "float32", "sigma": "float32", "dsigma": "float32"}).to_parquet(TAB / "aerocom_lifetime_profiles.parquet", index=False)
    X = D.reset_index().merge(derive(P, D), on=["model", "region", "time"], how="outer")
    if "loadlt1ss" in X:                                     # SALSA2.0 stores the same field under both names
        X.loc[np.isclose(X.loadlt1ss, X.loadlt25ss, rtol=1e-3), ["loadlt1ss", "loadlt25ss"]] = np.nan
    X.to_parquet(TAB / "aerocom_lifetime_regional_monthly.parquet", index=False)
    print(X.shape)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    M = X.groupby("model")[[c for c in X if c not in ("model", "region", "time", "ps", "pr", "prc", "loadlt1ss", "loadlt25ss")]].median()
    M.index = M.index.str[:26]
    print(M.round(3).to_string())
    f = ROOT / "Data/tables/aerocom_regional_monthly.parquet"
    f = f if f.exists() else TAB / "aerocom_regional_monthly.parquet"
    b = pd.read_parquet(f)[["model", "region", "time", "loadss", "loadso4"]]
    c = X.merge(b, on=["model", "region", "time"])
    for a, o in (("col_ss", "loadss"), ("col_so4", "loadso4")):
        print(f"\n{a} / {o}, median per model\n", (c[a] / c[o]).groupby(c.model).median().dropna().round(3).to_string())


if __name__ == "__main__":
    main()
