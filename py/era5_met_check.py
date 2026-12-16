"""Humidity, mixing height and model wind against ERA5 and ATom (docs/SEASALT_CONSTRAINT_PLAN.md section 10).

1. ERA5 (public copy) 6-hourly, 2010 and Aug 2024 - Aug 2025: RH at 2 m (dew point), boundary-layer height,
   and <U^3.41> of the DAILY MEAN wind vector (what a model file with daily uas/vas allows).
   -> Data/ERA5/met/ERA5_met_YYYYMM.nc (1 deg)
2. ERA5 at the 95 ATom ocean profiles (nearest hour and cell, pressure-interpolated to the 13 ATom layers):
   RH over water, wind speed, 10 m wind, boundary-layer height -> Data/ERA5/era5_at_atom.parquet
3. Box means: MIROC-SPRINTARS daily wind, RH, mixing height; CAM5-ATRAS and INCA mixing height;
   AeroCom lowest-level RH; ECHAM 2024-25 surface RH -> figure/seasalt_constraint/met_boxes.csv
Run: sbatch jobs/era5_met.sbatch
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from era5_wind_check import BASE, MONTHS, field, get, to1

ROOT = Path(__file__).resolve().parents[1]
DST, OUT = ROOT / "Data/ERA5/met", ROOT / "figure/seasalt_constraint"
MET = ROOT / "Data/AP3_raw_extra/met"
LEV = np.array([1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450, 500, 550, 600,
                650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000.])
COR = ["ATOM_PAC_S", "ATOM_PAC_N", "ATOM_ATL_S", "ATOM_ATL_N"]


def es(t):
    """Saturation vapour pressure over water, Pa (Bolton 1980); t in K."""
    c = t - 273.15
    return 611.2 * np.exp(17.67 * c / (c + 243.5))


def month(ym):
    y, m = ym
    f = DST / f"ERA5_met_{y}{m:02d}.nc"
    if f.exists():
        return f"{f.name} exists"
    t, acc, n, day = dt.datetime(y, m, 1), {}, 0, []
    add = lambda k, x: acc.__setitem__(k, acc.get(k, 0) + x)        # noqa: E731
    while t.month == m:
        add("rh2m", to1(np.clip(es(field("2m_dewpoint_temperature", t)) / es(field("2m_temperature", t)), 0, 1.05)))
        add("blh", to1(field("boundary_layer_height", t)))
        n += 1
        if y == 2010:
            day.append((field("10m_u_component_of_wind", t), field("10m_v_component_of_wind", t)))
            if len(day) == 4:
                s = np.hypot(sum(d[0] for d in day) / 4, sum(d[1] for d in day) / 4)
                add("Ud1", to1(s))
                add("Ud341", to1(s**3.41))
                add("nd", 1)
                day = []
        t += dt.timedelta(hours=6)
    nd = acc.pop("nd", 1)
    ds = xr.Dataset({k: (("latitude", "longitude"), (v / (nd if k.startswith("Ud") else n)).astype("f4")) for k, v in acc.items()},
                    coords=dict(latitude=np.arange(-89.5, 90), longitude=np.arange(0.5, 360)))
    ds.to_netcdf(f)
    return f"{f.name} n={n}"


def atom_one(a):
    from numcodecs import Blosc
    i, t, lat, lon, P = a
    h = pd.Timestamp(t).round("h").to_pydatetime()
    k = int((h - dt.datetime(1900, 1, 1)).total_seconds() // 3600)
    iy, ix = int(round((90 - lat) * 4)), int(round(lon * 4)) % 1440
    col = {}
    for n, v in dict(t="temperature", q="specific_humidity", u="u_component_of_wind", v="v_component_of_wind").items():
        x = np.frombuffer(Blosc().decode(get(f"{BASE}/{v}/{k}.0.0.0")), "<f4").reshape(37, 721, 1440)
        col[n] = x[:, iy, ix].astype(float)
    r = dict(i=i, u10=float(np.hypot(field("10m_u_component_of_wind", h)[iy, ix], field("10m_v_component_of_wind", h)[iy, ix])),
             blh=float(field("boundary_layer_height", h)[iy, ix]),
             rh2m=float(es(field("2m_dewpoint_temperature", h)[iy, ix]) / es(field("2m_temperature", h)[iy, ix])))
    ip = lambda y: np.interp(np.log(P), np.log(LEV), y)             # noqa: E731
    T, q = ip(col["t"]), ip(col["q"])
    e = q * P * 100 / (0.622 + 0.378 * q)
    r["rh"], r["U"] = list(100 * e / es(T)), list(np.hypot(ip(col["u"]), ip(col["v"])))
    return r


def atom():
    f = ROOT / "Data/ERA5/era5_at_atom.parquet"
    d = xr.open_dataset(ROOT / "Data/ATom/ATom_aerosol_profiles.nc", decode_times=False)
    P = pd.read_parquet(ROOT / "Data/ATom/atom_profile_columns.parquet").reset_index(drop=True)
    k = np.flatnonzero((P.full & P.ocean & P.lat.between(-62, 62)).values)
    pr = d["ambient_pressure"].values.astype(float)
    z = np.arange(13) + 0.5
    jobs = []
    for i in k:
        p = pr[i].copy()
        ok = np.isfinite(p) & (p > 0)
        p = np.exp(np.interp(z, z[ok], np.log(p[ok])))
        jobs.append((int(i), P.time[i], P.lat[i], P.lon[i], p))
    if not f.exists():
        with ProcessPoolExecutor(12) as ex:
            R = pd.DataFrame(list(ex.map(atom_one, jobs)))
        R.to_parquet(f, index=False)
    R = pd.read_parquet(f)
    print("ATom profiles matched with ERA5:", len(R))
    g = lambda v: d[v].values.astype(float)                         # noqa: E731
    rha, ua = g("RHw_DLH")[R.i], np.hypot(g("U"), g("V"))[R.i]
    rhe, ue = np.stack(R.rh), np.stack(R.U)
    ss = (np.nan_to_num(g("Sea_Salt_fine")) + np.nan_to_num(g("Sea_Salt_coarse")))[R.i]
    rows = []
    for grp, s in (("62S-8S", P.lat[R.i].between(-62, -8).values), ("62S-40S", P.lat[R.i].between(-62, -40).values),
                   ("40S-8S", P.lat[R.i].between(-40, -8).values), ("8S-62N", (P.lat[R.i] > -8).values)):
        for L in range(5):
            for n, a, e in (("RH", rha, rhe), ("wind", ua, ue)):
                x, y = a[s, L], e[s, L]
                q = np.isfinite(x) & np.isfinite(y)
                if q.sum() > 5:
                    rows.append(dict(group=grp, layer=f"{L}-{L + 1} km", var=n, n=int(q.sum()), atom=x[q].mean(), era5=y[q].mean(), bias=(y[q] - x[q]).mean(),
                                     rmse=np.sqrt(((y[q] - x[q]) ** 2).mean()), r=np.corrcoef(x[q], y[q])[0, 1]))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "met_atom_era5.csv", index=False)
    print(T.round(2).to_string(index=False))
    return R


def rmean(a, la, lo, inside):
    """Area mean over cells in the box; a (time, lat, lon) -> (time,)."""
    lo2, la2 = np.meshgrid(lo, la)
    k = inside(lo2.ravel() % 360, la2.ravel()).reshape(lo2.shape)
    w = np.cos(np.deg2rad(la2)) * k
    x = np.asarray(a, float)
    ok = np.isfinite(x)
    return np.where(ok, x, 0).reshape(len(x), -1) @ w.ravel() / np.maximum((ok * w).reshape(len(x), -1).sum(1), 1e-9)


def boxes():
    import regions as reg
    import seasalt_constraint_run as sc
    B = {r: (lambda lo, la, r=r: reg.points_in_region(lo, la, r), reg.REGIONS[r]["season_months"]) for r in sc.REGIONS}
    for b in COR:
        sp = json.loads((ROOT / f"Data/cache/dashboard/polygons/{b}.json").read_text())
        B[b] = (lambda lo, la, s=sp: reg.ring_contains(lo, la, s["ring"]), sp["season_months"])
    rows = []
    put = lambda src, v, per, M: [rows.append(dict(source=src, var=v, period=per, region=r, value=float(np.nanmean([M[r][m - 1] for m in s])))) for r, (_, s) in B.items()]  # noqa: E731
    # ERA5 and CCMP
    for per, ym in (("2010", MONTHS[:12]), ("2024-25", MONTHS[12:24])):
        o = {m: xr.open_dataset(DST / f"ERA5_met_{y}{m:02d}.nc") for y, m in ym}
        for v in ("rh2m", "blh") + (("Ud1", "Ud341") if per == "2010" else ()):
            a = np.stack([o[m][v].values for m in range(1, 13)])
            put("ERA5", v, per, {r: rmean(a, o[1].latitude.values, o[1].longitude.values, f) for r, (f, _) in B.items()})
    # MIROC-SPRINTARS daily
    mi = lambda v: xr.open_dataset(MET / f"aerocom3_MIROC-SPRINTARS_AP3-CTRL_{v}_Surface_2010_daily.nc", decode_times=False)  # noqa: E731
    U, V = mi("uas"), mi("vas")
    mon = pd.date_range("2010-01-01", periods=365).month.values
    s = np.hypot(U.uas.values, V.vas.values)
    la, lo = U.lat.values, U.lon.values
    for v, a in (("Ud1", s), ("Ud341", s**3.41), ("rh2m", mi("rhs").rhs.values), ("blh", mi("bldep").bldep.values)):
        a = np.stack([a[mon == m].mean(0) for m in range(1, 13)])
        put("MIROC-SPRINTARS", v, "2010", {r: rmean(a, la, lo, f) for r, (f, _) in B.items()})
    for n in ("CAM5-ATRAS", "INCA"):
        d = xr.open_dataset(MET / f"aerocom3_{n}_AP3-CTRL_bldep_Surface_2010_monthly.nc", decode_times=False)
        put(n, "blh", "2010", {r: rmean(d.bldep.values, d.lat.values, d.lon.values, f) for r, (f, _) in B.items()})
    # AeroCom lowest level RH
    for f in sorted((ROOT / "Data/AP3_meteo_sample").glob("*_rh_ModelLevel_2010_monthly.nc")):
        d = xr.open_dataset(f, decode_times=False)
        lev = [x for x in d.rh.dims if x not in ("time", "lat", "lon")][0]
        x = d.rh
        # lowest level = the end with higher humidity variance-free test: use pressure coordinate or hybrid b
        c = next((d[k].values for k in ("hybm", "b") if k in d and d[k].ndim == 1), d[lev].values if lev in d else np.arange(x.sizes[lev]))
        j = int(np.nanargmax(c))
        a = x.isel({lev: j}).transpose("time", "lat", "lon").values.astype(float)
        a = np.where((a > 1e3) | (a < 0), np.nan, a)
        if np.nanmedian(a) > 1.5:
            a = a / 100
        name = f.name.split("_")[1]
        print(name, "lowest level index", j, "of", x.sizes[lev], "median RH", round(float(np.nanmedian(a)), 3))
        put(name, "rh2m", "2010", {r: rmean(a, d.lat.values, d.lon.values, g) for r, (g, _) in B.items()})
    # ECHAM 2024-25
    p = [pd.read_parquet(ROOT / "Data/PPE_regional/ppe_regional_monthly.parquet", columns=["ppe_id", "region", "time", "relhum_sfc"])]
    p += [pd.read_parquet(ROOT / f"Data/cache/dashboard/polygons/{b}_monthly.parquet")[["ppe_id", "time", "relhum_sfc"]].assign(region=b) for b in COR]
    p = pd.concat(p)
    p = p.loc[p.ppe_id == "pd2024"].assign(month=lambda x: pd.to_datetime(x.time).dt.month)
    g = p.groupby(["region", "month"]).relhum_sfc.median()
    for r, (_, se) in B.items():
        rows.append(dict(source="ECHAM 2024-25 median", var="rh2m", period="2024-25", region=r, value=float(np.mean([g.get((r, m), np.nan) for m in se]))))
        q = p.loc[(p.region == r) & p.month.isin(se)].groupby("month").relhum_sfc.agg(lambda v: v.quantile(.95) - v.quantile(.05)).mean()
        rows.append(dict(source="ECHAM 2024-25 spread 5-95", var="rh2m", period="2024-25", region=r, value=float(q)))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "met_boxes.csv", index=False)
    for (v, per), h in T.groupby(["var", "period"]):
        print(f"\n{v} {per}\n", h.pivot_table(index="source", columns="region", values="value")[list(B)].round(3).to_string())


def main():
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 200)
    DST.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(16) as ex:
        for s in ex.map(month, MONTHS):
            print(s, flush=True)
    atom()
    boxes()


if __name__ == "__main__":
    main()
