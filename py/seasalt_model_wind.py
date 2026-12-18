"""Wind of the models themselves against ERA5 in the six boxes.  [2026-12-17]

ECHAM-HAM 2024-25: monthly 10 m wind speed of 25 members (echam stream) against ERA5 and CCMP.
CAM5-ATRAS, INCA, MIROC-SPRINTARS 2010: wind of the lowest level (MIROC: daily 10 m wind), monthly mean vector, brought to 10 m with a neutral log profile (z0 = 0.1 mm).
The monthly vector is weaker than the mean speed, so these three are compared with each other only. MIROC daily wind against ERA5 is in met_boxes.csv.
Emission ~ U^3.41.   Out: figure/seasalt_constraint/model_wind_{echam,aerocom}.csv     Run: PYTHONPATH=py:. python py/seasalt_model_wind.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import ap3_extra_vars as ax
import ap3_lifetime_vars as lv
import regional_aggregates as ra
import regions as reg
import seasalt_sensitivity as ss

R = Path("/gpfs/work3/0/prjs1474/ybhatti/Pace_PPE_Output/PPE_Experiments")
SIX, OUT = ss.SIX, ss.OUT


def echam(members=range(10, 251, 10)):
    W, rows = None, []
    for e in members:
        f = [p for p in (R / f"PPE_ENS_{e}").glob(f"PPE_ENS_{e}_*_echam.nc") if "restart" not in p.name]
        if not f:
            continue
        with xr.open_dataset(f[0], decode_times=False) as d:
            u, t = d.wind10.load(), d.time.values
        W = ra.weights_from_defs(u.isel(time=0, drop=True), {n: reg.REGIONS[n] for n in SIX}) if W is None else W
        m = ra.regional_means(u.expand_dims(ens=[0]), W)[0]
        mo = (pd.Timestamp("2024-04-01") + pd.to_timedelta(t - 1, unit="D")).month
        rows += [dict(member=e, region=r, U=m[[ss.in_season(r, k) for k in mo], i].mean()) for i, r in enumerate(SIX)]
    d = pd.DataFrame(rows)
    w = pd.read_csv(OUT / "era5_wind_summary.csv").query("period == '2024-25'").set_index("region")
    g = d.groupby("region").U.agg(["mean", "min", "max", "count"]).loc[SIX]
    g["ERA5"], g["CCMP"] = w.U1, w.c_U1
    g["E_vs_ERA5_pct"], g["E_spread_pct"] = ((g["mean"] / g.ERA5) ** 3.41 - 1) * 100, ((g["max"] / g["min"]) ** 3.41 - 1) * 100
    return g.reset_index()


def aerocom():
    rows = []
    for m in ("CAM5-ATRAS_AP3-CTRL", "INCA_AP3-CTRL", "MIROC-SPRINTARS_AP3-CTRL"):
        c, sig = {}, 1.0
        for v in ("ua", "va") if "MIROC" not in m else ():
            with xr.open_dataset(ax.RAW / "met" / f"aerocom3_{m}_{v}_ModelLevel_2010_monthly.nc", decode_times=False) as d:
                x = ax.to_std(d, v)[v]
                lev = [k for k in x.dims if k not in ("time", "lat", "lon")][0]
                p = np.asarray(d[lev], float) if lev in d.variables else np.arange(x.sizes[lev])
                i = int(np.argmax(p))
                sig = p[i] / (101300 if p.max() > 2e3 else 1000 if p.max() > 2 else 1)
                c[v] = x.isel({lev: i}).load().drop_vars(lev, errors="ignore").assign_coords(time=ax.T2010)
        if "MIROC" in m:                                    # daily 10 m wind -> monthly mean vector
            for v in "ua", "va":
                with xr.open_dataset(ax.RAW / "met" / f"aerocom3_{m}_{v}s_Surface_2010_daily.nc", decode_times=False) as d:
                    x = ax.to_std(d, v + "s")[v + "s"]
                    day = pd.date_range("2010-01-01", periods=x.sizes["time"]).month
                    c[v] = xr.concat([x.isel(time=np.flatnonzero(day == k)).mean("time") for k in range(1, 13)], dim="time").assign_coords(time=ax.T2010)
        h = max(44331 * (1 - min(sig, .9995) ** .1903), 10)
        s = (np.hypot(c["ua"], c["va"]) * np.log(10 / 1e-4) / np.log(h / 1e-4)).transpose("time", "lat", "lon")
        s = lv.ad.normalize_longitude(s.to_dataset(name="x")).sortby("lat")["x"]
        b = lv.box_mean((s**3.41).expand_dims(ens=[0]))[0]
        rows += [dict(model=m, level_m=h, region=r, U341=b[[ss.in_season(r, k) for k in range(1, 13)], lv.NAMES.index(r)].mean()) for r in SIX]
    d = pd.DataFrame(rows)
    d["vs_mean_pct"] = (d.U341 / d.groupby("region").U341.transform("mean") - 1) * 100
    return d


if __name__ == "__main__":
    for n, f in (("echam", echam), ("aerocom", aerocom)):
        try:
            d = f()
            d.to_csv(OUT / f"model_wind_{n}.csv", index=False)
            print(d.round(2).to_string())
        except Exception as e:
            print(n, "failed:", type(e).__name__, e)
