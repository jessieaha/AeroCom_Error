"""How far is the ERA5 wind (which nudges the PPEs and most AeroCom models) from observed wind,
and what does that do to sea-salt emission?   (docs/SEASALT_CONSTRAINT_PLAN.md section 9)

Input : ERA5 hourly 0.25 deg, public copy (ARCO-ERA5, storage.googleapis.com/gcp-public-data-arco-era5),
        10 m u and v at 00/06/12/18 UTC, SST on days 5/15/25 at 00 UTC; 2010 and Aug 2024 - Aug 2025.
        CCMP v3.1 moments (py/ccmp_wind_moments.py), same hours and months. CCMP starts from ERA5 and
        is pulled towards satellite winds, so ERA5 - CCMP is the part that the satellites correct: a
        lower bound of the ERA5 error, not an independent one.
        RSS merged-radiometer monthly wind (satellites only; ends Jan 2023, so 2010 only).
        ECHAM pd2024 monthly vector-mean stress over water (ppe_regional_monthly.parquet).
Output: Data/ERA5/moments/ERA5_moments_YYYYMM.nc          1 deg: U1, U2, U3, U341, U341_2deg, taux, tauy, sst
        figure/seasalt_constraint/era5_wind_monthly.csv   region x month
        figure/seasalt_constraint/era5_wind_summary.csv   region season x period

Sea-salt emission goes with U^3.41 (Monahan / Gong type source functions), so the emission error from the wind
is <U_ERA5^3.41> / <U_CCMP^3.41>. U341_2deg uses u and v averaged over 2 deg first: the loss a
T63 (~1.9 deg) model has even with perfect ERA5 nudging.

Run: sbatch jobs/era5_wind.sbatch
"""
from __future__ import annotations

import datetime as dt
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
DST = ROOT / "Data/ERA5/moments"
OUT = ROOT / "figure/seasalt_constraint"
MONTHS = [(2010, m) for m in range(1, 13)] + [(2024, m) for m in range(8, 13)] + [(2025, m) for m in range(1, 9)]
RHO = 1.22


def get(url, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def field(var, t):
    """0.25 deg field, latitude 90..-90, longitude 0..359.75."""
    from numcodecs import Blosc
    h = int((t - dt.datetime(1900, 1, 1)).total_seconds() // 3600)
    a = np.frombuffer(Blosc().decode(get(f"{BASE}/{var}/{h}.0.0")), "<f4").reshape(721, 1440)
    return a.astype("f8")


def to1(a):
    """Node-centred 0.25 deg field -> 1 deg cells (edge nodes count half), latitude -89.5..89.5."""
    k = np.array([.5, 1, 1, 1, .5]) / 4
    y = sum(k[i] * a[i:720 + i + 1:4][:180] for i in range(5))
    b = np.concatenate([y, y[:, :1]], axis=1)
    return sum(k[i] * b[:, i:1440 + i + 1:4][:, :360] for i in range(5))[::-1]


def month(ym):
    y, m = ym
    f = DST / f"ERA5_moments_{y}{m:02d}.nc"
    if f.exists():
        return f"{f.name} exists"
    t0, t = time.time(), dt.datetime(y, m, 1)
    acc, n = {}, 0
    while t.month == m:
        u, v = field("10m_u_component_of_wind", t), field("10m_v_component_of_wind", t)
        s = np.hypot(u, v)
        u1, v1 = to1(u), to1(v)
        u2, v2 = (np.repeat(np.repeat(x.reshape(90, 2, 180, 2).mean((1, 3)), 2, 0), 2, 1) for x in (u1, v1))
        # Large & Yeager (2004) neutral drag: Cd = (2.70/U + 0.142 + U/13.09) 1e-3
        cdu = RHO * 1e-3 * (2.70 + 0.142 * s + s**2 / 13.09)
        for k, x in (("U1", s), ("U2", s**2), ("U3", s**3), ("U341", s**3.41), ("taux", cdu * u), ("tauy", cdu * v)):
            acc[k] = acc.get(k, 0) + to1(x)
        acc["U341_2deg"] = acc.get("U341_2deg", 0) + np.hypot(u2, v2) ** 3.41
        n += 1
        t += dt.timedelta(hours=6)
    d = {k: (("latitude", "longitude"), (x / n).astype("f4")) for k, x in acc.items()}
    sst = np.mean([to1(field("sea_surface_temperature", dt.datetime(y, m, q))) for q in (5, 15, 25)], axis=0)
    d["sst"] = (("latitude", "longitude"), sst.astype("f4"))
    ds = xr.Dataset(d, coords=dict(latitude=np.arange(-89.5, 90), longitude=np.arange(0.5, 360)),
                    attrs=dict(source="ARCO-ERA5 0.25 deg, 6-hourly", n_times=n, month=f"{y}-{m:02d}"))
    ds.to_netcdf(f)
    return f"{f.name} n={n} {time.time() - t0:.0f}s"


def rss():
    """RSS merged radiometer monthly wind speed, satellites only; None when the file cannot be read."""
    f = ROOT / "Data/ERA5/ws_v07r02_198801_202301.nc4.nc"
    if not f.exists():
        try:
            f.write_bytes(get("https://data.remss.com/wind/monthly_1deg/" + f.name))
        except Exception as e:  # noqa: BLE001
            print("RSS file not available:", e)
            return None
    ds = xr.open_dataset(f, decode_times=False)
    print("RSS variables:", {k: (v.dims, v.shape, dict(v.attrs)) for k, v in ds.variables.items()})
    return ds


def regional():
    import regions as reg
    import seasalt_constraint_run as sc
    sys.path.insert(0, str(ROOT))
    lat, lon = np.arange(-89.5, 90), np.arange(0.5, 360)
    lon2, lat2 = np.meshgrid(lon, lat)
    w = np.cos(np.deg2rad(lat2))
    import json
    masks, seas = {}, {}
    for r in sc.REGIONS:
        masks[r] = reg.points_in_region(lon2.ravel(), lat2.ravel(), r).reshape(lon2.shape)
        seas[r] = reg.REGIONS[r]["season_months"]
    for b in ("ATOM_PAC_S", "ATOM_PAC_N", "ATOM_ATL_S", "ATOM_ATL_N"):
        sp = json.loads((ROOT / f"Data/cache/dashboard/polygons/{b}.json").read_text())
        masks[b] = reg.ring_contains(lon2.ravel(), lat2.ravel(), sp["ring"]).reshape(lon2.shape)
        seas[b] = sp["season_months"]
    R = rss()
    rw = None
    if R is not None:
        cand = [k for k, v in R.data_vars.items() if v.ndim == 3 and v.shape[1:] == (180, 360) and v.shape[0] > 300]
        print("RSS 3-D fields:", cand)
        if cand:
            la = next((R[k].values for k in R.variables if R[k].shape == (180,)), None)
            k = next((c for c in cand if "wind" in c.lower() and "clim" not in c.lower() and "anom" not in c.lower()), cand[0])
            rw = R[k].values.astype("f8")
            rw[(rw < 0) | (rw > 60)] = np.nan
            if la is not None and la[0] > la[-1]:
                rw = rw[:, ::-1]
            print("RSS used:", k, "median", np.nanmedian(rw[264]))
    rows = []
    for y, m in MONTHS:
        e = xr.open_dataset(DST / f"ERA5_moments_{y}{m:02d}.nc")
        fc = ROOT / f"Data/CCMP/moments/CCMP_moments_{y}{m:02d}.nc"
        c = xr.open_dataset(fc) if fc.exists() else None
        for r, mk in masks.items():
            ok = mk & np.isfinite(e.sst.values)
            if c is not None:
                ok &= np.isfinite(c.U341.values)
            if not ok.any():
                continue
            mean = lambda a, k=ok: float((a[k] * w[k]).sum() / w[k].sum())  # noqa: E731
            d = dict(region=r, year=y, month=m, season=m in seas[r], n=int(ok.sum()), sst=mean(e.sst.values) - 273.15,
                     tau=mean(np.hypot(e.taux.values, e.tauy.values)))
            for k in ("U1", "U2", "U3", "U341", "U341_2deg"):
                d[k] = mean(e[k].values)
            if c is not None:
                for k in ("U1", "U2", "U3", "U341", "obs_frac"):
                    d["c_" + k] = mean(c[k].values)
                a, b = e.U1.values[ok], c.U1.values[ok]
                d["pat_rmse"] = float(np.sqrt(np.mean((a - b) ** 2)))
            if rw is not None and y == 2010:
                x = rw[(y - 1988) * 12 + m - 1]
                g = ok & np.isfinite(x)
                if g.sum() > 0.5 * ok.sum():
                    d["r_U1"], d["e_U1_r"], d["c_U1_r"] = mean(x, g), mean(e.U1.values, g), mean(c.U1.values, g) if c is not None else np.nan
            rows.append(d)
    M = pd.DataFrame(rows)
    # ECHAM pd2024 stress, median member
    p = pd.read_parquet(ROOT / "Data/PPE_regional/ppe_regional_monthly.parquet", columns=["ppe_id", "region", "model", "time", "stress_water"])
    t = pd.to_datetime(p.time)
    p = p.assign(year=t.dt.year, month=t.dt.month)
    for pid in ("pd2024", "pd2010"):
        q = p.loc[p.ppe_id == pid].groupby(["region", "year", "month"]).stress_water.median().rename(f"tau_{pid}").reset_index()
        M = M.merge(q, on=["region", "year", "month"], how="left")
    M.to_csv(OUT / "era5_wind_monthly.csv", index=False)
    per = lambda d: "2010" if d.year == 2010 else ("2024-25" if (d.year, d.month) < (2025, 8) else "x")  # noqa: E731
    M["period"] = M.apply(per, axis=1)
    S = M.loc[M.season & (M.period != "x")].groupby(["region", "period"]).mean(numeric_only=True).reset_index()
    S["dU_pct"] = 100 * (S.U1 / S.c_U1 - 1)
    S["E_era5_vs_ccmp_pct"] = 100 * (S.U341 / S.c_U341 - 1)
    S["E_2deg_vs_025_pct"] = 100 * (S.U341_2deg / S.U341 - 1)
    S["E_monthly_mean_pct"] = 100 * (S.U1**3.41 / S.U341 - 1)
    if "r_U1" in S:
        S["era5_vs_rss_pct"] = 100 * (S.e_U1_r / S.r_U1 - 1)
        S["ccmp_vs_rss_pct"] = 100 * (S.c_U1_r / S.r_U1 - 1)
    for pid in ("pd2024", "pd2010"):
        S[f"tau_{pid}_vs_era5_pct"] = 100 * (S[f"tau_{pid}"] / S.tau - 1)
    S.to_csv(OUT / "era5_wind_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    cols = [c for c in S if c.endswith("pct")]
    print(S[["region", "period", "sst", "U1", "c_U1", "U341", "c_U341", "c_obs_frac", "pat_rmse"] + cols].round(2).to_string(index=False))


def main():
    DST.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(16) as ex:
        for s in ex.map(month, MONTHS):
            print(s, flush=True)
    regional()


if __name__ == "__main__":
    main()
