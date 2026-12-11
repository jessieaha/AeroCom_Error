"""Regional CCMP v3.1 wind moments for the ocean boxes (sea-salt emission predictor).

Input : Data/CCMP/moments/CCMP_moments_YYYYMM.nc (py/ccmp_wind_moments.py; 1 deg, monthly
        <U>, <U^2>, <U^3>, <U^3.41> from 6-hourly analyses, obs_frac = share of 6-hourly
        values with satellite observations).
Output: Data/PPE_regional/ccmp_regional_monthly.parquet   region, year, month, U1..U341, obs_frac
        Data/PPE_regional/ccmp_regional_seasonal.parquet  per region season and period
                                                           (2010; 2024-25 = Aug 2024 - Jul 2025, the
                                                           SPEXone months; ICON uses Sep 2024 - Aug 2025)

Masks: regions.points_in_region (box or ring + Natural Earth ocean mask), cos-lat area weights,
the same definition the regional tables use. Cells without CCMP data (sea ice, > 80 deg) are skipped.

Run: .venv-1/bin/python py/ccmp_regional.py
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import regions as reg

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Data" / "CCMP" / "moments"
OUT = ROOT / "Data" / "PPE_regional"
VARS = ["U1", "U2", "U3", "U341", "obs_frac"]
PERIODS = {"2010": [(2010, m) for m in range(1, 13)],
           "2024-25": [(2024, m) for m in range(8, 13)] + [(2025, m) for m in range(1, 8)],
           "2024-25_icon": [(2024, m) for m in range(9, 13)] + [(2025, m) for m in range(1, 9)]}


def main():
    files = sorted(SRC.glob("CCMP_moments_*.nc"))
    if not files:
        raise SystemExit(f"no files in {SRC}")
    with xr.open_dataset(files[0]) as ds:
        lat, lon = ds["latitude"].values, ds["longitude"].values
    lon2, lat2 = np.meshgrid(lon, lat)
    w = np.cos(np.deg2rad(lat2))
    names = [n for n, c in reg.REGIONS.items() if c.get("surface_type") == "ocean"]
    masks = {n: reg.points_in_region(lon2.ravel(), lat2.ravel(), n).reshape(lon2.shape) for n in names}

    rows = []
    for f in files:
        y, m = map(int, re.search(r"(\d{4})(\d{2})", f.name).groups())
        with xr.open_dataset(f) as ds:
            fields = {v: ds[v].values for v in VARS}
        for n in names:
            ok = masks[n] & np.isfinite(fields["U341"])
            if not ok.any():
                continue
            r = dict(region=n, year=y, month=m, n_cells=int(ok.sum()))
            for v in VARS:
                r[v] = float(np.sum(fields[v][ok] * w[ok]) / np.sum(w[ok]))
            rows.append(r)
    mon = pd.DataFrame(rows)
    # gustiness factor: <U^3.41> / <U>^3.41 (what a monthly-mean wind would miss)
    mon["U341_over_U1pow"] = mon["U341"] / mon["U1"] ** 3.41
    OUT.mkdir(parents=True, exist_ok=True)
    mon.to_parquet(OUT / "ccmp_regional_monthly.parquet", index=False)

    seas = []
    for n in names:
        months = set(reg.REGIONS[n]["season_months"])
        for pname, ym in PERIODS.items():
            g = mon.loc[(mon["region"] == n) & mon.apply(lambda r: (r["year"], r["month"]) in ym, axis=1)
                        & mon["month"].isin(months)]
            if g.empty:
                continue
            s = dict(region=n, period=pname, n_months=len(g))
            for v in VARS + ["U341_over_U1pow"]:
                s[v] = float(g[v].mean())
            seas.append(s)
    seas = pd.DataFrame(seas)
    seas.to_parquet(OUT / "ccmp_regional_seasonal.parquet", index=False)
    with pd.option_context("display.width", 200):
        print(seas.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
