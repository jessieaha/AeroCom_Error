"""Liquid water path of the ECHAM-HAM 2024-25 members over the ocean boxes.  [2026-12-17]

Input : PPE_ENS_<n>/xlvi_hifreq.nc (monthly means, Aug 2024 - Jul 2025, kg m-2; not xlvi_echam.nc, which is about 259 times too small), read from the folder given as argument as <n>.nc
Output: Data/PPE_regional/echam_lwp_regional_monthly.parquet (model, region, month, lwp)
Run: PYTHONPATH=py:. python py/echam_lwp_regional.py <folder>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import aerocom_data as ad
import regional_aggregates as ra
import regions as reg

ROOT = Path(__file__).resolve().parents[1]


def main():
    names = [n for n, c in reg.REGIONS.items() if c.get("surface_type") == "ocean"]
    defs, w, rows = {n: reg.REGIONS[n] for n in names}, None, []
    for f in sorted(Path(sys.argv[1]).glob("*.nc"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0):
        with xr.open_dataset(f, decode_times=False) as d:
            x = ad.normalize_longitude(d[["xlvi"]].load()).sortby("lat")["xlvi"]
            days = d.time.values
        if len(days) != 12:
            print("skip", f.name, len(days))
            continue
        # the stamp is the end of the month: 0.5 d back gives the month itself
        mon = (pd.Timestamp("2024-04-01") + pd.to_timedelta(days - 1, unit="D")).month
        w = ra.weights_from_defs(x.isel(time=0, drop=True), defs) if w is None else w
        m = ra.regional_means(x.expand_dims(ens=[0]), w)[0]
        rows.append(pd.DataFrame(m, columns=names).assign(month=mon, model=f.stem).melt(["month", "model"], var_name="region", value_name="lwp"))
    r = pd.concat(rows, ignore_index=True)
    r.to_parquet(ROOT / "Data/PPE_regional/echam_lwp_regional_monthly.parquet", index=False)
    print(r.shape, sorted(r.month.unique()), r.groupby("region").lwp.describe()[["mean", "std", "min", "max"]].round(4).to_string())


if __name__ == "__main__":
    main()
