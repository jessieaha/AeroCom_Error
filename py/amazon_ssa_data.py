"""Amazon box: SPEXone L2 pixels, POLDER-GRASP pixels and AERONET inversions, reduced to small tables.

Only the box and the columns needed are read, one month at a time. AERONET inversions come from
print_web_data_inv_v3 (open, no login); the Amazon rows are kept in Data/AERONET/inv_amazon/.
Out: Data/cache/amazon_ssa_{spexone,polder,aeronet}.parquet
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Data/cache"
LON, LAT = (-74.5, -41.5), (-18.5, -1.5)  # regions.py "amazon" (73-43 W, 17-3 S) plus 1.5 deg, for sites just outside


def spexone() -> pd.DataFrame:
    parts = []
    w = (440, 550, 670, 865)
    cols = ["lat", "lon", "date"] + [f"{v}_{k}nm" for v in ("aot", "ssa") for k in w] + ["aot_uncertainty_550nm", "ssa_uncertainty_550nm"]
    for f in sorted((ROOT / "Data/SPEXone").glob("*RTAPLAND*.parquet")):
        t = pq.read_table(f, columns=cols, filters=[("lat", ">=", LAT[0]), ("lat", "<=", LAT[1]), ("lon", ">=", LON[0]), ("lon", "<=", LON[1])])
        parts.append(t.to_pandas())
        print(f.name, len(parts[-1]), flush=True)
    d = pd.concat(parts, ignore_index=True)
    d["date"] = pd.to_datetime(d.date, utc=True).dt.tz_localize(None)
    return d


def polder() -> pd.DataFrame:
    parts = []
    for m in range(1, 13):
        with xr.open_dataset(ROOT / f"Data/POLDER_GRASP/PARASOL_POLDER_GRASP-M-MRF_2010{m:02d}.nc") as x:
            d = x.to_dataframe().reset_index(drop=True)
        lon = (d.longitude + 180) % 360 - 180
        parts.append(d.loc[lon.between(*LON) & d.latitude.between(*LAT)].assign(longitude=lon, month=m))
    return pd.concat(parts, ignore_index=True)


def aeronet() -> pd.DataFrame:
    """All points, one row per sky scan; SSA at 550 nm linear in wavelength between 440 and 675 nm."""
    parts = []
    for f in sorted((ROOT / "Data/AERONET/inv_amazon").glob("amz_*_SSA_*.csv")):
        scan, year = f.stem.split("_")[1], int(f.stem.split("_")[-1])
        d = pd.read_csv(f, na_values=[-999, -999.0], encoding="latin-1", low_memory=False)
        t = pd.DataFrame({"site": d.AERONET_Site, "time": pd.to_datetime(d["Date(dd:mm:yyyy)"] + " " + d["Time(hh:mm:ss)"], format="%d:%m:%Y %H:%M:%S"),
                          "lat": d["Latitude(Degrees)"], "lon": d["Longitude(Degrees)"], "elev": d["Elevation(m)"], "aod440": d["Coincident_AOD440nm"],
                          **{f"ssa{k}": d[f"Single_Scattering_Albedo[{k}nm]"] for k in (440, 675, 870, 1020)}})
        parts.append(t.assign(scan=scan[:3], level=scan[3:], year=year))
    d = pd.concat(parts, ignore_index=True)
    d["ssa550"] = d.ssa440 + (d.ssa675 - d.ssa440) * (550 - 440) / (675 - 440)
    return d


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("spexone", spexone), ("polder", polder), ("aeronet", aeronet)):
        t = fn()
        t.to_parquet(OUT / f"amazon_ssa_{name}.parquet", index=False)
        print(name, t.shape, t.columns.tolist())
