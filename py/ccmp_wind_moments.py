"""CCMP v3.1 10 m wind (RSS) for the sea-salt emission predictor.

Source: https://data.remss.com/ccmp/v03.1/  (no login; same product as PO.DAAC CCMP_WINDS_10M6HR_L4_V3.1)
Reference: Mears, C. et al. 2022, Remote Sensing 14, 4230 (CCMP v3.0); v3.1 adds ERA5 background updates.

Sea-salt emission scales with ~U10^3.41 (Monahan / Gong), so the monthly mean of U^n is needed,
not (mean U)^n. The RSS monthly files only hold mean u, v, w. This script therefore:

  monthly  : downloads the RSS monthly-mean files            -> Data/CCMP/monthly/
  moments  : streams the daily 6-hourly files, accumulates per month
             <U>, <U^2>, <U^3>, <U^3.41> and the fraction of 6-hourly values with
             satellite observations (nobs > 0), coarsens to 1 deg, deletes the raw file
                                                             -> Data/CCMP/moments/CCMP_moments_YYYYMM.nc

Months: 2010-01..2010-12 (POLDER / AeroCom / ECHAM 2010) and 2024-08..2025-08 (SPEXone, ECHAM / ICON 2024-25).

Run (login node, network-bound, ~1 CPU):
  .venv-1/bin/python py/ccmp_wind_moments.py monthly
  for w in 0 1 2 3; do nohup .venv-1/bin/python py/ccmp_wind_moments.py moments $w 4 > Data/logs/ccmp_moments_w$w.log 2>&1 & done
  (one daily file is 33 MB; RSS serves ~0.3 MB/s per connection, so 4 workers take ~5-6 h)
"""
from __future__ import annotations

import calendar
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Data" / "CCMP"
URL = "https://data.remss.com/ccmp/v03.1"
MONTHS = [(2010, m) for m in range(1, 13)] + [(2024, m) for m in range(8, 13)] + [(2025, m) for m in range(1, 9)]
POWERS = {"U1": 1.0, "U2": 2.0, "U3": 3.0, "U341": 3.41}


def fetch(url: str, dest: Path) -> bool:
    r = subprocess.run(["curl", "-sS", "-f", "--retry", "3", "-o", str(dest), url], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  FAILED {url}: {r.stderr.strip()}", flush=True)
        dest.unlink(missing_ok=True)
        return False
    return True


def monthly():
    d = OUT / "monthly"
    d.mkdir(parents=True, exist_ok=True)
    for y, m in MONTHS:
        name = f"CCMP_Wind_Analysis_{y}{m:02d}_monthly_mean_V03.1_L4.nc"
        if (d / name).exists() and (d / name).stat().st_size > 1e6:
            continue
        ok = fetch(f"{URL}/Y{y}/M{m:02d}/{name}", d / name)
        print(f"{name}: {'ok' if ok else 'missing'}", flush=True)


def coarsen(a: np.ndarray, f: int = 4) -> np.ndarray:
    """0.25 deg (720 x 1440) -> 1 deg mean (180 x 360), NaN-aware."""
    ny, nx = a.shape
    b = a.reshape(ny // f, f, nx // f, f)
    return np.nanmean(b, axis=(1, 3))


def moments(worker: int = 0, nworkers: int = 1):
    d = OUT / "moments"
    d.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"ccmp_w{worker}_", dir=str(OUT)))
    try:
        for y, m in MONTHS[worker::nworkers]:
            out = d / f"CCMP_moments_{y}{m:02d}.nc"
            if out.exists():
                continue
            acc = {k: None for k in POWERS}
            acc_obs, n, lat, lon = None, 0, None, None
            ndays = calendar.monthrange(y, m)[1]
            for day in range(1, ndays + 1):
                name = f"CCMP_Wind_Analysis_{y}{m:02d}{day:02d}_V03.1_L4.nc"
                f = tmp / name
                if not fetch(f"{URL}/Y{y}/M{m:02d}/{name}", f):
                    continue
                with xr.open_dataset(f) as ds:
                    ws = ds["ws"].values.astype("float64") if "ws" in ds else np.hypot(ds["uwnd"].values, ds["vwnd"].values)
                    nobs = ds["nobs"].values.astype("float64")
                    lat, lon = ds["latitude"].values, ds["longitude"].values
                f.unlink()
                for k, p in POWERS.items():
                    s = np.nansum(ws ** p, axis=0)
                    acc[k] = s if acc[k] is None else acc[k] + s
                o = np.sum(nobs > 0, axis=0).astype("float64")
                acc_obs = o if acc_obs is None else acc_obs + o
                n += ws.shape[0]
            if n == 0:
                print(f"{y}-{m:02d}: no data", flush=True)
                continue
            lat1 = lat.reshape(-1, 4).mean(axis=1)
            lon1 = lon.reshape(-1, 4).mean(axis=1)
            dv = {k: (("latitude", "longitude"), coarsen(v / n).astype("float32"),
                      {"long_name": f"monthly mean of U10^{POWERS[k]:g} (6-hourly)", "units": f"(m s-1)^{POWERS[k]:g}"})
                  for k, v in acc.items()}
            dv["obs_frac"] = (("latitude", "longitude"), coarsen(acc_obs / n).astype("float32"),
                              {"long_name": "fraction of 6-hourly analyses with satellite observations (nobs>0)"})
            xr.Dataset(dv, coords={"latitude": lat1, "longitude": lon1},
                       attrs={"source": "RSS CCMP v3.1 6-hourly, data.remss.com", "n_times": n,
                              "month": f"{y}-{m:02d}", "coarsened": "0.25 -> 1 deg mean of moments"}
                       ).to_netcdf(out)
            print(f"{y}-{m:02d}: {n} analyses -> {out.name}", flush=True)
    finally:
        for f in tmp.glob("*"):
            f.unlink()
        tmp.rmdir()


if __name__ == "__main__":
    if sys.argv[1] == "monthly":
        monthly()
    else:  # moments [worker nworkers]
        moments(*(int(a) for a in sys.argv[2:4]))
