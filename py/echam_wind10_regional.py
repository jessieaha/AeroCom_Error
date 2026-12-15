"""Monthly ECHAM 10 m wind speed per PPE member and ocean region (pd2024).

Section 5, step 1 of docs/SEASALT_CONSTRAINT_PLAN.md. The echam stream holds monthly
means only (12 records, Aug 2024 - Jul 2025), so the model gives <U> and not <U^3.41>.
<U> is enough for two checks:
  * driver: nudged model wind against CCMP <U> in the same box and months;
  * member spread of the wind (nudged, so expected to be small).

Same region weights as the PPE tables (regional_aggregates.weights_from_defs).
Output: Data/PPE_regional/ppe_wind10_regional_monthly.parquet

  PYTHONPATH=py python py/echam_wind10_regional.py --workers 16
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import xarray as xr

import PPE_set
import regional_aggregates as ra
import regions as reg
from ppe_extract_monthly import ens_id_from_name

PPE = "pd2024"
OUT = PPE_set.REGIONAL_DIR / "ppe_wind10_regional_monthly.parquet"


def echam_file(d):
    hits = [p for p in sorted(d.glob(PPE_set.FILE_GLOBS_2024["echam"])) if "restart_" not in p.name]
    if len(hits) > 1:
        raise RuntimeError(f"{d.name}: several echam files {[p.name for p in hits]}")
    return hits[0] if hits else None


def member(path, weights, names):
    ens = ens_id_from_name(path.parent.name)
    try:
        with xr.open_dataset(path, engine="netcdf4") as ds:
            t = pd.to_datetime(ds["time"].values)      # end of the averaging month
            u = ds["wind10"].values.astype(np.float64)
    except Exception as exc:
        return ens, None, f"{type(exc).__name__}: {exc}"
    if u.shape[1:] != weights.shape[1:]:
        return ens, None, f"grid {u.shape}"
    # stamps are 23:52 on the last day of the averaging month
    months = (t - pd.Timedelta(hours=1)).to_period("M").to_timestamp()
    m = np.einsum("tyx,ryx->tr", u, weights) / weights.sum(axis=(1, 2))
    df = pd.DataFrame(m, columns=names)
    df["time"] = months
    df = df.melt(id_vars="time", var_name="region", value_name="U10")
    df.insert(0, "ens", ens)
    return ens, df, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    root = PPE_set.PPE_RUNS[PPE]["root"]
    dirs = sorted((d for d in root.glob(PPE_set.PPE_PATTERN) if d.is_dir()),
                  key=lambda d: ens_id_from_name(d.name))
    files, none = [], []
    for d in dirs:
        f = echam_file(d)
        (files if f else none).append(f or d.name)
    print(f"{len(dirs)} member directories, {len(files)} with an echam file; without: {none}")

    names = [n for n, c in reg.REGIONS.items() if c.get("surface_type") == "ocean"]
    with xr.open_dataset(files[0], engine="netcdf4") as ds:
        tpl = ds["wind10"].isel(time=0, drop=True).load()
    w = ra.weights_from_defs(tpl, {n: reg.REGIONS[n] for n in names}).values
    print("regions", dict(zip(names, (w > 0).sum(axis=(1, 2)))))

    out = []
    with ProcessPoolExecutor(a.workers) as ex:
        for ens, df, err in ex.map(partial(member, weights=w, names=names), files):
            if err:
                print(f"  ens {ens}: SKIPPED {err}")
            else:
                out.append(df)
    r = pd.concat(out, ignore_index=True)
    r.insert(0, "ppe_id", PPE)
    y0, y1 = PPE_set.PPE_RUNS[PPE]["period"]
    bad = r.loc[(r.time < pd.Timestamp(y0)) | (r.time > pd.Timestamp(y1)), "time"].unique()
    print("members", r.ens.nunique(), "months", r.time.nunique(), "outside period:", bad)
    r.to_parquet(OUT, index=False)
    print("written", OUT, r.shape)


if __name__ == "__main__":
    main()
