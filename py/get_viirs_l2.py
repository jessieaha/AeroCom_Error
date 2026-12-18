"""VIIRS Deep Blue / SOAR L2 ocean retrievals around ship and island photometer days south of 5S.  [2026-12-17]

For every reference day of obs_aod_check.py from June 2024 on, the daytime granules that cover the position are fetched one by
one, the ocean pixels within +-0.5 deg are kept (the SPEXone window), and the granule is deleted. Network bound; 8 connections.
  SNPP    collection 2.0 (2.1 has no L2 files for this period)
  NOAA20  collections 2.1 and 2.0, so a version effect can be told from a satellite effect
  NOAA21  collection 2.1
Earthdata login from ~/.netrc. Restart safe: finished granules are listed in the done file.
Out: Data/VIIRS/L2_match/{pixels_*.parquet,done.txt}   Run: python py/get_viirs_l2.py
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import netCDF4
import numpy as np
import pandas as pd

import obs_aod_check as oac

DST = oac.ROOT / "Data/VIIRS/L2_match"
COLL = {"SNPP v2.0": "C2600303218-LAADS", "NOAA20 v2.1": "C4218100848-LAADS", "NOAA21 v2.1": "C4218210959-LAADS", "NOAA20 v2.0": "C2600305692-LAADS"}
R = 0.5
VAR = {"aod": "Aerosol_Optical_Thickness_550_Ocean_Best_Estimate", "aod_all": "Aerosol_Optical_Thickness_550_Ocean", "ae": "Angstrom_Exponent_Ocean_Best_Estimate",
       "fmf": "Fine_Mode_Fraction_550_Ocean_Best_Estimate", "qa": "Aerosol_Optical_Thickness_QA_Flag_Ocean", "type": "Aerosol_Type_Ocean"}
LOCK, NC = Lock(), Lock()                                    # netCDF4 is not thread safe


def references() -> pd.DataFrame:
    r = pd.concat([oac.man(), oac.islands()], ignore_index=True).dropna(subset=["aod", "ae", "lat", "lon"])
    return r.loc[(r.aod > 0) & (r.date >= "2024-06-01") & (r.lat < -5)].reset_index(drop=True)


def cmr(coll: str, box: str, t0: str, t1: str) -> list:
    u = f"https://cmr.earthdata.nasa.gov/search/granules.json?concept_id={coll}&bounding_box={box}&temporal={t0},{t1}&day_night_flag=day&page_size=2000"
    for k in range(4):
        try:
            return json.load(urllib.request.urlopen(u, timeout=90))["feed"]["entry"]
        except Exception as e:                               # noqa: BLE001
            err = e
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"CMR failed: {err}")


def todo(ref: pd.DataFrame) -> dict:
    """{(platform, link): set of reference rows}"""
    jobs = {}
    for pf, coll in COLL.items():
        for (src, nm), g in ref.groupby(["src", "name"]):
            parts = [g] if src == "island" else [g.loc[[i]] for i in g.index]
            for p in parts:
                lon = (p.lon.mean() + 180) % 360 - 180
                box = f"{max(lon - R, -180):.3f},{p.lat.mean() - R:.3f},{min(lon + R, 180):.3f},{p.lat.mean() + R:.3f}"
                days = {d.strftime("%Y-%m-%d"): i for i, d in p.date.items()}
                for e in cmr(coll, box, f"{p.date.min():%Y-%m-%d}T00:00:00Z", f"{p.date.max():%Y-%m-%d}T23:59:59Z"):
                    i = days.get(e["time_start"][:10])
                    if i is not None:
                        link = next(q["href"] for q in e["links"] if q["href"].startswith("https") and q["href"].endswith(".nc"))
                        jobs.setdefault((pf, link), set()).add(i)
    return jobs


def one(job, ref, tmp):
    (pf, link), rows = job
    f = os.path.join(tmp, link.split("/")[-1])
    for k in range(3):
        c = subprocess.run(["curl", "-s", "-f", "-n", "-L", "--max-time", "300", "-c", "/dev/null", "-b", "/dev/null", "-o", f, link]).returncode
        if c == 0:
            break
        time.sleep(5)
    if c != 0:
        return pf, link, None
    out = []
    try:
        with NC, netCDF4.Dataset(f) as d:
            la, lo = d["Latitude"][:].filled(np.nan), d["Longitude"][:].filled(np.nan) % 360
            for i in rows:
                p = ref.loc[i]
                dl = (lo - p.lon + 180) % 360 - 180
                k = (np.abs(la - p.lat) <= R) & (np.abs(dl) * np.cos(np.deg2rad(p.lat)) <= R)
                if k.any():
                    v = {n: np.ma.filled(d[x][:].astype(float), np.nan)[k] for n, x in VAR.items()}
                    sp = np.ma.filled(d["Spectral_Aerosol_Optical_Thickness_Ocean"][:4].astype(float), np.nan)[:, k]
                    q = pd.DataFrame(dict(i=i, platform=pf, granule=os.path.basename(f), lat=la[k], lon=lo[k], **v, aod488=sp[0], aod670=sp[2], aod865=sp[3]))
                    out.append(q.loc[q.aod_all > -900])
    finally:
        os.unlink(f)
    return pf, link, pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main():
    DST.mkdir(parents=True, exist_ok=True)
    ref = references()
    ref.to_parquet(DST / "reference.parquet")
    done_file = DST / "done.txt"
    done = set(done_file.read_text().split("\n")) if done_file.exists() else set()
    jobs = {k: v for k, v in todo(ref).items() if k[1] not in done}
    print(len(ref), "reference days;", len(jobs), "granules to fetch;", pd.Series([k[0] for k in jobs]).value_counts().to_dict(), flush=True)
    buf, names, n, bad = [], [], 0, 0

    def flush():
        if buf:
            pd.concat(buf, ignore_index=True).to_parquet(DST / f"pixels_{int(time.time() * 1000)}.parquet")
            buf.clear()
        with done_file.open("a") as h:
            h.write("".join(x + "\n" for x in names))
        names.clear()

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp, ThreadPoolExecutor(8) as pool:
        for pf, link, q in pool.map(lambda j: one(j, ref, tmp), jobs.items()):
            n += 1
            if q is None:
                bad += 1
                print("failed", link, flush=True)
                if bad > 40:
                    raise SystemExit("too many failures")
                continue
            names.append(link)
            if len(q):
                buf.append(q)
            if n % 100 == 0:
                flush()
                print(n, "done", bad, "failed", time.strftime("%H:%M"), flush=True)
    flush()
    print("finished", n, "failed", bad, flush=True)


if __name__ == "__main__":
    main()
