"""SPEXone, POLDER-GRASP and VIIRS Deep Blue against all AERONET sites and ship photometers.  [2026-12-16]

py/obs_aod_check.py uses only ships and remote islands (the correction in the sea-salt chain). Here every AERONET
site is used, to show how the instruments do in general and whether the ocean bias is an ocean problem.

Daily match   AERONET V3 daily mean (level 2.0; level 1.5 where a site-month has no 2.0 yet) and the satellite mean on
              the same UTC day: SPEXone within 25 km, POLDER 1 deg cells within 100 km. At least 2 (SPEXone) retrievals.
Monthly match VIIRS Deep Blue 1 deg monthly (SNPP and NOAA-20) at sites with >= 8 days in the month.
Boxes         VIIRS against SPEXone monthly box means in the six sea-salt boxes, Aug 2024 - Aug 2025.
AE: [2026-12-16] 440-550 nm for satellites and photometers (ae_pair.py); before: satellites 550-865 / 870 against 440-870.
VIIRS has only its own ocean AE: compare with care.
Out: figure/seasalt_constraint/val_{matches.parquet,summary.csv,viirs_sites.csv,viirs_boxes.csv}
Run: sbatch jobs/obs_validation.sbatch
"""
from __future__ import annotations

import re
from io import StringIO

import numpy as np
import pandas as pd

import ae_pair as ap
import pyarrow.parquet as pq
import xarray as xr
from scipy.spatial import cKDTree

import cameo_toolbox as ct
import obs_aod_check as oac
import PPE_set as cfg
import regions as reg
from seasalt_constraint_run import REGIONS

ROOT, OUT = oac.ROOT, oac.OUT
RADIUS_KM = {"SPEXone": 25.0, "POLDER": 100.0}
MIN_RETRIEVALS = {"SPEXone": 2, "POLDER": 1}


def aeronet() -> pd.DataFrame:
    parts = []
    for f in sorted((ROOT / "Data/AERONET/all").glob("aeronet_L*.csv")):
        txt = f.read_text(encoding="latin-1").splitlines()
        i = next((k for k, l in enumerate(txt) if l.startswith("AERONET_Site,")), None)
        if i is None:
            print("no table in", f.name)
            continue
        t = pd.read_csv(StringIO("\n".join(txt[i:])), index_col=False, low_memory=False)
        t = t.loc[t.iloc[:, 1].astype(str).str.match(r"\d\d:\d\d:\d{4}")]
        latc, lonc = [c for c in t if "Latitude" in c][0], [c for c in t if "Longitude" in c][0]
        num = t[[c for c in t if re.fullmatch(r"AOD_\d+nm|440-870_Angstrom_Exponent", c)]].apply(pd.to_numeric, errors="coerce")
        aod, ae = oac.to_ref(num, direct=True)
        parts.append(pd.DataFrame(dict(src="AERONET", level=f.name[8:11], name=t.iloc[:, 0], date=pd.to_datetime(t.iloc[:, 1], format="%d:%m:%Y"),
                                       lat=pd.to_numeric(t[latc]), lon=pd.to_numeric(t[lonc]) % 360, aod=aod, ae=ae)))
    a = pd.concat(parts, ignore_index=True).dropna(subset=["aod", "ae", "lat", "lon"])
    a = a.loc[a.aod > 0]
    a["ym"] = a.date.dt.to_period("M")
    has20 = a.loc[a.level == "L20", ["name", "ym"]].drop_duplicates().assign(h=True)
    a = a.merge(has20, on=["name", "ym"], how="left")
    return a.loc[(a.level == "L20") | a.h.isna()].drop(columns="h")


def xyz(lat, lon):
    la, lo = np.deg2rad(np.asarray(lat, float)), np.deg2rad(np.asarray(lon, float))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def satellites(which: str, days: set):
    """Yields (surface, frame) one month at a time, to keep the memory small."""
    if which == "POLDER":
        t = oac.polder(days)
        yield "grid", t
        return
    # cols = ["lat", "lon", "date", "aot_550nm", "aot_865nm"]  # [2026-12-16, old]
    two = f"aot_{ap.second('SPEXone')}nm"
    cols = ["lat", "lon", "date", "aot_550nm", two]
    for f in sorted((ROOT / "Data/SPEXone").glob("Extract*.parquet")):
        t = pq.read_table(f, columns=cols).to_pandas()
        t["date"] = pd.to_datetime(t.date, utc=True).dt.tz_localize(None).dt.normalize()
        t = t.loc[t.date.isin(days) & (t.aot_550nm > 0.01) & (t[two] > 0)]
        yield ("land" if "LAND" in f.name else "ocean"), t.rename(columns={"aot_550nm": "aod", two: "a870"}).assign(lon=lambda x: x.lon % 360, lam2=float(ap.second("SPEXone")))


def daily_matches(ref: pd.DataFrame, which: str) -> pd.DataFrame:
    by_day, out = dict(tuple(ref.groupby("date"))), []
    chord = 2 * np.sin(RADIUS_KM[which] / 6371.0 / 2)
    for surface, t in satellites(which, set(by_day)):
        for d, g in t.groupby("date"):
            p = by_day[d]
            hits = cKDTree(xyz(g.lat, g.lon)).query_ball_point(xyz(p.lat, p.lon), chord)
            aod, a2 = g.aod.to_numpy(), g.a870.to_numpy()
            for i, h in zip(p.index, hits):
                if len(h) >= MIN_RETRIEVALS[which]:
                    out.append((i, surface, len(h), aod[h].mean(), a2[h].mean()))
    m = pd.DataFrame(out, columns=["i", "surface", "n_sat", "aod_sat", "a2_sat"]).set_index("i")
    # lam = 870 if which == "POLDER" else 865  # [2026-12-16, old]
    lam = ap.second(which)
    m["ae_sat"] = -np.log(m.aod_sat / m.a2_sat) / np.log(550 / lam)
    return ref.join(m, how="inner").assign(sat=which)


def stats(g: pd.DataFrame) -> dict:
    d, e = g.aod_sat - g.aod, g.ae_sat - g.ae
    hi = g.aod > 0.1                                       # AE is mostly noise at low AOD
    keys, rng = g["name"].to_numpy(), np.random.default_rng(0)
    s = g.groupby("name")[["aod_sat", "aod"]].sum().to_numpy()
    k = rng.integers(0, len(s), (2000, len(s)))
    b = s[k].sum(1)
    return dict(n=len(g), sites=len(np.unique(keys)), ref_aod=g.aod.mean(), sat_aod=g.aod_sat.mean(), bias=d.mean(), rmse=np.sqrt((d**2).mean()), r=g.aod_sat.corr(g.aod),
                ratio=g.aod_sat.mean() / g.aod.mean(), ratio_lo=np.percentile(b[:, 0] / b[:, 1], 2.5), ratio_hi=np.percentile(b[:, 0] / b[:, 1], 97.5),
                in_ee=(d.abs() <= 0.03 + 0.1 * g.aod).mean(), ae_ref=g.ae.median(), ae_sat=g.ae_sat.median(), ae_bias=e.median(), ae_rmse=np.sqrt((e**2).mean()),
                ae_bias_hi=e[hi].median(), ae_r_hi=g.ae_sat[hi].corr(g.ae[hi]))


def summary(A: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [("all", lambda g: g.aod > 0), ("land", lambda g: g.surface == "land"), ("ocean retrieval, coastal or island site", lambda g: (g.surface == "ocean") & (g.src == "AERONET")),
              ("ocean retrieval, ship", lambda g: (g.surface != "land") & (g.src == "MAN")), ("ocean retrieval, AOD < 0.1", lambda g: (g.surface == "ocean") & (g.aod < .1)),
              ("ocean retrieval, AOD 0.1-0.3", lambda g: (g.surface == "ocean") & g.aod.between(.1, .3)), ("ocean retrieval, AOD > 0.3", lambda g: (g.surface == "ocean") & (g.aod > .3)),
              ("ocean retrieval, south of 5S", lambda g: (g.surface == "ocean") & (g.lat < -5))]
    for sat, g in A.groupby("sat"):
        for lab, fn in groups:
            q = g.loc[fn(g)]
            if len(q) >= 10:
                rows.append(dict(sat=sat, sample=lab, **stats(q)))
    return pd.DataFrame(rows)


def viirs() -> xr.Dataset:
    names = {"Aerosol_Optical_Thickness_550_Ocean_Mean": "aod", "Angstrom_Exponent_Ocean_Mean": "ae", "Aerosol_Optical_Thickness_550_Land_Ocean_Mean": "aod_lo"}
    parts = []
    for f in sorted((ROOT / "Data/VIIRS").glob("*.nc")):
        y, doy = re.search(r"\.A(\d{4})(\d{3})\.", f.name).groups()
        t = pd.Timestamp(int(y), 1, 1) + pd.Timedelta(days=int(doy) - 1)
        with xr.open_dataset(f) as ds:
            lat, lon = (next(c for c in ds.variables if c.lower().startswith(k) and ds[c].ndim == 1) for k in ("latitude", "longitude"))
            d = {v: (("lat", "lon"), ds[k].where(ds[k] > -900).to_numpy()) for k, v in names.items() if k in ds}
            p = xr.Dataset(d, dict(lat=np.round(ds[lat].to_numpy().ravel(), 2), lon=np.round(ds[lon].to_numpy().ravel(), 2)))
        parts.append(p.expand_dims(time=[t], platform=[re.search(r"SNPP|NOAA2\d", f.name).group()]))
    return xr.combine_by_coords(parts).sortby("lat")


def viirs_compare(ref: pd.DataFrame, V: xr.Dataset):
    a = ref.loc[(ref.src == "AERONET") & (ref.date >= "2024-07-01")]
    m = a.groupby(["name", "ym"]).agg(lat=("lat", "first"), lon=("lon", "first"), aod=("aod", "mean"), ae=("ae", "median"), days=("aod", "size")).reset_index()
    m = m.loc[(m.days >= 8) & m.ym.dt.to_timestamp().isin(V.time.values)]
    ix = dict(time=xr.DataArray(m.ym.dt.to_timestamp().to_numpy(), dims="p"), lat=xr.DataArray(m.lat.to_numpy(), dims="p"), lon=xr.DataArray((m.lon.to_numpy() + 180) % 360 - 180, dims="p"))
    rows = []
    for pf in V.platform.values:
        s = V.sel(platform=pf).sel(time=ix["time"]).sel(lat=ix["lat"], lon=ix["lon"], method="nearest")
        for sample, va in (("ocean retrieval, coastal or island site", "aod"), ("all", "aod_lo")):
            if va in s:
                q = m.assign(aod_sat=s[va].to_numpy(), ae_sat=s["ae"].to_numpy()).dropna(subset=["aod_sat"])
                rows.append(q.assign(sat=f"VIIRS {pf}", sample=sample))
    M = pd.concat(rows, ignore_index=True)
    M.assign(ym=M.ym.astype(str)).to_csv(OUT / "val_viirs_sites.csv", index=False)
    T = pd.DataFrame([dict(sat=k[0], sample=k[1] + ", monthly", **stats(g)) for k, g in M.groupby(["sat", "sample"])])
    # boxes
    O = pd.read_parquet(cfg.REGIONAL_DIR / "obs_monthly.parquet")
    O = O.loc[(O.ppe_id == "pd2024") & O.variable.isin(["AOD", ap.sat_var("SPEXone")])].pivot_table(index=["region", "year", "month"], columns="variable", values="mean")
    lo, la = np.meshgrid(V.lon.values, V.lat.values)
    sea, w, b = ~ct.point_is_land(lo.ravel() % 360, la.ravel()), np.cos(np.deg2rad(la)), []
    for r in REGIONS:
        k = (reg.points_in_region(lo.ravel() % 360, la.ravel(), r) & sea).reshape(la.shape)
        W = xr.DataArray(np.where(k, w, 0.0), dims=("lat", "lon"))
        for pf in V.platform.values:
            s = V.sel(platform=pf)
            for t in V.time.values:
                tt = pd.Timestamp(t)
                d = s.sel(time=t)
                o = O.loc[(r, tt.year, tt.month)] if (r, tt.year, tt.month) in O.index else pd.Series(dtype=float)
                b.append(dict(region=r, platform=pf, year=tt.year, month=tt.month, season=tt.month in reg.REGIONS[r]["season_months"], AOD=float(d.aod.weighted(W).mean()), AE=float(d.ae.weighted(W).mean()),
                              SPEX_AOD=o.get("AOD", np.nan), SPEX_AE=o.get(ap.sat_var("SPEXone"), np.nan)))
    B = pd.DataFrame(b)
    B.to_csv(OUT / "val_viirs_boxes.csv", index=False)
    q = B.loc[B.season].groupby(["region", "platform"])[["AOD", "SPEX_AOD", "AE", "SPEX_AE"]].mean()
    print("\nVIIRS against SPEXone in the sea-salt boxes, box season\n", q.assign(ratio=q.SPEX_AOD / q.AOD, dAE=q.SPEX_AE - q.AE).round(3).to_string())
    return T


def main():
    pd.set_option("display.width", 260, "display.max_columns", 40)
    A, M = aeronet(), oac.man(direct=True).dropna(subset=["aod", "ae", "lat", "lon"])
    ref = pd.concat([A, M.loc[M.aod > 0]], ignore_index=True)
    print(f"AERONET: {len(A)} site days, {A.name.nunique()} sites; level 1.5 share {(A.level == 'L15').mean():.2f}; months {A.ym.min()} to {A.ym.max()}")
    D = pd.concat([daily_matches(ref.loc[ref.date.dt.year == 2010], "POLDER"), daily_matches(ref.loc[ref.date >= "2024-06-01"], "SPEXone")], ignore_index=True)
    k = D.surface == "grid"                                # POLDER cells: take the surface from the site position
    D.loc[k, "surface"] = np.where(ct.point_is_land(D.lon[k].to_numpy(), D.lat[k].to_numpy()) & (D.src[k] == "AERONET"), "land", "ocean")
    D.drop(columns="ym").to_parquet(OUT / "val_matches.parquet")
    S = pd.concat([summary(D), viirs_compare(ref, viirs())], ignore_index=True)
    S.to_csv(OUT / "val_summary.csv", index=False)
    print("\n", S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
