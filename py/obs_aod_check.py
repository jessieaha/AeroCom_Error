"""SPEXone and POLDER-GRASP AOD / AE over the remote ocean against sun photometers.

Reference: AERONET Maritime Aerosol Network (ship, V3 level 2.0 daily) and remote-island
AERONET sites (V3 level 2.0 daily), Data/AERONET/. All reference values are brought to
550 and 870 nm with the 440-870 nm Angstrom exponent.
Match: same UTC day; SPEXone retrievals within 0.5 deg, POLDER 1 deg cells within 1 deg.
Outputs: figure/seasalt_constraint/obs_aod_{matches,summary,man_boxes}.csv
MAN policy: co-authorship must be offered to the cruise PIs before publication.
"""
from __future__ import annotations

import re
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

import ae_pair as ap

import regions as reg
from seasalt_constraint_run import REGIONS

ROOT = Path(__file__).resolve().parents[1]
# OUT = ROOT / "figure" / "seasalt_constraint"  # [2026-12-16, old]
OUT = ap.OUT
D = ROOT / "Data" / "AERONET"


def to_ref(t, direct=False):
    t = t.where(t > -900)
    a = t["440-870nm_Angstrom_Exponent"] if "440-870nm_Angstrom_Exponent" in t else t["440-870_Angstrom_Exponent"]
    base, lam = t["AOD_500nm"], pd.Series(500.0, t.index)
    for w in (675, 440):
        v = t[f"AOD_{w}nm"]
        use = base.isna() & v.notna()
        base, lam = base.where(~use, v), lam.where(~use, float(w))
    # return base * (550 / lam) ** (-a), a  # [2026-12-16, old] AE 440-870
    return base * (550 / lam) ** (-a), ap.photometer(t, a, direct)   # AOD at 550 nm as before, AE at the pair of the chain


def man(direct=False):
    rows = []
    for f in sorted((D / "man" / "AOD").glob("*_daily.lev20")):
        txt = f.read_text(encoding="latin-1").splitlines()
        i = next((k for k, l in enumerate(txt) if l.startswith("Date(dd:mm:yyyy)")), None)
        if i is None or len(txt) <= i + 1:
            continue
        t = pd.read_csv(StringIO("\n".join(txt[i:])), index_col=False)
        # "(int)": 500 nm interpolated for Microtops without that channel (269 of 759 cruises)
        t = t.rename(columns={"AOD_500nm(int)": "AOD_500nm"})
        num = t.drop(columns=[c for c in t if "Date" in c or "Time" in c]).apply(pd.to_numeric, errors="coerce")
        aod, ae = to_ref(num, direct)
        rows.append(pd.DataFrame(dict(src="MAN", name=f.name.replace("_daily.lev20", ""),
                                      date=pd.to_datetime(t.iloc[:, 0], format="%d:%m:%Y"),
                                      lat=num["Latitude"], lon=num["Longitude"] % 360, aod=aod, ae=ae)))
    return pd.concat(rows, ignore_index=True)


def islands():
    rows = []
    for f in sorted((D / "sites").glob("*_L20.csv")):
        txt = f.read_text(encoding="latin-1").splitlines()
        i = next(k for k, l in enumerate(txt) if l.startswith("AERONET_Site,"))
        t = pd.read_csv(StringIO("\n".join(txt[i:])), index_col=False)
        t = t.loc[t.iloc[:, 1].astype(str).str.match(r"\d\d:\d\d:\d{4}")]
        latc, lonc = [c for c in t if "Latitude" in c][0], [c for c in t if "Longitude" in c][0]
        keep = [c for c in t if re.fullmatch(r"AOD_\d+nm|440-870_Angstrom_Exponent", c)]
        num = t[keep].apply(pd.to_numeric, errors="coerce")
        aod, ae = to_ref(num)
        rows.append(pd.DataFrame(dict(src="island", name=re.sub(r"_(2010|2024)_L20\.csv", "", f.name),
                                      date=pd.to_datetime(t.iloc[:, 1], format="%d:%m:%Y"),
                                      lat=pd.to_numeric(t[latc]), lon=pd.to_numeric(t[lonc]) % 360, aod=aod, ae=ae)))
    return pd.concat(rows, ignore_index=True)


def match(ref, sat, r):
    """sat: date, lat, lon, aod, ae. Mean of the retrievals in a +-r deg window on the same day."""
    out = []
    S = {d: g for d, g in sat.groupby("date")}
    for i, p in ref.iterrows():
        g = S.get(p.date)
        if g is None:
            continue
        dl = (g.lon.values - p.lon + 180) % 360 - 180
        k = (np.abs(g.lat.values - p.lat) <= r) & (np.abs(dl) * np.cos(np.deg2rad(p.lat)) <= r)
        if k.any():
            a, b = g.aod.values[k].mean(), g.a870.values[k].mean()
            out.append((i, int(k.sum()), a, -np.log(a / b) / np.log(550 / g.lam2.values[0])))
    m = pd.DataFrame(out, columns=["i", "n_sat", "aod_sat", "ae_sat"]).set_index("i")
    return ref.join(m, how="inner")


def polder(days):
    # the column "a870" and "lam2" hold the second wavelength of the pair (440 or 870 nm)  [2026-12-16]
    two = f"AOD_{ap.second('POLDER')}"
    t = pd.read_parquet(ROOT / "Data/AP3_POLDER_Collocated/POLDER_GRASP_coloc_3h_AP3_2010_v1.parquet",
                        columns=["time", "longitude", "latitude", "AOD_550", two])
    t["date"] = pd.to_datetime(t.time).dt.normalize()
    t = t.loc[t.date.isin(days) & (t.AOD_550 > 0.01) & (t[two] > 0)]
    return t.rename(columns={"longitude": "lon", "latitude": "lat", "AOD_550": "aod", two: "a870"}).assign(lon=lambda x: x.lon % 360, lam2=float(ap.second("POLDER")))


def spexone(days):
    parts, two = [], f"aot_{ap.second('SPEXone')}nm"
    for f in sorted((ROOT / "Data/SPEXone").glob("*OCEAN*.parquet")):
        t = pd.read_parquet(f, columns=["lat", "lon", "date", "aot_550nm", two])
        t["date"] = pd.to_datetime(t.date, utc=True).dt.tz_localize(None).dt.normalize()
        t = t.loc[t.date.isin(days) & (t.aot_550nm > 0.01) & (t[two] > 0)]
        parts.append(t.rename(columns={"aot_550nm": "aod", two: "a870"}).assign(lon=lambda x: x.lon % 360, lam2=float(ap.second("SPEXone"))))
    return pd.concat(parts, ignore_index=True)


def main():
    M, I = man(), islands()
    R = pd.concat([M, I], ignore_index=True).dropna(subset=["aod", "ae", "lat", "lon"])
    R = R.loc[R.aod > 0]
    print(f"MAN level 2.0: {len(M)} ship days, {M.name.nunique()} cruises, {M.date.min():%Y-%m} to {M.date.max():%Y-%m}; "
          f"{(M.lat < -5).sum()} south of 5S. Islands: {I.groupby('name').size().to_dict()}")
    A = []
    for nm, load, r, sel in (("POLDER", polder, 1.0, R.date.dt.year == 2010),
                             ("SPEXone", spexone, 0.5, R.date >= "2024-06-01")):
        ref = R.loc[sel]
        m = match(ref, load(set(ref.date)), r)
        A.append(m.assign(sat=nm))
    A = pd.concat(A, ignore_index=True)
    A["zone"] = np.where(A.lat < -5, "south of 5S", "north of 5S")
    A.to_csv(OUT / "obs_aod_matches.csv", index=False)

    def stat(g):
        d, e = g.aod_sat - g.aod, g.ae_sat - g.ae
        n = len(g)
        rng = np.random.default_rng(0)
        keys = (g.name if False else g["name"] + g.date.dt.strftime("%Y%m")).values
        u = np.unique(keys)
        b, ba = [], []
        for _ in range(1000):
            k = np.concatenate([np.flatnonzero(keys == q) for q in rng.choice(u, len(u))])
            b.append(g.aod_sat.values[k].mean() / g.aod.values[k].mean())
            ba.append(np.nanmedian(e.values[k]))
        return pd.Series(dict(n=n, groups=len(u), ref=g.aod.mean(), sat=g.aod_sat.mean(), bias=d.mean(), med_bias=d.median(),
                              ratio=g.aod_sat.mean() / g.aod.mean(), ratio_lo=np.percentile(b, 2.5), ratio_hi=np.percentile(b, 97.5),
                              rmse=np.sqrt((d**2).mean()), r=g.aod_sat.corr(g.aod), ae_ref=g.ae.median(), ae_sat=g.ae_sat.median(),
                              ae_bias=e.median(), ae_bias_lo=np.percentile(ba, 2.5), ae_bias_hi=np.percentile(ba, 97.5)))
    rows = []
    for nm, g in A.groupby("sat"):
        for lab, q in (("south of 5S, all", g.lat < -5), ("south of 5S, ships", (g.lat < -5) & (g.src == "MAN")),
                       ("south of 5S, islands", (g.lat < -5) & (g.src == "island")),
                       ("all ocean, reference AOD < 0.15", g.aod < 0.15)):
            if q.sum() >= 5:
                rows.append(stat(g.loc[q]).rename((nm, lab)))
    T = pd.DataFrame(rows)
    T.index = pd.MultiIndex.from_tuples(T.index, names=["sat", "sample"])
    T.to_csv(OUT / "obs_aod_summary.csv")
    print(T.round(3).to_string())
    print("\nper island, south of 5S:\n", A.loc[(A.lat < -5) & (A.src == "island")].groupby(["sat", "name"])[["aod", "aod_sat", "ae", "ae_sat"]].agg("mean").round(3).assign(
        n=A.loc[(A.lat < -5) & (A.src == "island")].groupby(["sat", "name"]).size()).to_string())

    rows = []
    for r in REGIONS:
        k = reg.points_in_region(M.lon.values, M.lat.values, r)
        g = M.loc[k].dropna(subset=["aod", "ae"])
        s = g.loc[g.date.dt.month.isin(reg.REGIONS[r]["season_months"])]
        rows.append(dict(region=r, n_all=len(g), cruises=g.name.nunique(), aod_all=g.aod.mean(), n_season=len(s),
                         aod_season=s.aod.mean(), aod_season_sd=s.aod.std(), ae_season=s.ae.median()))
    B = pd.DataFrame(rows)
    B.to_csv(OUT / "obs_aod_man_boxes.csv", index=False)
    print("\nShip climatology 2004-present in the boxes (daily, level 2.0)\n", B.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
