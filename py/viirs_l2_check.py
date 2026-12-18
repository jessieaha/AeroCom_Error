"""VIIRS L2 ocean AOD and AE of each satellite against ship and island photometers.  [2026-12-17]

Input: get_viirs_l2.py. Same reference days, window (+-0.5 deg, same UTC day) and statistics as for SPEXone in obs_aod_check.py; AE is 550-865 nm for VIIRS,
so the photometer AE is 440-870 nm. Only pixels that pass the product's quality filter (best estimate). 95 % ranges: bootstrap over site-months.
  stats     each satellite on all its matches and on the days that all satellites share; NOAA20 in collection 2.0 and 2.1
            "equal weight per site" gives every island and the ships together the same weight; this one is used as the correction (burden_only)
  pairs     satellite against satellite on the same days (sees a bias between instruments without the photometer noise)
Out: figure/seasalt_constraint/viirs_l2_{matches,stats,pairs}.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ae_pair as ap
import obs_aod_check as oac

SRC, OUT = oac.ROOT / "Data/VIIRS/L2_match", ap.OUT
ALL = ["SNPP v2.0", "NOAA20 v2.1", "NOAA21 v2.1"]
MIN_PIX = 5
# [2026-12-16] Two Amsterdam Island days have a photometer AOD of 3.3 and 1.1 (next highest 0.25) while VIIRS sees 0.11-0.18. They pull the ratio of means. Not plausible for
# this clean site, and no box has such an AOD, so reference days above 1 are left out for every satellite.
MAX_REF = 1.0


def wmedian(x, w) -> float:
    k = np.isfinite(x)
    x, w = x[k], w[k]
    o = np.argsort(x)
    c = np.cumsum(w[o]) - w[o] / 2
    return float(np.interp(.5 * w.sum(), c, x[o])) if len(x) else np.nan


def matches() -> pd.DataFrame:
    ref = pd.read_parquet(SRC / "reference.parquet")
    pair = ap.PAIR
    try:
        ap.use("550-865")
        wide = pd.concat([oac.man(), oac.islands()], ignore_index=True)[["src", "name", "date", "ae"]].rename(columns={"ae": "ae_ref"})
    finally:
        ap.use(pair)
    ref = ref.reset_index().rename(columns={"index": "i"}).merge(wide.drop_duplicates(["src", "name", "date"]), on=["src", "name", "date"], how="left")
    p = pd.concat([pd.read_parquet(f) for f in sorted(SRC.glob("pixels_*.parquet"))], ignore_index=True).dropna(subset=["aod"])
    p = p.drop_duplicates(["platform", "i", "granule", "lat", "lon"])
    g = p.groupby(["platform", "i"]).agg(n_pix=("aod", "size"), aod_sat=("aod", "mean"), a550=("aod_all", "mean"), a865=("aod865", "mean"), fmf=("fmf", "mean")).reset_index()
    g["ae_sat"] = np.log(g.a550 / g.a865) / np.log(865 / 550)               # from the mean AODs, as for the boxes
    # return g.loc[g.n_pix >= MIN_PIX].merge(ref, on="i").rename(columns={"platform": "sat"})
    g = g.loc[g.n_pix >= MIN_PIX].merge(ref, on="i").rename(columns={"platform": "sat"})
    return g.loc[g.aod < MAX_REF].reset_index(drop=True)


def stat(g, w=None) -> dict:
    d, e = g.aod_sat - g.aod, g.ae_sat - g.ae_ref
    w = np.ones(len(g)) if w is None else np.asarray(w, float)          # [2026-12-16] optional weights
    S_, R_, E_ = g.aod_sat.to_numpy(), g.aod.to_numpy(), e.to_numpy()
    keys = g["name"] + g.date.dt.strftime("%Y%m")
    idx = [np.flatnonzero(keys.to_numpy() == k) for k in keys.unique()]
    rng, b = np.random.default_rng(0), []
    for _ in range(1000):
        k = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        # b.append((g.aod_sat.to_numpy()[k].mean() / g.aod.to_numpy()[k].mean(), np.nanmedian(e.to_numpy()[k])))
        b.append(((w[k] * S_[k]).sum() / (w[k] * R_[k]).sum(), wmedian(E_[k], w[k])))
    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    return dict(n=len(g), groups=len(idx), ref=np.average(R_, weights=w), retrieved=np.average(S_, weights=w), bias=np.average(d, weights=w), ratio=(w * S_).sum() / (w * R_).sum(), ratio_lo=lo[0], ratio_hi=hi[0], ratio_median=(g.aod_sat / g.aod).median(), rmse=np.sqrt((d**2).mean()), mad=d.abs().median(),
                r=g.aod_sat.corr(g.aod), ae_ref=g.ae_ref.median(), ae_sat=g.ae_sat.median(), ae_bias=wmedian(E_, w), ae_bias_lo=lo[1], ae_bias_hi=hi[1])


def main():
    pd.set_option("display.width", 240, "display.max_columns", 40, "display.max_rows", 200)
    m = matches()
    m.to_csv(OUT / "viirs_l2_matches.csv", index=False)
    sx = pd.read_csv(OUT / "obs_aod_matches.csv", parse_dates=["date"]).query("sat == 'SPEXone' and lat < -5")
    sx_days = set(zip(sx["name"], sx.date))
    has = m.pivot_table(index="i", columns="sat", values="aod_sat")
    common = has.index[has.reindex(columns=ALL).notna().all(axis=1)]
    vers = has.index[has.reindex(columns=["NOAA20 v2.0", "NOAA20 v2.1"]).notna().all(axis=1)]
    rows = []
    for s, g in m.groupby("sat"):
        on_sx = pd.Series([(a, b) in sx_days for a, b in zip(g["name"], g.date)], g.index)
        for lab, k in (("all", g.i > -1), ("ships", g.src == "MAN"), ("islands", g.src == "island"), ("reference AOD < 0.1", g.aod < .1), ("reference AOD 0.1-0.3", g.aod.between(.1, .3)),
                       ("south of 30S", g.lat < -30), ("without La Réunion", ~g["name"].str.startswith("REUNION")), ("equal weight per site", g.i > -1), ("days all satellites share", g.i.isin(common)), ("days of the SPEXone matches", on_sx),
                       ("both NOAA20 versions", g.i.isin(vers) & s.startswith("NOAA20"))):
            if k.sum() >= 8:
                h = g.loc[k]
                site = h["name"].where(h.src == "island", "ships")
                rows.append(dict(sat=s, sample=lab, **stat(h, 1 / site.groupby(site).transform("size") if lab == "equal weight per site" else None)))
    for lab, g in (("all", sx),):
        rows.append(dict(sat="SPEXone (AE 440-550)", sample=lab, n=len(g), ref=g.aod.mean(), retrieved=g.aod_sat.mean(), ratio=g.aod_sat.mean() / g.aod.mean(), bias=(g.aod_sat - g.aod).mean(), r=g.aod_sat.corr(g.aod), ae_bias=(g.ae_sat - g.ae).median()))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "viirs_l2_stats.csv", index=False)
    ae = m.pivot_table(index="i", columns="sat", values="ae_sat")
    mon = m.drop_duplicates("i").set_index("i")
    keys = mon["name"] + mon.date.dt.strftime("%Y%m")
    pr = []
    for a, b in (("NOAA20 v2.1", "SNPP v2.0"), ("NOAA20 v2.0", "SNPP v2.0"), ("NOAA21 v2.1", "NOAA20 v2.1"), ("NOAA21 v2.1", "SNPP v2.0"), ("NOAA20 v2.1", "NOAA20 v2.0")):
        if {a, b} <= set(has):
            k = has[[a, b]].dropna().index
            u = keys[k]
            idx = [k[(u == q).to_numpy()] for q in u.unique()]
            rng = np.random.default_rng(1)
            bs = [np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))]) for _ in range(1000)]
            x = np.array([(has[a].loc[q].mean() / has[b].loc[q].mean(), (ae[a] - ae[b]).loc[q].median()) for q in bs])
            lo, hi = np.percentile(x, [2.5, 97.5], axis=0)
            pr.append(dict(a=a, b=b, n=len(k), ratio=has[a][k].mean() / has[b][k].mean(), ratio_lo=lo[0], ratio_hi=hi[0], d_ae=(ae[a] - ae[b])[k].median(), d_ae_lo=lo[1], d_ae_hi=hi[1]))
    Q = pd.DataFrame(pr)
    Q.to_csv(OUT / "viirs_l2_pairs.csv", index=False)
    print(T.round(3).to_string(index=False), "\n\n", Q.round(3).to_string(index=False))
    print("\nper site: ratio and AE bias\n", m.loc[m.src == "island"].groupby(["name", "sat"]).apply(lambda g: pd.Series(dict(n=len(g), ref=g.aod.mean(), ratio=g.aod_sat.mean() / g.aod.mean(), dAE=(g.ae_sat - g.ae_ref).median()))).round(2).unstack().to_string())


if __name__ == "__main__":
    main()
