"""Sulfate in the sea-salt boxes: how much is there, and does it disturb the sea-salt constraint?  [2026-12-17]

1. shares()  SO4 and sea salt in AOD, burden, dry and wet deposition; dry fraction of sea salt alone and of sea salt + SO4.
2. leak()    Does the SO4 share explain what the relation f_SS ~ AE misses? Leave-one-out residual against the SO4 share.
3. scale()   SO4 AOD of every model times 0.5 and 2, sea salt unchanged. AOD and AE change, the chain is applied again, and the retrieved
             sea-salt AOD should not move. The AE 440-550 of SO4 itself is not archived: 1.7 is used, range 1.3-2.1.
4. dry()     Is AE linked to dry deposition of sea salt, or only to that of sea salt + SO4 together?
HAM: species AOD excludes water; SO4 and sea salt get their kappa x volume part of it, as in seasalt_constraint_run.
Out: figure/seasalt_constraint/so4_{shares,leak,scale,dry}.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import figure_book as fb
import fire_constraint_check as fcc
import seasalt_constraint_run as sc
import seasalt_drywet as dw
import seasalt_sensitivity as ss

OUT, SIX, WINDY, ROOT = ss.OUT, ss.SIX, ss.WINDY, ss.ROOT
SO4_AE = 1.7


def table() -> pd.DataFrame:
    S = dw.table()
    S = S.loc[S.region.isin(SIX)].copy()
    ham = S.ppe_id.isin(fcc.HAM).to_numpy()
    vol = {k: S[f"load{k}"] / fcc.RHO[k] for k in fcc.KAPPA}
    kv = sum(fcc.KAPPA[k] * vol[k] for k in fcc.KAPPA)
    rest = (S.od550aer - S[fcc.SPECIES_AOD].sum(axis=1, min_count=5)).clip(lower=0)
    S["AOD_SO4"] = S.od550so4 + np.where(ham, rest * fcc.KAPPA["so4"] * vol["so4"] / kv, 0)
    S["f_SO4"] = (S.AOD_SO4 / S.od550aer).where(S.f_SS.notna())
    S["b_SO4"] = S.loadso4 / (S.loadso4 + S.loadss)
    ok = S.kd.notna() & S.kw.notna() & ~S.model.str.startswith("INCA")          # reported fluxes in the right units
    D, W, d4, w4 = (S[c].abs().where(ok) for c in ("dryss", "wetss", "dryso4", "wetso4"))
    S["dry_SS"], S["dry_SO4"], S["dry_both"] = D / (D + W), d4 / (d4 + w4), (D + d4) / (D + W + d4 + w4)
    S["d_SO4"] = (d4 + w4) / (D + W + d4 + w4)
    S["lnk_both"] = np.log((D + d4) / (S.loadss + S.loadso4) * 86400)
    return S


def leak(S) -> pd.DataFrame:
    rows = []
    for r, g in S.loc[S.ppe_id == "AeroCom"].groupby("region"):
        g = g.dropna(subset=["AE", "f_SS", "f_SO4"])
        e1, e2 = -dw.loo_line(g, ["AE"], "f_SS"), -dw.loo_line(g, ["AE", "f_SO4"], "f_SS")
        s = fb.stats(g.f_SO4, pd.Series(e1, g.index))
        rows.append(dict(region=r, n=len(g), f_SO4=g.f_SO4.median(), r_AE_SO4=g.AE.corr(g.f_SO4), r_resid_SO4=s["r"], p=s["p"], rms_AE=ss.rms(e1), rms_AE_SO4=ss.rms(e2)))
    return pd.DataFrame(rows)


def scale(S) -> pd.DataFrame:
    rows = []
    for r, g in S.groupby("region"):
        a = g.loc[g.ppe_id == "AeroCom"]
        tr = sc.train(a)
        for pid, h in g.dropna(subset=["AE", "f_SS", "AOD_SO4"]).groupby("ppe_id"):
            for ae4 in (1.3, SO4_AE, 2.1):
                for k in (.5, 2):
                    up = lambda ae: (550 / 440) ** ae                                       # noqa: E731
                    d5 = (k - 1) * h.AOD_SO4
                    a5, a4 = h.od550aer + d5, h.od550aer * up(h.AE) + d5 * up(ae4)
                    new = ss.share(tr, np.log(a4 / a5) / np.log(550 / 440)) * a5 / (ss.share(tr, h.AE) * h.od550aer)
                    rows.append(dict(region=r, set=pid, so4_ae=ae4, factor=k, dAOD=float((a5 / h.od550aer).median()), dAODss=float(new.median()), lo=float(new.quantile(.05)), hi=float(new.quantile(.95))))
    return pd.DataFrame(rows)


def dry(S) -> pd.DataFrame:
    rows = []
    for drop in ("", "CY4[256]R1"):
        for lab, y in (("sea salt, dry rate", "lnkd"), ("sea salt + SO4, dry rate", "lnk_both"), ("sea salt, dry fraction", "dry_SS"), ("sea salt + SO4, dry fraction", "dry_both"), ("SO4, dry fraction", "dry_SO4")):
            for r, g in S.loc[S.ppe_id == "AeroCom"].groupby("region"):
                g = g.loc[~g.model.str.contains(drop)] if drop else g
                g = g.dropna(subset=["AE", y, "lnk_both"])
                s = fb.stats(g.AE, g[y])
                rows.append(dict(quantity=lab, sample="without IFS" if drop else "all", region=r, n=len(g), median=g[y].median(), r=s["r"], p=s["p"]))
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 300)
    S = table()
    sh = S.groupby(["region", "ppe_id"])[["f_SS", "f_SO4", "b_SO4", "d_SO4", "dry_SS", "dry_SO4", "dry_both"]].median().reset_index()
    P = pd.read_parquet(ROOT / "Data/ATom/atom_profile_columns.parquet")
    g = P.loc[P.full & P.ocean & P.lat.between(-62, -8)]
    sh = pd.concat([sh, pd.DataFrame([dict(region="ATom 62-8S", ppe_id="measured (SO4 with OA in AOD)", f_SS=g.AOD_SS.sum() / g.AOD.sum(), f_SO4=g.AOD_SO4OA.sum() / g.AOD.sum(), b_SO4=g.B_SO4.sum() / (g.B_SO4.sum() + g.B_SS.sum()))])])
    d = dry(S)
    for n, t in (("shares", sh), ("leak", leak(S)), ("scale", scale(S)), ("dry", d)):
        t.to_csv(OUT / f"so4_{n}.csv", index=False)
    print("shares\n", sh.round(2).to_string(index=False), "\n\nleak\n", leak(S).round(3).to_string(index=False))
    q = scale(S)
    print("\nscale: retrieved sea-salt AOD after / before\n", q.pivot_table(index=["set", "factor", "so4_ae"], columns="region", values="dAODss").round(2).to_string())
    print("AOD after / before\n", q.loc[q.so4_ae == SO4_AE].pivot_table(index=["set", "factor"], columns="region", values="dAOD").round(2).to_string())
    print("\ndry\n", d.groupby(["sample", "quantity"], sort=False).agg(n=("n", "max"), median=("median", "median"), r_min=("r", "min"), r_med=("r", "median"), r_max=("r", "max"), boxes_p05=("p", lambda v: int((v < .05).sum()))).round(2).to_string())


if __name__ == "__main__":
    main()
