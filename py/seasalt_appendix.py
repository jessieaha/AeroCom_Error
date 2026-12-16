"""Appendix numbers for the sea-salt page: absorption (1 - SSA) and fine-mode fraction per box.

Out: figure/seasalt_constraint/app_absorption.csv, app_finemode.csv
Run: inside jobs/seasalt_sensitivity.sbatch
"""
import numpy as np
import pandas as pd

import atom_marine as am
import fire_constraint_check as fcc
import fire_constraint_run as fcr
import PPE_set as cfg
import regions as reg
import seasalt_constraint_run as sc
import seasalt_extras_constraint as sx


def main():
    S = sc.season_frame(fcc.load_monthly(sc.REGIONS))
    o = pd.read_parquet(cfg.REGIONAL_DIR / "obs_monthly.parquet")
    o = o.loc[o.region.isin(sc.REGIONS) & o.variable.isin(["AOD", "AAOD", "SSA"]) & o.ppe_id.isin(["AeroCom", "pd2024"])]
    o = o.loc[[m in reg.REGIONS[r]["season_months"] for r, m in zip(o.region, o.month)]]
    w = o.pivot_table(index=["region", "ppe_id"], columns="variable", values="mean").reset_index()
    P = pd.read_parquet(am.ROOT / "Data/ATom/atom_profile_columns.parquet")
    sh = am.group(P, "SH ocean 62-8S")
    rows = []
    for r in sc.REGIONS:
        d = dict(region=r)
        for x in w.loc[w.region == r].itertuples():
            s = fcr.OBS_FOR[x.ppe_id]
            d[f"{s}_AOD"], d[f"{s}_AAOD"], d[f"{s}_1mSSA"] = x.AOD, x.AAOD, x.AAOD / x.AOD
        for pid, g in S.loc[S.region == r].groupby("ppe_id"):
            v = (g.abs550aer / g.od550aer).replace([np.inf, -np.inf], np.nan).dropna()
            v = v[(v > 0) & (v < .5)]
            d[f"{pid}_n"] = len(v)
            d[f"{pid}_lo"], d[f"{pid}"], d[f"{pid}_hi"] = v.quantile([.16, .5, .84])
            d[f"{pid}_AAOD"] = g.abs550aer.median()
            q = g[["AE", "f_SS"]].assign(v=v).dropna()
            d[f"{pid}_r_rest"] = np.corrcoef(1 - q.f_SS, q.v)[0, 1] if len(q) > 5 else np.nan
        rows.append(d)
    A = pd.DataFrame(rows)
    A["atom_1mSSA"] = sh.AAOD.sum() / sh.AOD[sh.AAOD.notna()].sum()
    A["atom_AAOD"] = sh.AAOD.mean()
    A.to_csv(am.OUT / "app_absorption.csv", index=False)
    print(A.round(4).T.to_string())
    R = sx.remotap()
    e = pd.read_csv(am.OUT / "ss_extras_aerocom.csv")      # rewritten by seasalt_extras_constraint.py with the pair of the chain
    rows = []
    for r, g in e.groupby("region"):
        d = dict(region=r, obs_FMF=R.FMF[r], obs_AOD=R.AOD[r], obs_n=R.n[r])
        d["FMF_lo"], d["FMF"], d["FMF_hi"] = g.FMF.quantile([.16, .5, .84])
        d["n"], d["FMF_SS"] = int(g.FMF.notna().sum()), g.FMF_SS.median()
        q = g[["FMF", "AE", "f_SS"]].dropna()
        for c in ("FMF", "AE"):
            b = np.polyfit(q[c], q.f_SS, 1)
            d[f"slope_{c}"], d[f"icpt_{c}"], d[f"r_{c}"], d[f"rmse_{c}"] = b[0], b[1], np.corrcoef(q[c], q.f_SS)[0, 1], np.std(q.f_SS - np.polyval(b, q[c]))
        d["f_from_FMF"] = np.clip(d["icpt_FMF"] + d["slope_FMF"] * R.FMF[r], 0, 1)
        rows.append(d)
    F = pd.DataFrame(rows)
    F.to_csv(am.OUT / "app_finemode.csv", index=False)
    print(F.round(3).T.to_string())


if __name__ == "__main__":
    main()
