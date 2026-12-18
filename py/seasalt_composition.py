"""What AOD is made of in the sea-salt boxes, where its error comes from, and whether sulfate needs its own constraint.  [2026-12-17]

composition()  AOD 550 nm per component, every AeroCom model and the ensemble medians. Three AeroCom ECHAM6 runs and the HAM ensembles archive species AOD
               without aerosol water; for the ensembles the water is shared by kappa x volume (as in seasalt_constraint_run), the AeroCom runs keep it as 'water / other'.
aod_split()    Error of total AOD in AOD units: emission, lifetime and MEC of sea salt, and all other aerosol. With AOD_SS = E tau MEC and
                   dAOD = (AOD_SS - AOD_SS,obs) + (AOD_rest - AOD_rest,obs)
                   AOD_SS - AOD_SS,obs = L ln(AOD_SS / AOD_SS,obs) = L (ln E + ln tau + ln MEC ratios),  L = (a - b) / ln(a / b), the logarithmic mean
               this is exact and has no cross term. It is the logarithmic split of the burden chapter, only weighted to AOD units (LMDI, Ang 2005).
joint()        AeroCom, one model left out: how well does AE give sea salt, sulfate and their sum? And what would a known sulfate share add?
wet()          Wet removal rate of sea salt: across models (one value per box) and inside each model (months), against rain.
Out: figure/seasalt_constraint/comp_{models,median,aod_split,aod_split_models,joint,joint_burden,wet}.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import figure_book as fb
import fire_constraint_check as fcc
import seasalt_constraint_run as sc
import seasalt_drywet as dw
import seasalt_sensitivity as ss
import seasalt_so4 as s4

OUT, SIX, WINDY = ss.OUT, ss.SIX, ss.WINDY
PARTS = ["SS", "SO4", "OA", "BC", "DU", "other"]
KEY = "AOD and AE corrected"


def composition(S) -> tuple[pd.DataFrame, pd.DataFrame]:
    S = S.copy()
    ham = S.ppe_id.isin(fcc.HAM).to_numpy()
    vol = {k: S[f"load{k}"] / fcc.RHO[k] for k in fcc.KAPPA}
    kv = sum(fcc.KAPPA[k] * vol[k] for k in fcc.KAPPA)
    spec = S[fcc.SPECIES_AOD].fillna(0).sum(axis=1)
    rest = (S.od550aer - spec).clip(lower=0)
    wet = lambda k: np.where(ham, rest * fcc.KAPPA[k] * vol[k] / kv, 0)                                 # noqa: E731
    T = pd.DataFrame({"region": S.region, "ppe_id": S.ppe_id, "model": S.model, "AOD": S.od550aer, "SS": S.od550ss + wet("ss"), "SO4": S.od550so4 + wet("so4"),
                      "OA": S.od550oa + wet("oa"), "BC": S.od550bc, "DU": S.od550dust})
    T = T.loc[S.od550ss.notna() & S.od550so4.notna()]
    T["water_apart"] = ~T.ppe_id.isin(fcc.HAM) & (spec < .6 * S.od550aer)                                 # species AOD archived without water
    T["other"] = (T.AOD - T[PARTS[:-1]].fillna(0).sum(axis=1)).clip(lower=0)
    # ensemble view: mean share of the members times the median AOD, so that the parts add up
    g = T.loc[~T.water_apart].copy()
    g[PARTS] = g[PARTS].fillna(0).div(g.AOD, axis=0)
    M = g.groupby(["region", "ppe_id"]).agg(AOD=("AOD", "median"), n=("AOD", "size"), **{p: (p, "mean") for p in PARTS}).reset_index()
    tot = M[PARTS].sum(axis=1)
    M[PARTS] = M[PARTS].div(tot, axis=0)
    q = g.groupby(["region", "ppe_id"])[["SS", "SO4"]].quantile([.16, .84]).unstack()
    q.columns = [f"{a}_{'lo' if b < .5 else 'hi'}" for a, b in q.columns]
    return T, M.merge(q.reset_index(), on=["region", "ppe_id"])


def aod_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    A = pd.read_csv(OUT / "ss_attribution_atom.csv")
    A = A.loc[(A.obs_aod == KEY) & A.region.isin(SIX)].replace([np.inf, -np.inf], np.nan).dropna(subset=["dE", "dtau", "dMEC", "dAOD"]).copy()
    o = A.AOD_SS_hat
    m = o * np.exp(A.dAOD_SS)
    L = np.where(np.isclose(m, o), o, (m - o) / A.dAOD_SS)
    for k, c in (("emission", "dE"), ("lifetime", "dtau"), ("MEC", "dMEC")):
        A[k] = L * A[c]
    A["sea salt"] = m - o
    A["other aerosol"] = A.dAOD - A["sea salt"]
    A["AOD_mod"] = A.AOD_obs + A.dAOD
    A["closure"] = A.emission + A.lifetime + A.MEC + A["other aerosol"] - A.dAOD
    A["abs_parts"] = A[["emission", "lifetime", "MEC", "other aerosol"]].abs().sum(axis=1)               # compensation: |dAOD| / sum of |parts|
    cols = ["AOD_obs", "AOD_SS_hat", "emission", "lifetime", "MEC", "sea salt", "other aerosol", "dAOD", "AOD_mod", "abs_parts", "closure"]
    A["abs_dAOD"] = A.dAOD.abs()
    # GISS-OMA has an AOD of 0.3-0.7 in the boxes, several times any other model; it would set the AeroCom mean. Listed per model, not in the mean.
    A["outlier"] = A.model.str.contains("GISS") & (A.ppe_id == "AeroCom")
    A_, A = A, A.loc[~A.outlier]
    G = A.groupby(["region", "ppe_id", "obs"])[cols + ["abs_dAOD"]].mean().reset_index().merge(A.groupby(["region", "ppe_id"]).size().rename("n").reset_index())
    G["cancel"] = 1 - G.abs_dAOD / G.abs_parts
    return G, A_[["region", "ppe_id", "model", "obs", "outlier", *cols]]


def joint(S) -> tuple[pd.DataFrame, pd.DataFrame]:
    a = S.loc[S.ppe_id == "AeroCom"].copy()
    a["f_both"] = a.f_SS + a.f_SO4
    rows, pool = [], []
    for r, g in a.groupby("region"):
        g = g.dropna(subset=["AE", "f_SS", "f_SO4"])
        for y, lab in (("f_SS", "sea salt"), ("f_SO4", "sulfate"), ("f_both", "sea salt + sulfate")):
            e0, e = dw.loo_line(g, [], y), dw.loo_line(g, ["AE"], y)
            s = fb.stats(g.AE, g[y])
            rows.append(dict(region=r, target=lab, n=len(g), mean=g[y].mean(), sd=g[y].std(), r=s["r"], p=s["p"], rms_mean=ss.rms(e0), rms_AE=ss.rms(e),
                             rel_AE=ss.rms(e) / g[y].mean()))
        # sea-salt share from AE alone, or as (sea salt + sulfate from AE) - (sulfate known within a given error)
        e1, e2 = dw.loo_line(g, ["AE"], "f_SS"), dw.loo_line(g, ["AE"], "f_both")
        pool.append(dict(region=r, case="AE alone", so4_error=np.nan, rms=ss.rms(e1)))
        for sd in (0, .1, .2, .3, .5):
            d4 = g.f_SO4.to_numpy()[:, None] * (np.exp(np.random.default_rng(2).normal(0, sd, (len(g), 500))) - 1)
            pool.append(dict(region=r, case="sum from AE, sulfate known", so4_error=sd, rms=float(np.sqrt(((e2[:, None] - d4) ** 2).mean()))))
    pool = pd.DataFrame(pool)
    # what it does to the burden error: only the share term of the budget changes
    b = pd.read_csv(OUT / "burden_budget.csv").pivot(index="region", columns="term", values="sd")
    k = pool.loc[pool.case == "AE alone"].set_index("region").rms
    pool["sd_lnB"] = [np.sqrt((b.loc[r] ** 2).sum() - b.loc[r, "share relation"] ** 2 * (1 - (v / k[r]) ** 2)) for r, v in zip(pool.region, pool.rms)]
    return pd.DataFrame(rows), pool


def wet(S) -> pd.DataFrame:
    a = S.loc[(S.ppe_id == "AeroCom") & S.lnkw.notna()]
    rows = []
    for r, g in a.groupby("region"):
        for x, lab in (("ln_pr", "rain"), ("ln_ft", "share above the boundary layer"), ("AE", "AE"), ("lnB", "burden")):
            h = g.dropna(subset=[x])
            if len(h) > 5:
                s = fb.stats(h[x], h.lnkw)
                rows.append(dict(view="across models", group=r, x=lab, n=len(h), r=s["r"], p=s["p"], slope=s["slope"]))
    m = ss.monthly()
    m = m.loc[(m.ppe_id == "AeroCom") & m.region.isin(SIX)].copy()
    pr = next(c for c in ("precip_x", "precip") if c in m)
    m["y"] = np.log((m.wetss.abs() / m.loadss * 86400).where(lambda v: (v > 0) & (v < 50)))
    m["x"] = np.log(m[pr].where(m[pr] > 0))
    m = m.replace([np.inf, -np.inf], np.nan).dropna(subset=["x", "y"])
    m = m.loc[m.model.isin(a.model)]
    for mod, g in m.groupby("model"):                        # all months of the six boxes; box means removed: the month-to-month signal only
        if len(g) < 24:
            continue
        for lab, h in (("inside a model, all boxes and months", g), ("inside a model, months only", g.assign(x=g.x - g.groupby("region").x.transform("mean"), y=g.y - g.groupby("region").y.transform("mean")))):
            s = fb.stats(h.x, h.y)
            rows.append(dict(view=lab, group=mod, x="rain", n=len(h), r=s["r"], p=s["p"], slope=s["slope"]))
    # the same rain, different removal: rate at 3 mm/day predicted by each model's own line
    for mod, g in m.groupby("model"):
        if len(g) >= 24:
            c = np.polyfit(g.x, g.y, 1)
            rows.append(dict(view="rate at 3 mm/day", group=mod, x="rain", n=len(g), rate=np.exp(np.polyval(c, np.log(3))), slope=c[0], intercept=c[1], rain_lo=np.exp(g.x.quantile(.05)), rain_hi=np.exp(g.x.quantile(.95))))
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 240, "display.max_columns", 40, "display.max_rows", 200)
    S = s4.table()
    T, M = composition(S)
    G, A = aod_split()
    J, Jb = joint(S)
    W = wet(S)
    for n, d in (("models", T), ("median", M), ("aod_split", G), ("aod_split_models", A), ("joint", J), ("joint_burden", Jb), ("wet", W)):
        d.to_csv(OUT / f"comp_{n}.csv", index=False)
    print("composition\n", M.round(3).to_string(index=False))
    print("\nAOD split, AOD units; largest closure error", float(A.closure.abs().max()), "\n", G.round(4).to_string(index=False))
    print("\njoint\n", J.round(3).to_string(index=False), "\n", Jb.pivot_table(index=["case", "so4_error"], columns="region", values=["rms", "sd_lnB"], dropna=False).dropna(how="all").round(3).T.to_string())
    print("\nwet\n", W.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
