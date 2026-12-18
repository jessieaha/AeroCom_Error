"""Split the AOD into sea salt and smoke with AE and 1-SSA together.  [2026-12-17]

Boxes from smoke_salt_screen.py: SMOKE_SEA (15-25S, 15W-13E, Aug-Oct) and SMOKE_SWA (25-40S, 50-20W, Aug-Sep).
f_SS and f_BB (BC + OA) are fitted linearly over AeroCom on AE 440-550, on 1-SSA (550 nm) or on both.
loo()   leave one AeroCom model out.  osse()  truth = model, AeroCom (left out) or ensemble member; noise on AOD, AE and 1-SSA.
apply() POLDER 2010 and SPEXone 2024 (harmonized with the ensemble fit, photometer correction of AOD and AE as in the sea-salt chain).
The AE correction comes from clean marine matches, so it is an assumption here.
Out: figure/seasalt_constraint/smoke_{points,loo,osse,applied,spread}.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import fire_constraint_check as fcc
import ppe_io
import regions as reg
import seasalt_constraint_run as sc
import seasalt_drywet as dw
import seasalt_sensitivity as ss

BOXES = {"SMOKE_SEA": [8, 9, 10], "SMOKE_SWA": [8, 9]}
OUT, POLY = ss.OUT, ss.POLY
X = {"median of the models": [], "AE": ["AE"], "1-SSA": ["oms"], "AE + 1-SSA": ["AE", "oms"]}
S_OMS = [0.0, 0.01, 0.022]            # error of 1-SSA; 0.022 is the value used for both satellites in obs_homogenize
N = 200


def data() -> pd.DataFrame:
    reg.REGIONS.update({b: dict(season_months=m) for b, m in BOXES.items()})          # known to this script only
    parts, keep = [], sc.REGIONS
    for b in BOXES:
        t = fcc.ifs_dry.to_dry(pd.read_parquet(POLY / f"{b}_monthly.parquet"))
        t["region"], t["model"], t["month"] = b, t.model.astype(str), pd.to_datetime(t.time).dt.month
        parts.append(fcc.derive(ppe_io.add_budget_columns(t, mask_outflow_lifetimes=False)))
    try:
        sc.REGIONS = list(BOXES)
        S = sc.season_frame(pd.concat(parts, ignore_index=True, sort=False))
    finally:
        sc.REGIONS = keep
    S = ss.clean(S)
    ham = S.ppe_id.isin(fcc.HAM).to_numpy()
    vol = {k: S[f"load{k}"] / fcc.RHO[k] for k in fcc.KAPPA}
    kv = sum(fcc.KAPPA[k] * vol[k] for k in fcc.KAPPA)
    rest = (S.od550aer - S[fcc.SPECIES_AOD].sum(axis=1, min_count=5)).clip(lower=0)
    S["f_BB"] = (S.od550bc + S.od550oa + np.where(ham, rest * fcc.KAPPA["oa"] * vol["oa"] / kv, 0)) / S.od550aer
    S["f_SO4"] = (S.od550so4 + np.where(ham, rest * fcc.KAPPA["so4"] * vol["so4"] / kv, 0)) / S.od550aer
    S["oms"] = (S.abs550aer / S.od550aer).where(lambda v: v > 1e-4)
    S.loc[S.f_SS.isna(), ["f_BB", "f_SO4"]] = np.nan          # species AOD without water
    return S


def obs() -> pd.DataFrame:
    T = pd.read_csv(OUT / "obs_aod_summary.csv").set_index(["sat", "sample"]).xs("south of 5S, all", level="sample")
    rows = []
    for b, mo in BOXES.items():
        o, h = pd.read_parquet(POLY / f"{b}_obs_monthly.parquet"), pd.read_parquet(POLY / f"{b}_obs.parquet").set_index(["ppe_id", "variable"])
        for sat, pid, fit in (("POLDER", "AeroCom", "pd2010"), ("SPEXone", "pd2024", "pd2024")):
            v = o.loc[(o.ppe_id == pid) & o.month.isin(mo)].groupby("variable")["mean"].mean()
            hz = {q: (v[q] - h.loc[(fit, q), "b"]) / h.loc[(fit, q), "a"] if h.loc[(fit, q), "r2"] > .9 else v[q] for q in ("AOD", "AAOD", "AE_440_550")}
            rows.append(dict(region=b, obs=sat, AOD_raw=v.AOD, AE_raw=v.AE_440_550, oms_raw=v.AAOD / v.AOD, AOD=hz["AOD"] / T.ratio[sat], AE=hz["AE_440_550"] - T.ae_bias[sat],
                             oms=hz["AAOD"] / hz["AOD"], s_aod=np.log(T.ratio_hi[sat] / T.ratio_lo[sat]) / 3.92, s_ae=(T.ae_bias_hi[sat] - T.ae_bias_lo[sat]) / 3.92))
    return pd.DataFrame(rows)


def coef(d, xs, y):
    return np.linalg.lstsq(np.column_stack([np.ones(len(d))] + [d[c] for c in xs]), d[y].to_numpy(float), rcond=None)[0]


def use(c, xs, v):
    return np.clip(c[0] + sum(k * v[x] for k, x in zip(c[1:], xs)), .02, 1)


def loo(S) -> pd.DataFrame:
    rows = []
    for r, g in S.loc[S.ppe_id == "AeroCom"].groupby("region"):
        g = g.dropna(subset=["AE", "oms", "f_SS", "f_BB"])
        for y in ("f_SS", "f_BB"):
            for lab, xs in X.items():
                e, c = dw.loo_line(g, xs, y), coef(g, xs, y)
                fit = np.column_stack([np.ones(len(g))] + [g[k] for k in xs]) @ c
                rows.append(dict(region=r, target=y, predictor=lab, n=len(g), rms=ss.rms(e), R2=1 - ((g[y] - fit) ** 2).sum() / ((g[y] - g[y].mean()) ** 2).sum(), intercept=c[0],
                                 **{"slope_" + k: v for k, v in zip(xs, c[1:])}, p_last=p_value(g, xs, y)))
    return pd.DataFrame(rows)


def p_value(g, xs, y):
    """p value of the last predictor (t test of the regression)."""
    if not xs:
        return np.nan
    from scipy import stats
    A = np.column_stack([np.ones(len(g))] + [g[k] for k in xs])
    c = np.linalg.lstsq(A, g[y].to_numpy(float), rcond=None)[0]
    e, k = g[y] - A @ c, len(g) - A.shape[1]
    se = np.sqrt((e**2).sum() / k * np.linalg.inv(A.T @ A)[-1, -1])
    return float(2 * stats.t.sf(abs(c[-1] / se), k))


def osse(S, O) -> pd.DataFrame:
    rng, rows = np.random.default_rng(5), []
    for r, g in S.groupby("region"):
        a = g.loc[g.ppe_id == "AeroCom"].dropna(subset=["AE", "oms", "f_SS", "f_BB"])
        for t in g.dropna(subset=["AE", "oms", "f_SS", "f_BB", "od550aer"]).itertuples():
            if t.ppe_id != "AeroCom" and not (t.model.isdigit() and int(t.model) % 5 == 0):
                continue
            tr = a.loc[a.model != t.model] if t.ppe_id == "AeroCom" else a
            o = O.loc[(O.region == r) & (O.obs == ("POLDER" if t.ppe_id in ("AeroCom", "pd2010") else "SPEXone"))].iloc[0]
            for s in S_OMS:
                v = dict(AE=t.AE + rng.normal(0, o.s_ae, N), oms=t.oms + rng.normal(0, s, N))
                for lab, xs in X.items():
                    for y, true in (("f_SS", t.f_SS), ("f_BB", t.f_BB)):
                        e = np.log(use(coef(tr, xs, y), xs, v) * np.ones(N) * np.exp(rng.normal(0, o.s_aod, N)) / true)
                        rows.append(dict(region=r, set=t.ppe_id, model=t.model, s_oms=s, predictor=lab, target=y, rms=ss.rms(e), bias=np.median(e)))
    return pd.DataFrame(rows)


def applied(S, O) -> pd.DataFrame:
    rng, rows = np.random.default_rng(6), []
    for o in O.itertuples():
        a = S.loc[(S.region == o.region) & (S.ppe_id == "AeroCom")].dropna(subset=["AE", "oms", "f_SS", "f_BB"])
        for lab, xs in X.items():
            d = dict(region=o.region, obs=o.obs, predictor=lab, AOD=o.AOD, AE=o.AE, oms=o.oms, inside=bool(all(a[x].min() <= getattr(o, x) <= a[x].max() for x in xs)))
            for y in ("f_SS", "f_BB"):
                c, e = coef(a, xs, y), ss.rms(dw.loo_line(a, xs, y))
                f0 = float(use(c, xs, dict(AE=o.AE, oms=o.oms)))
                f = np.clip(use(c, xs, dict(AE=o.AE + rng.normal(0, o.s_ae, 20000), oms=o.oms + rng.normal(0, .022, 20000))) + rng.normal(0, e, 20000), .02, 1)
                d |= {y: f0, y + "_lo": np.percentile(f, 16), y + "_hi": np.percentile(f, 84), "AOD_" + y[2:]: f0 * o.AOD}
            rows.append(d)
    return pd.DataFrame(rows)


def physical(S) -> pd.DataFrame:
    """Absorption closure instead of a regression: f_BB = (1-SSA) / (1-SSA_BB), and f_SS = 1 - f_BB - (dust, SO4, rest).

    1-SSA_BB = AAOD / AOD_BB, the absorption per smoke extinction (all absorption given to smoke; dust is < 5 % of the AOD here).
    'median': 1-SSA_BB of the other AeroCom models. 'known': the true one +-20 %, as if it were measured. The remainder is always the AeroCom median."""
    rng, rows = np.random.default_rng(7), []
    S = S.assign(oms_bb=S.oms / S.f_BB, rest=1 - S.f_BB - S.f_SS).dropna(subset=["oms_bb", "f_SS"])
    for (r, pid), g in S.groupby(["region", "ppe_id"]):
        a = S.loc[(S.region == r) & (S.ppe_id == "AeroCom")]
        e = {k: [] for k in ("median BB", "median SS", "known BB", "known SS")}
        for t in g.itertuples():
            o = a.loc[a.model != t.model] if pid == "AeroCom" else a
            for k, w in (("median", np.full(N, o.oms_bb.median())), ("known", t.oms_bb * np.exp(rng.normal(0, .2, N)))):
                f = np.clip(t.oms / w, .02, .98)
                e[k + " BB"].append(np.log(f / t.f_BB)), e[k + " SS"].append(np.log(np.clip(1 - f - o.rest.median(), .02, 1) / t.f_SS))
        rows.append(dict(region=r, set=pid, n=len(g), oms_bb=g.oms_bb.median(), lo=g.oms_bb.quantile(.16), hi=g.oms_bb.quantile(.84), r_oms_fBB=g.oms.corr(g.f_BB), r_oms_omsBB=np.log(g.oms).corr(np.log(g.oms_bb)),
                         **{k: np.exp(ss.rms(np.concatenate(v))) for k, v in e.items()}))
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
    S, O = data(), obs()
    S["AOD_BB"], S["B"] = S.f_BB * S.od550aer, S.loadss * 1e6
    cols = ["od550aer", "AE", "oms", "f_SS", "f_BB", "f_SO4", "AOD_SS", "AOD_BB", "B", "MEC_SS"]
    S[["region", "ppe_id", "model", *cols]].to_csv(OUT / "smoke_points.csv", index=False)
    q = S.groupby(["region", "ppe_id"])[cols].quantile([.16, .5, .84]).unstack()
    L, E, A = loo(S), osse(S, O), applied(S, O)
    Q = E.groupby(["region", "target", "set", "s_oms", "predictor"], sort=False).agg(truths=("model", "nunique"), factor=("rms", lambda v: np.exp(ss.rms(v))), bias=("bias", "median")).reset_index()
    for n, t in (("loo", L), ("osse", Q), ("applied", A), ("obs", O), ("physical", physical(S))):
        t.to_csv(OUT / f"smoke_{n}.csv", index=False)
    print("models\n", q.round(3).T.unstack(level=1).to_string(), "\n\nobs\n", O.round(3).to_string(index=False), "\n\nloo\n", L.round(3).to_string(index=False))
    print("\nOSSE error factor of sea-salt and smoke AOD\n", Q.pivot_table(index=["region", "target", "set", "s_oms"], columns="predictor", values="factor", sort=False).round(2).to_string())
    print("\napplied\n", A.round(3).to_string(index=False))
    print("\nabsorption closure, error factors\n", physical(S).round(2).to_string(index=False))
    g = S.loc[S.ppe_id == "AeroCom"].dropna(subset=["f_SS"])
    print("\ncorrelation AE - 1-SSA over AeroCom", {r: round(h.AE.corr(h.oms), 2) for r, h in g.groupby("region")})


if __name__ == "__main__":
    main()
