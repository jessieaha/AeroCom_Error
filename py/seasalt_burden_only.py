"""Sea-salt constraint on the burden alone, without lifetime and emission.  [2026-12-17]

B = f_SS(AE) AOD / MEC. The lifetime is known only within a factor of about 1.8 and is not used here.
Estimates per box: POLDER 2010, SPEXone 2024-25, VIIRS 2024-25 (mean of three instruments, each corrected on its own), ships 2004-26. They share the relation f_SS ~ AE and the ATom MEC, so these two errors
do not shrink by averaging. Only the AOD and AE errors and the scatter between the estimates (years, sampling) do.
Model error: ln(B_mod/B_obs) = ln(AOD_mod/AOD_obs) + ln(f_mod/f_obs) - ln(MEC_mod/MEC_obs), exact, no cross term.
Out: figure/seasalt_constraint/burden_{combined,budget,models,members,osse,holdout}.csv
Run after seasalt_final, seasalt_sensitivity and seasalt_exact_osse: PYTHONPATH=py:. python py/seasalt_burden_only.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ae_pair as ap
import atom_marine as am
import seasalt_constraint_run as sc
import seasalt_sensitivity as ss
from seasalt_final import S_TRANSFER

OUT, SIX, WINDY = ss.OUT, ss.SIX, ss.WINDY
SETS = ["AeroCom", "pd2010", "pd2024", "icon2025"]
Z90 = 1.645


def viirs(S) -> pd.DataFrame:
    """ln burden of each VIIRS instrument per box, 2024-25, without the MEC. Monthly level 3 box means (obs_validation.py), each corrected with its own level 2
    matches against photometers (viirs_l2_check.py). VIIRS gives AE 550-865 nm, so the share relation is refitted over AeroCom at that pair."""
    f = OUT / "viirs_l2_stats.csv"
    if not f.exists():
        return pd.DataFrame(columns=["region", "sat"])
    # st = pd.read_csv(f).query("sample == 'all'").set_index("sat")     # [2026-12-16] a third of all matches is La Réunion, which reads 2x high on every 2024-25 satellite
    st = pd.read_csv(f).query("sample == 'equal weight per site'").set_index("sat")
    b = pd.read_csv(OUT / "val_viirs_boxes.csv").query("season").groupby(["region", "platform"])[["AOD", "AE"]].mean()
    rows = []
    for r in SIX:
        a = S.loc[(S.region == r) & (S.ppe_id == "AeroCom")]
        ae = ap.ang(a.od550aer, a.od865aer, 550, 865)
        ae = ae.where(np.isfinite(ae), ap.ang(a.od550aer, a.od870aer, 550, 870)).where(lambda v: v.between(-.5, 2.5))
        h = sc.fit(ae, a.f_SS)
        for pf, ver in (("SNPP", "v2.0"), ("NOAA20", "v2.1"), ("NOAA21", "v2.1")):
            if f"{pf} {ver}" not in st.index or (r, pf) not in b.index:
                continue
            q, x = st.loc[f"{pf} {ver}"], b.loc[(r, pf)]
            s = float(np.clip(h["intercept"] + h["slope"] * (x.AE - q.ae_bias), .02, 1))
            rows.append(dict(region=r, sat=pf, AOD_raw=x.AOD, AOD=x.AOD / q.ratio, AE=x.AE - q.ae_bias, f=s, lnfA=np.log(s * x.AOD / q.ratio),
                             own=np.hypot(np.log(q.ratio_hi / q.ratio_lo) / 3.92, abs(h["slope"]) * (q.ae_bias_hi - q.ae_bias_lo) / 3.92 / s)))
    return pd.DataFrame(rows)


def combined(S, O, T, P, use=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """[2026-12-17] use: names of the estimates to combine (seasalt_viirs_value.py); None = all four."""
    mec, lo, hi = am.boot(am.group(P, "SH ocean 62-8S"), "AOD_SS", "B_SS")
    ship = pd.read_csv(OUT / "ss_ship_burden.csv").set_index("region")
    rows, bud, V = [], [], viirs(S)
    if use is None:
        V.to_csv(OUT / "burden_viirs.csv", index=False)
    for r in SIX:
        tr = sc.train(ss.clean(S.loc[(S.region == r) & (S.ppe_id == "AeroCom")]))
        slope, est = abs(tr["fss"]["slope"]), []
        for sat in ("POLDER", "SPEXone"):
            o = O.loc[(O.region == r) & (O.obs == sat)].iloc[0]
            f = float(ss.share(tr, o.AEc))
            s_ae = slope * (T.ae_bias_hi[sat] - T.ae_bias_lo[sat]) / 3.92 / f
            est.append((sat, f, o.AODc, np.hypot(np.log(T.ratio_hi[sat] / T.ratio_lo[sat]) / 3.92, s_ae)))
        h = ship.loc[r]
        # B_lo..B_hi of the ships is the 95 % range of a bootstrap over cruises
        est.append(("ships", h.f, h.AOD, np.log(h.B_hi / h.B_lo) / 3.92))
        v = V.loc[V.region == r]
        if len(v):                                           # the VIIRS instruments share algorithm and reference days: one estimate, not three
            est.append(("VIIRS", v.f.mean(), np.exp(v.lnfA.mean()) / v.f.mean(), v.own.mean()))
        est = [e for e in est if use is None or e[0] in use]
        f, aod, own = (np.array([e[i] for e in est], float) for i in (1, 2, 3))
        x = np.log(f * aod / mec * 1e3)
        # random-effects mean (DerSimonian and Laird 1986): weights 1 / (own^2 + between^2)
        w = 1 / own**2
        q = (w * (x - (w * x).sum() / w.sum()) ** 2).sum()
        btw2 = max(0.0, (q - len(x) + 1) / (w.sum() - (w**2).sum() / w.sum()))
        w = 1 / (own**2 + btw2)
        m = (w * x).sum() / w.sum()
        t = {"observations (AOD, AE, years)": 1 / w.sum(), "share relation": (ap.s_f() / f.mean()) ** 2, "MEC, ATom sampling": (np.log(hi / lo) / 3.92) ** 2,
             "MEC, other region": S_TRANSFER[r] ** 2}
        sd = np.sqrt(sum(t.values()))
        rows.append(dict(region=r, **{f"B_{e[0]}": np.exp(v) for e, v in zip(est, x)}, between=np.sqrt(btw2), B=np.exp(m), sd=sd, lo68=np.exp(m - sd), hi68=np.exp(m + sd),
                         lo90=np.exp(m - Z90 * sd), hi90=np.exp(m + Z90 * sd), AOD_obs=np.exp((w * np.log(aod)).sum() / w.sum()), f_obs=np.exp((w * np.log(f)).sum() / w.sum()), MEC_obs=mec))
        bud += [dict(region=r, term=k, sd=np.sqrt(v), share=v / sd**2) for k, v in t.items()]
    return pd.DataFrame(rows), pd.DataFrame(bud)


def models(S, C) -> pd.DataFrame:
    d = S.loc[S.region.isin(SIX), ["region", "ppe_id", "model", "od550aer", "f_SS", "MEC_SS", "loadss"]].merge(C[["region", "B", "sd", "AOD_obs", "f_obs", "MEC_obs"]], on="region")
    d["Bm"] = d.loadss * 1e6
    d["dB"], d["dAOD"], d["df"], d["dMEC"] = np.log(d.Bm / d.B), np.log(d.od550aer / d.AOD_obs), np.log(d.f_SS / d.f_obs), -np.log(d.MEC_SS / d.MEC_obs)
    return d.replace([np.inf, -np.inf], np.nan).dropna(subset=["dB"])


def members(D, C) -> pd.DataFrame:
    """Share of each ensemble inside the observed burden range, per box and in all boxes at once."""
    rows = []
    for z, lab in ((1, "16-84 %"), (Z90, "5-95 %")):
        W = (D.dB.abs() <= z * D.sd).groupby([D.ppe_id, D.model, D.region]).first().unstack()
        for s in SETS:
            w = W.loc[s]
            rows.append(dict(set=s, range=lab, n=len(w), **{r: w[r].fillna(False).astype(float).mean() for r in SIX},
                             windy=w[WINDY].fillna(False).all(axis=1).mean(), six=w[SIX].fillna(False).all(axis=1).mean()))
    return pd.DataFrame(rows)


def osse(S) -> pd.DataFrame:
    """Known truth: error of the estimate against the median model, burden only (osse_runs.parquet)."""
    V = pd.read_parquet(OUT / "osse_runs.parquet").query("case == 'chain as used'")
    t = V.groupby(["set", "region", "model"]).agg(eB=("eB", ss.rms), in68=("in68B", "mean"), in90=("in90B", "mean")).reset_index()
    a = S.loc[S.ppe_id == "AeroCom"].set_index(["region", "model"]).loadss
    tru = S.set_index(["ppe_id", "region", "model"]).loadss
    t["prior"] = [np.log(a[r].drop(m, errors="ignore").median() / tru[(s, r, m)]) for s, r, m in zip(t.set, t.region, t.model)]
    t["boxes"] = np.where(t.region.isin(WINDY), "windy", "other")
    return t.groupby(["boxes", "set"]).agg(truths=("model", "nunique"), chain=("eB", lambda v: np.exp(ss.rms(v))), median_model=("prior", lambda v: np.exp(ss.rms(v))),
                                           in68=("in68", "mean"), in90=("in90", "mean")).reset_index()


def holdout(D) -> pd.DataFrame:
    """Does a burden that fits in the other five boxes also fit in the sixth? Rank of |dB| over models."""
    rows = []
    for s in SETS:
        W = D.loc[D.ppe_id == s].pivot(index="model", columns="region", values="dB").dropna()
        for r in SIX:
            o = W.drop(columns=r).mean(axis=1)
            rows.append(dict(set=s, box=r, n=len(W), r=o.corr(W[r]), before=np.exp(W[r].std()), after=np.exp((W[r] - np.polyval(np.polyfit(o, W[r], 1), o)).std(ddof=2))))
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    S = ss.clean(ss.season_frame(ss.monthly()))
    O1, T = ss.obs_monthly()
    O = O1.loc[[ss.in_season(r, m) for r, m in zip(O1.region, O1.month)]].groupby(["region", "obs"])[["AODc", "AEc"]].mean().reset_index()
    P = pd.read_parquet(ss.ROOT / "Data/ATom/atom_profile_columns.parquet")
    C, bud = combined(S, O, T, P)
    D = models(S, C)
    q = D.groupby(["region", "ppe_id"]).Bm.quantile([.05, .16, .5, .84, .95]).unstack()
    q["above"] = D.assign(k=D.dB > Z90 * D.sd).groupby(["region", "ppe_id"]).k.mean()
    q["below"] = D.assign(k=D.dB < -Z90 * D.sd).groupby(["region", "ppe_id"]).k.mean()
    C["cut_ln"] = [1 - np.log(c.hi90 / c.lo90) / np.log(q.loc[(c.region, "AeroCom"), .95] / q.loc[(c.region, "AeroCom"), .05]) for c in C.itertuples()]
    e = D.assign(boxes=np.where(D.region.isin(WINDY), "windy", "other")).dropna(subset=["dAOD", "df", "dMEC"])
    e = e.loc[e.od550aer.notna()].groupby(["boxes", "ppe_id", "region"])[["dAOD", "df", "dMEC", "dB"]].mean().groupby(["boxes", "ppe_id"]).mean()
    out = dict(combined=C, budget=bud, models=D, members=members(D, C), osse=osse(S), holdout=holdout(D), split=e.reset_index(), ranges=q.reset_index())
    for n, d in out.items():
        d.to_csv(OUT / f"burden_{n}.csv", index=False)
        print(f"\n{n}\n", (d if n != "models" else d.groupby("ppe_id").size().to_frame("rows")).round(2).to_string())


if __name__ == "__main__":
    main()
