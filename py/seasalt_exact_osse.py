"""Exact ATom regions and observing-system simulation (OSSE) for the sea-salt constraint.  [2026-12-16]

1. exact()  The chain run inside the four ATom corridor boxes, in the campaign months, with the MEC measured
            in that same box. No MEC has to be carried to another region, so that error term disappears.
            Also: AeroCom models sampled at the profile positions and months against the measured columns.
2. osse()   One model is the true atmosphere. Its satellite AOD and AE get the errors found against sun
            photometers, its MEC is sampled only at the 95 ATom profiles (flight days resampled), its rain gets
            10 % error. The chain, trained on the other models, then estimates burden and emission with its own
            uncertainty. Because the truth is known this tests the stated uncertainty, and repeating it with
            one input made perfect shows which new measurement would help most.
Truth from AeroCom: 2010 simulations with ambient sea-salt AOD. Truth from the PPE: every 5th member; the MEC
comes from its corridor-box means because species AOD with water is not available at the profiles.
Out: figure/seasalt_constraint/{exact_boxes,exact_models,osse_runs,osse_summary}.csv
Run: sbatch jobs/seasalt_sensitivity.sbatch seasalt_exact_osse
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ae_pair as ap

import atom_marine as am
import ifs_dry
import regions as reg
import seasalt_constraint_run as sc
import seasalt_sensitivity as ss
from seasalt_final import S_TRANSFER

OUT, SIX, COR, WINDY = ss.OUT, ss.SIX, ss.COR, ss.WINDY
RNG = np.random.default_rng(11)
# S_F = 0.07  # [2026-12-16, old]
S_F = ap.s_f()               # leave-one-out error of the share relation (absolute)
N_TRUTH, N_POST = 40, 2000   # noise realisations per truth, posterior draws per realisation
CASES = {                    # inputs replaced by the truth
    "chain as used": (), "no ATom: AeroCom median MEC": ("prior_mec",), "MEC measured in the box": ("mec",),
    "share of sea salt known": ("f",), "satellite AOD without error": ("aod",), "lifetime known": ("tau",),
    "MEC in the box and share known": ("mec", "f"), "MEC, share and lifetime known": ("mec", "f", "tau")}


def tau_error(S: pd.DataFrame) -> pd.Series:
    """Leave-one-out ln error of the lifetime relation, per box."""
    keep = sc.REGIONS
    try:
        sc.REGIONS = SIX + COR
        return sc.loo(S).groupby("region").tau.agg(ss.rms)
    finally:
        sc.REGIONS = keep


def exact(S, O, T, s_tau):
    P = pd.read_parquet(ss.ROOT / "Data/ATom/atom_profile_columns.parquet")
    P = P.loc[P.full & P.ocean]
    A = pd.read_csv(OUT / "atom_boxes.csv").set_index("box")
    # at = pd.read_parquet(ss.ROOT / "Data/ATom/aerocom_at_atom.parquet")  # [2026-12-17, old] IFS sea salt at 80 % RH
    at = ifs_dry.to_dry(pd.read_parquet(ss.ROOT / "Data/ATom/aerocom_at_atom.parquet"))
    rows, mods = [], []
    for b in COR:
        g = P.loc[reg.ring_contains(P.lon.values, P.lat.values, ss.SPEC[b]["ring"])]
        days = [d[["B_SS", "AOD_SS", "AOD"]] for _, d in g.groupby("date")]
        bs = [pd.concat([days[i] for i in RNG.integers(0, len(days), len(days))]).mean() for _ in range(2000)]
        bs = pd.DataFrame(bs)
        tr = sc.train(ss.clean(S.loc[(S.region == b) & (S.ppe_id == "AeroCom")]))
        a = A.loc[b]
        s_m = (np.log(a.MEC_SS_hi) - np.log(a.MEC_SS_lo)) / 3.92
        for sat in ("POLDER", "SPEXone"):
            o = O.loc[(O.region == b) & (O.obs == sat)].iloc[0]
            f, tau, n = float(ss.share(tr, o.AEc)), float(ss.tau_of(tr, o.precip, o.AEc)), 20000
            aod = o.AODc * np.exp(RNG.normal(0, np.log(T.ratio_hi[sat] / T.ratio_lo[sat]) / 3.92, n))
            fs = np.clip(f + RNG.normal(0, S_F, n), .02, 1)
            B = fs * aod / (a.MEC_SS * np.exp(RNG.normal(0, s_m, n))) * 1e3
            E = B / (tau * np.exp(RNG.normal(0, s_tau[b], n)))
            d = dict(box=b, obs=sat, profiles=len(g), flight_days=len(days), AOD=o.AODc, AE=o.AEc, f=f, f_atom=a.f_SS, f_atom_lo=a.f_SS_lo, f_atom_hi=a.f_SS_hi,
                     MEC=a.MEC_SS, tau=tau, sdB=np.log(B).std(), B_atom=g.B_SS.mean() * 1e3, B_atom_lo=bs.B_SS.quantile(.025) * 1e3,
                     B_atom_hi=bs.B_SS.quantile(.975) * 1e3, AOD_atom=g.AOD.mean())
            for k, v in (("B", B), ("E", E)):
                d[k], d[k + "_lo"], d[k + "_hi"] = np.nanpercentile(v, [50, 16, 84])
            # total AOD of the campaign days scaled to the satellite mean: compares MEC and share, not the weather of those days
            d["B_atom_scaled"] = d["B_atom"] * o.AODc / g.AOD.mean()
            for pid in ("AeroCom", "pd2010", "pd2024"):
                m = S.loc[(S.region == b) & (S.ppe_id == pid)]
                d[f"{pid}_B"], d[f"{pid}_E"] = m.loadss.median() * 1e6, m.E.median() * 86400e6
            rows.append(d)
        h = at.loc[at.p.isin(g.index)]
        for mod, x in h.groupby("model"):
            if len(x) < 5 or x[["od550aer", "od550ss", "loadss"]].isna().any().any() or x.od550ss.sum() / x.od550aer.sum() < 0.1:
                continue
            q = g.loc[x.p]
            mods.append(dict(box=b, model=mod, n=len(x), B=x.loadss.mean() * 1e6, B_atom=q.B_SS.mean() * 1e3, AOD=x.od550aer.mean(), AOD_atom=q.AOD.mean(),
                             AOD_SS=x.od550ss.mean(), AOD_SS_atom=q.AOD_SS.mean(), MEC=x.od550ss.sum() / x.loadss.sum() / 1e3, MEC_atom=q.AOD_SS.sum() / q.B_SS.sum()))
    X, M = pd.DataFrame(rows), pd.DataFrame(mods)
    X.to_csv(OUT / "exact_boxes.csv", index=False)
    M.to_csv(OUT / "exact_models.csv", index=False)
    print("\nExact ATom boxes: chain with the MEC of the same box; burden mg m-2, emission mg m-2 d-1\n", X.round(3).T.to_string())
    r = M.assign(rB=M.B / M.B_atom, rAOD=M.AOD / M.AOD_atom, rMEC=M.MEC / M.MEC_atom)
    print("\nAeroCom at the profile positions and months / ATom: quantiles 16-50-84\n", r.groupby("box")[["rB", "rAOD", "rMEC"]].quantile([.16, .5, .84]).unstack().round(2).to_string())


def truth_mec(S):
    """Per truth: flight-day sums (AOD_SS, burden) at the profiles, or corridor-box means for PPE members."""
    P = pd.read_parquet(ss.ROOT / "Data/ATom/atom_profile_columns.parquet")
    a = ifs_dry.to_dry(pd.read_parquet(ss.ROOT / "Data/ATom/aerocom_at_atom.parquet")).merge(P[["date"]], left_on="p", right_index=True)
    out = {("AeroCom", m): g.groupby("date")[["od550ss", "loadss"]].sum().to_numpy() for m, g in a.dropna(subset=["od550ss", "loadss"]).groupby("model")}
    c = S.loc[S.region.isin(COR) & (S.ppe_id != "AeroCom")].dropna(subset=["AOD_SS", "loadss"])
    out.update({k: g[["AOD_SS", "loadss"]].to_numpy() for k, g in c.groupby(["ppe_id", "model"]) if len(g) == 4})
    return out


def osse(S, T, s_tau):
    mecs, rows = truth_mec(S), []
    P = pd.read_parquet(ss.ROOT / "Data/ATom/atom_profile_columns.parquet")
    _, lo, hi = am.boot(am.group(P, "SH ocean 62-8S"), "AOD_SS", "B_SS")
    s_samp = np.log(hi / lo) / 3.92
    for r in SIX:
        g = ss.clean(S.loc[S.region == r])
        a = g.loc[g.ppe_id == "AeroCom"]
        for t in g.dropna(subset=["od550aer", "AE", "AOD_SS", "loadss", "E", "tau", "precip_x", "MEC_SS", "f_SS"]).itertuples():
            if (t.ppe_id, t.model) not in mecs or (t.ppe_id != "AeroCom" and not (t.model.isdigit() and int(t.model) % 5 == 0)):
                continue
            oth = a.loc[a.model != t.model] if t.ppe_id == "AeroCom" else a
            tr, sat = sc.train(oth), "POLDER" if t.ppe_id in ("AeroCom", "pd2010") else "SPEXone"
            s_a = np.log(T.ratio_hi[sat] / T.ratio_lo[sat]) / 3.92
            s_ae = (T.ae_bias_hi[sat] - T.ae_bias_lo[sat]) / 3.92
            x, slope = mecs[t.ppe_id, t.model], abs(tr["fss"]["slope"])
            for case, fix in CASES.items():
                for _ in range(N_TRUTH):
                    aod = t.od550aer * (1 if "aod" in fix else np.exp(RNG.normal(0, s_a)))
                    ae = t.AE + RNG.normal(0, s_ae)
                    f = t.f_SS if "f" in fix else float(ss.share(tr, ae))
                    k = RNG.integers(0, len(x), len(x))
                    mec = x[k, 0].sum() / x[k, 1].sum() / 1e3
                    mec = t.MEC_SS if "mec" in fix else oth.MEC_SS.median() if "prior_mec" in fix else mec
                    tau = t.tau if "tau" in fix else float(ss.tau_of(tr, t.precip_x * np.exp(RNG.normal(0, .1)), ae))
                    # stated uncertainty, as in seasalt_final.chain
                    z = RNG.normal(size=(5, N_POST))
                    fd = np.full(N_POST, f) if "f" in fix else np.clip(f + np.hypot(S_F, slope * s_ae) * z[0], .02, 1)
                    s_m = 0.0 if "mec" in fix else np.log(oth.MEC_SS).std() if "prior_mec" in fix else np.hypot(s_samp, S_TRANSFER[r])
                    lnB = np.log(fd) + np.log(aod) - np.log(mec * 1e3) + (0 if "aod" in fix else s_a) * z[1] + s_m * z[2]
                    lnE = lnB - np.log(tau * 86400) - (0 if "tau" in fix else s_tau[r]) * z[3]
                    d = dict(region=r, set=t.ppe_id, model=t.model, case=case)
                    for v, post, true in (("B", lnB, np.log(t.loadss)), ("E", lnE, np.log(t.E))):
                        q = np.percentile(post, [2.5, 5, 16, 50, 84, 95, 97.5]) if np.isfinite(post).all() else np.full(7, np.nan)
                        d |= {f"e{v}": q[3] - true, f"in68{v}": q[2] <= true <= q[4], f"in90{v}": q[1] <= true <= q[5], f"width{v}": q[4] - q[2]}
                    rows.append(d)
    V = pd.DataFrame(rows).dropna(subset=["eB", "eE"])
    V.to_parquet(OUT / "osse_runs.parquet")
    parts = []
    for lab, k in (("all boxes", V.region.notna()), ("windy boxes", V.region.isin(WINDY)), ("other boxes", ~V.region.isin(WINDY))):
        for (s, c), h in V.loc[k].groupby(["set", "case"], sort=False):
            parts.append(dict(boxes=lab, set=s, case=c, truths=h.model.nunique(), n=len(h), **{f"{n}{v}": fn(h[f"e{v}"]) for v in "BE" for n, fn in (("rms", ss.rms), ("bias", np.median), ("med", ss.med))},
                              **{f"cov{p}{v}": h[f"in{p}{v}"].mean() for v in "BE" for p in (68, 90)}, widthB=h.widthB.median(), widthE=h.widthE.median(),
                              within2B=(h.eB.abs() < np.log(2)).mean(), within2E=(h.eE.abs() < np.log(2)).mean()))
    Q = pd.DataFrame(parts)
    Q.to_csv(OUT / "osse_summary.csv", index=False)
    print("\nOSSE: ln errors of the estimate against the known truth; cov68/cov90 = share of truths inside the stated 16-84 / 5-95 % range\n", Q.round(3).to_string(index=False))


def main():
    pd.set_option("display.width", 260, "display.max_columns", 60, "display.max_rows", 400)
    S = ss.season_frame(ss.monthly())
    O1, T = ss.obs_monthly()
    k = [ss.in_season(r, m) for r, m in zip(O1.region, O1.month)]
    O = O1.loc[k].groupby(["region", "obs"])[["AODc", "AEc", "precip"]].mean().reset_index()
    s_tau = tau_error(S)
    print("lifetime leave-one-out ln error", s_tau.round(2).to_dict())
    exact(S, O, T, s_tau)
    osse(S, T, s_tau)


if __name__ == "__main__":
    main()
