"""Sensitivity and verification of the sea-salt constraint (docs/SEASALT_CONSTRAINT_PLAN.md section 9).

Burden estimate:  B^ = f_SS(AE) * AOD / MEC_ATom,   E^ = B^ / tau(Pr, AE).
"Corridor boxes" are the four ocean boxes around the ATom flight tracks.

Sensitivity
  A  share of the variance of ln B^ and ln E^ from each input (Monte Carlo, one input at a time)
  B  the same estimate with other choices (satellite, correction, share relation, MEC, model family)
  C  ECHAM pd2024: which of the 28 perturbed parameters set ln B, E, tau, MEC, AOD, AE (log-linear, CV R2)
  D  parameters of the members that match the constrained burden; search of the parameter space with the emulator
Verification
  V0 models that agree on AOD: how far apart are their burdens?
  V1 perfect-model test: every model in turn is the truth, its own MEC in the corridor boxes is "ATom"
  V2 corridor boxes: estimate from satellites against what ATom measured (absolute AOD_SS and burden)
  V3 months and year not used: emission per <U^3.41> from season + POLDER 2010 predicts the other months and SPEXone 2024-25
  V4 members that match in the three windiest boxes, tested on boxes and quantities that were not used
  V5 same model family, two sea-salt sources: AeroCom ECHAM6.3-HAM2.3 against the PPE median
Run: sbatch jobs/seasalt_sensitivity.sbatch
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

import ae_pair as ap
from scipy import stats

import atom_marine as am
import fire_constraint_check as fcc
import fire_constraint_run as fcr
import obs_aod_check as oac
import obs_harmonized as oh
import ppe_io
import PPE_set as cfg
import regions as reg
import seasalt_constraint_run as sc
from seasalt_final import S_TRANSFER

warnings.filterwarnings("ignore")
ROOT, OUT = am.ROOT, am.OUT
POLY = ROOT / "Data/cache/dashboard/polygons"
SIX = list(sc.REGIONS)
WINDY = ["SAO_SOND", "SPO_DJF", "SIO_DJF"]
COR = ["ATOM_PAC_S", "ATOM_PAC_N", "ATOM_ATL_S", "ATOM_ATL_N"]
SPEC = {b: json.loads((POLY / f"{b}.json").read_text()) for b in COR}
for _b in COR:                                                    # known to this process only
    reg.REGIONS[_b] = dict(season_months=SPEC[_b]["season_months"], role="corridor", surface_type="ocean")
RNG = np.random.default_rng(3)
N = 40000
HAM = "ECHAM6.3-HAM2.3"
rms = lambda v: float(np.sqrt(np.nanmean(np.square(v))))          # noqa: E731
med = lambda v: float(np.nanmedian(np.abs(v)))                    # noqa: E731


def monthly():
    parts = [fcc.load_monthly(SIX)]
    for b in COR:
        t = pd.read_parquet(POLY / f"{b}_monthly.parquet")
        t["region"], t["model"], t["month"] = b, t["model"].astype(str), pd.to_datetime(t["time"]).dt.month
        t = fcc.ifs_dry.to_dry(t)                                         # [2026-12-17] IFS sea salt is reported at 80 % RH
        parts.append(fcc.derive(ppe_io.add_budget_columns(t, mask_outflow_lifetimes=False)))
    return pd.concat(parts, ignore_index=True, sort=False)


def season_frame(m, months=None):
    """sc.season_frame on all ten boxes; months = {region: list} overrides the seasons."""
    keep_r, keep_s = sc.REGIONS, {r: dict(reg.REGIONS[r]) for r in SIX}
    try:
        if months:
            for r in months:
                reg.REGIONS[r] = {**reg.REGIONS[r], "season_months": months[r]}
        sc.REGIONS = SIX + COR
        return sc.season_frame(m)
    finally:
        sc.REGIONS = keep_r
        for r, v in keep_s.items():
            reg.REGIONS[r] = v


def obs_monthly():
    o = [pd.read_parquet(cfg.REGIONAL_DIR / "obs_monthly.parquet")]
    o += [pd.read_parquet(POLY / f"{b}_obs_monthly.parquet") for b in COR]
    o = pd.concat(o, ignore_index=True)
    o = o.loc[o.region.isin(SIX + COR) & o.ppe_id.isin(["AeroCom", "pd2024"])]
    w = o.pivot_table(index=["region", "ppe_id", "year", "month"], columns="variable", values="mean").reset_index()
    w["obs"] = w.ppe_id.map(fcr.OBS_FOR)
    # w["AE"] = np.where(w.obs == "SPEXone", w.AE_550_865, w.AE_550_870)  # [2026-12-16, old]
    w["AE"] = np.where(w.obs == "SPEXone", w[ap.sat_var("SPEXone")], w[ap.sat_var("POLDER")])
    T = pd.read_csv(OUT / "obs_aod_summary.csv").set_index(["sat", "sample"])
    T = T.xs("south of 5S, all", level="sample")
    # w["AODc"] = w.AOD / w.obs.map(T.ratio)  # [2026-12-16, old] raw regional means
    # w["AEc"] = w.AE - w.obs.map(T.ae_bias)  # [2026-12-16, old]
    w = oh.harmonize(w)                        # [2026-12-16] keeps AOD_raw, AE_raw
    w["AODc"], w["AODcr"] = w.AOD / w.obs.map(T.ratio), w.AOD_raw / w.obs.map(T.ratio)
    w["AEc"], w["AEcr"] = w.AE - w.obs.map(T.ae_bias), w.AE_raw - w.obs.map(T.ae_bias)
    return w, T


def in_season(r, month):
    return month in (SPEC[r]["season_months"] if r in COR else reg.REGIONS[r]["season_months"])


def clean(g):
    return g.replace([np.inf, -np.inf], np.nan)


def share(t, ae):
    return np.clip(t["fss"]["intercept"] + t["fss"]["slope"] * np.asarray(ae, float), 0.02, 1)


def tau_of(t, pr, ae):
    p = t["tau"]
    v = p["A"] + p["alpha"] * np.asarray(pr, float) + p["beta"] * np.asarray(ae, float)
    return np.where(v > 0, 1 / np.where(v > 0, v, 1), np.nan)


# ------------------------------------------------------------------ verification
def v0(S, O):
    rows = []
    for r in SIX:
        o = O.loc[(O.region == r) & (O.obs == "POLDER")].iloc[0]
        g = S.loc[S.region == r].dropna(subset=["od550aer", "loadss"])
        for tol in (0.1, 0.2):
            k = g.loc[np.abs(np.log(g.od550aer / o.AODc)) < tol]
            b = k.loadss * 1e6
            a = k.loc[k.ppe_id == "AeroCom", "loadss"] * 1e6
            rows.append(dict(region=r, tol=tol, n=len(k), n_aerocom=len(a), p5=b.quantile(.05), p95=b.quantile(.95),
                             factor=b.quantile(.95) / b.quantile(.05), min=b.min(), max=b.max(),
                             aer_min=a.min(), aer_max=a.max()))
    V = pd.DataFrame(rows)
    V.to_csv(OUT / "ver_v0_same_aod.csv", index=False)
    print("\nV0 burden (mg m-2) of models whose AOD is within exp(tol) of corrected POLDER\n", V.round(2).to_string(index=False))


def v1(S):
    """Truth t: relations from the other AeroCom models; MEC from t in the corridor boxes."""
    # all four corridors, and the two in the same latitude band as the box (NEAR)
    mc = {}
    for nm, bx in (("all", COR), ("south", COR[::2]), ("north", COR[1::2])):
        c = S.loc[S.region.isin(bx)].groupby(["ppe_id", "model"])[["AOD_SS", "loadss"]].sum(min_count=len(bx))
        mc["MEC_" + nm] = c.AOD_SS / c.loadss / 1e3
    S = S.merge(pd.DataFrame(mc).reset_index(), on=["ppe_id", "model"], how="left")
    S["MECcor"] = np.where(S.region.isin(WINDY), S.MEC_south, S.MEC_north)
    rows = []
    for r in SIX:
        g = clean(S.loc[S.region == r])
        a = g.loc[g.ppe_id == "AeroCom"]
        full = sc.train(a)
        e = a.dropna(subset=["od550aer", "loadss"])
        fullp = np.polyfit(np.log(e.od550aer), np.log(e.loadss), 1)
        for _, t in g.dropna(subset=["od550aer", "AE", "AOD_SS", "loadss", "MECcor"]).iterrows():
            if t.ppe_id == "AeroCom":
                oth = a.loc[a.model != t.model]
                tr, e2 = sc.train(oth), oth.dropna(subset=["od550aer", "loadss"])
                p = np.polyfit(np.log(e2.od550aer), np.log(e2.loadss), 1)
            else:
                oth, tr, p = a, full, fullp
            f = float(share(tr, t.AE))
            B, tau = f * t.od550aer / t.MECcor / 1e3, float(tau_of(tr, t.precip_x, t.AE))
            L = np.log
            rows.append(dict(region=r, set=t.ppe_id, model=t.model, B=t.loadss * 1e6, Bhat=B * 1e6,
                             e_B=L(B / t.loadss), e_prior=L(oth.loadss.median() / t.loadss),
                             e_aod=p[1] + p[0] * L(t.od550aer) - L(t.loadss),
                             e_clim=L(f * t.od550aer / oth.MEC_SS.median() / 1e3 / t.loadss),
                             e_f=L(f / t.f_SS), e_mec=L(t.MECcor / t.MEC_SS), e_mec_all=L(t.MEC_all / t.MEC_SS), e_tau=L(tau / t.tau),
                             e_E=L(B / (tau * 86400) / t.E), e_E_prior=L(oth.E.median() / t.E)))
    V = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    V.to_csv(OUT / "ver_v1_perfect_model.csv", index=False)
    print("\nV1 perfect-model test: RMS ln error (median |factor|) of the burden")
    q = V.groupby("set")[["e_prior", "e_aod", "e_clim", "e_B", "e_f", "e_mec", "e_tau", "e_E_prior", "e_E"]]
    print("n", V.groupby("set").model.nunique().to_dict())
    print("rms\n", q.agg(rms).round(3).to_string())
    print("median |.|, as a factor\n", np.exp(q.agg(med)).round(2).to_string())
    print("bias (median ln)\n", q.median().round(3).to_string())
    h = V.loc[V.set == "AeroCom"]
    print("AeroCom MEC transfer, median ln and rms: nearest corridors / all four\n", h.groupby("region")[["e_mec", "e_mec_all", "e_B"]].agg(["median", rms]).round(2).to_string())
    print("AeroCom per box, rms\n", h.groupby("region")[["e_prior", "e_aod", "e_clim", "e_B", "e_f", "e_mec"]].agg(rms).round(3).to_string())
    print(h.loc[h.region == "SPO_DJF", ["model", "B", "Bhat", "e_prior", "e_B", "e_f", "e_mec"]].round(2).to_string(index=False))
    h = h.dropna(subset=["e_B"])
    within = {k: float((np.abs(h[c]) < np.log(k)).mean()) for c in ("e_B",) for k in (1.25, 1.5, 2)}
    print("AeroCom estimates within a factor", within, "prior", {k: float((np.abs(h.e_prior) < np.log(k)).mean()) for k in (1.25, 1.5, 2)})
    return V


def v2(S, O, P, T):
    sh = am.group(P, "SH ocean 62-8S")
    mec = am.boot(sh, "AOD_SS", "B_SS")[0]
    M = oac.man().dropna(subset=["aod", "ae", "lat", "lon"])
    M = M.loc[M.aod > 0]
    P = P.loc[P.full & P.ocean]
    rows = []
    for b in COR:
        ring = SPEC[b]["ring"]
        g = P.loc[reg.ring_contains(P.lon.values, P.lat.values, ring)]
        k = reg.ring_contains(M.lon.values, M.lat.values, ring) & M.date.dt.month.isin(SPEC[b]["season_months"]).values
        s = M.loc[k]
        d = dict(box=b, n=len(g), atom_AOD=g.AOD.mean(), atom_AOD_SS=g.AOD_SS.mean(), atom_B=g.B_SS.mean() * 1e3 if g.B_SS.mean() < 1 else g.B_SS.mean(),
                 ship_days=len(s), ship_AOD=s.aod.mean(), ship_AE=s.ae.median())
        x = np.array([g[["AOD_SS", "B_SS"]].sample(frac=1, replace=True, random_state=i).mean().values for i in range(2000)])
        for j, c in enumerate(("AOD_SS", "B_SS")):
            u = 1e3 if c == "B_SS" and g.B_SS.mean() < 1 else 1
            d[f"atom_{c}_lo"], d[f"atom_{c}_hi"] = np.percentile(x[:, j], [2.5, 97.5]) * u
        tr = sc.train(clean(S.loc[(S.region == b) & (S.ppe_id == "AeroCom")]))
        if len(s):
            d["ship_f"] = float(share(tr, d["ship_AE"]))
            d["ship_B"] = d["ship_f"] * d["ship_AOD"] / mec * 1e3
        for sat in ("POLDER", "SPEXone"):
            o = O.loc[(O.region == b) & (O.obs == sat)].iloc[0]
            f = float(share(tr, o.AEc))
            d.update({f"{sat}_AOD": o.AODc, f"{sat}_AE": o.AEc, f"{sat}_AOD_SS": f * o.AODc, f"{sat}_B": f * o.AODc / mec * 1e3})
        for pid in ("AeroCom", "pd2024", "pd2010"):
            d[f"{pid}_B"] = S.loc[(S.region == b) & (S.ppe_id == pid), "loadss"].median() * 1e6
        rows.append(d)
    V = pd.DataFrame(rows)
    V.to_csv(OUT / "ver_v2_corridor.csv", index=False)
    print(f"\nV2 corridor boxes: satellites + chain against ATom columns (burden mg m-2, MEC {mec:.2f})\n", V.round(3).T.to_string())


def v3(m, O1, S):
    """Emission per <U^3.41> from POLDER 2010 and the box season -> all other months, both satellites."""
    U = pd.read_parquet(cfg.REGIONAL_DIR / "ccmp_regional_monthly.parquet")
    mec = am.boot(am.group(pd.read_parquet(ROOT / "Data/ATom/atom_profile_columns.parquet"), "SH ocean 62-8S"), "AOD_SS", "B_SS")[0]
    rows = []
    by_month = {mo: clean(season_frame(m, {r: [mo] for r in SIX})) for mo in range(1, 13)}
    for r in SIX:
        d = O1.loc[O1.region == r].merge(U, on=["region", "year", "month"])
        est = []
        for x in d.itertuples():
            F = by_month[x.month]
            F = F.loc[F.region == r]
            tr = sc.train(F.loc[F.ppe_id == "AeroCom"])
            if not (np.isfinite(x.AODc) and np.isfinite(x.AEc) and np.isfinite(x.precip)) or tr["tau"] is None:
                continue
            f, tau = float(share(tr, x.AEc)), float(tau_of(tr, x.precip, x.AEc))
            tmed = float(F.loc[F.ppe_id == "AeroCom", "tau"].median())
            pid = "AeroCom" if x.obs == "POLDER" else "pd2024"
            est.append(dict(region=r, obs=x.obs, month=x.month, season=in_season(r, x.month), U341=x.U341, f=f, tau=tau, tmed=tmed,
                            AOD_SS=f * x.AODc, rest=(1 - f) * x.AODc, AOD=x.AODc,
                            aer=float(F.loc[F.ppe_id == "AeroCom", "AOD_SS"].median()),
                            ppe=float(F.loc[F.ppe_id == ("pd2010" if x.obs == "POLDER" else "pd2024"), "AOD_SS"].median())))
        e = pd.DataFrame(est)
        k = e.season & (e.obs == "POLDER")
        # AOD_SS = eff * U341 * tau * MEC, eff from the season of POLDER 2010 only
        for tc in ("tau", "tmed"):
            eff = (e.AOD_SS[k] / mec / e[tc][k]).mean() / e.U341[k].mean()
            e[f"pred_{tc}"] = eff * e.U341 * e[tc] * mec
        e["pred_wind"] = e.AOD_SS[k].mean() * e.U341 / e.U341[k].mean()      # constant lifetime
        e["persist"] = e.AOD_SS[k].mean()
        e["used"] = k
        rows.append(e)
    V = pd.concat(rows, ignore_index=True)
    V.to_csv(OUT / "ver_v3_other_months.csv", index=False)
    print("\nV3 sea-salt AOD in months not used; ln error rms / bias / r")
    for name, g in (("POLDER 2010, other months", V.loc[(V.obs == "POLDER") & ~V.used]), ("SPEXone 2024-25, all months", V.loc[V.obs == "SPEXone"]),
                    ("SPEXone, box season", V.loc[(V.obs == "SPEXone") & V.season])):
        for w, gg in (("all", g), ("windiest three", g.loc[g.region.isin(WINDY)])):
            print(f"{name:30s} {w:15s} n={len(gg)}", {c: tuple(round(v, 2) for v in (rms(np.log(gg[c] / gg.AOD_SS)), float(np.log(gg[c] / gg.AOD_SS).median()),
                  float(np.corrcoef(np.log(gg[c]), np.log(gg.AOD_SS))[0, 1]))) for c in ("pred_tau", "pred_tmed", "pred_wind", "persist", "aer", "ppe") if gg[c].nunique() > 1})
    return V


def v4(S, O):
    K = pd.read_csv(OUT / "ss_member_check.csv")
    K["model"] = K.model.astype(str)
    n3 = K.loc[K.region.isin(WINDY)].groupby(["ppe_id", "model"]).inside.sum()
    ok = n3[n3 == 3].index
    C = pd.read_csv(OUT / "ss_final_chain.csv")
    C = C.loc[C.obs_aod == "AOD and AE corrected"].groupby("region").agg(lo=("B_lo", "min"), mid=("B", "median"), hi=("B_hi", "max"))
    S = S.set_index(["ppe_id", "model"])
    S["match"] = S.index.isin(ok)
    S = S.reset_index()
    V2 = pd.read_csv(OUT / "ver_v2_corridor.csv").set_index("box")
    rows = []
    for (r, pid, mt), g in S.groupby(["region", "ppe_id", "match"]):
        if pid == "icon2025" and g.loadss.notna().sum() == 0:
            continue
        o = O.loc[(O.region == r) & (O.obs == fcr.OBS_FOR.get(pid, "POLDER"))].iloc[0]
        bh = C.mid[r] if r in C.index else np.mean([V2.POLDER_B[r], V2.SPEXone_B[r]])
        rows.append(dict(region=r, set=pid, match=mt, n=len(g), B=g.loadss.median() * 1e6, B_hat=bh, B_ratio=g.loadss.median() * 1e6 / bh,
                         AOD_ratio=g.od550aer.median() / o.AODc, AE=g.AE.median(), AE_obs=o.AEc, f=g.f_SS.median(), MEC=g.MEC_SS.median(),
                         rest=g.AOD_rest.median(), AOD_SS=g.AOD_SS.median()))
    V = pd.DataFrame(rows)
    V.to_csv(OUT / "ver_v4_matching_members.csv", index=False)
    print("\nV4 members matching the three windiest boxes:", n3[n3 == 3].groupby("ppe_id").size().to_dict())
    print(V.loc[V.set.isin(["pd2024", "icon2025", "AeroCom"])].round(2).to_string(index=False))
    return ok


def v5(S):
    rows = []
    for r in SIX + COR:
        g = S.loc[S.region == r]
        for lab, k in ((HAM, (g.ppe_id == "AeroCom") & g.model.str.startswith(HAM) & ~g.model.str.contains("SALSA", case=False)),
                       ("PPE 2010 median", g.ppe_id == "pd2010"),
                       ("ECHAM-SALSA", (g.ppe_id == "AeroCom") & g.model.str.contains("SALSA", case=False))):
            h = g.loc[k]
            rows.append(dict(region=r, run=lab, n=len(h), names=";".join(h.model.unique()[:3]), B=h.loadss.median() * 1e6, E=h.E.median() * 86400e6,
                             tau=h.tau.median(), AOD=h.od550aer.median(), AOD_SS=h.AOD_SS.median(), AE=h.AE.median(), MEC=h.MEC_SS.median(), f=h.f_SS.median()))
    V = pd.DataFrame(rows)
    V.to_csv(OUT / "ver_v5_two_sources.csv", index=False)
    print("\nV5 one model family, two sea-salt sources\n", V.round(3).to_string(index=False))


# ------------------------------------------------------------------ sensitivity
def s_ab(S, O, T, V1, P):
    sh = am.group(P, "SH ocean 62-8S")
    mec, lo, hi = am.boot(sh, "AOD_SS", "B_SS")
    h = V1.loc[V1.set == "AeroCom"]
    L = sc.loo(S.loc[S.region.isin(SIX)])
    s_tau, s_f = L.groupby("region").tau.agg(rms), ap.s_f()
    s_tr = h.groupby("region").e_mec.agg(rms)                      # MEC from the corridors used in another box
    s_tr_med = float(1.4826 * med(h.e_mec))
    print("\nMEC transfer corridor -> box, ln: rms", s_tr.round(2).to_dict(), "robust sd", round(s_tr_med, 3))
    rows, post = [], []
    z = lambda s: RNG.normal(0, s, N)                              # noqa: E731
    for r in SIX:
        tr = sc.train(clean(S.loc[(S.region == r) & (S.ppe_id == "AeroCom")]))
        sl = abs(tr["fss"]["slope"])
        for sat in ("POLDER", "SPEXone"):
            o = O.loc[(O.region == r) & (O.obs == sat)].iloc[0]
            f, t = float(share(tr, o.AEc)), float(tau_of(tr, o.precip, o.AEc))
            sa = np.log(T.ratio_hi[sat] / T.ratio_lo[sat]) / 3.92
            sae = sl * (T.ae_bias_hi[sat] - T.ae_bias_lo[sat]) / 3.92
            c = {"satellite AOD": z(sa), "satellite AE": np.log(np.clip(f + z(sae), .02, 1) / f), "share relation": np.log(np.clip(f + z(s_f), .02, 1) / f),
                 "ATom MEC, sampling": z(np.log(hi / lo) / 3.92), "ATom MEC, other region": z(S_TRANSFER[r]),  # [2026-12-16] was z(s_tr_med), one value for all boxes
                 "lifetime": z(s_tau[r])}
            lnB = sum(v for k, v in c.items() if k != "lifetime")
            lnE = lnB - c["lifetime"]
            for k, v in c.items():
                rows.append(dict(region=r, obs=sat, term=k, sd=v.std(), shareB=v.var() / lnB.var() if k != "lifetime" else np.nan, shareE=v.var() / lnE.var()))
            B0 = f * o.AODc / mec * 1e3
            post.append(dict(region=r, obs=sat, B=B0, sdB=lnB.std(), E=B0 / t, sdE=lnE.std(),
                             **{f"B{q}": B0 * np.exp(np.percentile(lnB, q)) for q in (5, 16, 84, 95)},
                             **{f"E{q}": B0 / t * np.exp(np.percentile(lnE, q)) for q in (5, 16, 84, 95)}))
    A, Q = pd.DataFrame(rows), pd.DataFrame(post)
    A.to_csv(OUT / "sens_a_budget.csv", index=False)
    print("\nA  variance shares, mean over boxes and satellites\n", A.groupby("term", sort=False)[["sd", "shareB", "shareE"]].mean().round(3).to_string())
    # spread before / after
    pr = []
    for r in SIX:
        g = S.loc[S.region == r]
        for lab, k in (("AeroCom", g.ppe_id == "AeroCom"), ("all models", g.ppe_id != "x")):
            for v, c, u in (("B", "loadss", 1e6), ("E", "E", 86400e6)):
                x = np.log((g.loc[k, c] * u).where(lambda q: q > 0).dropna())
                if lab == "all models":                            # each ensemble one quarter of the weight
                    w = 1 / g.loc[x.index].groupby("ppe_id").ppe_id.transform("size")
                    y = np.random.default_rng(0).choice(x.values, N, p=(w / w.sum()).values)
                else:
                    y = x.values
                q = Q.loc[(Q.region == r) & (Q.obs == "POLDER")].iloc[0]
                a, b = np.exp(np.percentile(y, [5, 95]))
                pr.append(dict(region=r, prior=lab, var=v, prior5=a, prior95=b, post5=q[f"{v}5"], post95=q[f"{v}95"],
                               cut_abs=1 - (q[f"{v}95"] - q[f"{v}5"]) / (b - a), cut_ln=1 - np.log(q[f"{v}95"] / q[f"{v}5"]) / np.log(b / a)))
    R = pd.DataFrame(pr)
    R.to_csv(OUT / "sens_a_reduction.csv", index=False)
    Q.to_csv(OUT / "sens_a_posterior.csv", index=False)
    print("\nposterior incl. MEC transfer\n", Q.round(2).to_string(index=False))
    print("\nspread 5-95 % before and after\n", R.round(2).to_string(index=False))
    # B choices
    ship = pd.read_csv(OUT / "ss_ship_burden.csv").set_index("region").B
    ab = pd.read_csv(OUT / "atom_boxes.csv").set_index("box").MEC_SS
    # ae = -np.log(sh.AOD / sh.AOD870) / np.log(550 / 870)  # [2026-12-16, old]
    ae = ap.atom(sh)
    tA = sc.fit(ae, sh.AOD_SS / sh.AOD)
    out = []
    for r in SIX:
        a = clean(S.loc[(S.region == r) & (S.ppe_id == "AeroCom")])
        tr, o = sc.train(a), {s: O.loc[(O.region == r) & (O.obs == s)].iloc[0] for s in ("POLDER", "SPEXone")}
        p, x = o["POLDER"], o["SPEXone"]
        B = lambda f, aod, k=mec: float(f) * aod / k * 1e3          # noqa: E731
        base = B(share(tr, p.AEc), p.AODc)
        fam = a.model.str.contains("ECHAM|HAM|SALSA|ICON", case=False)
        mx = clean(S.loc[(S.region == r) & S.ppe_id.isin(["pd2010", "pd2024"])])
        ch = {"base: POLDER, AOD and AE corrected": base, "POLDER as given": B(share(tr, p.AE), p.AOD), "POLDER, only AOD corrected": B(share(tr, p.AE), p.AODc),
              "POLDER corrected, not harmonized": B(share(tr, p.AEcr), p.AODcr),
              "SPEXone corrected": B(share(tr, x.AEc), x.AODc), "SPEXone corrected, not harmonized": B(share(tr, x.AEcr), x.AODcr), "SPEXone as given": B(share(tr, x.AE), x.AOD), "ships only, no satellite": ship[r],
              "share relation from ATom": B(np.clip(tA["intercept"] + tA["slope"] * p.AEc, .02, 1), p.AODc),
              "share relation from the PPEs": B(share(sc.train(mx), p.AEc), p.AODc),
              "share relation without ECHAM models": B(share(sc.train(a.loc[~fam]), p.AEc), p.AODc),
              **{f"MEC from {b}": B(share(tr, p.AEc), p.AODc, ab[b]) for b in COR},
              "MEC from the AeroCom median": B(share(tr, p.AEc), p.AODc, a.MEC_SS.median())}
        jk = [B(share(sc.train(a.loc[a.model != mm]), p.AEc), p.AODc) for mm in a.model.unique()]
        ch["leave one model out, lowest"], ch["leave one model out, highest"] = min(jk), max(jk)
        out += [dict(region=r, choice=k, B=v, rel=v / base) for k, v in ch.items()]
    C = pd.DataFrame(out)
    C.to_csv(OUT / "sens_b_choices.csv", index=False)
    print("\nB  burden with another choice / base\n", C.pivot_table(index="choice", columns="region", values="rel", sort=False)[SIX]
          .assign(mean=lambda d: np.exp(np.log(d).mean(axis=1))).round(2).to_string())
    return Q


def s_cd(S, ok, O):
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.model_selection import cross_val_predict, KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    X = pd.read_csv(ROOT / "Data/tables/pd2024_parameters.csv")
    X["model"] = X.ens.astype(int).astype(str)
    X = X.set_index("model").drop(columns="ens")
    X = X.loc[:, X.nunique() > 5]
    Z = np.log(X)
    Z = (Z - Z.mean()) / Z.std()
    cv = KFold(10, shuffle=True, random_state=0)
    r2 = lambda y, p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()  # noqa: E731
    P = S.loc[S.ppe_id == "pd2024"]
    rows, emu = [], {}
    for r in SIX:
        g = P.loc[P.region == r].set_index("model").reindex(Z.index)
        Y = dict(lnB=np.log(g.loadss), lnE=np.log(g.E), lntau=np.log(g.tau), lnMEC=np.log(g.MEC_SS), lnAOD=np.log(g.od550aer), AE=g.AE, lnAODrest=np.log(g.AOD_rest))
        for t, y in Y.items():
            k = np.isfinite(y)
            lin = LinearRegression().fit(Z[k], y[k])
            rl = r2(y[k], cross_val_predict(LinearRegression(), Z[k], y[k], cv=cv))
            top = np.argsort(-np.abs(lin.coef_))[:8]
            qm = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), RidgeCV(np.logspace(-2, 3, 12)))
            pq = cross_val_predict(qm, Z[k].iloc[:, top], y[k], cv=cv)
            emu[r, t] = (qm.fit(Z[k].iloc[:, top], y[k]), top, float(np.std(y[k] - pq)))
            for n, c in zip(Z, lin.coef_):
                rows.append(dict(region=r, target=t, par=n, coef=c, frac=c**2 / y[k].var(), r2_lin=rl, r2_quad=r2(y[k], pq), sd=y[k].std()))
    C = pd.DataFrame(rows)
    C.to_csv(OUT / "sens_c_parameters.csv", index=False)
    print("\nC  pd2024: cross-validated R2 (linear, quadratic in the 8 strongest), sd of the target, mean over boxes")
    print(C.groupby("target", sort=False)[["r2_lin", "r2_quad", "sd"]].mean().round(2).to_string())
    f = C.pivot_table(index="par", columns="target", values="frac", sort=False)
    print("share of the variance, mean over boxes (parameters above 3 % anywhere)\n", f.loc[f.max(axis=1) > .03].sort_values("lnB", ascending=False).round(2).to_string())
    # D matching members
    k = X.index.isin([mm for p, mm in ok if p == "pd2024"])
    D = pd.DataFrame([dict(par=c, p=stats.ks_2samp(X[c][k], X[c][~k]).pvalue, match=X[c][k].median(), lo=X[c][k].min(), hi=X[c][k].max(),
                           all=X[c].median(), pmin=X[c].min(), pmax=X[c].max()) for c in X]).sort_values("p")
    D.to_csv(OUT / "sens_d_matching_parameters.csv", index=False)
    print(f"\nD  parameters of the {k.sum()} matching members (KS test; 28 tests, so p < 0.002 counts)\n", D.head(8).round(4).to_string(index=False))
    # parameter space: independent draws from each parameter's own distribution
    n = 200000
    draw = np.column_stack([RNG.choice(Z[c].values, n) + RNG.normal(0, .05, n) for c in Z])
    ch = pd.read_csv(OUT / "ss_final_chain.csv")
    ch = ch.loc[ch.obs_aod == "AOD and AE corrected"].groupby("region").agg(lo=("B_lo", "min"), hi=("B_hi", "max"))
    pred = lambda r, t: emu[r, t][0].predict(draw[:, emu[r, t][1]]) + RNG.normal(0, emu[r, t][2], n)  # noqa: E731
    inB, inA, B = {}, {}, {}
    for r in SIX:
        B[r] = np.exp(pred(r, "lnB")) * 1e6
        a = np.exp(pred(r, "lnAOD"))
        inB[r] = (B[r] > ch.lo[r]) & (B[r] < ch.hi[r])
        inA[r] = np.abs(np.log(a / O.loc[(O.region == r) & (O.obs == "SPEXone"), "AODc"].iloc[0])) < .2
    al = lambda d, rs: np.logical_and.reduce([d[r] for r in rs])   # noqa: E731
    Qp = pd.read_csv(OUT / "sens_a_posterior.csv").groupby("region").agg(lo=("B5", "min"), hi=("B95", "max"))
    wide = {r: (B[r] > Qp.lo[r]) & (B[r] < Qp.hi[r]) for r in SIX}
    f2 = {r: np.abs(np.log(B[r] / np.sqrt(ch.lo[r] * ch.hi[r]))) < np.log(2) for r in SIX}
    print("\nwide target (5-95 % of both satellites)", Qp.round(1).to_dict("index"))
    print("draws inside, wide range: windy", al(wide, WINDY).mean(), "six", al(wide, SIX).mean(), "| within a factor 2: windy", al(f2, WINDY).mean(), "six", al(f2, SIX).mean(),
          "| members within a factor 2 in six boxes:", {p: int((g.pivot_table(index="model", columns="region", values="loadss")[SIX].mul(1e6).div(pd.Series({r: np.sqrt(ch.lo[r] * ch.hi[r]) for r in SIX}))
          .pipe(np.log).abs() < np.log(2)).all(axis=1).sum()) for p, g in S.loc[S.region.isin(SIX)].groupby("ppe_id")})
    w, six, aw, a6 = al(inB, WINDY), al(inB, SIX), al(inA, WINDY), al(inA, SIX)
    trop = [r for r in SIX if r not in WINDY]
    E = dict(n=n, windy=w.mean(), six=six.mean(), windy_aod=(w & aw).mean(), six_aod=(six & a6).mean(), aod_only=a6.mean(),
             **{f"over_{r}": float(np.median(B[r][w]) / np.sqrt(ch.lo[r] * ch.hi[r])) for r in trop}, **{f"above_{r}": float((B[r][w] > ch.hi[r]).mean()) for r in trop})
    pd.Series(E).to_csv(OUT / "sens_d_parameter_space.csv")
    print("\nparameter space (emulator incl. its error): fraction of draws inside the constrained burden\n", {k: round(float(v), 4) for k, v in E.items()})
    print("burden ranges used", ch.round(1).to_dict("index"))


def main():
    pd.set_option("display.width", 250, "display.max_columns", 80, "display.max_rows", 400)
    m = monthly()
    S = season_frame(m)
    O1, T = obs_monthly()
    k = [in_season(r, mo) for r, mo in zip(O1.region, O1.month)]
    O = O1.loc[k].groupby(["region", "obs"])[["AOD", "AE", "AODc", "AEc", "AODcr", "AEcr", "precip"]].mean().reset_index()
    print(O.round(3).to_string(index=False))
    P = pd.read_parquet(ROOT / "Data/ATom/atom_profile_columns.parquet")
    v0(S, O)
    V1 = v1(S)
    v2(S, O, P, T)
    v3(m, O1, S)
    ok = v4(S, O)
    v5(S)
    s_ab(S, O, T, V1, P)
    s_cd(S, ok, O)


if __name__ == "__main__":
    main()
