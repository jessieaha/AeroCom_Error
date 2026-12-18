"""Sea salt and sulfate constrained together, down to the emission.  [2026-12-17]

chain_loo()   One AeroCom model is the truth, the others train the chain. Routes to the emission of sea salt:
                sea salt alone          f_SS(AE) AOD / MEC_SS / tau_SS
                sum minus sulfate       (f_sum(AE) AOD - median sulfate AOD) / MEC_SS / tau_SS
                sum as one aerosol      f_sum(AE) AOD / MEC_sum / tau_sum       (emission of sea salt + production of sulfate)
                surface concentration   C_surface x (E / C of the other models)
              Every factor is the geometric mean of the other models unless a predictor is named. All routes are scored on the same models.
profile()     Vertical information as predictor: depth of the layer H = burden / surface concentration for sea salt and sulfate, their ratio, and the
              share of sea salt above 2 km. Targets: lifetime, extinction per gram and the AOD shares. Scored against the mean on the same models.
split()       AOD error of every model in AOD units (logarithmic-mean split, exact): sea-salt emission = wind + source level + source pattern, sea-salt
              lifetime and MEC, sulfate burden and MEC, all other aerosol.
                wind     ln <U^3.41> of ERA5 on 2 degrees (it nudges the ensembles and most AeroCom models) / CCMP. One value per box and period: the
                         wind of the single models is not archived.
                level    mean over the six boxes of ln(E_mod / E_obs) - wind: the strength of the source function
                pattern  what is left per box: its dependence on sea surface temperature, size, sea state
swap()        What the ensembles would emit with another source function: E_model x F_new / F_Long-Sofiev, against the constrained emission.
Run after seasalt_source_functions and the sea-salt chain:  PYTHONPATH=py:. python py/seasalt_so4_joint.py
Out: figure/seasalt_constraint/joint4_{loo,loo_summary,robust,profile,profile_obs,applied,split,split_mean,swap,sst}.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

import figure_book as fb
import seasalt_drywet as dw
import seasalt_sensitivity as ss
import seasalt_so4 as s4

OUT, SIX, WINDY, ROOT = ss.OUT, ss.SIX, ss.WINDY, ss.ROOT
KEY = "AOD and AE corrected"
DAY = 86400e6                                    # kg m-2 s-1 -> mg m-2 d-1
gm = lambda v: float(np.exp(np.log(v.where(v > 0)).mean()))                                             # noqa: E731


def table() -> pd.DataFrame:
    S = s4.table().replace([np.inf, -np.inf], np.nan)
    S["f_sum"] = S.f_SS + S.f_SO4
    S["AOD_sum"] = S.AOD_SS + S.AOD_SO4
    S["B_SS"], S["B_SO4"] = S.loadss * 1e6, S.loadso4 * 1e6                                              # mg m-2
    S["B_sum"] = S.B_SS + S.B_SO4
    S["MEC_SO4"], S["MEC_sum"] = S.AOD_SO4 / S.B_SO4 * 1e3, S.AOD_sum / S.B_sum * 1e3
    S["MEC_SS"] = S.MEC_SS.where(S.f_SS.notna())
    dep = (S.dryso4.abs() + S.wetso4.abs()).fillna(S.depso4.abs())
    k = S.B_SO4 / (dep * DAY)
    S["P_SO4"] = (dep * DAY).where(k.between(.3, 30))                                                    # production = deposition; wrong units drop out
    S["tau_SO4"] = S.B_SO4 / S.P_SO4
    S["E_SS"] = S.E * DAY
    S["E_sum"] = S.E_SS + S.P_SO4
    S["tau_sum"] = S.B_sum / S.E_sum
    x = dw.season_mean(pd.read_parquet(ROOT / "Data/tables/aerocom_extra_regional_monthly.parquet"), ["sconcso4"])
    S = S.merge(x.assign(ppe_id="AeroCom"), on=["ppe_id", "region", "model"], how="left")
    S["C_SS"] = S.sconcss.where(S.sconcss > 0)
    S["H_SS"], S["H_SO4"] = S.loadss / S.C_SS, S.loadso4 / S.sconcso4.where(S.sconcso4 > 0)              # m
    for c in ("H_SS", "H_SO4"):
        S[c] = S[c].where(S[c].between(50, 2e4))
    for c in ("H_SS", "H_SO4", "tau_sum", "tau_SO4", "MEC_sum", "MEC_SO4", "B_SS", "B_SO4", "B_sum"):
        S["ln_" + c] = np.log(S[c].where(S[c] > 0))
    S["ln_H_ratio"] = S.ln_H_SO4 - S.ln_H_SS
    return S


def line(o, x, y, at):
    c = np.polyfit(o[x], o[y], 1)
    return float(np.polyval(c, at))


def chain_loo(S) -> pd.DataFrame:
    a = S.loc[(S.ppe_id == "AeroCom")]
    rows = []
    for r, g in a.groupby("region"):
        g = g.dropna(subset=["AE", "f_SS", "f_sum", "MEC_SS", "tau", "E_SS", "tau_sum", "MEC_sum"])
        for t in g.itertuples():
            o = g.loc[g.model != t.model]
            L = {}
            m1, t1 = gm(o.MEC_SS), gm(o.tau)
            f1 = np.clip(line(o, "AE", "f_SS", t.AE), .02, 1)
            f2 = np.clip(line(o, "AE", "f_sum", t.AE), .02, 1)
            m2, t2 = gm(o.MEC_sum), gm(o.tau_sum)
            so4 = o.AOD_SO4.median()
            A = t.od550aer
            est = {"sea salt alone": (f1 * A, m1, t1), "sum minus sulfate": (max(f2 * A - so4, .02 * A), m1, t1)}
            for k, (aod, m, tau) in est.items():
                L[k] = dict(AOD=np.log(aod / t.AOD_SS), MEC=-np.log(m / t.MEC_SS), B=np.log(aod / m * 1e3 / t.B_SS), tau=-np.log(tau / t.tau), E=np.log(aod / m * 1e3 / tau / t.E_SS),
                            E_mec=np.log(aod / t.MEC_SS * 1e3 / tau / t.E_SS), B_mec=np.log(aod / t.MEC_SS * 1e3 / t.B_SS))
            L["sum as one aerosol"] = dict(AOD=np.log(f2 * A / t.AOD_sum), MEC=-np.log(m2 / t.MEC_sum), B=np.log(f2 * A / m2 * 1e3 / t.B_sum), tau=-np.log(t2 / t.tau_sum),
                                           E=np.log(f2 * A / m2 * 1e3 / t2 / t.E_sum), E_mec=np.log(f2 * A / t.MEC_sum * 1e3 / t2 / t.E_sum), B_mec=np.log(f2 * A / t.MEC_sum * 1e3 / t.B_sum))
            L["no observation (median model)"] = dict(AOD=np.log(o.AOD_SS.median() / t.AOD_SS), MEC=np.nan, B=np.log(o.B_SS.median() / t.B_SS), tau=np.nan, E=np.log(o.E_SS.median() / t.E_SS))
            q = o.dropna(subset=["C_SS"])
            if np.isfinite(t.C_SS) and len(q) > 4:
                L["surface concentration"] = dict(E=np.log(t.C_SS * gm(q.E_SS / q.C_SS) / t.E_SS), B=np.log(t.C_SS * gm(q.B_SS / q.C_SS) / t.B_SS))
                L["sea salt alone, same models"] = L["sea salt alone"]
            rows += [dict(region=r, model=t.model, route=k, **v) for k, v in L.items()]
    return pd.DataFrame(rows)


def loo_summary(R) -> pd.DataFrame:
    R = R.assign(boxes=np.where(R.region.isin(WINDY), "windy", "other"))
    A = pd.concat([R, R.assign(boxes="all")])
    f = lambda v: np.exp(ss.rms(v.dropna())) if v.notna().any() else np.nan                               # noqa: E731
    q = A.groupby(["boxes", "route"], sort=False)[["AOD", "MEC", "B", "tau", "E", "B_mec", "E_mec"]].agg(f)
    q["models"] = A.groupby(["boxes", "route"]).model.nunique()
    return q.reset_index()


PROFILE = [("sea-salt lifetime", "lntau"), ("lifetime of the sum", "ln_tau_sum"), ("sulfate lifetime", "ln_tau_SO4"), ("MEC of sea salt", "lnMEC"), ("MEC of the sum", "ln_MEC_sum"),
           ("sea-salt share of AOD", "f_SS"), ("sulfate share of AOD", "f_SO4"), ("share of the sum", "f_sum")]
PRED = {"depth of sea salt": ["ln_H_SS"], "depth of sulfate": ["ln_H_SO4"], "depth ratio": ["ln_H_ratio"], "share above 2 km": ["ln_ft"], "AE": ["AE"], "rain": ["ln_pr"],
        "AE + depth of sea salt": ["AE", "ln_H_SS"], "AE + depth of sulfate": ["AE", "ln_H_SO4"], "AE + depth ratio": ["AE", "ln_H_ratio"], "rain + depth of sea salt": ["ln_pr", "ln_H_SS"]}


def profile(S) -> pd.DataFrame:
    """Error of the target (ln units, or share of AOD) with and without the predictor, same models, all boxes pooled; AE alone as a second reference for the pairs."""
    a, rows = S.loc[S.ppe_id == "AeroCom"], []
    for lab, y in PROFILE:
        for name, xs in PRED.items():
            e, e0, e1, rr, n, sig = [], [], [], [], [], 0
            for _, g in a.groupby("region"):
                g = g.dropna(subset=[y, "AE", *xs])
                if len(g) < len(xs) + 5:
                    continue
                e.append(dw.loo_line(g, xs, y)), e0.append(dw.loo_line(g, [], y)), e1.append(dw.loo_line(g, xs[:1], y)), n.append(len(g))
                s = fb.stats(g[xs[-1]], g[y])
                rr.append(s["r"]), (sig := sig + (s["p"] < .05))
            if n:
                c = np.concatenate
                rows.append(dict(target=lab, log=y.startswith("ln"), predictor=name, boxes=len(n), models=max(n), r=np.median(rr), r_min=min(rr), r_max=max(rr), boxes_p05=sig,
                                 err=ss.rms(c(e)), err_mean=ss.rms(c(e0)), err_first=ss.rms(c(e1))))
    d = pd.DataFrame(rows)
    d["gain"] = 1 - d.err / d.err_mean
    return d


def robust(S, R, H) -> pd.DataFrame:
    """Checks of the two weak points: is the gain of the sum over sea salt alone more than noise, and does the link of MEC and layer depth survive without IFS?"""
    rows = []
    q = R.pivot_table(index=["model", "region"], columns="route", values=["E", "B", "AOD"])
    rng, mods = np.random.default_rng(3), q.index.get_level_values(0).unique()
    idx = {m: np.flatnonzero(q.index.get_level_values(0) == m) for m in mods}
    for v in ("AOD", "B", "E"):
        x, y = (q[(v, k)].to_numpy() for k in ("sea salt alone", "sum as one aerosol"))
        d = [np.exp(ss.rms(y[i]) - ss.rms(x[i])) for i in (np.concatenate([idx[m] for m in rng.choice(mods, len(mods))]) for _ in range(3000))]
        rows.append(dict(check=f"error factor of the sum / sea salt alone, {v}", sample="models resampled", value=np.exp(ss.rms(y) - ss.rms(x)), lo=np.quantile(d, .025), hi=np.quantile(d, .975), n=len(mods)))
    a = S.loc[S.ppe_id == "AeroCom"]
    for lab, drop in (("all", "^$"), ("without IFS", "ECMWF"), ("without IFS and GISS", "ECMWF|GISS")):
        g = a.loc[~a.model.str.contains(drop)].dropna(subset=["ln_H_SS", "lnMEC", "AE"])
        rr = [h.ln_H_SS.corr(h.lnMEC) for _, h in g.groupby("region")]
        rows.append(dict(check="r of ln MEC and ln depth of sea salt", sample=lab, value=np.median(rr), lo=min(rr), hi=max(rr), n=g.model.nunique()))
        e = [(dw.loo_line(h, ["ln_H_SS"], "lnMEC"), dw.loo_line(h, [], "lnMEC"), np.exp(line(h, "ln_H_SS", "lnMEC", np.log(H["H_SS"][0])))) for _, h in g.groupby("region")]
        rows.append(dict(check="error factor of MEC, depth / mean of the models", sample=lab, value=np.exp(ss.rms(np.concatenate([x[0] for x in e]))), lo=np.nan, hi=np.exp(ss.rms(np.concatenate([x[1] for x in e]))), n=g.model.nunique()))
        m = [x[2] for x in e]
        rows.append(dict(check="MEC at the depth measured by ATom (ATom MEC 2.13)", sample=lab, value=np.median(m), lo=min(m), hi=max(m), n=g.model.nunique()))
        g = a.loc[~a.model.str.contains(drop)].dropna(subset=["ln_H_SO4", "ln_tau_SO4"])
        rr = [h.ln_H_SO4.corr(h.ln_tau_SO4) for _, h in g.groupby("region")]
        rows.append(dict(check="r of ln sulfate lifetime and ln depth of sulfate", sample=lab, value=np.median(rr), lo=min(rr), hi=max(rr), n=g.model.nunique()))
        # burden is in both lifetime (B / P) and depth (B / C): the same test without it
        rr = [np.log(h.sconcso4).corr(np.log(h.P_SO4)) for _, h in g.groupby("region")]
        rows.append(dict(check="r of ln sulfate production and ln surface concentration", sample=lab, value=np.median(rr), lo=min(rr), hi=max(rr), n=g.model.nunique()))
    return pd.DataFrame(rows)


def atom_depth() -> dict:
    """Measured layer depth over the ocean 62-8 S: burden / concentration in the lowest kilometre, sea salt and sulfate."""
    d = xr.open_dataset(ROOT / "Data/ATom/ATom_aerosol_profiles.nc", decode_times=False)
    v = lambda n: d[n].values.astype(float)                                                             # noqa: E731
    P = pd.read_parquet(ROOT / "Data/ATom/atom_profile_columns.parquet")
    k = (P.full & P.ocean & P.lat.between(-62, -8)).to_numpy()
    s = v("Sea_Salt_fine") + v("Sea_Salt_coarse")
    q = np.nan_to_num(v("Sulfate_fine")) + np.nan_to_num(v("Sulfate_coarse"))
    fac = v("ambient_pressure") / 1013.25 * 273.15 / v("ambient_temperature")                            # mass is given at standard density
    s, q = np.nan_to_num(s * fac)[k], np.nan_to_num(q * fac)[k]
    rng = np.random.default_rng(1)
    i = [rng.integers(0, len(s), len(s)) for _ in range(2000)]
    H = lambda x: np.array([1000 * x[j].sum() / x[j][:, 0].sum() for j in i])                            # noqa: E731
    a, b = H(s), H(q)
    return {n: (float(np.median(x)), *np.quantile(x, [.025, .975])) for n, x in (("H_SS", a), ("H_SO4", b), ("ratio", b / a))}


def atom_mass_share() -> float:
    P = pd.read_parquet(ROOT / "Data/ATom/atom_profile_columns.parquet")
    g = P.loc[P.full & P.ocean & P.lat.between(-62, -8)]
    return float(g.B_SO4.sum() / (g.B_SO4.sum() + g.B_SS.sum()))


def applied(S) -> pd.DataFrame:
    """Shares, AOD and burden of sea salt, sulfate and their sum in the boxes, satellites corrected, ATom MEC for sea salt, AeroCom MEC and lifetime for sulfate."""
    C = pd.read_csv(OUT / "ss_final_chain.csv").query("obs_aod == @KEY and set in ('AeroCom', 'pd2024')")
    J = pd.read_csv(OUT / "comp_joint.csv").set_index(["region", "target"]).rms_AE
    rows, b4 = [], atom_mass_share()
    for c in C.itertuples():
        a = S.loc[(S.ppe_id == "AeroCom") & (S.region == c.region)].dropna(subset=["AE", "f_SS", "f_sum"])
        f1, f2 = (float(np.clip(line(a, "AE", y, c.AE), .02, 1)) for y in ("f_SS", "f_sum"))
        f4 = max(f2 - f1, 0)
        m4, t4 = gm(a.MEC_SO4), gm(a.tau_SO4)
        # the sum as one aerosol: ATom MEC for sea salt, AeroCom MEC for sulfate, mixed with the mass share of sulfate that ATom measured
        m2 = (1 - b4) * c.MEC + b4 * m4
        t2 = gm(a.tau_sum) * c.tau / gm(a.tau)                                                           # same lifetime step as the chain, shifted to the sum
        B2 = f2 * c.AOD / m2 * 1e3
        rows.append(dict(b4_ATom=b4, MEC_sum=m2, tau_sum=t2, B_sum=B2, E_sum=B2 / t2, region=c.region, obs=c.obs, AOD=c.AOD, AE=c.AE, f_SS=f1, f_SS_err=J[(c.region, "sea salt")], f_SO4=f4, f_SO4_err=J[(c.region, "sulfate")], f_sum=f2, f_sum_err=J[(c.region, "sea salt + sulfate")],
                         AOD_SS=f1 * c.AOD, AOD_SO4=f4 * c.AOD, AOD_sum=f2 * c.AOD, B_SS=c.B, B_SO4=f4 * c.AOD / m4 * 1e3, MEC_SO4=m4, tau_SO4=t4, P_SO4=f4 * c.AOD / m4 * 1e3 / t4, E_SS=c.E, tau_SS=c.tau,
                         B_SO4_model=a.B_SO4.median(), P_SO4_model=a.P_SO4.median(), AOD_SO4_model=a.AOD_SO4.median(), E_SS_model=a.E_SS.median()))
    return pd.DataFrame(rows)


PARTS = ["wind", "source level", "source pattern", "lifetime", "MEC", "sulfate burden", "sulfate MEC", "other aerosol"]


def wind_term() -> pd.Series:
    w = pd.read_csv(OUT / "era5_wind_summary.csv")
    w["wind"] = np.log(w.U341_2deg / w.c_U341)
    return w.set_index(["region", "period"])[["wind", "sst"]]


def split(S, P) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    A = pd.read_csv(OUT / "ss_attribution_atom.csv")
    A = A.loc[(A.obs_aod == KEY) & A.region.isin(SIX)].replace([np.inf, -np.inf], np.nan).dropna(subset=["dE", "dtau", "dMEC", "dAOD"]).copy()
    A["period"] = np.where(A.obs == "POLDER", "2010", "2024-25")
    A = A.merge(wind_term().reset_index(), on=["region", "period"])
    A["ln_source"] = A.dE - A.wind
    A["ln_level"] = A.groupby(["ppe_id", "model"]).ln_source.transform("mean")
    A["ln_pattern"] = A.ln_source - A.ln_level
    A = A.merge(S[["ppe_id", "region", "model", "AOD_SO4", "B_SO4", "MEC_SO4", "f_sum"]], on=["ppe_id", "region", "model"], how="left")
    A = A.merge(P[["region", "obs", "AOD_SO4", "B_SO4", "MEC_SO4"]].rename(columns=lambda c: c + "_hat" if c.startswith(("AOD", "B_", "MEC")) else c), on=["region", "obs"])
    A = A.dropna(subset=["AOD_SO4", "B_SO4"]).copy()
    lm = lambda m, o: np.where(np.isclose(m, o), o, (m - o) / np.log(m / o))                             # noqa: E731
    o = A.AOD_SS_hat
    L1 = lm(o * np.exp(A.dAOD_SS), o)
    L4 = lm(A.AOD_SO4, A.AOD_SO4_hat)
    for k, c in (("wind", "wind"), ("source level", "ln_level"), ("source pattern", "ln_pattern"), ("lifetime", "dtau"), ("MEC", "dMEC")):
        A["a_" + k] = L1 * A[c]
    A["a_sulfate burden"], A["a_sulfate MEC"] = L4 * np.log(A.B_SO4 / A.B_SO4_hat), L4 * np.log(A.MEC_SO4 / A.MEC_SO4_hat)
    A["a_other aerosol"] = A.dAOD - (o * np.exp(A.dAOD_SS) - o) - (A.AOD_SO4 - A.AOD_SO4_hat)
    A["closure"] = A[["a_" + k for k in PARTS]].sum(axis=1) - A.dAOD
    A["outlier"] = A.model.str.contains("GISS") & (A.ppe_id == "AeroCom")
    cols = ["AOD_obs", "dAOD", "wind", "ln_level", "ln_pattern", "dE", "dtau", "dMEC", "dAOD_SS", *["a_" + k for k in PARTS]]
    G = A.loc[~A.outlier].groupby(["region", "ppe_id", "obs"])[cols].mean().reset_index()
    rows = []
    for (p, m), g in A.groupby(["ppe_id", "model"]):
        if len(g) == 6:
            rows.append(dict(ppe_id=p, model=m, r_sst=g.sst.corr(g.ln_source), slope_per10C=10 * np.polyfit(g.sst, g.ln_source, 1)[0], level=g.ln_level.iloc[0], spread=g.ln_pattern.std()))
    return A, G, pd.DataFrame(rows)


def swap() -> pd.DataFrame:
    F = pd.read_csv(OUT / "sf_boxes.csv").query("cut == 10")
    C = pd.read_csv(OUT / "ss_final_chain.csv").query("obs_aod == @KEY and set != 'AeroCom'")
    f = F.pivot_table(index=["region", "obs"], columns="function", values="E")
    rows = []
    for c in C.itertuples():
        x = f.loc[(c.region, c.obs)]
        for n in x.index:
            rows.append(dict(region=c.region, set=c.set, function=n, needed=c.E / c.Em, factor=x[n] / x["L11T"], before=c.Em / c.E, after=c.Em * x[n] / x["L11T"] / c.E, offline_vs_model=x["L11T"] / c.Em))
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 300)
    S = table()
    a = S.loc[S.ppe_id == "AeroCom"]
    print("models with sulfate deposition", a.P_SO4.notna().groupby(a.model).any().sum(), "| layer depth, sea salt and sulfate", a.H_SS.notna().groupby(a.model).any().sum(), a.H_SO4.notna().groupby(a.model).any().sum())
    print(a.groupby("region")[["H_SS", "H_SO4", "tau", "tau_SO4", "tau_sum", "MEC_SS", "MEC_SO4", "MEC_sum", "B_SS", "B_SO4", "E_SS", "P_SO4"]].median().round(2).to_string())
    R = chain_loo(S)
    Q = loo_summary(R)
    P = profile(S)
    H = atom_depth()
    Ho = pd.DataFrame([dict(quantity=k, value=v[0], lo=v[1], hi=v[2]) for k, v in H.items()])
    ap_ = applied(S)
    K = robust(S, R, H)
    K.to_csv(OUT / "joint4_robust.csv", index=False)
    print("\nrobust\n", K.round(2).to_string(index=False))
    A, G, T = split(S, ap_)
    W = swap()
    for n, d in (("loo", R), ("loo_summary", Q), ("profile", P), ("profile_obs", Ho), ("applied", ap_), ("split", A), ("split_mean", G), ("sst", T), ("swap", W)):
        d.to_csv(OUT / f"joint4_{n}.csv", index=False)
    print("\nloo, error factors\n", Q.round(2).to_string(index=False))
    print("\nprofile\n", P.round(2).to_string(index=False), "\n", Ho.round(2).to_string(index=False))
    print("\napplied\n", ap_.round(3).to_string(index=False))
    print("\nsplit, closure", float(A.closure.abs().max()), "\n", G.assign(w=G.region.isin(WINDY)).groupby(["w", "ppe_id"]).mean(numeric_only=True).round(3).to_string())
    print(T.groupby("ppe_id").agg(["median", lambda v: v.quantile(.16), lambda v: v.quantile(.84)]).drop(columns="model", errors="ignore").round(2).to_string() if False else T.groupby("ppe_id")[["r_sst", "slope_per10C", "level", "spread"]].median().round(2).to_string())
    q = W.assign(w=W.region.isin(WINDY))
    print("\nswap: model / constrained emission after the change\n", np.exp(np.log(q.set_index(["w", "set", "function"]).after).groupby(level=[0, 1, 2]).mean()).unstack().round(2).to_string())
    print("before", np.exp(np.log(q.set_index(["w", "set"]).before).groupby(level=[0, 1]).mean()).round(2).to_dict())
    print("scatter over boxes", np.exp(np.log(q.set_index(["set", "function"]).after).groupby(level=[0, 1]).std()).unstack().round(2).to_string())


if __name__ == "__main__":
    main()
