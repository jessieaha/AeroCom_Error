"""What constrains the lifetime of sea salt, sulfate and their sum?  [2026-12-17]

Plan: docs/SEASALT_CONSTRAINT_PLAN.md section 16. Season means per box and model, AeroCom 2010, each model's own rain, cloud and profiles
(ap3_lifetime_vars.py); ECHAM-HAM 2024-25 members for rain and cloud water.

screen()     One predictor (or two) against ln tau, ln k_dry, ln k_wet. Error of leave-one-model-out and leave-one-family-out, against the mean of the
             other models on the same models. Classes: O observable, D diagnostic (a model quantity that is not measured), B built in (shares burden or
             flux with the target; never ranked as skill).
best_p()     Permutation test on the best observable predictor: the lifetimes are shuffled over the models, the whole screen is repeated.
pattern()    Does the lifetime of one model follow the predictor over the boxes and months of that model?
physical()   1/tau = v_d / H + k_wet. Which of the three must be known to get the lifetime? v_d = dry flux / surface concentration.
shape()      H = burden / surface concentration shares the burden with tau = burden / emission. The height of the profile alone does not.
level()      Split of the spread of ln tau between the models: level of the model (mean over the six boxes) and pattern (what is left per box).
one_box()    If the lifetime of a hidden model were known in one box, how well is it known in the other five?
same10()     H of sulfate and the shape of its profile on the same models.
echam()      Lifetime against cloud water and rain over 250 members, before and after taking out the perturbed parameters.
coverage()   Chain lifetime for a hidden model: how often the 68 and 90 % ranges hold the truth, and how wide they are.
Out: figure/seasalt_constraint/life_{table,screen,robust,perm,pattern,physical,echam,echam_par,coverage,obs}.csv
Run: PYTHONPATH=py:. python py/seasalt_lifetime_screen.py
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import xarray as xr

import ap3_lifetime_vars as lv
import fire_constraint_check as fcc
import regions as reg
import seasalt_drywet as dw
import seasalt_sensitivity as ss
import seasalt_so4_joint as sj

OUT, SIX, WINDY, ROOT = ss.OUT, ss.SIX, ss.WINDY, ss.ROOT
TARGETS = {"ln_tau": "lifetime, sea salt", "ln_tau_SO4": "lifetime, sulfate", "ln_tau_sum": "lifetime, sum", "lnkd": "dry rate, sea salt", "lnkw": "wet rate, sea salt", "ln_kw4": "wet rate, sulfate", "x_vd": "deposition velocity, sea salt"}
PRED = {  # name: (column, class, targets for which the quantity is built in)
    "rain": ("x_pr", "O", ()), "convective share of rain": ("cvf", "O", ()), "cloud cover": ("clt", "O", ()), "liquid water path": ("x_lwp", "O", ()),
    "water vapour column": ("x_cwv", "O", ()), "stability (700 hPa)": ("lts", "O", ()), "relative humidity, 2 m": ("RH", "O", ()), "AE 440-550 nm": ("AE", "O", ()),
    "fine share of salt mass (< 2.5 um)": ("x_fine", "O", ()),
    "H, sea salt": ("ln_H_SS", "O", ()), "H, sulfate": ("ln_H_SO4", "O", ()), "mean height, sea salt": ("x_z_ss", "O", ()), "mean height, sulfate": ("x_z_so4", "O", ()),
    "share above 2 km, sea salt": ("x_hi_ss", "O", ()), "share above 2 km, sulfate": ("x_hi_so4", "O", ()),
    "surface conc., sea salt": ("x_c_ss", "O", ()), "surface conc., sulfate": ("x_c_so4", "O", ()),
    "cloud water met by salt": ("x_cw_ss", "D", ()), "cloud water met by sulfate": ("x_cw_so4", "D", ()), "deposition velocity": ("x_vd", "D", ("ln_tau", "lnkd", "x_vd")), "MEC, sea salt": ("lnMEC", "D", ()),
    "wet rate per rain": ("x_kwpr", "D", ("ln_tau", "lnkw")),
    "sulfate share of burden": ("s4b", "B", tuple(TARGETS)), "dry share of removal": ("dryf", "B", tuple(TARGETS)), "emission, sea salt": ("x_E", "B", ("ln_tau", "ln_tau_sum"))}
PAIRS = [("rain", "AE 440-550 nm"), ("rain", "mean height, sea salt"), ("rain", "H, sea salt"), ("H, sea salt", "AE 440-550 nm"), ("rain", "H, sulfate"), ("cloud cover", "mean height, sulfate"), ("rain", "cloud cover"), ("rain", "mean height, sulfate")]
MIN = 8
FAMILY = [("ECHAM", "ECHAM"), ("IFS", "IFS"), ("TM5", "TM5|EC-Earth"), ("Oslo-CTM", "OsloCTM"), ("SPRINTARS", "SPRINTARS"), ("CAM/NorESM", "CAM5|NorESM"), ("GISS", "GISS")]


def family(m):
    import re
    return next((f for f, k in FAMILY if re.search(k, m)), m)


def table() -> pd.DataFrame:
    S = sj.table()
    X = fcc.ifs_dry.to_dry(pd.read_parquet(ROOT / "Data/tables/aerocom_lifetime_regional_monthly.parquet"))
    cols = [c for c in X if c not in ("model", "region", "time")]
    # the column of the 3-D field must agree with the burden of the model within 10 %, else its profile is not used (GISS sea salt: 1.17)
    b = fcc.ifs_dry.to_dry(pd.read_parquet(ROOT / "Data/tables/aerocom_regional_monthly.parquet"))[["model", "region", "time", "loadss", "loadso4"]]
    X = X.merge(b, on=["model", "region", "time"], how="left")
    for a, o in (("ss", "loadss"), ("so4", "loadso4")):
        q = (X[f"col_{a}"] / X[o]).groupby(X.model).transform("median")
        bad = q.notna() & ~q.between(.9, 1.1)
        print("profile not used:", a, sorted(X.model[bad].unique()))
        X.loc[bad, [f"{k}_{a}" for k in ("H", "z", "lo", "hi", "r", "cw")]] = np.nan
    X = X.drop(columns=["loadss", "loadso4"])
    x = dw.season_mean(X, cols).assign(ppe_id="AeroCom")
    S = S.drop(columns=[c for c in cols if c in S]).merge(x, on=["ppe_id", "region", "model"], how="left")
    # IFS carries sea salt up to 20 um at 80 % RH: burden is dry in S, the loadlt files are not
    ifs = S.model.str.contains("ECMWF-IFS")
    k = np.where(ifs, fcc.ifs_dry.FACTOR, 1.0)
    L = lambda v: np.log(v.where(v > 0))                                                                 # noqa: E731
    own = S.pr * 86400
    S["x_pr"] = L(own.where(own.between(.05, 30), S.precip_x))
    S["cvf"], S["x_lwp"], S["x_cwv"] = S.prc / S.pr, L(S.lwp), L(S.cwv)
    S["x_fine"] = L((S.loadlt25ss / k / S.loadss).where(lambda v: v.between(.01, 1.05)))
    # layer depth: 3-D fields where the surface file is missing
    for a, b in (("SS", "ss"), ("SO4", "so4")):
        S[f"ln_H3_{a}"] = L(S[f"H_{b}"])
        S[f"ln_H_{a}"] = S[f"ln_H_{a}"].fillna(S[f"ln_H3_{a}"])
        S[f"x_z_{b}"], S[f"x_hi_{b}"] = L(S[f"z_{b}"]), L(S[f"hi_{b}"])
        S[f"x_cw_{b}"] = L(S[f"cw_{b}"])
    S["x_c_ss"], S["x_c_so4"] = L(S.loadss / np.exp(S.ln_H_SS)), L(S.loadso4 / np.exp(S.ln_H_SO4))
    S["ln_tau"] = L(S.tau)
    S["ln_B_SS"] = L(S.loadss)
    S["ln_kw4"] = L((S.wetso4.abs() / S.loadso4 * 86400).where(lambda v: v < 30))
    S["vd"] = S.k_dry * np.exp(S.ln_H_SS)                                                                 # m per day
    S["x_vd"], S["x_kwpr"], S["x_E"] = L(S.vd), S.lnkw - S.x_pr, L(S.E_SS)
    S["s4b"], S["dryf"] = S.B_SO4 / S.B_sum, S.k_dry / (S.k_dry + S.k_wet)
    S["family"] = S.model.map(family)
    S.loc[S.ppe_id != "AeroCom", "family"] = ""
    return S.replace([np.inf, -np.inf], np.nan)


def cv(g, xs, y, group="model") -> np.ndarray:
    """Residuals of g[y] ~ 1 + xs with the model (or its family) left out."""
    X, v, f = np.column_stack([np.ones(len(g))] + [g[c] for c in xs]).astype(float), g[y].to_numpy(float), g[group].to_numpy()
    out = np.full(len(g), np.nan)
    for u in np.unique(f):
        k = f != u
        out[~k] = X[~k] @ np.linalg.lstsq(X[k], v[k], rcond=None)[0] - v[~k]
    return out


def score(a, names, y, group="model"):
    xs = [PRED[n][0] for n in names]
    e, e0, r, n = [], [], [], []
    for _, g in a.groupby("region"):
        g = g.dropna(subset=[y, *xs])
        if len(g) < MIN:
            continue
        e.append(cv(g, xs, y, group)), e0.append(cv(g, [], y, group)), n.append(len(g)), r.append(g[xs[-1]].corr(g[y]))
    if len(n) < 3:
        return None
    e, e0 = np.concatenate(e), np.concatenate(e0)
    return dict(boxes=len(n), models=max(n), r=np.median(r), r_min=min(r), r_max=max(r), err=np.exp(ss.rms(e)), err_mean=np.exp(ss.rms(e0)), gain=1 - ss.rms(e) / ss.rms(e0))


def screen(S, drop="^$") -> pd.DataFrame:
    a = S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX) & ~S.model.str.contains(drop)]
    rows = []
    for y, lab in TARGETS.items():
        for names in [(p,) for p in PRED] + PAIRS:
            q = score(a, names, y)
            if q is None:
                continue
            c = "B" if any(y in PRED[p][2] for p in names) or any(PRED[p][1] == "B" for p in names) else max((PRED[p][1] for p in names), key="OD".index)
            f = score(a, names, y, "family")
            rows.append(dict(target=lab, y=y, predictor=" + ".join(names), cls=c, **q, gain_family=f["gain"], err_family=f["err"]))
    return pd.DataFrame(rows)


def best_p(S, n=1000) -> pd.DataFrame:
    """p value of the best single observable predictor, corrected for the number tried."""
    a0 = S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX)]
    obs, rng, rows = [p for p, v in PRED.items() if v[1] == "O"], np.random.default_rng(11), []

    def hat(X):
        H = X @ np.linalg.pinv(X)
        return H, 1 - np.diag(H)
    for y, lab in TARGETS.items():
        W = a0.pivot(index="model", columns="region", values=y).dropna(how="all")
        mods = W.index.to_numpy()
        prep = []
        for p in obs:
            blocks = []
            for r in W.columns:
                g = a0.loc[(a0.region == r)].set_index("model").reindex(mods)
                blocks.append(g[PRED[p][0]].to_numpy(float))
            prep.append((p, blocks))

        def gains(V):
            out = {}
            for p, blocks in prep:
                s1 = s0 = 0.0
                nb = 0
                for j, x in enumerate(blocks):
                    v = V[:, j]
                    k = np.isfinite(x) & np.isfinite(v)
                    if k.sum() < MIN:
                        continue
                    nb += 1
                    H, d = hat(np.column_stack([np.ones(k.sum()), x[k]]))
                    s1 += (((v[k] - H @ v[k]) / d) ** 2).sum()
                    m = k.sum()
                    s0 += (((v[k] - v[k].mean()) * m / (m - 1)) ** 2).sum()
                if nb >= 3:
                    out[p] = 1 - np.sqrt(s1 / s0)
            return out
        V = W.to_numpy(float)
        g0 = gains(V)
        best = max(g0, key=g0.get)
        null, one = [], {p: 0 for p in g0}
        for _ in range(n):
            g = gains(V[rng.permutation(len(V))])
            null.append(max(g.values()))
            for p in g0:
                one[p] += g.get(p, -9) >= g0[p]
        for p in g0:
            rows.append(dict(target=lab, y=y, predictor=p, gain=g0[p], best=p == best, p_single=(one[p] + 1) / (n + 1), p_family_wise=(np.sum(np.array(null) >= g0[p]) + 1) / (n + 1), null95=np.quantile(null, .95), tried=len(g0)))
    return pd.DataFrame(rows)


def monthly(S) -> pd.DataFrame:
    m = ss.monthly()
    m = m.loc[(m.ppe_id == "AeroCom") & m.region.isin(SIX)].copy()
    X = pd.read_parquet(ROOT / "Data/tables/aerocom_lifetime_regional_monthly.parquet")
    X["month"] = pd.to_datetime(X.time).dt.month
    m = m.merge(X.drop(columns=["time", "ps"]), on=["model", "region", "month"], how="left", suffixes=("", "_own"))
    ok = S.loc[(S.ppe_id == "AeroCom") & S.ln_tau.notna(), "model"].unique()
    m = m.loc[m.model.isin(ok)]
    L = lambda v: np.log(v.where(v > 0))                                                                 # noqa: E731
    m["ln_tau"] = L(m.loadss / m.emiss / 86400)
    own = m.pr * 86400
    m["x_pr"] = L(own.where(own.between(.02, 40), m.precip.where(m.precip > 0)))
    m["x_lwp"], m["x_cwv"], m["x_z_ss"], m["x_H"], m["x_AE"] = L(m.lwp), L(m.cwv), L(m.z_ss), L(m.H_ss), m.AE_440_550.where(m.AE_440_550.between(-.5, 2.5))
    return m.replace([np.inf, -np.inf], np.nan)


def pattern(M) -> pd.DataFrame:
    rows = []
    for lab, c in (("rain", "x_pr"), ("cloud cover", "clt"), ("liquid water path", "x_lwp"), ("water vapour column", "x_cwv"), ("stability (700 hPa)", "lts"), ("mean height, sea salt", "x_z_ss"), ("H, sea salt", "x_H"), ("AE 440-550 nm", "x_AE")):
        for m, g in M.groupby("model"):
            g = g.dropna(subset=["ln_tau", c])
            if len(g) < 40 or g[c].std() == 0:
                continue
            bx, mo = (lambda k: g.groupby(k)[[c, "ln_tau"]].transform("mean")), None
            b = bx("region")
            rows.append(dict(predictor=lab, model=m, n=len(g), r=g[c].corr(g.ln_tau), r_boxes=b[c].corr(b.ln_tau), r_months=(g[c] - b[c]).corr(g.ln_tau - b.ln_tau), slope=np.polyfit(g[c], g.ln_tau, 1)[0]))
    return pd.DataFrame(rows)


def anomalies(M) -> pd.DataFrame:
    """Monthly box values minus the mean of the model over its 72 box-months."""
    out = []
    for lab, c in (("water vapour column", "x_cwv"), ("cloud cover", "clt"), ("H, sea salt", "x_H"), ("rain", "x_pr"), ("stability (700 hPa)", "lts"), ("liquid water path", "x_lwp")):
        g = M.dropna(subset=["ln_tau", c])
        g = g.loc[g.groupby("model").ln_tau.transform("size") >= 40]
        k = g.groupby("model")[[c, "ln_tau"]].transform("mean")
        out.append(pd.DataFrame(dict(predictor=lab, model=g.model, region=g.region, month=g.month, dx=g[c] - k[c], dlntau=g.ln_tau - k.ln_tau)))
    return pd.concat(out)


def profiles() -> pd.DataFrame:
    """Share of the column below 13 km in every kilometre, six boxes, whole year."""
    P = pd.read_parquet(ROOT / "Data/tables/aerocom_lifetime_profiles.parquet")
    P = P.loc[P.region.isin(SIX) & P["var"].isin(["mmrss", "mmrso4"])].astype({"value": float, "dsigma": float})
    P = P.groupby(["var", "model", "level"])[["dsigma", "value"]].mean().reset_index()
    e, rows = (1 - np.arange(14) * 1000 / 44331.0) ** (1 / .1903), []
    for (v, m), g in P.groupby(["var", "model"]):
        if v == "mmrss" and "GISS" in m:
            continue
        g = g.sort_values("level")
        top = 1 - np.cumsum(g.dsigma.to_numpy())
        C = np.r_[0, np.cumsum((g.value * g.dsigma).to_numpy())]
        c = np.interp(-e, -np.r_[1, top], C)
        rows += [dict(species=v[3:], model=m, z=i * 1000 + 500, share=x) for i, x in enumerate(np.diff(c) / c[-1])]
    return pd.DataFrame(rows)


def sulfate_at_atom(S, A) -> pd.DataFrame:
    """Sulfate lifetime at the layer depth that ATom measured, per box."""
    h, rows = A.set_index(["species", "quantity"]).loc[("so4", "H")], []
    for r, g in S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX)].dropna(subset=["ln_H_SO4", "ln_tau_SO4"]).groupby("region"):
        c = np.polyfit(g.ln_H_SO4, g.ln_tau_SO4, 1)
        e = ss.rms(cv(g, ["ln_H_SO4"], "ln_tau_SO4"))
        f = lambda v: float(np.exp(np.polyval(c, np.log(v))))                                            # noqa: E731, B023
        rows.append(dict(region=r, models=len(g), tau=f(h.value), tau_Hlo=f(h.lo), tau_Hhi=f(h.hi), factor=np.exp(e), median_model=g.tau_SO4.median(), inside=bool(g.ln_H_SO4.min() <= np.log(h.value) <= g.ln_H_SO4.max())))
    return pd.DataFrame(rows)


def physical(S) -> pd.DataFrame:
    """Error of the sea-salt lifetime when one term of 1/tau = v_d / H + k_wet is the model's own and the others are the geometric mean of the other models."""
    a = S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX)].dropna(subset=["vd", "ln_H_SS", "k_wet", "k_dry", "x_pr"])
    rows = []
    for r, g in a.groupby("region"):
        for t in g.itertuples():
            o = g.loc[g.model != t.model]
            m = {"v": np.exp(np.log(o.vd).mean()), "H": np.exp(o.ln_H_SS.mean()), "k": np.exp(o.lnkw.mean())}
            own = {"v": t.vd, "H": np.exp(t.ln_H_SS), "k": t.k_wet}
            kp = np.exp((o.lnkw - o.x_pr).mean() + t.x_pr)
            for lab, use in (("none", ""), ("H", "H"), ("wet rate", "k"), ("deposition velocity", "v"), ("H and wet rate", "Hk"), ("H and deposition velocity", "Hv"), ("deposition velocity and wet rate", "vk")):
                q = {k: own[k] if k in use else m[k] for k in m}
                rows.append(dict(region=r, model=t.model, known=lab, e=np.log(1 / (q["v"] / q["H"] + q["k"]) * (t.k_dry + t.k_wet))))
            rows.append(dict(region=r, model=t.model, known="H and rain", e=np.log(1 / (m["v"] / own["H"] + kp) * (t.k_dry + t.k_wet))))
            rows.append(dict(region=r, model=t.model, known="dry rate", e=np.log(1 / (t.k_dry + m["k"]) * (t.k_dry + t.k_wet))))
    d = pd.DataFrame(rows)
    return d.groupby("known", sort=False).agg(models=("model", "nunique"), err=("e", lambda v: np.exp(ss.rms(v)))).reset_index()


def wide(S, y="ln_tau"):
    a = S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX)]
    return a.pivot(index="model", columns="region", values=y).dropna()


def level(S) -> pd.DataFrame:
    """Two-way split of the variance over models: ln x = box mean + level of the model + rest."""
    rows = []
    for lab, c in (("sea-salt lifetime", "ln_tau"), ("lifetime of the sum", "ln_tau_sum"), ("sulfate lifetime", "ln_tau_SO4"), ("deposition velocity", "x_vd"), ("dry rate", "lnkd"), ("wet rate", "lnkw"), ("burden of sea salt", "ln_B_SS"), ("emission of sea salt", "x_E"), ("MEC", "lnMEC"), ("H, sea salt", "ln_H_SS")):
        W = wide(S, c)
        D = W - W.mean()
        lv_, n, k = D.mean(axis=1), len(W), W.shape[1]
        rest = D.sub(lv_, axis=0)
        v_rest = (rest**2).to_numpy().sum() / ((n - 1) * (k - 1))
        v_lev = max(lv_.var(ddof=1) - v_rest / k, 0)
        rows.append(dict(quantity=lab, models=n, factor_level=np.exp(np.sqrt(v_lev)), factor_pattern=np.exp(np.sqrt(v_rest)), share_level=v_lev / (v_lev + v_rest)))
    return pd.DataFrame(rows)


def one_box(S) -> pd.DataFrame:
    rows = []
    for lab, c in (("sea-salt lifetime", "ln_tau"), ("lifetime of the sum", "ln_tau_sum"), ("deposition velocity", "x_vd")):
        W = wide(S, c)
        for known in SIX:
            for m in W.index:
                o = W.drop(index=m)
                for r in [b for b in SIX if b != known]:
                    rows.append(dict(quantity=lab, known=known, region=r, model=m, e0=o[r].mean() - W.loc[m, r], e=(o[r] - o[known]).mean() + W.loc[m, known] - W.loc[m, r]))
    d = pd.DataFrame(rows)
    f = lambda v: np.exp(ss.rms(v))                                                                      # noqa: E731
    g = d.groupby(["quantity", "known"], sort=False).agg(models=("model", "nunique"), err_unknown=("e0", f), err_known=("e", f)).reset_index()
    h = d.groupby("quantity", sort=False).agg(models=("model", "nunique"), err_unknown=("e0", f), err_known=("e", f)).reset_index().assign(known="mean")
    return pd.concat([g, h], ignore_index=True)


def same10(S) -> pd.DataFrame:
    a = S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX)].dropna(subset=["x_hi_so4", "x_z_so4", "ln_H_SO4", "ln_tau_SO4"])
    rows = []
    for n in ("H, sulfate", "mean height, sulfate", "share above 2 km, sulfate", "surface conc., sulfate"):
        for lab, q in (("all", a), ("without GISS", a.loc[~a.model.str.contains("GISS")]), ("without ECHAM", a.loc[~a.model.str.contains("ECHAM")])):
            t = score(q, (n,), "ln_tau_SO4")
            rows.append(dict(predictor=n, sample=lab, **(t or {})))
    return pd.DataFrame(rows)


def echam(S) -> tuple[pd.DataFrame, pd.DataFrame]:
    W = pd.read_parquet(ROOT / "Data/PPE_regional/echam_lwp_regional_monthly.parquet")
    m = ss.monthly()
    m = m.loc[(m.ppe_id == "pd2024") & m.region.isin(SIX), ["region", "model", "month", "loadss", "emiss", "precip", "aprl", "aprc", "loadso4", "emi_SO4"]].copy()
    d = m.merge(W, on=["region", "model", "month"])
    d = d.loc[[ss.in_season(r, k) for r, k in zip(d.region, d.month)]].groupby(["region", "model"]).mean(numeric_only=True).reset_index()
    d["ln_tau"] = np.log(d.loadss / d.emiss / 86400)
    d["cvf"] = d.aprc / (d.aprl + d.aprc)
    for c in ("lwp", "precip", "aprl", "aprc"):
        d["x_" + c] = np.log(d[c].where(d[c] > 0))
    par = pd.read_csv(ROOT / "Data/tables/pd2024_parameters.csv")
    par["model"] = par.pop("ens").astype(str)
    pc = [c for c in par if c != "model"]
    par[pc] = np.log(par[pc].where(par[pc] > 0))
    d = d.merge(par, on="model").replace([np.inf, -np.inf], np.nan).dropna(subset=["ln_tau", "x_lwp", "x_precip", *pc])
    a, b = [], []
    for r, g in d.groupby("region"):
        Z = np.column_stack([np.ones(len(g)), (g[pc] - g[pc].mean()) / g[pc].std()])
        res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]                                     # noqa: E731, B023
        y = g.ln_tau.to_numpy()
        ry = res(y)
        for lab, c in (("liquid water path", "x_lwp"), ("rain", "x_precip"), ("large-scale rain", "x_aprl"), ("convective share of rain", "cvf")):
            x = g[c].to_numpy()
            rx = res(x)
            a.append(dict(region=r, predictor=lab, n=len(g), r=np.corrcoef(x, y)[0, 1], r_after_parameters=np.corrcoef(rx, ry)[0, 1], spread=x.std(ddof=1), slope=np.polyfit(x, y, 1)[0], R2_par_of_predictor=1 - rx.var() / x.var(), sd_lntau=y.std(ddof=1), R2_par_of_tau=1 - ry.var() / y.var()))
        for c in pc:
            b.append(dict(region=r, parameter=c, r_tau=g[c].corr(g.ln_tau), r_lwp=g[c].corr(g.x_lwp), r_rain=g[c].corr(g.x_precip)))
    d[["region", "model", "ln_tau", "lwp", "precip", "cvf", "scale_wetdep_ic", "scale_wetdep_bc", "scale_drydep_acc", "scale_emi_ss_coarse", "scale_emi_ss_acc"]].to_csv(OUT / "life_echam_points.csv", index=False)
    return pd.DataFrame(a), pd.DataFrame(b)


def coverage(S, cands) -> pd.DataFrame:
    """Range for a hidden model from the leave-one-out errors of the others (Student t), against the plain spread of the models."""
    from scipy import stats
    a = S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX)]
    rows = []
    for y, names in cands:
        xs = [PRED[n][0] for n in names]
        for r, g in a.groupby("region"):
            g = g.dropna(subset=[y, *xs, "AE", "x_pr"])
            if len(g) < MIN + 1:
                continue
            for i in range(len(g)):
                t, o = g.iloc[i], g.drop(index=g.index[i])
                X = np.column_stack([np.ones(len(o))] + [o[c] for c in xs]).astype(float)
                v = o[y].to_numpy(float)
                c = np.linalg.lstsq(X, v, rcond=None)[0]
                dof = len(o) - X.shape[1]
                s = np.sqrt(((v - X @ c) ** 2).sum() / dof)
                x0 = np.r_[1.0, [float(t[k]) for k in xs]]
                se = s * np.sqrt(1 + x0 @ np.linalg.pinv(X.T @ X) @ x0)
                e = (float(t[y]) - x0 @ c) / se
                rows.append(dict(target=TARGETS[y], predictor=" + ".join(names) or "mean of the models", region=r, model=t.model, e=float(t[y]) - x0 @ c, se=se, in68=abs(e) <= stats.t.ppf(.84, dof), in90=abs(e) <= stats.t.ppf(.95, dof), w68=2 * stats.t.ppf(.84, dof) * se))
    d = pd.DataFrame(rows)
    return d.groupby(["target", "predictor"], sort=False).agg(models=("model", "nunique"), in68=("in68", "mean"), in90=("in90", "mean"), width68=("w68", lambda v: np.exp(v.mean())), err=("e", lambda v: np.exp(ss.rms(v)))).reset_index()


def atom_shape() -> pd.DataFrame:
    """Height numbers of ATom over the ocean 62-8 S, 13 layers of 1 km, with a bootstrap over profiles."""
    d = xr.open_dataset(ROOT / "Data/ATom/ATom_aerosol_profiles.nc", decode_times=False)
    v = lambda n: d[n].values.astype(float)                                                             # noqa: E731
    P = pd.read_parquet(ROOT / "Data/ATom/atom_profile_columns.parquet")
    k = (P.full & P.ocean & P.lat.between(-62, -8)).to_numpy()
    fac = v("ambient_pressure") / 1013.25 * 273.15 / v("ambient_temperature")
    q = {"ss": np.nan_to_num((v("Sea_Salt_fine") + v("Sea_Salt_coarse")) * fac)[k], "so4": (np.nan_to_num(v("Sulfate_fine")) + np.nan_to_num(v("Sulfate_coarse")))[k] * np.nan_to_num(fac)[k]}
    z = np.arange(13) * 1000 + 500.0
    rng, rows = np.random.default_rng(2), []
    day = P.date[k].to_numpy()
    days = np.unique(day)
    for s, x in q.items():
        D = np.array([x[day == u].sum(0) for u in days])
        b = D[rng.integers(0, len(D), (4000, len(D)))].sum(1)
        for lab, f in (("z", lambda m: (m * z).sum(-1) / m.sum(-1)), ("hi", lambda m: m[..., 2:].sum(-1) / m.sum(-1)), ("lo", lambda m: m[..., 0] / m.sum(-1)), ("H", lambda m: 1000 * m.sum(-1) / m[..., 0]), ("r", lambda m: m[..., 2] / m[..., 0])):
            rows.append(dict(species=s, quantity=lab, value=f(D.sum(0)), lo=np.quantile(f(b), .025), hi=np.quantile(f(b), .975), profiles=len(x), days=len(days)))
        # old band: total over the drawn days / number of days, so about 4 times too high (4 profiles per day)
        # pd.DataFrame(dict(z=z, value=x.mean(0), lo=np.quantile(b / D.shape[0], .025, axis=0), hi=np.quantile(b / D.shape[0], .975, axis=0))).to_csv(OUT / f"life_atom_profile_{s}.csv", index=False)
        sh = b / b.sum(-1, keepdims=True) * x.mean(0).sum()                                             # band of the shape, on the scale of the mean column
        pd.DataFrame(dict(z=z, value=x.mean(0), lo=np.quantile(sh, .025, axis=0), hi=np.quantile(sh, .975, axis=0))).to_csv(OUT / f"life_atom_profile_{s}.csv", index=False)
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 400)
    S = table()
    a = S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX)]
    keep = ["region", "model", "family", *dict.fromkeys([*TARGETS, *(v[0] for v in PRED.values())]), "ln_H3_SS", "ln_H3_SO4", "top_so4", "k_dry", "k_wet", "vd", "tau", "tau_SO4", "tau_sum", "E_SS", "B_SS", "B_SO4"]
    a[keep].to_csv(OUT / "life_table.csv", index=False)
    print("H from the surface file against H from the 3-D field", (a.ln_H_SS - a.ln_H3_SS).groupby(a.model).median().dropna().round(2).to_dict())
    c = (a.B_SS / a.B_sum / a.tau + a.B_SO4 / a.B_sum / a.tau_SO4) * a.tau_sum
    v = a.dropna(subset=["vd"])
    print("deposition velocity cm s-1\n", (v.vd / 864).groupby([v.region]).describe().round(2).to_string(), "\n", (v.vd / 864).groupby(v.model).median().round(2).to_string())
    print("closure of 1/tau_sum", float((c - 1).abs().max()))
    N = screen(S)
    R = pd.concat([screen(S, k).assign(sample=n) for n, k in (("without IFS", "ECMWF"), ("without GISS", "GISS"), ("without ECHAM", "ECHAM"))])
    N.to_csv(OUT / "life_screen.csv", index=False), R.to_csv(OUT / "life_robust.csv", index=False)
    print(N.drop(columns="y").round(2).to_string())
    Q = best_p(S)
    Q.to_csv(OUT / "life_perm.csv", index=False)
    print("\npermutation\n", Q.sort_values(["y", "gain"], ascending=[True, False]).groupby("y").head(4).round(3).to_string())
    M = monthly(S)
    anomalies(M).to_csv(OUT / "life_anomalies.csv", index=False)
    profiles().to_csv(OUT / "life_profiles.csv", index=False)
    W = pattern(M)
    W.to_csv(OUT / "life_pattern.csv", index=False)
    print("\npattern\n", W.groupby("predictor", sort=False).agg(models=("model", "nunique"), r=("r", "median"), r_boxes=("r_boxes", "median"), r_months=("r_months", "median"), same_sign=("r", lambda v: max((v > 0).mean(), (v < 0).mean())), slope=("slope", "median")).round(2).to_string())
    E, B = echam(S)
    cand = [("ln_tau", ()), ("ln_tau", ("rain", "AE 440-550 nm")), ("ln_tau", ("H, sea salt",)), ("ln_tau", ("mean height, sea salt",)), ("ln_tau_SO4", ()), ("ln_tau_SO4", ("H, sulfate",)), ("ln_tau_SO4", ("mean height, sulfate",)),
            ("ln_tau_sum", ()), ("ln_tau_sum", ("rain", "AE 440-550 nm")), ("ln_tau_sum", ("H, sulfate",)), ("ln_tau_sum", ("mean height, sulfate",))]
    for n, d in (("physical", physical(S)), ("level", level(S)), ("one_box", one_box(S)), ("same10", same10(S)), ("echam", E), ("echam_par", B), ("coverage", coverage(S, cand)), ("obs", atom_shape()), ("so4_atom", sulfate_at_atom(S, atom_shape()))):
        d.to_csv(OUT / f"life_{n}.csv", index=False)
        print(f"\n{n}\n", (d if n != "echam_par" else d.groupby("parameter")[["r_tau", "r_lwp", "r_rain"]].median().sort_values("r_tau", key=abs, ascending=False).head(10)).round(3).to_string())


if __name__ == "__main__":
    main()
