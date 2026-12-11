#!/usr/bin/env python
"""[2026-12-01] Joint AAOD + AOD constraint of emission, lifetime, MAC and effective MEC.

Follows Zhong et al. (2023, Sci. Adv.) and notebooks/AAOD_error_attribution.ipynb, with the
user's changes (2026-12-01):
  * MAC from 1 - SSA through the origin (the strongest observable relation in every screen:
    median r = 0.91 for MAC_total, 0.76 for MAC_BC+OA), not MEC from AE (median |r| = 0.24).
  * effective MEC = MAC / (1 - SSA) = AOD / B. With MAC^ = k (1 - SSA_0) the constrained
    effective MEC is k (the slope), so AAOD and AOD give the SAME burden:
        B^ = AAOD_0 / MAC^ = AOD_0 / k
  * emission and lifetime both get a regression that uses AOD and AAOD (plus Pr and AE for
    1/tau); B^ = E tau is then split between them, weighted by each regression's
    cross-validated error (sigma_E, sigma_tau):
        r = ln B^ - ln E^ - ln tau^
        ln E* = ln E^ + r sigma_E^2 / (sigma_E^2 + sigma_tau^2),  ln tau* = ln tau^ + r sigma_tau^2 / (...)
    "tau-first" (Zhong 2023: E = B^ / tau^) and "E-first" (tau = B^ / E^) are the two limits.
  * lifetime in the source regions (emission based, as Zhong 2023); deposition based as a variant.
  * error split as in the notebook (additive, cross term):
        dAAOD = dE tau_C MAC_C + E_C dtau MAC_C + E_C tau_C dMAC + cross     (AAOD_C = AAOD_0)
        dAOD  = dE tau_C MEC_C + E_C dtau MEC_C + E_C tau_C dMEC + cross     (AOD_C  = AOD_0)
    and the AOD of the component (BC+OA or sea salt) predicted from the constrained emission
    (emission correlates with component AOD), the rest of the observed AOD = AOD_rest.

Cases:
  fire   BC+OA budget, africa / amazon, pipeline (JJAS/JASO) and optimised (JAS/ASO) seasons
  marine total-aerosol budget in the sea-salt boxes (AAOD there is not sea salt), emission and
         deposition lifetime; the sea-salt AOD as component

Run:  PYTHONPATH=py:. .venv-1/bin/python py/joint_constraint.py   (~1-2 min)
Out:  figure/fire_constraint/FC12..FC15, figure/seasalt_constraint/SC4..SC6, joint_*.csv
"""
from __future__ import annotations

import itertools
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, FancyBboxPatch  # noqa: E402

import PPE_set as cfg  # noqa: E402
import figure_book as fb  # noqa: E402
import fire_constraint_check as fcc  # noqa: E402
import fire_constraint_run as fcr  # noqa: E402
import ppe_io  # noqa: E402
import ppe_plots as pp  # noqa: E402
import regions as reg  # noqa: E402

# [2026-12-10] clean boxes SSPO_AMJ / STPO_W_AMJ / SIO_DJF added (docs/SEASALT_CONSTRAINT_PLAN.md 6.3)
MARINE_REGIONS = ["SAO_SOND", "SPO_DJF", "STPO_AMJ", "SSPO_AMJ", "STPO_W_AMJ", "SIO_DJF"]

warnings.filterwarnings("ignore", category=RuntimeWarning)

OUT_FIRE = cfg.PROJECT_ROOT / "figure" / "fire_constraint"
OUT_SS = cfg.PROJECT_ROOT / "figure" / "seasalt_constraint"
SETS = fb.SOURCES
OBS_FOR = fcr.OBS_FOR

# notebooks/AAOD_error_attribution.ipynb, figure 3 colours
NB = {"E": "#90da4b", "tau": "#f1abed", "X": "#f4b238", "cross": "#ebe27f"}
COMP_COL, REST_COL = "#7fa7d9", "#c8c8c8"

SEASONS = {
    "fire": {"pipeline": {"africa": (6, 7, 8, 9), "amazon": (7, 8, 9, 10)},
             "optimised": {"africa": (7, 8, 9), "amazon": (8, 9, 10)}},
    # "marine": {"pipeline": {r: tuple(reg.REGIONS[r]["season_months"]) for r in ("SAO_SOND", "SPO_DJF", "STPO_AMJ")}},  # [2026-12-10, old]
    # [2026-12-10] clean boxes SSPO_AMJ / STPO_W_AMJ / SIO_DJF added (docs/SEASALT_CONSTRAINT_PLAN.md 6.3)
    "marine": {"pipeline": {r: tuple(reg.REGIONS[r]["season_months"]) for r in MARINE_REGIONS}},
}
DEP = [f"{p}{s}" for p in ("dep", "dry", "wet") for s in ("ss", "so4", "bc", "oa")] + ["depdust", "drydu", "wetdu"]
ADD = list(dict.fromkeys(fcr.ADD + ["emiss", "loadss", "emi_SO4", "emi_DMS", "burden_SO2", "burden_DMS", "abs550dust",
                                    "abs550ss"] + DEP))
BUDGET = {
    "fire": dict(B=("loadbc", "loadoa"), E=("emibc", "emioa"), D=("dep_bc", "dep_oa"), comp="AOD_BB",
                 tau_ok=(0.3, 50.0), tauD_ok=(0.3, 100.0), name="BC+OA", comp_name="AOD$_{BC+OA}$"),
    "marine": dict(B=("loadbc", "loadoa", "loaddust", "loadss", "loadso4"), E=("emi_lt",),
                   D=("dep_bc", "dep_oa", "dep_du", "dep_ss", "dep_so4"), comp="AOD_SS",
                   tau_ok=(0.1, 50.0), tauD_ok=(0.1, 100.0), name="total aerosol", comp_name="AOD$_{SS}$"),
}
# candidate regressions (predictor names, see design())
TAU_SETS = {"Pr+AE (Zhong)": ("Pr", "AE"), "Pr": ("Pr",), "Pr+lnAOD+lnAAOD": ("Pr", "lnAOD", "lnAAOD"),
            "Pr+AE+lnAOD+lnAAOD": ("Pr", "AE", "lnAOD", "lnAAOD"), "AE+lnAOD+lnAAOD": ("AE", "lnAOD", "lnAAOD")}
E_SETS = {"lnAOD": ("lnAOD",), "lnAAOD": ("lnAAOD",), "lnAOD+lnAAOD": ("lnAOD", "lnAAOD"),
          "lnAOD+lnAAOD+AE": ("lnAOD", "lnAAOD", "AE")}
COMP_SETS = {"lnE*": ("lnE",), "lnB^": ("lnB",), "lnAOD+lnAAOD": ("lnAOD", "lnAAOD"),
             "lnAOD+lnAAOD+AE": ("lnAOD", "lnAAOD", "AE")}

# published values (literature/), read from text or figures as marked
PAPER = {
    "share": {  # Zhong et al. 2023 Fig. 3 legend (AeroCom, 17 models)
        "amazon": {"E": 19, "tau": 20, "X": 47, "cross": 14},
        "africa": {"E": 40, "tau": 15, "X": 31, "cross": 14},
    },
    "share_aod_2022": {"E": 38, "tau": 22, "X": 27, "cross": 13},  # Zhong 2022 Nat. Commun., 5 regions
    "notebook": {  # notebooks/AAOD_error_attribution.ipynb cell 36 output (deposition tau, homogenised POLDER)
        "africa": {"E": 26.9, "tau": 21.3, "X": 11.3, "cross": 40.5, "MAC": 0.834, "tau_d": 8.72, "E_kg": 1.157e-10},
        "amazon": {"E": 41.0, "tau": 7.8, "X": 9.0, "cross": 42.1, "MAC": 0.537, "tau_d": 10.14, "E_kg": 6.155e-11},
    },
    "MAC_2023": {"africa": 0.95, "amazon": 0.50},          # Fig. 2 horizontal dashed lines (read from figure)
    "E_BC_2023": {"africa": 27.5e-12, "amazon": 6.0e-12},  # Fig. 4 Cons_BC (read from figure)
    "E_OA_2023": {"africa": 25.4e-11, "amazon": 18.8e-11},  # Fig. 4 Cons_OA (read from figure)
    "E_tot_2022": {"africa": 27.9e-11, "amazon": 18.2e-11},  # Table 1, all species (text)
    "tau_2022": {"africa": 4.0, "amazon": 4.3},             # Table 1, total aerosol (text)
    "MEC_2022": {"africa": 5.9, "amazon": 5.9},             # Table 1, total aerosol (text)
    "SSA_obs_2023": {"africa": 0.87, "amazon": 0.925},      # Fig. 2 vertical dashed (read from figure)
}


def _short(model):
    """notebooks/AAOD_error_attribution.ipynb: strip common AeroCom CTRL suffixes."""
    name = str(model)
    for suffix in ("_AP3-CTRL2016-PD", "_AP3-CTRL2016", "_AP3-CTRL-2010", "_AP3-CTRL2019", "_AP3-CTRL", "-met2010"):
        name = name.replace(suffix, "")
    return name


_ALL_AEROCOM = []


def short_model_name(model):
    """As the notebook, but names that collide (TM5-met2010_AP3-CTRL2019 and TM5_AP3-CTRL2016 both give
    "TM5") keep their experiment year."""
    name = _short(model)
    if sum(_short(m) == name for m in _ALL_AEROCOM) > 1:
        year = next((y for y in ("2019", "2016", "2015", "2010") if y in str(model)), "")
        name = f"{name} {year}".strip()
    return name


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def season_means(m: pd.DataFrame, months: dict, case: str, season: str) -> pd.DataFrame:
    sub = pd.concat([m.loc[(m["region"] == r) & m["month"].isin(ms)] for r, ms in months.items()])
    cols = [c for c in ADD if c in sub]
    s = sub.groupby(["ppe_id", "model", "region"], sort=False)[cols].mean(numeric_only=True).reset_index()
    s = ppe_io.add_lifetime_drivers(ppe_io.add_budget_columns(s, mask_outflow_lifetimes=False))
    fb.add_fractions(s)  # dep_bc, dep_oa, dep_du, dep_ss, dep_so4 (|dep| or |dry|+|wet|)
    s["precip_x"] = s["precip_acc"].where(s["precip_acc"].notna(), s["precip"])
    ae865 = -np.log(s["od550aer"] / s["od865aer"]) / np.log(550 / 865)
    ae870 = -np.log(s["od550aer"] / s["od870aer"]) / np.log(550 / 870)
    s["AE"] = ae865.where(np.isfinite(ae865), ae870)
    if "ANG_550nm_865nm_f" in s:
        s["AE"] = s["AE"].where(np.isfinite(s["AE"]), s["ANG_550nm_865nm_f"])
    # component AOD incl. its share of the HAM water (HAM species AODs exclude water)
    ham = s["ppe_id"].isin(fcc.HAM).to_numpy()
    spec = s[fcc.SPECIES_AOD].sum(axis=1, min_count=len(fcc.SPECIES_AOD))
    rest_w = (s["od550aer"] - spec).clip(lower=0)
    vol = {k: s[f"load{k}"] / fcc.RHO[k] for k in fcc.KAPPA}
    kv = sum(fcc.KAPPA[k] * vol[k] for k in fcc.KAPPA)
    for comp, cols_, kap in (("BB", ("od550bc", "od550oa"), ("oa",)), ("SS", ("od550ss",), ("ss",))):
        w = (sum(fcc.KAPPA[k] * vol[k] for k in kap) / kv).where(kv > 0)
        s[f"AOD_{comp}"] = sum(s[c] for c in cols_) + np.where(ham, rest_w * w, 0.0)
    b = BUDGET[case]
    s["B"] = sum(s[c] for c in b["B"])
    s["E"] = sum(s[c] for c in b["E"])
    s["D"] = sum(s[c] for c in b["D"]) if all(c in s for c in b["D"]) else np.nan
    s["tau"] = s["B"] / s["E"] / 86400.0
    s["tau_D"] = s["B"] / s["D"] / 86400.0
    s["MAC"] = s["abs550aer"] / (s["B"] * 1e3)
    s["MEC"] = s["od550aer"] / (s["B"] * 1e3)          # effective MEC = MAC / (1 - SSA)
    s["om"] = s["abs550aer"] / s["od550aer"]           # 1 - SSA
    s["SSA"] = 1 - s["om"]
    s["COMP"] = s[b["comp"]]
    s["REST"] = s["od550aer"] - s["COMP"]
    s["rBC_a"] = s["loadbc"] / (s["loadbc"] + s["loadoa"])
    s["rBC_e"] = s["emibc"] / (s["emibc"] + s["emioa"])
    # QC (AeroCom): lifetime window (E and B do not belong together otherwise), AE, precipitation
    aer = s["ppe_id"] == "AeroCom"
    s["qc"] = ""
    bad = aer & ~s["tau"].between(*b["tau_ok"])
    s.loc[bad, ["tau", "E"]] = np.nan
    s.loc[bad, "qc"] += "tau "
    s.loc[aer & ~s["tau_D"].between(*b["tauD_ok"]), "tau_D"] = np.nan
    bad = aer & ~s["AE"].between(-0.5, 2.5)
    s.loc[bad, "AE"] = np.nan
    s.loc[bad, "qc"] += "AE "
    bad = aer & ~(s["precip_x"] > 0)
    s.loc[bad, "precip_x"] = np.nan
    if case == "marine":
        bad = aer & (s["COMP"] / s["od550aer"] < 0.1)
        s.loc[bad, ["COMP", "REST"]] = np.nan
        s.loc[bad, "qc"] += "AOD_SS "
    for c in ("tau", "tau_D"):
        s[f"inv_{c}"] = 1.0 / s[c]
    s["case"], s["season"] = case, season
    return s


def obs_means(om: pd.DataFrame, months: dict, season: str) -> pd.DataFrame:
    rows = []
    for (pid, region), g in om.loc[om["region"].isin(months)].groupby(["ppe_id", "region"]):
        g = g.loc[g["month"].isin(months[region])]
        if g.empty:
            continue
        piv = g.pivot_table(index=["year", "month"], columns="variable", values="mean")
        ae = "AE_550_865" if OBS_FOR[pid] == "SPEXone" else "AE_550_870"
        aod, aaod = float(piv["AOD"].mean()), float(piv["AAOD"].mean())
        rows.append(dict(ppe_id=pid, region=region, season=season, obs=OBS_FOR[pid], kind="raw",
                         months=" ".join(f"{y}-{mo:02d}" for y, mo in piv.index),
                         n=int(g.loc[g["variable"] == "AOD", "n"].sum()),
                         AOD=aod, AAOD=aaod, om=aaod / aod, AE=float(piv[ae].mean()) if ae in piv else np.nan,
                         Pr=float(piv["precip"].mean()) if "precip" in piv else np.nan))
    return pd.DataFrame(rows)


def obs_homogenised(obs_reg: pd.DataFrame, regions) -> pd.DataFrame:
    """Pipeline-season homogenised AAOD and SSA (Zhong et al. sampling correction), as the notebook."""
    rows = []
    for (pid, region), g in obs_reg.loc[obs_reg["region"].isin(regions)].groupby(["ppe_id", "region"]):
        v = g.set_index("variable")
        get = lambda var: (float(v.loc[var, "homogenized"]) if var in v.index and np.isfinite(v.loc[var, "homogenized"])
                           else float(v.loc[var, "raw_mean"]) if var in v.index else np.nan)
        ae = "AE_550_865" if OBS_FOR[pid] == "SPEXone" else "AE_550_870"
        aaod, ssa = get("AAOD"), get("SSA")
        rows.append(dict(ppe_id=pid, region=region, season="pipeline", obs=OBS_FOR[pid], kind="homogenised",
                         AOD=aaod / (1 - ssa), AAOD=aaod, om=1 - ssa, AE=get(ae), Pr=get("precip")))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# regressions
# ---------------------------------------------------------------------------
def design(d, preds):
    col = {"Pr": d["precip_x"] if "precip_x" in d else d["Pr"], "AE": d["AE"],
           "lnAOD": np.log(d["od550aer"] if "od550aer" in d else d["AOD"]),
           "lnAAOD": np.log(d["abs550aer"] if "abs550aer" in d else d["AAOD"]),
           "lnE": np.log(d["E"]) if "E" in d else None, "lnB": np.log(d["B"]) if "B" in d else None}
    return np.column_stack([np.ones(len(d))] + [np.asarray(col[p], float) for p in preds])


def ols(X, y):
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    if ok.sum() < X.shape[1] + 3:
        return None
    coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    return coef


def loo_resid(d, preds, ycol, transform):
    """Leave-one-out residuals in ln(target): transform maps the regression output to the target."""
    y_raw = d[ycol].to_numpy(float)
    y = transform["fwd"](y_raw)
    X = design(d, preds)
    out = np.full(len(d), np.nan)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    for i in np.where(ok)[0]:
        tr = ok.copy()
        tr[i] = False
        coef = ols(X[tr], y[tr])
        if coef is None:
            continue
        pred = transform["inv"](X[i] @ coef)
        out[i] = np.log(pred / y_raw[i]) if pred > 0 and y_raw[i] > 0 else np.nan
    return out


TF_INV = {"fwd": lambda v: 1.0 / v, "inv": lambda v: 1.0 / v if v > 0 else np.nan}   # 1/tau regression
TF_LN = {"fwd": np.log, "inv": np.exp}                                                 # ln regression


def through_origin(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.sum(x[ok] * y[ok]) / np.sum(x[ok] ** 2)) if ok.sum() >= 3 else np.nan


def fit_chain(tr: pd.DataFrame, tau_set, e_set, comp_set, tau_col="tau", flux="E") -> dict:
    """flux = "E" (emission lifetime, B = E tau) or "D" (deposition lifetime, B = D tau_D)."""
    d = tr.replace([np.inf, -np.inf], np.nan)
    k = through_origin(d["om"], d["MAC"])
    ycol = tau_col
    tp, ep, cp = TAU_SETS[tau_set], E_SETS[e_set], COMP_SETS[comp_set]
    ct = ols(design(d, tp), 1.0 / d[ycol].to_numpy(float))
    ce = ols(design(d, ep), np.log(d[flux].to_numpy(float)))
    cc = ols(design(d, cp), np.log(d["COMP"].to_numpy(float)))
    st = np.nanstd(loo_resid(d, tp, ycol, TF_INV))
    se = np.nanstd(loo_resid(d, ep, flux, TF_LN))
    out = dict(k=k, ct=ct, ce=ce, cc=cc, s_tau=st, s_E=se, tau_set=tau_set, e_set=e_set, comp_set=comp_set,
               prior=dict(E=d[flux].median(), tau=d[ycol].median(), MAC=d["MAC"].median(), MEC=d["MEC"].median(),
                          B=d["B"].median(), COMP=d["COMP"].median()))
    out["ssa_rbc"] = fcr.fit(d["SSA"], d["rBC_a"])
    out["rbc_ae"] = fcr.fit(d["rBC_a"], d["rBC_e"])
    return out


def apply_chain(f: dict, o: dict, rbc_from="brown") -> dict:
    """o: AOD, AAOD, om (1-SSA), AE, Pr (scalars)."""
    obs = pd.DataFrame([dict(AOD=o["AOD"], AAOD=o["AAOD"], AE=o["AE"], Pr=o["Pr"])])
    mac = f["k"] * o["om"]
    mec = mac / o["om"]                                  # = k
    B = o["AAOD"] / (mac * 1e3)                           # = AOD / (k 1e3)  [kg m-2]
    res = dict(MAC=mac, MEC=mec, B=B)
    tau_hat = np.nan
    if f["ct"] is not None:
        inv = (design(obs, TAU_SETS[f["tau_set"]]) @ f["ct"]).item()
        tau_hat = 1.0 / inv if inv > 0 else np.nan
    e_hat = float(np.exp((design(obs, E_SETS[f["e_set"]]) @ f["ce"]).item())) if f["ce"] is not None else np.nan
    b, e, t = np.log(B), np.log(e_hat), np.log(tau_hat * 86400.0)
    r = b - e - t
    se2, st2 = f["s_E"] ** 2, f["s_tau"] ** 2
    we = se2 / (se2 + st2) if np.isfinite(se2 + st2) and se2 + st2 > 0 else 0.5
    res.update(E_hat=e_hat, tau_hat=tau_hat, w_E=we,
               E_joint=float(np.exp(e + r * we)), tau_joint=float(np.exp(t + r * (1 - we)) / 86400.0),
               E_taufirst=float(B / (tau_hat * 86400.0)), tau_taufirst=tau_hat,
               E_Efirst=e_hat, tau_Efirst=float(B / e_hat / 86400.0))
    # component AOD from the constrained emission / burden / observation
    cpreds = COMP_SETS[f["comp_set"]]
    cobs = obs.assign(E=res["E_joint"], B=B)
    res["COMP"] = float(np.exp((design(cobs, cpreds) @ f["cc"]).item())) if f["cc"] is not None else np.nan
    res["REST"] = o["AOD"] - res["COMP"]
    # rBC (fire)
    ssa = 1 - o["om"]
    rbc_a = (fcr.brown_rbc(ssa) if rbc_from == "brown"
             else f["ssa_rbc"]["intercept"] + f["ssa_rbc"]["slope"] * ssa)
    rbc_e = float(np.clip(f["rbc_ae"]["intercept"] + f["rbc_ae"]["slope"] * rbc_a, 0, 1)) \
        if np.isfinite(f["rbc_ae"]["slope"]) else np.nan
    res.update(rBC_a=float(rbc_a), rBC_e=rbc_e, E_BC=res["E_joint"] * rbc_e, E_OA=res["E_joint"] * (1 - rbc_e))
    return res


def candidate_skill(S: pd.DataFrame, case) -> pd.DataFrame:
    """LOO median |ln(est/true)| of every single regression, per set / region / season."""
    rows = []
    for (season, pid, region), g in S.groupby(["season", "ppe_id", "region"]):
        g = g.replace([np.inf, -np.inf], np.nan)
        for name, preds in TAU_SETS.items():
            for tc in ("tau", "tau_D"):
                if g[tc].notna().sum() < 8:
                    continue
                r = loo_resid(g, preds, tc, TF_INV)
                rows.append(dict(case=case, season=season, ppe_id=pid, region=region, target=tc, predictors=name,
                                 n=int(np.isfinite(r).sum()), loo_mad=float(np.nanmedian(np.abs(r))),
                                 prior_mad=float(np.nanmedian(np.abs(np.log(g[tc] / g[tc].median()))))))
        for flux in ("E", "D"):
            if g[flux].notna().sum() < 8:
                continue
            for name, preds in E_SETS.items():
                r = loo_resid(g, preds, flux, TF_LN)
                rows.append(dict(case=case, season=season, ppe_id=pid, region=region, target=flux, predictors=name,
                                 n=int(np.isfinite(r).sum()), loo_mad=float(np.nanmedian(np.abs(r))),
                                 prior_mad=float(np.nanmedian(np.abs(np.log(g[flux] / g[flux].median()))))))
        k = through_origin(g["om"], g["MAC"])
        mac_err = np.log(k * g["om"] / g["MAC"])
        rows.append(dict(case=case, season=season, ppe_id=pid, region=region, target="MAC", predictors="k(1-SSA)",
                         n=int(np.isfinite(mac_err).sum()), loo_mad=float(np.nanmedian(np.abs(mac_err))),
                         prior_mad=float(np.nanmedian(np.abs(np.log(g["MAC"] / g["MAC"].median()))))))
    return pd.DataFrame(rows)


def choose(skill: pd.DataFrame, season, region, target, sets, ppe_id="AeroCom", default=None):
    q = skill.loc[(skill["season"] == season) & (skill["region"] == region) & (skill["target"] == target)
                  & (skill["ppe_id"] == ppe_id) & skill["predictors"].isin(list(sets))]
    if q.empty or q["loo_mad"].isna().all():
        return default or list(sets)[0]
    return str(q.sort_values("loo_mad").iloc[0]["predictors"])


def loo_chain(S: pd.DataFrame, skill: pd.DataFrame, case: str, tau_col="tau") -> pd.DataFrame:
    """Outer LOO over AeroCom models: every chain variant against the left-out model."""
    rows = []
    flux = "D" if tau_col == "tau_D" else "E"
    comp_main = "lnE*" if flux == "E" else "lnB^"
    a = S.loc[S["ppe_id"] == "AeroCom"]
    need = [flux, tau_col, "MAC", "om", "od550aer", "abs550aer", "precip_x", "AE", "COMP"]
    for (season, region), g in a.groupby(["season", "region"]):
        g = g.replace([np.inf, -np.inf], np.nan)
        ts = choose(skill, season, region, tau_col, TAU_SETS)
        es = choose(skill, season, region, flux, E_SETS)
        for _, t in g.dropna(subset=need).iterrows():
            tr = g.loc[g["model"] != t["model"]]
            o = dict(AOD=t["od550aer"], AAOD=t["abs550aer"], om=t["om"], AE=t["AE"], Pr=t["precip_x"])
            for label, tset, eset in (("Zhong (tau: Pr+AE)", "Pr+AE (Zhong)", es), ("joint (selected)", ts, es)):
                f = fit_chain(tr, tset, eset, comp_main, tau_col, flux)
                c = apply_chain(f, o, rbc_from="model")
                fB = fit_chain(tr, tset, eset, "lnB^", tau_col, flux)
                cB = apply_chain(fB, o, rbc_from="model")
                fO = fit_chain(tr, tset, eset, "lnAOD+lnAAOD", tau_col, flux)
                cO = apply_chain(fO, o, rbc_from="model")
                rows.append(dict(
                    case=case, season=season, region=region, model=t["model"], chain=label, tau_set=tset, e_set=eset,
                    flux=flux,
                    w_E=c["w_E"], MAC=np.log(c["MAC"] / t["MAC"]), MEC=np.log(c["MEC"] / t["MEC"]),
                    B=np.log(c["B"] / t["B"]),
                    E_joint=np.log(c["E_joint"] / t[flux]), tau_joint=np.log(c["tau_joint"] / t[tau_col]),
                    E_taufirst=np.log(c["E_taufirst"] / t[flux]), tau_taufirst=np.log(c["tau_taufirst"] / t[tau_col]),
                    E_Efirst=np.log(c["E_Efirst"] / t[flux]), tau_Efirst=np.log(c["tau_Efirst"] / t[tau_col]),
                    COMP_from_E=np.log(c["COMP"] / t["COMP"]) if flux == "E" else np.nan,
                    COMP_from_B=np.log(cB["COMP"] / t["COMP"]),
                    COMP_from_obs=np.log(cO["COMP"] / t["COMP"]),
                    E_BC=np.log(c["E_BC"] / t["emibc"]) if case == "fire" else np.nan,
                    E_OA=np.log(c["E_OA"] / t["emioa"]) if case == "fire" else np.nan,
                    prior_E=np.log(tr[flux].median() / t[flux]), prior_tau=np.log(tr[tau_col].median() / t[tau_col]),
                    prior_MAC=np.log(tr["MAC"].median() / t["MAC"]), prior_MEC=np.log(tr["MEC"].median() / t["MEC"]),
                    prior_B=np.log(tr["B"].median() / t["B"]), prior_COMP=np.log(tr["COMP"].median() / t["COMP"])))
    return pd.DataFrame(rows)


def additive(Em, Tm, Xm, Ec, Tc, Xc, Ym, Yc):
    """Notebook (Zhong 2023 Eq. 4) additive split; E in kg m-2 s-1, tau in d, X in m2 g-1."""
    em, ec = Em * 1e3 * 86400.0, Ec * 1e3 * 86400.0
    dE, dT, dX = (em - ec) * Tc * Xc, ec * (Tm - Tc) * Xc, ec * Tc * (Xm - Xc)
    cross = (Ym - Yc) - (dE + dT + dX)
    den = abs(dE) + abs(dT) + abs(dX) + abs(cross)
    pct = [abs(v) / den * 100 if den > 0 else np.nan for v in (dE, dT, dX, cross)]
    return dict(dE=dE, dT=dT, dX=dX, cross=cross, total=Ym - Yc, pE=pct[0], pT=pct[1], pX=pct[2], pC=pct[3])


def attribution(S: pd.DataFrame, O: pd.DataFrame, skill: pd.DataFrame, case: str, chain="joint",
                tau_col="tau", train_on="AeroCom") -> pd.DataFrame:
    rows = []
    flux = "D" if tau_col == "tau_D" else "E"
    comp_main = "lnE*" if flux == "E" else "lnB^"
    for (season, region), g in S.groupby(["season", "region"]):
        for pid in SETS:
            train = g.loc[g["ppe_id"] == (pid if train_on == "own" else "AeroCom")]
            if train[flux].notna().sum() < 8 or train[tau_col].notna().sum() < 8:
                continue
            tid = train["ppe_id"].iloc[0]
            ts = choose(skill, season, region, tau_col, TAU_SETS, ppe_id=tid)
            es = choose(skill, season, region, flux, E_SETS, ppe_id=tid)
            if chain == "zhong":
                ts = "Pr+AE (Zhong)"
            f = fit_chain(train, ts, es, comp_main, tau_col, flux)
            for _, ob in O.loc[(O["season"] == season) & (O["region"] == region) & (O["ppe_id"] == pid)].iterrows():
                o = dict(AOD=ob["AOD"], AAOD=ob["AAOD"], om=ob["om"], AE=ob["AE"], Pr=ob["Pr"])
                c = apply_chain(f, o)
                Ec = c["E_taufirst"] if chain == "zhong" else c["E_joint"]
                Tc = c["tau_taufirst"] if chain == "zhong" else c["tau_joint"]
                for _, m in g.loc[g["ppe_id"] == pid].dropna(subset=[flux, tau_col, "MAC"]).iterrows():
                    aaod = additive(m[flux], m[tau_col], m["MAC"], Ec, Tc, c["MAC"], m["abs550aer"], ob["AAOD"])
                    aod = additive(m[flux], m[tau_col], m["MEC"], Ec, Tc, c["MEC"], m["od550aer"],
                                   Ec * 1e3 * 86400 * Tc * c["MEC"])
                    rows.append(dict(
                        case=case, season=season, region=region, ppe_id=pid, model=m["model"], obs=ob["obs"],
                        obs_kind=ob["kind"], chain=chain, tau_col=tau_col, flux=flux, tau_set=ts, e_set=es,
                        w_E=c["w_E"],
                        E_c=Ec, tau_c=Tc, MAC_c=c["MAC"], MEC_c=c["MEC"], B_c=c["B"], k=f["k"],
                        E_m=m[flux], tau_m=m[tau_col], MAC_m=m["MAC"], MEC_m=m["MEC"],
                        AAOD_m=m["abs550aer"], AAOD_o=ob["AAOD"], AOD_m=m["od550aer"], AOD_o=ob["AOD"],
                        SSA_o=1 - ob["om"], AE_o=ob["AE"], Pr_o=ob["Pr"],
                        COMP_c=c["COMP"], REST_c=c["REST"], COMP_m=m["COMP"], REST_m=m["REST"],
                        dCOMP=m["COMP"] - c["COMP"], dREST=m["REST"] - c["REST"],
                        rBC_a_c=c["rBC_a"], rBC_e_c=c["rBC_e"], E_BC_c=c["E_BC"], E_OA_c=c["E_OA"],
                        E_BC_m=m["emibc"], E_OA_m=m["emioa"], rBC_a_m=m["rBC_a"],
                        **{f"aaod_{k}": v for k, v in aaod.items()}, **{f"aod_{k}": v for k, v in aod.items()}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def _nb_panel(ax, sub, pre, xlabel_x, title, models, dot_label):
    """Signed stacked bars in the notebook style (common alphabetical model order)."""
    sub = sub.set_index("model").reindex(models).reset_index()
    x = np.arange(len(sub))
    pos, neg = np.zeros(len(sub)), np.zeros(len(sub))
    means = {k: sub[f"{pre}_p{k}"].mean() for k in ("E", "T", "X", "C")}
    sds = {k: sub[f"{pre}_p{k}"].std() for k in ("E", "T", "X", "C")}
    comps = [(f"{pre}_dE", "E", NB["E"], "E"), (f"{pre}_dT", "τ", NB["tau"], "T"),
             (f"{pre}_dX", xlabel_x, NB["X"], "X"), (f"{pre}_cross", "cross", NB["cross"], "C")]
    for col, _lab, colr, _k in comps:
        v = np.nan_to_num(sub[col].to_numpy(float))
        bottom = np.where(v >= 0, pos, neg)
        ax.bar(x, v, bottom=bottom, color=colr, width=0.8)
        pos = np.where(v >= 0, pos + v, pos)
        neg = np.where(v < 0, neg + v, neg)
    ax.scatter(x, sub[f"{pre}_total"], color="black", s=40, zorder=5)
    ax.axhline(0, color="black", lw=1)
    # robust y-range: one or two huge compensating stacks (e.g. GISS-OMA, MEC_eff vs cross in the
    # AOD split) would flatten every other model; clipped stacks are labelled with their extent
    tot = sub[f"{pre}_total"].to_numpy(float)
    hi = max(np.nanpercentile(pos, 90) * 1.3, np.nanmax(tot) * 1.15 if np.isfinite(tot).any() else 0)
    lo = min(np.nanpercentile(neg, 10) * 1.3, np.nanmin(tot) * 1.15 if np.isfinite(tot).any() else 0)
    pad = 0.05 * (hi - lo if hi > lo else 1.0)
    hi, lo = max(hi, pad), min(lo, -pad)
    ax.set_ylim(lo, hi)
    for xi, p_, n_ in zip(x, pos, neg):
        if p_ > hi:
            ax.text(xi, hi, f"{p_:.2f}", ha="center", va="top", fontsize=6.5, rotation=90, color="#333333")
        if n_ < lo:
            ax.text(xi, lo, f"{n_:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90, color="#333333")
    ax.set_xticks(x, [short_model_name(mm) for mm in sub["model"]], rotation=90, fontsize=7.5)
    ax.text(0.01, 0.98, title, transform=ax.transAxes, va="top", ha="left", fontsize=12, fontweight="bold")
    handles = [Patch(facecolor=c_, label=f"{lab} ({means[k]:.0f} ± {sds[k]:.0f}%)")
               for (_c, lab, c_, k) in comps] + [Line2D([0], [0], marker="o", color="black", ls="None", label=dot_label)]
    ax.legend(handles=handles, loc="lower right", fontsize=8, title="Error components", title_fontsize=9, frameon=True)
    ax.tick_params(axis="y", labelsize=9)
    return means


def fig_fire_split(A: pd.DataFrame, season: str, title: str):
    a = A.loc[(A["ppe_id"] == "AeroCom") & (A["season"] == season)]
    models = sorted(a["model"].unique())
    fig = plt.figure(figsize=(24, 22))
    gs = fig.add_gridspec(3, 3, width_ratios=(1, 1, 0.42), hspace=1.0, wspace=0.18, top=0.95, bottom=0.07)
    for j, region in enumerate(("africa", "amazon")):
        sub = a.loc[a["region"] == region]
        if sub.empty:
            continue
        r = sub.iloc[0]
        ax = fig.add_subplot(gs[0, j])
        _nb_panel(ax, sub, "aaod", "MAC", f"{region.upper()}  AAOD", models, "AAOD model − obs")
        ax.set_ylabel("AAOD error contribution", fontsize=11, fontweight="bold")
        ax.set_title(f"E_C = {r['E_c']:.2e} kg m⁻² s⁻¹, τ_C = {r['tau_c']:.1f} d, MAC_C = {r['MAC_c']:.2f} m² g⁻¹ "
                     f"(SSA_obs {r['SSA_o']:.3f}, AAOD_obs {r['AAOD_o']:.3f})", fontsize=9)
        ax = fig.add_subplot(gs[1, j])
        _nb_panel(ax, sub, "aod", "MEC$_{eff}$", f"{region.upper()}  AOD", models, "AOD model − obs")
        ax.set_ylabel("AOD error contribution", fontsize=11, fontweight="bold")
        ax.set_title(f"MEC_eff,C = MAC_C/(1 − SSA_obs) = {r['MEC_c']:.2f} m² g⁻¹, B_C = AOD_obs/MEC_eff,C = "
                     f"{r['B_c'] * 1e6:.1f} mg m⁻² (AOD_obs {r['AOD_o']:.3f})", fontsize=9)
        ax = fig.add_subplot(gs[2, j])
        s2 = sub.set_index("model").reindex(models).reset_index()
        x = np.arange(len(s2))
        ax.bar(x - 0.2, s2["dCOMP"], 0.38, color=COMP_COL, label="AOD$_{BC+OA}$ − AÔD$_{BC+OA}$(E_C)")
        ax.bar(x + 0.2, s2["dREST"], 0.38, color=REST_COL, label="AOD$_{rest}$ − AÔD$_{rest}$")
        ax.scatter(x, s2["aod_total"], color="black", s=40, zorder=5, label="AOD model − obs")
        ax.axhline(0, color="black", lw=1)
        ax.set_xticks(x, [short_model_name(mm) for mm in s2["model"]], rotation=90, fontsize=7.5)
        ax.text(0.01, 0.98, f"{region.upper()}  AOD = AOD$_{{BC+OA}}$ + AOD$_{{rest}}$", transform=ax.transAxes,
                va="top", fontsize=12, fontweight="bold")
        ax.set_title(f"AOD_obs {r['AOD_o']:.3f} = AÔD_BC+OA {r['COMP_c']:.3f} (from E_C) + AÔD_rest {r['REST_c']:.3f}",
                     fontsize=9)
        ax.set_ylabel("AOD error", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8, loc="lower right")
    axl = fig.add_subplot(gs[:, 2])
    axl.axis("off")
    lines = ["SHARED MODEL LIST:"] + [f"  {i:>2d}. {short_model_name(mm)}" for i, mm in enumerate(models, 1)]
    r0 = a.iloc[0]
    lines += ["", "CHAIN", f"  τ: 1/τ ~ {r0['tau_set']}", f"  E: ln E ~ {r0['e_set']}",
              f"  weight on E regression w_E = {r0['w_E']:.2f}", f"  MAC = k (1 − SSA), k = {r0['k']:.2f}",
              "  MEC_eff = MAC/(1 − SSA) = k", "  B = AAOD/MAC = AOD/MEC_eff",
              "  E_C, τ_C: B split by the",
              "  cross-validated errors"]
    axl.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=10, family="monospace", transform=axl.transAxes)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    return fig


def fig_compare_published(Afire: dict, consts: pd.DataFrame):
    """Shares vs Zhong 2023 Fig. 3 (+ notebook), constrained values vs Zhong 2023 / 2022."""
    fig, axes = plt.subplots(1, 3, figsize=(25, 7.5), gridspec_kw=dict(width_ratios=(1.15, 1.15, 1.5)))
    keys = [("E", "E"), ("tau", "τ"), ("X", "MAC"), ("cross", "cross")]
    for ax, region in zip(axes[:2], ("africa", "amazon")):
        series = [("Zhong 2023 (published)", PAPER["share"][region], "#444444", None)]
        nb = PAPER["notebook"][region]
        series.append(("notebook (dep. τ, homog.)", {"E": nb["E"], "tau": nb["tau"], "X": nb["X"], "cross": nb["cross"]},
                       "#9e9e9e", None))
        for label, A in Afire.items():
            a = A.loc[(A["ppe_id"] == "AeroCom") & (A["region"] == region)]
            if a.empty:
                continue
            series.append((label, {"E": a["aaod_pE"].mean(), "tau": a["aaod_pT"].mean(), "X": a["aaod_pX"].mean(),
                                   "cross": a["aaod_pC"].mean()}, None,
                           {"E": a["aaod_pE"].std(), "tau": a["aaod_pT"].std(), "X": a["aaod_pX"].std(),
                            "cross": a["aaod_pC"].std()}))
        w = 0.8 / len(series)
        for i, (label, vals, col, sd) in enumerate(series):
            xs = np.arange(len(keys)) + (i - (len(series) - 1) / 2) * w
            colors = [NB[k] for k, _ in keys] if col is None else [col] * len(keys)
            ax.bar(xs, [vals[k] for k, _ in keys], w * 0.92, color=colors, edgecolor="black", lw=0.6,
                   hatch=["", "//", "..", "xx", "--"][i % 5], alpha=0.95,
                   yerr=[sd[k] for k, _ in keys] if sd else None, capsize=2)
        ax.set_xticks(np.arange(len(keys)), [lab for _, lab in keys])
        ax.set_ylabel("mean share of |AAOD error| (%)")
        ax.set_title(f"{region}: AAOD error shares", fontsize=11)
        ax.legend(handles=[Patch(facecolor="white", edgecolor="black", hatch=["", "//", "..", "xx", "--"][i % 5],
                                 label=s[0]) for i, s in enumerate(series)], fontsize=7.5, loc="upper right")
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes[2]
    ax.axis("off")
    tbl = ax.table(cellText=consts.values, colLabels=consts.columns, loc="upper left", cellLoc="center",
                   colLoc="center", colWidths=[0.08, 0.17, 0.25, 0.13, 0.17, 0.17])
    tbl.auto_set_font_size(False)
    for (r_, c_), cell in tbl.get_celld().items():
        cell.set_fontsize(7.2)
        cell.set_height(0.052)
    ax.set_title("constrained values, AeroCom vs POLDER 2010 (E in kg m⁻² s⁻¹; Z23 = Zhong 2023, Z22 = Zhong 2022)",
                 fontsize=10)
    fig.suptitle("FC13  Comparison with the published constraint (Zhong et al. 2023 Sci. Adv. Fig. 2–4; "
                 "Zhong et al. 2022 Nat. Commun. Table 1) and the earlier notebook", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_mec_explained(S: pd.DataFrame, O: pd.DataFrame, numbers):
    s = S.loc[(S["case"] == "fire") & (S["season"] == "optimised")]
    fig = plt.figure(figsize=(21, 12))
    gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.27)
    for j, region in enumerate(("africa", "amazon")):
        g = s.loc[s["region"] == region]
        ax = fig.add_subplot(gs[0, j])
        xmax = np.nanpercentile(g["om"], 99.5) * 1.1
        xs = np.linspace(0, xmax, 10)
        for mec in (2, 4, 6, 8, 10, 12, 16):
            ax.plot(xs, mec * xs, color="#cccccc", lw=0.8, zorder=0)
            ax.text(xmax, mec * xmax, f" {mec}", fontsize=7, color="#888888", va="center")
        for pid in SETS:
            d = g.loc[g["ppe_id"] == pid, ["om", "MAC", "model"]].dropna()
            st = fb._style(pid)
            if pid == "AeroCom":
                ax.scatter(d["om"], d["MAC"], **pp.AEROCOM_STYLE)
            else:
                ax.scatter(d["om"], d["MAC"], s=5, color=st["color"], alpha=0.3, lw=0)
            k = through_origin(d["om"], d["MAC"])
            ax.plot(xs, k * xs, color=st["color"], lw=2 if pid == "AeroCom" else 1.3, ls="--" if pid == "AeroCom" else "-",
                    label=f"{pp.SHORT_LABEL.get(pid, 'AeroCom')}: k = MEC$_{{eff}}$ = {k:.1f}")
        ob = O.loc[(O["region"] == region) & (O["kind"] == "raw") & (O["season"] == "optimised")]
        for _, r in ob.drop_duplicates("obs").iterrows():
            ax.axvline(r["om"], color=fb.OBS_COLOR[r["obs"]], ls=":", lw=1.5, label=f"{r['obs']} 1 − SSA = {r['om']:.3f}")
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, None)
        ax.set_xlabel("1 − SSA (column)")
        ax.set_ylabel("MAC = AAOD / (BC+OA) burden [m² g⁻¹]")
        ax.set_title(f"({'ab'[j]}) {region}: grey lines MAC = MEC$_{{eff}}$·(1 − SSA); each model lies on its own line",
                     fontsize=9.5)
        ax.legend(fontsize=7.5, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
    ax = fig.add_subplot(gs[0, 2])
    for pid in SETS:
        d = s.loc[s["ppe_id"] == pid]
        st = fb._style(pid)
        x_, y_ = d["MAC"] / d["om"], d["MEC"]
        if pid == "AeroCom":
            ax.scatter(x_, y_, **pp.AEROCOM_STYLE)
        else:
            ax.scatter(x_, y_, s=5, color=st["color"], alpha=0.3, lw=0)
    lim = [0, np.nanpercentile(s["MEC"], 99.5) * 1.05]
    ax.plot(lim, lim, color="black", lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("MAC / (1 − SSA) [m² g⁻¹]")
    ax.set_ylabel("AOD / (BC+OA) burden [m² g⁻¹]")
    ax.set_title("(c) identity: effective MEC = MAC/(1 − SSA) = AOD/B (1:1)", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax = fig.add_subplot(gs[1, 0])
    txt, r_ae, r_mac = [], [], []
    for pid in SETS:
        d = s.loc[(s["ppe_id"] == pid)]
        st = fb._style(pid)
        if pid == "AeroCom":
            ax.scatter(d["AE"], d["MEC"], **pp.AEROCOM_STYLE)
        else:
            ax.scatter(d["AE"], d["MEC"], s=5, color=st["color"], alpha=0.3, lw=0)
        for region in ("africa", "amazon"):
            q = d.loc[d["region"] == region]
            f_ = fcr.fit(q["AE"], q["MEC"])
            f2 = fcr.fit(q["om"], q["MAC"], origin=True)
            txt.append(f"{pp.SHORT_LABEL.get(pid, 'AeroCom'):11s} {region:6s}  r(MEC_eff, AE) = {f_['r']:+.2f}   "
                       f"r(MAC, 1−SSA) = {f2['r']:+.2f}")
            r_ae.append(abs(f_["r"]))
            r_mac.append(abs(f2["r"]))
    ax.set_xlabel("AE (column)")
    ax.set_ylabel("MEC$_{eff}$ = AOD / B [m² g⁻¹]")
    ax.set_title(f"(d) MEC$_{{eff}}$ vs AE: |r| {min(r_ae):.2f}–{max(r_ae):.2f}, weaker than MAC vs 1 − SSA "
                 f"({min(r_mac):.2f}–{max(r_mac):.2f}); AE is not used for MEC", fontsize=9.5)
    ax.text(0.01, -0.28, "\n".join(txt), transform=ax.transAxes, va="top", fontsize=7.2, family="monospace")
    ax.spines[["top", "right"]].set_visible(False)
    # (e) schematic
    ax = fig.add_subplot(gs[1, 1:])
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec="#555555", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="#555555", lw=1.3))

    box(0.1, 4.7, 1.8, 0.9, "AAOD$_0$", "#fde0c5")
    box(0.1, 3.1, 1.8, 0.9, "AOD$_0$", "#fde0c5")
    box(2.6, 3.9, 2.1, 0.9, "1 − SSA$_0$ =\nAAOD$_0$/AOD$_0$", "#fde0c5")
    box(5.4, 4.7, 2.2, 0.9, "MAC$_C$ = k (1 − SSA$_0$)", "#d6ead2")
    box(5.4, 3.1, 2.2, 0.9, "MEC$_{eff,C}$ = MAC$_C$/(1 − SSA$_0$) = k", "#d6ead2")
    box(8.1, 3.9, 1.8, 0.9, "B$_C$ = AAOD$_0$/MAC$_C$\n= AOD$_0$/k", "#cfe0f3")
    box(5.4, 1.5, 2.2, 0.9, "1/τ ~ Pr, AE, ln AOD, ln AAOD\nln E ~ ln AOD, ln AAOD", "#d6ead2")
    box(8.1, 1.5, 1.8, 0.9, "E$_C$·τ$_C$ = B$_C$\n(weighted split)", "#f6d3ef")
    box(2.6, 0.2, 4.9, 0.9, "AAOD error: E, τ, MAC + cross    AOD error: E, τ, MEC$_{eff}$ + cross\n"
        "AOD$_{BC+OA}$(E$_C$) and AOD$_{rest}$ = AOD$_0$ − AOD$_{BC+OA}$", "#fff3b0")
    arrow(1.9, 5.15, 2.6, 4.45)
    arrow(1.9, 3.55, 2.6, 4.25)
    arrow(4.7, 4.35, 5.4, 5.1)
    arrow(4.7, 4.35, 5.4, 3.55)
    arrow(7.6, 5.15, 8.1, 4.5)
    arrow(7.6, 3.55, 8.1, 4.2)
    arrow(9.0, 3.9, 9.0, 2.4)
    arrow(7.6, 1.95, 8.1, 1.95)
    arrow(8.1, 1.6, 7.5, 0.75)
    ax.text(0.1, 5.85, "(e) chain: AAOD and AOD give the same burden; SSA only decides MAC vs MEC$_{eff}$",
            fontsize=10, fontweight="bold")
    fig.suptitle("FC14  Effective MEC = MAC / (1 − SSA): why the MAC–(1 − SSA) slope through the origin is a mass "
                 "extinction coefficient (fire regions, JAS / ASO)", fontsize=13, fontweight="bold")
    return fig


def fig_rbc_amazon(m: pd.DataFrame, om: pd.DataFrame, shares: pd.DataFrame):
    """The rBC route over the Amazon: SPEXone SSA sits at Brown's intercept."""
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    A, Bv = fcc.BROWN_A, fcc.BROWN_B
    # (a) monthly SSA, Amazon (and Africa faint)
    ax = axes[0, 0]
    months = np.arange(1, 13)
    for name, pid, mk in (("SPEXone", "pd2024", "s"), ("POLDER", "pd2010", "o")):
        o = om.loc[(om["region"] == "amazon") & (om["ppe_id"] == pid) & (om["variable"] == "SSA")]
        o = o.groupby("month").agg(mean=("mean", "mean"), n=("n", "sum")).reindex(months)
        ax.scatter(months, o["mean"], s=np.clip(o["n"].fillna(0) / 6, 10, 160), marker=mk, color=fb.OBS_COLOR[name],
                   zorder=4, label=f"{name} ({'2024-25' if name == 'SPEXone' else '2010'}; size ~ n)")
        ax.plot(months, o["mean"], color=fb.OBS_COLOR[name], lw=1)
    mm = m.loc[m["region"] == "amazon"].assign(SSA=lambda d: 1 - d["abs550aer"] / d["od550aer"])
    for pid in SETS:
        g = mm.loc[mm["ppe_id"] == pid].groupby("month")["SSA"].median().reindex(months)
        st = fb._style(pid)
        ax.plot(months, g, color=st["color"], ls="--", lw=1.2, label=f"{pp.SHORT_LABEL.get(pid, 'AeroCom')} median")
    ax.axhline(A, color="#6a4ce2", lw=2, label="Brown intercept 0.969 (rBC = 0)")
    ax.axhspan(A - 0.022, A + 0.022, color="#6a4ce2", alpha=0.08)
    for mo in (8, 9, 10):
        ax.axvspan(mo - 0.5, mo + 0.5, color="#f0f0f0", zorder=0)
    ax.set_xticks(months, list(fb.MONTH))
    ax.set_ylabel("SSA₅₅₀ (column), amazon")
    ax.set_title("(a) monthly SSA over the Amazon (grey: ASO); band = ±0.022 retrieval uncertainty (Zhong 2023)",
                 fontsize=9.5)
    ax.legend(fontsize=7.5, loc="lower left", ncol=2)
    ax.set_ylim(0.75, 1.0)
    # (b) Brown relation with the observed SSA projected
    ax = axes[0, 1]
    x = np.linspace(0, 0.25, 50)
    ax.plot(x, A - Bv * x, color="#6a4ce2", lw=2, label="Brown 2021: SSA = 0.969 − 0.779 BC:TC")
    ax.fill_between(x, (A - 0.002) - (Bv + 0.017) * x, (A + 0.002) - (Bv - 0.017) * x, color="#6a4ce2", alpha=0.15)
    obs_rows = []
    for region, ls in (("amazon", "-"), ("africa", ":")):
        for name, pid in (("SPEXone", "pd2024"), ("POLDER", "pd2010")):
            mo = (8, 9, 10) if region == "amazon" else (7, 8, 9)
            o = om.loc[(om["region"] == region) & (om["ppe_id"] == pid) & om["month"].isin(mo)]
            piv = o.pivot_table(index="month", columns="variable", values="mean")
            ssa = 1 - piv["AAOD"].mean() / piv["AOD"].mean()
            xc = max((A - ssa) / Bv, 0)
            obs_rows.append((region, name, ssa))
            ax.axhline(ssa, color=fb.OBS_COLOR[name], ls=ls, lw=1.2)
            ax.axhspan(ssa - 0.022, ssa + 0.022, color=fb.OBS_COLOR[name], alpha=0.06)
            ax.plot([xc, xc], [0.75, ssa], color=fb.OBS_COLOR[name], ls=ls, lw=1)
            ax.text(0.25, ssa, f" {name} {region} {ssa:.3f} → BC:TC {xc:.3f}", fontsize=7.5, va="center",
                    color=fb.OBS_COLOR[name])
    ax.set_xlim(0, 0.25)
    ax.set_ylim(0.75, 1.0)
    ax.set_xlabel("BC / (BC + OC), carbon basis")
    ax.set_ylabel("SSA₅₅₀")
    ax.set_title("(b) observed SSA (amazon solid, africa dotted; ASO / JAS) projected on Brown's line", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="lower left")
    # (c) implied ambient rBC vs SSA with sensitivity; model rBC bands
    ax = axes[1, 0]
    ssa = np.linspace(0.85, 0.99, 200)
    for kk, ls in ((1.5, ":"), (1.7, "-"), (1.9, "--")):
        ax.plot(ssa, fcr.brown_rbc(ssa, kk), color="black", ls=ls, lw=1.3, label=f"implied rBC, OA/OC = {kk}")
    for region, name, s_ in obs_rows:
        if region != "amazon":
            continue
        lo, hi = fcr.brown_rbc(s_ + 0.022), fcr.brown_rbc(s_ - 0.022)
        ax.errorbar(s_, fcr.brown_rbc(s_), yerr=[[fcr.brown_rbc(s_) - lo], [hi - fcr.brown_rbc(s_)]],
                    xerr=0.022, fmt="o", color=fb.OBS_COLOR[name], capsize=3, ms=7, label=f"{name} amazon ASO")
    sh = shares.set_index(["ppe_id", "region"])
    for i, pid in enumerate(SETS):
        if (pid, "amazon") not in sh.index:
            continue
        st = fb._style(pid)
        v = sh.loc[(pid, "amazon")]
        xb = 0.976 + 0.004 * i
        ax.plot([xb, xb], [v["rBC_m_p05"], v["rBC_m_p95"]], color=st["color"], lw=3, alpha=0.7)
        ax.plot(xb, v["rBC_m_med"], "o", color=st["color"], ms=6)
        ax.axhline(v["rBC_m_med"], color=st["color"], lw=0.8, ls="--",
                   label=f"{pp.SHORT_LABEL.get(pid, 'AeroCom')} model rBC median (bar at right: 5–95 %)")
    ax.set_xlabel("observed column SSA₅₅₀")
    ax.set_ylabel("ambient rBC = BC / (BC + OA)")
    ax.set_title("(c) implied rBC flattens to 0 at SSA 0.969: SPEXone amazon ASO (0.966) gives rBC ≈ 0", fontsize=9.5)
    ax.set_ylim(0, 0.2)
    ax.set_xlim(0.85, 0.99)
    ax.legend(fontsize=7.2, loc="upper center")
    # (d) column vs BB-only SSA (eq. 5) and the implied rBC per observation
    ax = axes[1, 1]
    rows = []
    for region, name, s_ in obs_rows:
        for pid in ("AeroCom", "pd2024", "icon2025", "pd2010"):
            if (pid, region) not in sh.index:
                continue
            v = sh.loc[(pid, region)]
            fa = v["fa_med"] if np.isfinite(v["fa_med"]) else 0.97
            ssa_bb = 1 - (1 - s_) * fa / v["fA_med"]
            rows.append(dict(region=region, obs=name, model_shares=pp.SHORT_LABEL.get(pid, "AeroCom"),
                             SSA_col=s_, SSA_BB=ssa_bb, rBC_col=fcr.brown_rbc(s_), rBC_BB=fcr.brown_rbc(ssa_bb)))
    t = pd.DataFrame(rows)
    lab = [f"{r.region[:3]} {r.obs[:4]} / {r.model_shares}" for r in t.itertuples()]
    y = np.arange(len(t))
    ax.barh(y - 0.18, t["rBC_col"], 0.36, color="#bbbbbb", label="from column SSA")
    ax.barh(y + 0.18, t["rBC_BB"], 0.36, color="#f47230", label="from BB-only SSA = 1 − (1 − SSA)·f_AAOD/f_AOD")
    ax.set_yticks(y, lab, fontsize=7)
    for pid in SETS:
        if (pid, "amazon") in sh.index:
            ax.axvline(sh.loc[(pid, "amazon"), "rBC_m_med"], color=fb._style(pid)["color"], lw=1, ls="--")
    ax.set_xlabel("implied ambient rBC (OA/OC 1.7)")
    ax.set_title("(d) Brown's relation is for BB-dominated aerosol: correcting the column SSA with the model\n"
                 "f_AOD, f_AAOD raises the implied rBC (dashed: model median rBC, amazon)", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="lower right")
    t.to_csv(OUT_FIRE / "rbc_amazon_ssa.csv", index=False)
    fig.suptitle("FC15  The rBC route over the Amazon: SPEXone SSA (2024) is at Brown's intercept, so the implied "
                 "rBC is ≈ 0 and extremely sensitive to SSA (ΔrBC ≈ ΔSSA/0.78/OA:OC)", fontsize=13,
                 fontweight="bold")
    fig.tight_layout()
    return fig


def fig_marine_split(A: pd.DataFrame, title: str, tau_label="τ"):
    a = A.loc[A["ppe_id"] == "AeroCom"]
    models = sorted(a["model"].unique())
    # regions = ["SAO_SOND", "SPO_DJF", "STPO_AMJ"]  # [2026-12-10, old]
    # fig = plt.figure(figsize=(30, 15))
    # gs = fig.add_gridspec(2, 4, width_ratios=(1, 1, 1, 0.42), hspace=0.95, wspace=0.18, top=0.92, bottom=0.12)
    regions = [r for r in MARINE_REGIONS if r in set(a["region"])]
    n = len(regions)
    fig = plt.figure(figsize=(10 * n, 15))
    gs = fig.add_gridspec(2, n + 1, width_ratios=(1,) * n + (0.42,), hspace=0.95, wspace=0.18, top=0.92, bottom=0.12)
    for j, region in enumerate(regions):
        sub = a.loc[a["region"] == region]
        if sub.empty:
            continue
        r = sub.iloc[0]
        ax = fig.add_subplot(gs[0, j])
        _nb_panel(ax, sub, "aaod", "MAC$_{tot}$", f"{region}  AAOD", models, "AAOD model − obs")
        ax.set_ylabel("AAOD error contribution", fontsize=11, fontweight="bold")
        ax.set_title(f"E_C {r['E_c']:.2e} kg m⁻² s⁻¹, {tau_label}_C {r['tau_c']:.2f} d, MAC_C {r['MAC_c']:.3f} m² g⁻¹ "
                     f"(SSA_obs {r['SSA_o']:.3f})", fontsize=8.5)
        ax = fig.add_subplot(gs[1, j])
        _nb_panel(ax, sub, "aod", "MEC$_{eff,tot}$", f"{region}  AOD", models, "AOD model − obs")
        ax.set_ylabel("AOD error contribution", fontsize=11, fontweight="bold")
        ax.set_title(f"MEC_eff,C = k = {r['MEC_c']:.2f} m² g⁻¹, B_C {r['B_c'] * 1e6:.1f} mg m⁻² (AOD_obs {r['AOD_o']:.3f}); "
                     f"AÔD_SS {r['COMP_c']:.3f}", fontsize=8.5)
    # axl = fig.add_subplot(gs[:, 3])  # [2026-12-10, old]
    axl = fig.add_subplot(gs[:, n])
    axl.axis("off")
    r0 = a.iloc[0]
    lines = ["SHARED MODEL LIST:"] + [f"  {i:>2d}. {short_model_name(mm)}" for i, mm in enumerate(models, 1)]
    lines += ["", "CHAIN (total aerosol)", f"  {tau_label}: 1/{tau_label} ~ {r0['tau_set']}", f"  E: ln E ~ {r0['e_set']}",
              "  MAC_tot = k (1 − SSA)", "  B_tot = AOD/k = AAOD/MAC"]
    axl.text(0, 1, "\n".join(lines), va="top", fontsize=10, family="monospace", transform=axl.transAxes)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    return fig


def fig_remote_absorption(S: pd.DataFrame, O: pd.DataFrame):
    s = S.loc[S["case"] == "marine"]
    # regions = ["SAO_SOND", "SPO_DJF", "STPO_AMJ"]  # [2026-12-10, old]
    regions = MARINE_REGIONS
    # fig, axes = plt.subplots(1, 3, figsize=(21, 6.2))  # [2026-12-10, old]
    fig, axes = plt.subplots(1, 3, figsize=(21 + 2.5 * (len(regions) - 3), 6.2))
    ax = axes[0]
    w = 0.2
    for i, pid in enumerate(SETS):
        gaps = []
        for region in regions:
            g = s.loc[(s["ppe_id"] == pid) & (s["region"] == region)]
            ob = O.loc[(O["ppe_id"] == pid) & (O["region"] == region) & (O["kind"] == "raw")]
            if g.empty or ob.empty:
                gaps.append((np.nan, np.nan))
                continue
            gaps.append((np.log(g["od550aer"].median() / ob["AOD"].iloc[0]),
                         np.log(g["abs550aer"].median() / ob["AAOD"].iloc[0])))
        gaps = np.array(gaps)
        xs = np.arange(len(regions)) + (i - 1.5) * w
        st = fb._style(pid)
        ax.bar(xs, gaps[:, 0], w * 0.45, color=st["color"], alpha=0.45)
        ax.bar(xs + w * 0.45, gaps[:, 1], w * 0.45, color=st["color"], label=pp.SHORT_LABEL.get(pid, "AeroCom"))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(np.arange(len(regions)), regions)
    ax.set_ylabel("ln(model median / obs)   (light: AOD, dark: AAOD)")
    ax.set_title("(a) AOD is close, AAOD 3–25× low (obs: POLDER 2010 / SPEXone 2024-25)", fontsize=9.5)
    ax.legend(fontsize=8)
    ax = axes[1]
    for i, pid in enumerate(SETS):
        g = s.loc[s["ppe_id"] == pid]
        st = fb._style(pid)
        for j, region in enumerate(regions):
            q = g.loc[g["region"] == region, "SSA"].dropna()
            if len(q):
                ax.boxplot(q, positions=[j + (i - 1.5) * 0.18], widths=0.14, showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor=st["color"], alpha=0.5))
    for j, region in enumerate(regions):
        for name, pid in (("POLDER", "AeroCom"), ("SPEXone", "pd2024")):
            ob = O.loc[(O["ppe_id"] == pid) & (O["region"] == region) & (O["kind"] == "raw")]
            if not ob.empty:
                ax.plot([j - 0.4, j + 0.4], [1 - ob["om"].iloc[0]] * 2, color=fb.OBS_COLOR[name], lw=2)
    ax.axhline(0.98, color="#2ca02c", ls="--", lw=1.2)
    # ax.text(2.45, 0.981, ...)  # [2026-12-10, old] x was for 3 regions
    ax.text(len(regions) - 0.55, 0.981, "clean marine 0.98\n(Smirnov 2003)", fontsize=7.5, color="#2ca02c", va="bottom", ha="right")
    ax.axhspan(0.98 - 0.04, 0.98, color="#2ca02c", alpha=0.06)
    ax.set_xticks(range(len(regions)), regions)
    ax.set_ylabel("SSA₅₅₀ (column)")
    ax.set_ylim(0.9, 1.0)
    ax.set_title("(b) model SSA (boxes) vs POLDER (purple) / SPEXone (orange);\nshaded: −0.04 = systematic difference "
                 "between POLDER SSA products (Schutgens 2021)", fontsize=9.5)
    ax = axes[2]
    for pid in SETS:
        g = s.loc[s["ppe_id"] == pid]
        st = fb._style(pid)
        if pid == "AeroCom":
            ax.scatter(g["om"], g["MAC"], **pp.AEROCOM_STYLE)
        else:
            ax.scatter(g["om"], g["MAC"], s=5, color=st["color"], alpha=0.3, lw=0)
        k = through_origin(g["om"], g["MAC"])
        xs = np.linspace(0, 0.07, 10)
        ax.plot(xs, k * xs, color=st["color"], ls="--" if pid == "AeroCom" else "-",
                label=f"{pp.SHORT_LABEL.get(pid, 'AeroCom')} k = {k:.2f}")
    for name, pid in (("POLDER", "AeroCom"), ("SPEXone", "pd2024")):
        for v in O.loc[(O["ppe_id"] == pid) & (O["kind"] == "raw"), "om"]:
            ax.axvline(v, color=fb.OBS_COLOR[name], ls=":", lw=1)
    ax.set_xlim(0, 0.07)
    ax.set_ylim(0, None)
    ax.set_xlabel("1 − SSA (column)")
    ax.set_ylabel("MAC$_{tot}$ = AAOD / total burden [m² g⁻¹]")
    ax.set_title("(c) observed 1 − SSA (dotted) lies outside every model: the MAC constraint extrapolates", fontsize=9.5)
    ax.legend(fontsize=7.5)
    for a_ in axes:
        a_.spines[["top", "right"]].set_visible(False)
    fig.suptitle("SC6  Remote-ocean absorption: the AAOD gap in the sea-salt boxes is an SSA gap", fontsize=13,
                 fontweight="bold")
    fig.tight_layout()
    return fig


def fig_loo(L: pd.DataFrame, case: str, title: str):
    qs = [("MAC", "prior_MAC"), ("MEC", "prior_MEC"), ("B", "prior_B"), ("E_taufirst", "prior_E"),
          ("E_Efirst", "prior_E"), ("E_joint", "prior_E"), ("tau_taufirst", "prior_tau"), ("tau_Efirst", "prior_tau"),
          ("tau_joint", "prior_tau"), ("COMP_from_E", "prior_COMP"), ("COMP_from_B", "prior_COMP"),
          ("COMP_from_obs", "prior_COMP")]
    if case == "fire":
        qs += [("E_BC", None), ("E_OA", None)]
    groups = list(L.groupby(["season", "region"]))
    fig, axes = plt.subplots(len(groups), 1, figsize=(20, 4.2 * len(groups)), squeeze=False)
    for ax, ((season, region), g) in zip(axes[:, 0], groups):
        g = g.loc[g["chain"] == "joint (selected)"]
        data, pos, col, ticks = [], [], [], []
        x = 0.0
        for q, pr in qs:
            data.append(np.abs(g[q].dropna()))
            pos.append(x)
            col.append("#257de0")
            if pr:
                data.append(np.abs(g[pr].dropna()))
                pos.append(x + 0.7)
                col.append("#f2a600")
            ticks.append((x + 0.35, q.replace("_", " ")))
            x += 2.0
        bp = ax.boxplot(data, positions=pos, widths=0.6, showfliers=False, patch_artist=True, whis=(10, 90))
        for p_, c in zip(bp["boxes"], col):
            p_.set_facecolor(c)
            p_.set_alpha(0.7)
        for med in bp["medians"]:
            med.set_color("k")
        ax.set_xticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=8, rotation=25, ha="right")
        g0 = g.iloc[0] if len(g) else None
        ax.set_title(f"{region} ({season}): AeroCom leave-one-model-out, τ ~ {g0['tau_set'] if g0 is not None else ''}, "
                     f"E ~ {g0['e_set'] if g0 is not None else ''}, n = {g['model'].nunique()}", fontsize=10)
        ax.set_ylabel("|ln(est / truth)|")
        ax.spines[["top", "right"]].set_visible(False)
    h = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.7) for c in ("#257de0", "#f2a600")]
    fig.legend(h, ["constrained", "no constraint (median of the other models)"], loc="upper right", fontsize=9)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
def run_case(case, m, om, obs_reg):
    S = pd.concat([season_means(m, months, case, season) for season, months in SEASONS[case].items()],
                  ignore_index=True)
    O = pd.concat([obs_means(om, months, season) for season, months in SEASONS[case].items()], ignore_index=True)
    O = pd.concat([O, obs_homogenised(obs_reg, list(SEASONS[case]["pipeline"]))], ignore_index=True)
    skill = candidate_skill(S, case)
    L = loo_chain(S, skill, case, "tau")
    LD = loo_chain(S.loc[S["ppe_id"] == "AeroCom"], skill, case, "tau_D") if case == "marine" else pd.DataFrame()
    raw = O.loc[O["kind"] == "raw"]
    A = attribution(S, raw, skill, case, "joint", "tau", "AeroCom")
    Aown = attribution(S, raw, skill, case, "joint", "tau", "own")
    Az = attribution(S, raw, skill, case, "zhong", "tau", "AeroCom")
    Ah = attribution(S, O.loc[O["kind"] == "homogenised"], skill, case, "zhong", "tau", "AeroCom")
    AD = attribution(S, raw, skill, case, "joint", "tau_D", "AeroCom") if case == "marine" else pd.DataFrame()
    return dict(S=S, O=O, skill=skill, L=L, LD=LD, A=A, Aown=Aown, Az=Az, Ah=Ah, AD=AD)


def summarise(R, case):
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    sk = R["skill"].loc[R["skill"]["ppe_id"] == "AeroCom"]
    print(f"\n=== {case}: single-regression LOO skill (AeroCom; median |ln err|, prior in brackets)")
    print(sk.pivot_table(index=["target", "predictors"], columns=["season", "region"], values="loo_mad").round(2).to_string())
    print(sk.drop_duplicates(["season", "region", "target"]).pivot_table(index="target", columns=["season", "region"],
                                                                          values="prior_mad").round(2).to_string())
    L = R["L"]
    num = list(L.select_dtypes("number").columns)
    print(f"\n=== {case}: chain LOO (median |ln err|)")
    print(L.groupby(["chain", "season", "region"])[num].agg(lambda v: np.nanmedian(np.abs(v))).round(2).T.to_string())
    for key in ("A", "Az", "Ah", "Aown", "AD"):
        A = R[key]
        if A.empty:
            continue
        g = A.groupby(["ppe_id", "season", "region"])
        print(f"\n=== {case} attribution {key}: constrained values and mean shares (%)")
        cols = ["E_c", "tau_c", "MAC_c", "MEC_c", "B_c", "w_E", "COMP_c", "REST_c", "rBC_a_c", "E_BC_c", "E_OA_c",
                "AAOD_o", "AOD_o", "SSA_o", "tau_set", "e_set"]
        print(g[cols].first().to_string())
        print(g[["aaod_pE", "aaod_pT", "aaod_pX", "aaod_pC", "aod_pE", "aod_pT", "aod_pX", "aod_pC"]].mean().round(1).to_string())
        print(g[["aaod_total", "aaod_dE", "aaod_dT", "aaod_dX", "aaod_cross", "aod_total", "dCOMP", "dREST"]].median()
              .round(4).to_string())


def main():
    OUT_FIRE.mkdir(parents=True, exist_ok=True)
    OUT_SS.mkdir(parents=True, exist_ok=True)
    om = pd.read_parquet(cfg.REGIONAL_DIR / "obs_monthly.parquet")
    obs_reg = pd.read_parquet(cfg.REGIONAL_DIR / "obs_regional.parquet")
    m_fire = fcc.load_monthly(["africa", "amazon"])
    # m_ss = fcc.load_monthly(["SAO_SOND", "SPO_DJF", "STPO_AMJ"])  # [2026-12-10, old]
    m_ss = fcc.load_monthly(MARINE_REGIONS)
    _ALL_AEROCOM.extend(sorted(set(m_fire.loc[m_fire["ppe_id"] == "AeroCom", "model"]) |
                               set(m_ss.loc[m_ss["ppe_id"] == "AeroCom", "model"])))
    R = {"fire": run_case("fire", m_fire, om, obs_reg), "marine": run_case("marine", m_ss, om, obs_reg)}
    for case, out in (("fire", OUT_FIRE), ("marine", OUT_SS)):
        for key in ("skill", "L", "LD", "A", "Aown", "Az", "Ah", "AD", "O"):
            if not R[case][key].empty:
                R[case][key].to_csv(out / f"joint_{case}_{key}.csv", index=False)
        summarise(R[case], case)

    F = R["fire"]
    numbers = {mm: i + 1 for i, mm in enumerate(sorted(F["S"].loc[F["S"]["ppe_id"] == "AeroCom", "model"].unique()))}
    figs_fire = {
        "FC12_error_split_notebook_style": fig_fire_split(
            F["A"], "optimised", "FC12  AeroCom AAOD and AOD error split (notebook style), joint AAOD + AOD constraint, "
            "POLDER 2010, africa JAS / amazon ASO"),
        "FC12b_error_split_notebook_style_pipeline_homogenised": fig_fire_split(
            F["Ah"], "pipeline", "FC12b  As the notebook / Zhong 2023: pipeline season (JJAS / JASO), homogenised POLDER, "
            "tau-first (1/τ ~ Pr + AE)"),
        "FC14_mec_eff_explained": fig_mec_explained(F["S"], F["O"], numbers),
        "FC16_chain_loo": fig_loo(F["L"], "fire", "FC16  Fire chain: leave-one-model-out recovery (AeroCom)"),
    }
    shares = pd.read_csv(OUT_FIRE / "shares_seasonal.csv")
    figs_fire["FC15_rbc_amazon_ssa"] = fig_rbc_amazon(m_fire, om, shares)
    # comparison table with the papers
    rows = []
    for region in ("africa", "amazon"):
        a = F["A"].loc[(F["A"]["ppe_id"] == "AeroCom") & (F["A"]["region"] == region) & (F["A"]["season"] == "optimised")]
        h = F["Ah"].loc[(F["Ah"]["ppe_id"] == "AeroCom") & (F["Ah"]["region"] == region)]
        if a.empty or h.empty:
            continue
        a, h = a.iloc[0], h.iloc[0]
        rows += [
            [region, "MAC [m² g⁻¹]", f"{PAPER['MAC_2023'][region]:.2f} (Z23 fig.)", f"{PAPER['notebook'][region]['MAC']:.2f}",
             f"{h['MAC_c']:.2f}", f"{a['MAC_c']:.2f}"],
            [region, "τ [d]", f"{PAPER['tau_2022'][region]:.1f} (Z22 tot.)", f"{PAPER['notebook'][region]['tau_d']:.1f} (dep)",
             f"{h['tau_c']:.1f}", f"{a['tau_c']:.1f}"],
            [region, "E_BC+OA [1e-11]",
             f"{(PAPER['E_BC_2023'][region] + PAPER['E_OA_2023'][region]) * 1e11:.1f} (Z23 BC+OA)",
             f"{PAPER['notebook'][region]['E_kg'] * 1e11:.1f}", f"{h['E_c'] * 1e11:.1f}", f"{a['E_c'] * 1e11:.1f}"],
            [region, "E_BC [1e-12]", f"{PAPER['E_BC_2023'][region] * 1e12:.1f} (Z23 fig.)", "–",
             f"{h['E_BC_c'] * 1e12:.1f}", f"{a['E_BC_c'] * 1e12:.1f}"],
            [region, "E_OA [1e-11]", f"{PAPER['E_OA_2023'][region] * 1e11:.1f} (Z23 fig.)", "–",
             f"{h['E_OA_c'] * 1e11:.1f}", f"{a['E_OA_c'] * 1e11:.1f}"],
            [region, "MEC_eff [m² g⁻¹]", f"{PAPER['MEC_2022'][region]:.1f} (Z22 tot.)", "–", f"{h['MEC_c']:.1f}",
             f"{a['MEC_c']:.1f}"],
            [region, "SSA_obs", f"{PAPER['SSA_obs_2023'][region]:.3f} (Z23 fig.)", "–", f"{h['SSA_o']:.3f}",
             f"{a['SSA_o']:.3f}"],
        ]
    for region in ("africa", "amazon"):
        a = F["A"].loc[(F["A"]["ppe_id"] == "AeroCom") & (F["A"]["region"] == region) & (F["A"]["season"] == "optimised")]
        h = F["Ah"].loc[(F["Ah"]["ppe_id"] == "AeroCom") & (F["Ah"]["region"] == region)]
        fmt = lambda d: "/".join(f"{d[c].mean():.0f}" for c in ("aod_pE", "aod_pT", "aod_pX", "aod_pC"))
        p22 = PAPER["share_aod_2022"]
        rows.append([region, "AOD shares E/τ/MEC/x [%]", f"{p22['E']}/{p22['tau']}/{p22['X']}/{p22['cross']} (Z22, 5 reg.)",
                     "–", fmt(h), fmt(a)])
    consts = pd.DataFrame(rows, columns=["region", "quantity", "published", "notebook", "JJAS/JASO homog.",
                                         "JAS/ASO joint"])
    consts.to_csv(OUT_FIRE / "joint_fire_vs_published.csv", index=False)
    Afire = {"this: JJAS/JASO, homog., τ-first": F["Ah"].loc[F["Ah"]["season"] == "pipeline"],
             "this: JJAS/JASO raw, joint": F["A"].loc[F["A"]["season"] == "pipeline"],
             "this: JAS/ASO raw, joint": F["A"].loc[F["A"]["season"] == "optimised"]}
    figs_fire["FC13_compare_published"] = fig_compare_published(Afire, consts)
    for name, fig in figs_fire.items():
        fig.savefig(OUT_FIRE / f"{name}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

    M = R["marine"]
    figs_ss = {
        "SC4_error_split_notebook_style": fig_marine_split(
            M["A"], "SC4  Sea-salt boxes: AeroCom AAOD and AOD error split, total-aerosol budget, emission lifetime "
            "(POLDER 2010)"),
        "SC5_error_split_deposition": fig_marine_split(
            M["AD"], "SC5  Sea-salt boxes: as SC4 with the deposition lifetime τ_D = B/D (AeroCom with deposition)",
            tau_label="τ_D"),
        "SC6_remote_absorption": fig_remote_absorption(M["S"], M["O"]),
        "SC7_chain_loo": fig_loo(M["L"], "marine", "SC7  Marine chain (total aerosol): leave-one-model-out (AeroCom)"),
    }
    for name, fig in figs_ss.items():
        fig.savefig(OUT_SS / f"{name}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    print("\nwritten to", OUT_FIRE, "and", OUT_SS)


if __name__ == "__main__":
    main()
