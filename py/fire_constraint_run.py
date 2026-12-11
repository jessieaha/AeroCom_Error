#!/usr/bin/env python
"""[2026-11-30] Fire-aerosol constraint, AeroCom first: seasons, correlations, LOO test.

Follows docs/FIRE_CONSTRAINT_PLAN.md and the user's choices (2026-11-30):
  * emission from the column AOD (AOD_total vs E_BC+OA, no BB share of AOD needed),
  * MAC from 1 - SSA (MAC = AAOD / (BC+OA) burden, as MAC in the AAOD notebook),
  * SSA splits the AAOD error into MAC and E*tau:  E*tau = AAOD / MAC,
  * lifetime from the source regions only (africa, amazon); the outflow AAOD is
    predicted from the African source E, tau, MAC with the meta-model of
    notebooks/AAOD_error_attribution_PPE.py (Zhong et al. 2022 Eq. 6),
  * observations matched to the same months and years as each model set,
  * season without June (africa, outflow) and July (amazon): JAS / ASO, next
    to the pipeline seasons JJAS / JASO for comparison.

Season means are means of the monthly regional means (all model sets, all
observations), ratios (SSA, MAC, AE, tau) are then taken from those means.
The observations here are the raw regional means of the retrievals in those
months (obs_monthly.parquet); the sampling homogenisation of the pipeline is
seasonal and only exists for JJAS / JASO, so it is shown for reference only.

Routes (each from AeroCom regressions, applied to an observation set):
  U (user):  E^ = exp(a + b ln AOD_0);  MAC^ = k (1 - SSA_0);  tau^ = AAOD_0 / (MAC^ E^)
  Z (Zhong 2023): MAC^ as U;  1/tau^ = A + alpha Pr_0 + beta AE_0;  E^ = AAOD_0 / (MAC^ tau^)
Leave-one-model-out: each AeroCom model in turn is the truth (its own AOD, AAOD,
SSA, AE, Pr as synthetic observations), regressions from the other models.

Run:  PYTHONPATH=py:. .venv-1/bin/python py/fire_constraint_run.py   (~20 s)
Out:  figure/fire_constraint/FC7..FC9 PNGs + constraint_*.csv
"""
from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import PPE_set as cfg  # noqa: E402
import figure_book as fb  # noqa: E402
import fire_constraint_check as fcc  # noqa: E402
import ppe_io  # noqa: E402
import ppe_plots as pp  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

OUT = fcc.OUT
SRC = ["africa", "amazon"]
SEASONS = {
    "pipeline": {"africa": (6, 7, 8, 9), "amazon": (7, 8, 9, 10), "outflow_af": (6, 7, 8, 9)},
    "optimised": {"africa": (7, 8, 9), "amazon": (8, 9, 10), "outflow_af": (7, 8, 9)},
}
SEASON_TAG = {"pipeline": "JJAS / JASO", "optimised": "JAS / ASO"}
SETS = fb.SOURCES
OBS_FOR = {"pd2024": "SPEXone", "icon2025": "SPEXone", "pd2010": "POLDER", "AeroCom": "POLDER"}
ADD = ["od550aer", "abs550aer", "od550bc", "od550oa", "od550so4", "od550ss", "od550dust", "od440aer", "od865aer",
       "od870aer", "loadbc", "loadoa", "loadso4", "loadss", "loaddust", "emibc", "emioa", "emiso2", "emiss",
       "emidust", "precip", "aprl", "aprc", "ANG_550nm_865nm_f", "abs550bc", "abs550oa"]
TAU_OK = (0.3, 50.0)   # AeroCom BC+OA lifetime window, as in the notebook / figure book


# ---------------------------------------------------------------------------
# season means
# ---------------------------------------------------------------------------
def season_frame(m: pd.DataFrame, season: str) -> pd.DataFrame:
    keep = []
    for region, months in SEASONS[season].items():
        keep.append(m.loc[(m["region"] == region) & m["month"].isin(months)])
    sub = pd.concat(keep)
    cols = [c for c in ADD if c in sub]
    g = sub.groupby(["ppe_id", "model", "region"], sort=False)[cols].mean(numeric_only=True)
    s = g.reset_index()
    s = ppe_io.add_lifetime_drivers(ppe_io.add_budget_columns(s, mask_outflow_lifetimes=True))
    s["precip_x"] = s["precip_acc"].where(s["precip_acc"].notna(), s["precip"])
    B = (s["loadbc"] + s["loadoa"]) * 1e3
    s["E"] = s["emibc"] + s["emioa"]
    s["AOD_BB"] = s["od550bc"] + s["od550oa"]
    s["SSA"] = 1 - s["abs550aer"] / s["od550aer"]
    s["om"] = 1 - s["SSA"]
    s["MAC"] = s["abs550aer"] / B                                      # AAOD / (BC+OA), notebook "MAC"
    # [2026-11-30] combined AAOD + AOD chain and rBC route
    s["MEC_BB"] = s["AOD_BB"] / B
    s["AOD_rest"] = s["od550aer"] - s["AOD_BB"]
    s["rBC_a"] = s["loadbc"] / (s["loadbc"] + s["loadoa"])             # ambient (burden)
    s["rBC_e"] = s["emibc"] / (s["emibc"] + s["emioa"])                # emitted
    s["MAC_total"] = s["abs550aer"] / (s["load_total"] * 1e3)
    s["tau"] = s["lifetime_BC_OA"]
    aer = s["ppe_id"] == "AeroCom"
    s.loc[aer & ~s["tau"].between(*TAU_OK), "tau"] = np.nan
    # same models out of every emission fit: a lifetime outside 0.3-50 d means E and B do not
    # belong together (CAM5_CTRL2016: ~60 d, near-zero BB emission with a normal AOD)
    s.loc[aer & s["tau"].isna() & s["region"].isin(SRC), "E"] = np.nan
    s["inv_tau"] = 1 / s["tau"]
    ae865 = -np.log(s["od550aer"] / s["od865aer"]) / np.log(550 / 865)
    ae870 = -np.log(s["od550aer"] / s["od870aer"]) / np.log(550 / 870)
    s["AE"] = ae865.where(np.isfinite(ae865), ae870)
    if "ANG_550nm_865nm_f" in s:
        s["AE"] = s["AE"].where(np.isfinite(s["AE"]), s["ANG_550nm_865nm_f"])
    s["season"] = season
    return s


def obs_season(om: pd.DataFrame, season: str) -> pd.DataFrame:
    """Observation season means in the same months (and therefore years) as each set."""
    rows = []
    for (pid, region), g in om.groupby(["ppe_id", "region"]):
        if region not in SEASONS[season]:
            continue
        g = g.loc[g["month"].isin(SEASONS[season][region])]
        if g.empty:
            continue
        piv = g.pivot_table(index=["year", "month"], columns="variable", values="mean")
        n = g.loc[g["variable"] == "AOD"].set_index(["year", "month"])["n"]
        ae = "AE_550_865" if OBS_FOR[pid] == "SPEXone" else "AE_550_870"
        aod, aaod = piv.get("AOD"), piv.get("AAOD")
        rows.append(dict(ppe_id=pid, region=region, season=season, obs=OBS_FOR[pid],
                         months=" ".join(f"{y}-{mo:02d}" for y, mo in piv.index),
                         n_retrievals=int(n.sum()) if len(n) else 0,
                         AOD=float(aod.mean()), AAOD=float(aaod.mean()),
                         SSA=float(1 - aaod.mean() / aod.mean()),
                         AE=float(piv[ae].mean()) if ae in piv else np.nan,
                         precip=float(piv["precip"].mean()) if "precip" in piv else np.nan))
    o = pd.DataFrame(rows)
    o["om"] = 1 - o["SSA"]
    return o


# ---------------------------------------------------------------------------
# relationships
# ---------------------------------------------------------------------------
def fit(x, y, origin=False):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return dict(n=int(ok.sum()), r=np.nan, r2=np.nan, slope=np.nan, intercept=np.nan, p=np.nan)
    s = pp.fit_stats(x[ok], y[ok], through_origin=origin)
    return dict(n=int(s["n"]), r=s["r"], r2=s["r2"], slope=s["slope"], intercept=s["intercept"], p=s["p"])


def plane(sub, ycol="inv_tau"):
    """1/tau = A + alpha Pr + beta AE (notebook regression)."""
    d = sub[[ycol, "precip_x", "AE"]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 6:
        return None
    X = np.column_stack([np.ones(len(d)), d["precip_x"], d["AE"]])
    coef, *_ = np.linalg.lstsq(X, d[ycol].to_numpy(), rcond=None)
    y = d[ycol].to_numpy()
    r2 = 1 - np.sum((y - X @ coef) ** 2) / np.sum((y - y.mean()) ** 2)
    return dict(A=coef[0], alpha=coef[1], beta=coef[2], r2=r2, n=len(d))


def relation_table(S: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (season, pid, region), g in S.groupby(["season", "ppe_id", "region"], sort=False):
        row = dict(season=season, ppe_id=pid, region=region)
        for name, (x, y, o, logs) in {
            "AOD~E": ("E", "od550aer", False, False),
            "lnAOD~lnE": ("E", "od550aer", False, True),
            "AOD~AOD_BB": ("AOD_BB", "od550aer", False, False),
            "AOD_BB~E": ("E", "AOD_BB", False, False),
            "AAOD~E": ("E", "abs550aer", False, False),
            "MAC~1-SSA(origin)": ("om", "MAC", True, False),
            "MAC_total~1-SSA(origin)": ("om", "MAC_total", True, False),
            "1/tau~Pr": ("precip_x", "inv_tau", False, False),
            "1/tau~AE": ("AE", "inv_tau", False, False),
        }.items():
            xx, yy = g[x], g[y]
            if logs:
                xx, yy = np.log(xx.where(xx > 0)), np.log(yy.where(yy > 0))
            s = fit(xx, yy, o)
            row[f"r[{name}]"], row[f"R2[{name}]"], row[f"n[{name}]"] = s["r"], s["r2"], s["n"]
        if region in SRC:
            p = plane(g)
            row["R2[1/tau~Pr+AE]"] = p["r2"] if p else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# constraint routes
# ---------------------------------------------------------------------------
def train(g: pd.DataFrame) -> dict:
    d = g[["E", "od550aer", "om", "MAC", "inv_tau", "precip_x", "AE"]].replace([np.inf, -np.inf], np.nan)
    e = d[["E", "od550aer"]].dropna()
    e = e.loc[(e["E"] > 0) & (e["od550aer"] > 0)]
    fe = fit(np.log(e["od550aer"]), np.log(e["E"]))
    fm = fit(d["om"], d["MAC"], origin=True)
    ft = plane(g)
    return dict(a=fe["intercept"], b=fe["slope"], r_e=fe["r"], k=fm["slope"], r_m=fm["r"], tau=ft)


def apply(model: dict, o: dict) -> dict:
    """Constrained E, tau, MAC from one set of observations (AOD, AAOD, om, AE, Pr)."""
    mac = model["k"] * o["om"]
    e_u = np.exp(model["a"] + model["b"] * np.log(o["AOD"]))
    out = dict(MAC=mac, E_U=e_u, tau_U=o["AAOD"] / (mac * e_u * 1e3) / 86400.0)   # E kg -> g
    if model["tau"]:
        t = model["tau"]
        inv = t["A"] + t["alpha"] * o["precip"] + t["beta"] * o["AE"]
        tau_z = 1 / inv if inv > 0 else np.nan
        out.update(tau_Z=tau_z, E_Z=o["AAOD"] / (mac * tau_z * 86400.0 * 1e3))
    else:
        out.update(tau_Z=np.nan, E_Z=np.nan)
    return out


def loo(S: pd.DataFrame) -> pd.DataFrame:
    rows = []
    a = S.loc[S["ppe_id"] == "AeroCom"]
    for (season, region), g in a.loc[a["region"].isin(SRC)].groupby(["season", "region"]):
        g = g.replace([np.inf, -np.inf], np.nan)
        full = g.dropna(subset=["E", "od550aer", "abs550aer", "om", "MAC", "tau", "precip_x", "AE"])
        for _, t in full.iterrows():
            mdl = train(g.loc[g["model"] != t["model"]])
            o = dict(AOD=t["od550aer"], AAOD=t["abs550aer"], om=t["om"], AE=t["AE"], precip=t["precip_x"])
            c = apply(mdl, o)
            others = g.loc[g["model"] != t["model"]]
            rows.append(dict(season=season, region=region, model=t["model"],
                             err_E_U=np.log(c["E_U"] / t["E"]), err_tau_U=np.log(c["tau_U"] / t["tau"]),
                             err_E_Z=np.log(c["E_Z"] / t["E"]), err_tau_Z=np.log(c["tau_Z"] / t["tau"]),
                             err_MAC=np.log(c["MAC"] / t["MAC"]),
                             prior_E=np.log(others["E"].median() / t["E"]),
                             prior_tau=np.log(others["tau"].median() / t["tau"]),
                             prior_MAC=np.log(others["MAC"].median() / t["MAC"])))
    return pd.DataFrame(rows)


def transfer(S: pd.DataFrame) -> pd.DataFrame:
    """AeroCom-trained routes applied to every PPE member as truth (structural transfer)."""
    rows = []
    for (season, region), g in S.loc[S["region"].isin(SRC)].groupby(["season", "region"]):
        mdl = train(g.loc[g["ppe_id"] == "AeroCom"])
        for pid in fb.PPES:
            p = g.loc[g["ppe_id"] == pid].dropna(subset=["E", "od550aer", "abs550aer", "om", "MAC", "tau"])
            if p.empty:
                continue
            o = dict(AOD=p["od550aer"].to_numpy(), AAOD=p["abs550aer"].to_numpy(), om=p["om"].to_numpy(),
                     AE=p["AE"].to_numpy(), precip=p["precip_x"].to_numpy())
            mac = mdl["k"] * o["om"]
            e_u = np.exp(mdl["a"] + mdl["b"] * np.log(o["AOD"]))
            tau_u = o["AAOD"] / (mac * e_u * 1e3) / 86400.0
            t = mdl["tau"]
            inv = t["A"] + t["alpha"] * o["precip"] + t["beta"] * o["AE"]
            tau_z = np.where(inv > 0, 1 / inv, np.nan)
            e_z = o["AAOD"] / (mac * tau_z * 86400.0 * 1e3)
            for name, est, true in (("E_U", e_u, p["E"]), ("tau_U", tau_u, p["tau"]), ("E_Z", e_z, p["E"]),
                                    ("tau_Z", tau_z, p["tau"]), ("MAC", mac, p["MAC"])):
                err = np.log(est / true.to_numpy())
                rows.append(dict(season=season, region=region, ppe_id=pid, quantity=name,
                                 median_err=float(np.nanmedian(err)), mad=float(np.nanmedian(np.abs(err))),
                                 r=float(pd.Series(np.log(est)).corr(pd.Series(np.log(true.to_numpy()))))))
    return pd.DataFrame(rows)


def attribution(S: pd.DataFrame, O: pd.DataFrame) -> pd.DataFrame:
    """Per model: ln(AAOD_m / AAOD_0) = dE + dtau + dMAC (route U, exact closure)."""
    rows = []
    for (season, region), g in S.loc[S["region"].isin(SRC)].groupby(["season", "region"]):
        mdl = train(g.loc[g["ppe_id"] == "AeroCom"])
        for pid in SETS:
            ob = O.loc[(O["season"] == season) & (O["region"] == region) & (O["ppe_id"] == pid)]
            if ob.empty:
                continue
            ob = ob.iloc[0]
            c = apply(mdl, dict(AOD=ob["AOD"], AAOD=ob["AAOD"], om=ob["om"], AE=ob["AE"], precip=ob["precip"]))
            for _, m in g.loc[g["ppe_id"] == pid].iterrows():
                rec = dict(season=season, region=region, ppe_id=pid, model=m["model"], obs=ob["obs"],
                           dAAOD=np.log(m["abs550aer"] / ob["AAOD"]),
                           dAOD=np.log(m["od550aer"] / ob["AOD"]), dOM=np.log(m["om"] / ob["om"]),
                           dE=np.log(m["E"] / c["E_U"]), dtau=np.log(m["tau"] / c["tau_U"]),
                           dMAC=np.log(m["MAC"] / c["MAC"]),
                           dE_Z=np.log(m["E"] / c["E_Z"]), dtau_Z=np.log(m["tau"] / c["tau_Z"]),
                           E_hat=c["E_U"], tau_hat=c["tau_U"], MAC_hat=c["MAC"], tau_hat_Z=c["tau_Z"],
                           E_hat_Z=c["E_Z"])
                rows.append(rec)
    return pd.DataFrame(rows)


def outflow_meta(S: pd.DataFrame, O: pd.DataFrame) -> pd.DataFrame:
    """Notebook meta-model: AAOD_out = c1 (E tau MAC) + c2 (E tau) + c3 MAC + c4, African source values."""
    rows = []
    for season, g in S.loc[S["ppe_id"] == "AeroCom"].groupby("season"):
        src = g.loc[g["region"] == "africa", ["model", "E", "tau", "MAC"]]
        out = g.loc[g["region"] == "outflow_af", ["model", "abs550aer"]].rename(columns={"abs550aer": "AAOD_out"})
        meta = src.merge(out, on="model").replace([np.inf, -np.inf], np.nan).dropna()
        if len(meta) < 6:
            continue
        et = meta["E"] * 1e3 * 86400 * meta["tau"]
        X = np.column_stack([et * meta["MAC"], et, meta["MAC"], np.ones(len(meta))])
        y = meta["AAOD_out"].to_numpy()
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        r2 = 1 - np.sum((y - X @ coef) ** 2) / np.sum((y - y.mean()) ** 2)
        mdl = train(g.loc[g["region"] == "africa"])
        ob = O.loc[(O["season"] == season) & (O["ppe_id"] == "AeroCom")].set_index("region")
        c = apply(mdl, dict(AOD=ob.loc["africa", "AOD"], AAOD=ob.loc["africa", "AAOD"], om=ob.loc["africa", "om"],
                            AE=ob.loc["africa", "AE"], precip=ob.loc["africa", "precip"]))
        et_c = c["E_U"] * 1e3 * 86400 * c["tau_U"]
        pred = coef @ np.array([et_c * c["MAC"], et_c, c["MAC"], 1.0])
        rows.append(dict(season=season, n=len(meta), r2_meta=r2, AAOD_out_pred=pred,
                         AAOD_out_obs=ob.loc["outflow_af", "AAOD"], AAOD_out_model_median=meta["AAOD_out"].median()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def fig_relations(S, O, numbers):
    panels = [("E", "od550aer", "E$_{BC+OA}$ [kg m⁻² s⁻¹]", "AOD₅₅₀ (total)", False, "AOD"),
              ("AOD_BB", "od550aer", "AOD$_{BC+OA}$", "AOD₅₅₀ (total)", False, "AOD"),
              ("om", "MAC", "1 − SSA", "MAC = AAOD / (BC+OA) [m² g⁻¹]", True, "om"),
              ("precip_x", "inv_tau", "precipitation [mm d⁻¹]", "1/τ$_{BC+OA}$ [d⁻¹] (source)", False, "precip")]
    fig, axes = plt.subplots(len(SRC), len(panels), figsize=(20, 9.5), constrained_layout=True)
    for i, region in enumerate(SRC):
        for j, (x, y, xl, yl, origin, ocol) in enumerate(panels):
            ax = axes[i, j]
            txt = []
            for pid in SETS:
                g = S.loc[(S["season"] == "optimised") & (S["ppe_id"] == pid) & (S["region"] == region)]
                g = g[[x, y, "model"]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(g) < 3:
                    continue
                st = fb._style(pid)
                if pid == "AeroCom":
                    old = S.loc[(S["season"] == "pipeline") & (S["ppe_id"] == pid) & (S["region"] == region)]
                    ax.scatter(old[x], old[y], s=22, marker="D", facecolors="none", edgecolors="#aaa", lw=0.8, zorder=3)
                    ax.scatter(g[x], g[y], **pp.AEROCOM_STYLE)
                    for _, r in g.iterrows():
                        k = numbers.get(r["model"])
                        if k:
                            ax.annotate(str(k), (r[x], r[y]), xytext=(3, 2), textcoords="offset points",
                                        fontsize=6.5, color="dodgerblue", fontweight="bold")
                else:
                    ax.scatter(g[x], g[y], s=4, color=st["color"], alpha=0.25, lw=0)
                s = fit(g[x], g[y], origin)
                if np.isfinite(s["slope"]):
                    xs = np.linspace(0 if origin else g[x].min(), g[x].max(), 20)
                    ax.plot(xs, s["slope"] * xs + (0 if origin else s["intercept"]), color=st["color"],
                            lw=2 if pid == "AeroCom" else 1.2, ls="--" if pid == "AeroCom" else "-")
                    s0 = fit(S.loc[(S["season"] == "pipeline") & (S["ppe_id"] == pid) & (S["region"] == region), x],
                             S.loc[(S["season"] == "pipeline") & (S["ppe_id"] == pid) & (S["region"] == region), y],
                             origin)
                    txt.append((f"{pp.SHORT_LABEL.get(pid, 'AeroCom')}: "
                                f"r={s['r']:.2f} R²={s['r2']:.2f} (old r={s0['r']:.2f}) n={s['n']}", st["color"]))
            for pid in SETS:
                ob = O.loc[(O["season"] == "optimised") & (O["ppe_id"] == pid) & (O["region"] == region)]
                if not ob.empty and ocol in ob and np.isfinite(ob[ocol].iloc[0]):
                    name = ob["obs"].iloc[0]
                    v = ob[ocol].iloc[0]
                    if ocol == "AOD":
                        ax.axhline(v, color=fb.OBS_COLOR[name], ls=":", lw=1.2)
                    else:
                        ax.axvline(v, color=fb.OBS_COLOR[name], ls=":", lw=1.2)
            for k, (t, c) in enumerate(txt):
                ax.text(0.02, 0.98 - 0.075 * k, t, transform=ax.transAxes, fontsize=7, color=c, va="top",
                        bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
            ax.set_xlabel(xl)
            ax.set_ylabel((f"{region} ({SEASON_TAG['optimised'].split(' / ')[SRC.index(region)]})\n" if j == 0 else "") + yl)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("FC7  Relations for the constraint, optimised season (africa JAS, amazon ASO). "
                 "Grey diamonds: AeroCom in the pipeline season; dotted: SPEXone (orange) / POLDER (purple) "
                 "in the same months and years", fontsize=11)
    return fig


def fig_loo(L, T):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), constrained_layout=True)
    qs = [("E", "err_E_U", "E: route U (AOD)"), ("E", "err_E_Z", "E: route Z (residual)"),
          ("tau", "err_tau_U", "τ: route U (residual)"), ("tau", "err_tau_Z", "τ: route Z (Pr, AE)"),
          ("MAC", "err_MAC", "MAC (1 − SSA)")]
    for ax, region in zip(axes, SRC):
        pos, data, labels, colors = [], [], [], []
        x = 0
        for q, col, lab in qs:
            for season, c in (("pipeline", "#b4b4b4"), ("optimised", "#257de0")):
                v = L.loc[(L["region"] == region) & (L["season"] == season), col].dropna()
                data.append(np.abs(v.to_numpy()))
                pos.append(x)
                colors.append(c)
                x += 0.8
            prior = L.loc[(L["region"] == region) & (L["season"] == "optimised"), f"prior_{q}"].dropna()
            data.append(np.abs(prior.to_numpy()))
            pos.append(x)
            colors.append("#f2a600")
            labels.append((x - 0.8, lab))
            x += 1.6
        bp = ax.boxplot(data, positions=pos, widths=0.65, showfliers=False, patch_artist=True, whis=(10, 90))
        for p_, c in zip(bp["boxes"], colors):
            p_.set_facecolor(c)
            p_.set_alpha(0.7)
        for med in bp["medians"]:
            med.set_color("k")
        ax.set_xticks([p for p, _ in labels], [l for _, l in labels], fontsize=8)
        ax.set_ylabel("|ln(estimate / truth)|  (0.2 ≈ 20 %)")
        ax.set_title(f"{region}: AeroCom leave-one-model-out", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    h = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.7) for c in ("#b4b4b4", "#257de0", "#f2a600")]
    fig.legend(h, ["pipeline season", "optimised season", "no constraint (median of other models)"],
               loc="outside upper right", frameon=False, fontsize=8)
    fig.suptitle("FC8  How well do the routes recover E, τ, MAC of a model they did not see? "
                 "(box 10–25–50–75–90 %)", fontsize=11)
    return fig


def fig_attr(A, numbers):
    a = A.loc[(A["ppe_id"] == "AeroCom") & (A["season"] == "optimised")]
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), constrained_layout=True)
    for ax, region in zip(axes, SRC):
        g = a.loc[a["region"] == region].dropna(subset=["dE", "dtau", "dMAC"]).sort_values("dAAOD")
        x = np.arange(len(g))
        w = 0.27
        ax.bar(x - w, g["dE"], w, color="#257de0", label="ln E_m / Ê  (AOD)")
        ax.bar(x, g["dtau"], w, color="#f2a600", label="ln τ_m / τ̂  (SSA split)")
        ax.bar(x + w, g["dMAC"], w, color="#00b894", label="ln MAC_m / MAĈ  (1 − SSA)")
        ax.plot(x, g["dAAOD"], "kD", ms=5, label="ln AAOD_m / AAOD_obs (= sum)")
        ax.axhline(0, color="#666", lw=0.8)
        ax.set_xticks(x, [str(numbers.get(m, m)) for m in g["model"]], fontsize=8)
        ax.set_ylabel(f"{region}\nlog error")
        ax.spines[["top", "right"]].set_visible(False)
        r = g.iloc[0]
        ax.set_title(f"{region} ({SEASON_TAG['optimised'].split(' / ')[SRC.index(region)]} 2010, POLDER): "
                     f"Ê = {r['E_hat']:.2e} kg m⁻² s⁻¹, τ̂ = {r['tau_hat']:.1f} d (route Z τ̂ = {r['tau_hat_Z']:.1f} d), "
                     f"MAĈ = {r['MAC_hat']:.2f} m² g⁻¹", fontsize=9.5, loc="left")
    axes[0].legend(fontsize=8, frameon=False, ncol=4, loc="upper left")
    axes[-1].set_xlabel("AeroCom model number (key: figure book); sorted by AAOD error")
    fig.suptitle("FC9  AeroCom AAOD error split per model (route U: E from AOD, MAC from 1 − SSA, τ from the "
                 "SSA split; source regions)", fontsize=11)
    return fig


# ---------------------------------------------------------------------------
# [2026-11-30] combined chain (user, 2026-11-30): AAOD route for E, rBC route, AOD split
# ---------------------------------------------------------------------------
K_OA_OC = 1.7               # fresh BB OA/OC (Zhong et al. 2023, field range 1.5-1.9)
K_OA_OC_RANGE = (1.5, 1.9)


def brown_rbc(ssa, k=K_OA_OC):
    """Ambient rBC = BC/(BC+OA) from SSA via Brown et al. (2021): SSA = 0.969 - 0.779 BC/(BC+OC)."""
    x = np.clip((fcc.BROWN_A - np.asarray(ssa, float)) / fcc.BROWN_B, 0.0, 1.0)
    return x / (x + (1.0 - x) * k)


def train_chain(g: pd.DataFrame) -> dict:
    d = g.replace([np.inf, -np.inf], np.nan)
    return dict(
        k=fit(d["om"], d["MAC"], origin=True)["slope"],              # F1: MAC = k (1 - SSA)
        tau=plane(d),                                                # F2: 1/tau = A + a Pr + b AE
        ssa_rbc=fit(d["SSA"], d["rBC_a"]),                           # modelled SSA -> ambient rBC
        rbc_ae=fit(d["rBC_a"], d["rBC_e"]),                          # ambient -> emitted rBC (Zhong S20B)
        mac_rbc=fit(d["rBC_a"], d["MAC"]),                           # MAC from ambient rBC
        aodbb_e=fit(d["E"], d["AOD_BB"]),                            # AOD_BC+OA from E (linear)
        mec_ae=fit(d["AE"], d["MEC_BB"]),                            # MEC_BC+OA from AE
    )


def apply_chain(t: dict, o: dict, rbc_from="brown", k_oaoc=K_OA_OC) -> dict:
    """o: AOD, AAOD, SSA, AE, precip (scalars or arrays)."""
    om = 1.0 - np.asarray(o["SSA"], float)
    mac = t["k"] * om
    tp = t["tau"]
    inv = tp["A"] + tp["alpha"] * np.asarray(o["precip"], float) + tp["beta"] * np.asarray(o["AE"], float)
    tau = np.where(inv > 0, 1.0 / np.where(inv > 0, inv, 1.0), np.nan)
    e = np.asarray(o["AAOD"], float) / (mac * tau * 86400.0 * 1e3)
    if rbc_from == "brown":
        rbc_a = brown_rbc(o["SSA"], k_oaoc)
    else:
        rbc_a = t["ssa_rbc"]["intercept"] + t["ssa_rbc"]["slope"] * np.asarray(o["SSA"], float)
    rbc_e = np.clip(t["rbc_ae"]["intercept"] + t["rbc_ae"]["slope"] * rbc_a, 0.0, 1.0)
    mec = t["mec_ae"]["intercept"] + t["mec_ae"]["slope"] * np.asarray(o["AE"], float)
    aod_bb_lin = t["aodbb_e"]["intercept"] + t["aodbb_e"]["slope"] * e
    aod_bb_phys = mec * e * 1e3 * tau * 86400.0
    aod = np.asarray(o["AOD"], float)
    return dict(MAC=mac, tau=tau, E=e, rBC_a=rbc_a, rBC_e=rbc_e, E_BC=e * rbc_e, E_OA=e * (1 - rbc_e),
                MAC_rbc=t["mac_rbc"]["intercept"] + t["mac_rbc"]["slope"] * rbc_a,
                AOD_BB_lin=aod_bb_lin, AOD_rest_lin=aod - aod_bb_lin,
                AOD_BB_phys=aod_bb_phys, AOD_rest_phys=aod - aod_bb_phys)


def _ln(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.where((a > 0) & (b > 0), np.log(np.where(a > 0, a, 1) / np.where(b > 0, b, 1)), np.nan)


def loo_chain(S: pd.DataFrame) -> pd.DataFrame:
    """Each AeroCom model as truth; chain trained on the others. The rBC step uses the modelled
    SSA -> rBC relation (as Zhong 2023 fig. S21) and, separately, Brown's in-situ relation."""
    rows = []
    a = S.loc[(S["ppe_id"] == "AeroCom") & S["region"].isin(SRC)]
    need = ["E", "abs550aer", "od550aer", "SSA", "MAC", "tau", "precip_x", "AE", "rBC_a", "rBC_e", "AOD_BB"]
    for (season, region), g in a.groupby(["season", "region"]):
        g = g.replace([np.inf, -np.inf], np.nan)
        for _, t in g.dropna(subset=need).iterrows():
            others = g.loc[g["model"] != t["model"]]
            tr = train_chain(others)
            o = dict(AOD=t["od550aer"], AAOD=t["abs550aer"], SSA=t["SSA"], AE=t["AE"], precip=t["precip_x"])
            cm, cb = apply_chain(tr, o, "model"), apply_chain(tr, o, "brown")
            rest = t["od550aer"] - t["AOD_BB"]
            rows.append(dict(
                season=season, region=region, model=t["model"],
                E=float(_ln(cm["E"], t["E"])), tau=float(_ln(cm["tau"], t["tau"])), MAC=float(_ln(cm["MAC"], t["MAC"])),
                MAC_rbc=float(_ln(cm["MAC_rbc"], t["MAC"])),
                E_BC=float(_ln(cm["E_BC"], t["emibc"])), E_OA=float(_ln(cm["E_OA"], t["emioa"])),
                E_BC_brown=float(_ln(cb["E_BC"], t["emibc"])), E_OA_brown=float(_ln(cb["E_OA"], t["emioa"])),
                AOD_BB_lin=float(_ln(cm["AOD_BB_lin"], t["AOD_BB"])), AOD_BB_phys=float(_ln(cm["AOD_BB_phys"], t["AOD_BB"])),
                AOD_rest_lin=float(cm["AOD_rest_lin"] - rest), AOD_rest_phys=float(cm["AOD_rest_phys"] - rest),
                prior_E=float(_ln(others["E"].median(), t["E"])), prior_tau=float(_ln(others["tau"].median(), t["tau"])),
                prior_MAC=float(_ln(others["MAC"].median(), t["MAC"])),
                prior_E_BC=float(_ln(others["emibc"].median(), t["emibc"])),
                prior_E_OA=float(_ln(others["emioa"].median(), t["emioa"])),
                prior_AOD_BB=float(_ln(others["AOD_BB"].median(), t["AOD_BB"])),
                prior_AOD_rest=float(others["AOD_rest"].median() - rest)))
    return pd.DataFrame(rows)


def attribution_chain(S: pd.DataFrame, O: pd.DataFrame) -> pd.DataFrame:
    """Per model and observation set (same months / years):
    ln(AAOD_m / AAOD_0) = dE + dtau + dMAC  (exact: E^ tau^ MAC^ = AAOD_0)
    AOD_m - AOD_0 = (AOD_BB,m - AOD_BB^) + (AOD_rest,m - AOD_rest^)
    dE_BC, dE_OA from the Brown rBC route (k = 1.7; k = 1.5 / 1.9 as sensitivity)."""
    rows = []
    for (season, region), g in S.loc[S["region"].isin(SRC)].groupby(["season", "region"]):
        tr = train_chain(g.loc[g["ppe_id"] == "AeroCom"])
        for pid in SETS:
            ob = O.loc[(O["season"] == season) & (O["region"] == region) & (O["ppe_id"] == pid)]
            if ob.empty:
                continue
            ob = ob.iloc[0]
            o = dict(AOD=ob["AOD"], AAOD=ob["AAOD"], SSA=ob["SSA"], AE=ob["AE"], precip=ob["precip"])
            c = apply_chain(tr, o, "brown")
            lo, hi = (apply_chain(tr, o, "brown", k) for k in K_OA_OC_RANGE)
            for _, m in g.loc[g["ppe_id"] == pid].iterrows():
                rows.append(dict(
                    season=season, region=region, ppe_id=pid, model=m["model"], obs=ob["obs"],
                    dAAOD=float(_ln(m["abs550aer"], ob["AAOD"])), dE=float(_ln(m["E"], c["E"])),
                    dtau=float(_ln(m["tau"], c["tau"])), dMAC=float(_ln(m["MAC"], c["MAC"])),
                    dE_BC=float(_ln(m["emibc"], c["E_BC"])), dE_OA=float(_ln(m["emioa"], c["E_OA"])),
                    dE_BC_k15=float(_ln(m["emibc"], lo["E_BC"])), dE_BC_k19=float(_ln(m["emibc"], hi["E_BC"])),
                    dAOD=m["od550aer"] - ob["AOD"], dAOD_BB=m["AOD_BB"] - float(c["AOD_BB_lin"]),
                    dAOD_rest=m["AOD_rest"] - float(c["AOD_rest_lin"]),
                    dAOD_BB_phys=m["AOD_BB"] - float(c["AOD_BB_phys"]),
                    dAOD_rest_phys=m["AOD_rest"] - float(c["AOD_rest_phys"]),
                    E_hat=float(c["E"]), tau_hat=float(c["tau"]), MAC_hat=float(c["MAC"]),
                    rBC_a_hat=float(c["rBC_a"]), rBC_e_hat=float(c["rBC_e"]), rBC_a_model=m["rBC_a"],
                    E_BC_hat=float(c["E_BC"]), E_OA_hat=float(c["E_OA"]), MAC_rbc_hat=float(c["MAC_rbc"]),
                    AOD_BB_hat=float(c["AOD_BB_lin"]), AOD_rest_hat=float(c["AOD_rest_lin"]),
                    AOD_BB_hat_phys=float(c["AOD_BB_phys"]), AOD_obs=ob["AOD"]))
    return pd.DataFrame(rows)


def fig_chain(C: pd.DataFrame, numbers):
    a = C.loc[(C["ppe_id"] == "AeroCom") & (C["season"] == "optimised")]
    fig, axes = plt.subplots(2, 2, figsize=(19, 9.5), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=(1.25, 1)))
    for i, region in enumerate(SRC):
        g = a.loc[a["region"] == region].dropna(subset=["dE", "dtau", "dMAC"]).sort_values("dAAOD")
        x = np.arange(len(g))
        ax = axes[i, 0]
        w = 0.27
        ax.bar(x - w, g["dE"], w, color="#257de0", label="E (AAOD / (MAC·τ))")
        ax.bar(x, g["dtau"], w, color="#f2a600", label="τ (Pr, AE)")
        ax.bar(x + w, g["dMAC"], w, color="#00b894", label="MAC (1 − SSA)")
        ax.plot(x, g["dAAOD"], "kD", ms=5, label="AAOD (= sum)")
        ax.plot(x - w, g["dE_BC"], "v", color="#0e3d7e", ms=5, label="E_BC (Brown rBC)")
        ax.plot(x - w, g["dE_OA"], "^", color="#ee7fac", ms=5, label="E_OA (Brown rBC)")
        ax.axhline(0, color="#666", lw=0.8)
        ax.set_xticks(x, [str(numbers.get(mm, mm)) for mm in g["model"]], fontsize=8)
        ax.set_ylabel(f"{region}\nln(model / constrained)")
        r = g.iloc[0]
        ax.set_title(f"{region}: Ê = {r['E_hat']:.2e} kg m⁻² s⁻¹, τ̂ = {r['tau_hat']:.1f} d, MAĈ = {r['MAC_hat']:.2f} "
                     f"m² g⁻¹, rBC (Brown, OA/OC 1.7) ambient {r['rBC_a_hat']:.3f} → emitted {r['rBC_e_hat']:.3f}",
                     fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax2 = axes[i, 1]
        g2 = g.sort_values("dAOD")
        x2 = np.arange(len(g2))
        ax2.bar(x2 - 0.2, g2["dAOD_BB"], 0.38, color="#f47230", label="AOD$_{BC+OA}$ − AÔD$_{BC+OA}$(Ê)")
        ax2.bar(x2 + 0.2, g2["dAOD_rest"], 0.38, color="#b4b4b4", label="AOD$_{rest}$ − AÔD$_{rest}$")
        ax2.plot(x2, g2["dAOD"], "kD", ms=5, label="AOD − AOD$_{obs}$ (= sum)")
        ax2.axhline(0, color="#666", lw=0.8)
        ax2.set_xticks(x2, [str(numbers.get(mm, mm)) for mm in g2["model"]], fontsize=8)
        r2 = g2.iloc[0]
        ax2.set_title(f"AOD$_{{obs}}$ = {r2['AOD_obs']:.2f} = AÔD$_{{BC+OA}}$ {r2['AOD_BB_hat']:.2f} + "
                      f"AÔD$_{{rest}}$ {r2['AOD_rest_hat']:.2f}", fontsize=9, loc="left")
        ax2.set_ylabel("AOD₅₅₀ error (absolute)")
        ax2.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=7.5, frameon=False, ncol=3, loc="lower right")
    axes[0, 1].legend(fontsize=7.5, frameon=False, loc="lower right")
    axes[-1, 0].set_xlabel("AeroCom model number, sorted by AAOD error")
    axes[-1, 1].set_xlabel("AeroCom model number, sorted by AOD error")
    fig.suptitle("FC10  Combined AAOD + AOD constraint, AeroCom vs POLDER 2010 (africa JAS, amazon ASO): "
                 "E from AAOD, MAC and τ; BC/OA split by Brown rBC; AOD split into BC+OA (from Ê) and rest",
                 fontsize=11)
    return fig


def fig_loo_chain(Lc: pd.DataFrame):
    qs = [("E", "prior_E", "E"), ("tau", "prior_tau", "τ"), ("MAC", "prior_MAC", "MAC (1−SSA)"),
          ("MAC_rbc", "prior_MAC", "MAC (rBC)"), ("E_BC", "prior_E_BC", "E_BC (model rBC)"),
          ("E_BC_brown", "prior_E_BC", "E_BC (Brown)"), ("E_OA", "prior_E_OA", "E_OA (model rBC)"),
          ("E_OA_brown", "prior_E_OA", "E_OA (Brown)"), ("AOD_BB_lin", "prior_AOD_BB", "AOD_BC+OA (Ê, linear)"),
          ("AOD_BB_phys", "prior_AOD_BB", "AOD_BC+OA (Ê τ̂ MEC(AE))")]
    fig, axes = plt.subplots(1, 2, figsize=(18, 5.5), constrained_layout=True, sharey=True)
    lo = Lc.loc[Lc["season"] == "optimised"]
    for ax, region in zip(axes, SRC):
        g = lo.loc[lo["region"] == region]
        data, pos, col, ticks = [], [], [], []
        x = 0.0
        for q, pr, lab in qs:
            data += [np.abs(g[q].dropna()), np.abs(g[pr].dropna())]
            pos += [x, x + 0.7]
            col += ["#257de0", "#f2a600"]
            ticks.append((x + 0.35, lab))
            x += 2.0
        bp = ax.boxplot(data, positions=pos, widths=0.6, showfliers=False, patch_artist=True, whis=(10, 90))
        for p_, c in zip(bp["boxes"], col):
            p_.set_facecolor(c)
            p_.set_alpha(0.7)
        for med in bp["medians"]:
            med.set_color("k")
        ax.set_xticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=8, rotation=30, ha="right")
        ax.set_title(f"{region} (optimised season): leave-one-model-out, AeroCom", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("|ln(estimate / truth)|")
    h = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.7) for c in ("#257de0", "#f2a600")]
    fig.legend(h, ["constrained", "no constraint (median of other models)"], loc="outside upper right",
               frameon=False, fontsize=8)
    fig.suptitle("FC11  Combined chain: recovery of E, τ, MAC, BC / OA emission and AOD$_{BC+OA}$ for an unseen model",
                 fontsize=11)
    return fig


def main():
    m = fcc.load_monthly()
    om = pd.read_parquet(cfg.REGIONAL_DIR / "obs_monthly.parquet")
    S = pd.concat([season_frame(m, s) for s in SEASONS], ignore_index=True)
    O = pd.concat([obs_season(om, s) for s in SEASONS], ignore_index=True)
    rel = relation_table(S)
    L = loo(S)
    T = transfer(S)
    A = attribution(S, O)
    M = outflow_meta(S, O)
    Lc = loo_chain(S)          # [2026-11-30] combined chain
    C = attribution_chain(S, O)
    Lc.to_csv(OUT / "constraint_chain_loo.csv", index=False)
    C.to_csv(OUT / "constraint_chain_attribution.csv", index=False)
    for name, t in (("constraint_obs_seasons", O), ("constraint_relations", rel), ("constraint_loo_aerocom", L),
                    ("constraint_transfer_ppe", T), ("constraint_attribution", A), ("constraint_outflow_meta", M)):
        t.to_csv(OUT / f"{name}.csv", index=False)
    numbers = {mm: i + 1 for i, mm in enumerate(sorted(S.loc[S["ppe_id"] == "AeroCom", "model"].unique()))}
    pd.Series(numbers).rename("number").to_csv(OUT / "constraint_aerocom_numbers.csv")
    for name, fig in (("FC7_constraint_relations", fig_relations(S, O, numbers)),
                      ("FC8_constraint_loo", fig_loo(L, T)), ("FC9_aaod_error_split", fig_attr(A, numbers)),
                      ("FC10_combined_chain", fig_chain(C, numbers)), ("FC11_combined_chain_loo", fig_loo_chain(Lc))):
        fig.savefig(OUT / f"{name}.png", dpi=150)
        plt.close(fig)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(O[["season", "ppe_id", "region", "obs", "months", "n_retrievals", "AOD", "AAOD", "SSA", "AE", "precip"]]
          .round(3).to_string(index=False))
    cols = ["season", "ppe_id", "region", "r[AOD~E]", "R2[AOD~E]", "r[lnAOD~lnE]", "r[AOD~AOD_BB]", "R2[AOD~AOD_BB]",
            "r[AOD_BB~E]", "r[AAOD~E]", "r[MAC~1-SSA(origin)]", "R2[MAC~1-SSA(origin)]", "r[MAC_total~1-SSA(origin)]",
            "R2[1/tau~Pr+AE]", "n[AOD~E]"]
    print(rel.loc[rel["region"].isin(SRC + ["outflow_af"]), cols].round(2).to_string(index=False))
    print(L.groupby(["season", "region"])[[c for c in L if c.startswith(("err", "prior"))]]
          .agg(lambda v: np.nanmedian(np.abs(v))).round(2).to_string())
    print(T.pivot_table(index=["season", "region", "ppe_id"], columns="quantity", values="mad").round(2).to_string())
    print(M.round(3).to_string(index=False))
    a = A.loc[A["ppe_id"] == "AeroCom"]
    print(a.groupby(["season", "region"])[["dAAOD", "dE", "dtau", "dMAC", "dE_Z", "dtau_Z"]]
          .agg(lambda v: np.nanmedian(np.abs(v))).round(2).to_string())
    print(a.groupby(["season", "region"])[["E_hat", "tau_hat", "MAC_hat", "tau_hat_Z"]].first().to_string())





def summary_chain():
    """Print the combined-chain numbers (called from __main__ after main)."""
    Lc = pd.read_csv(OUT / "constraint_chain_loo.csv")
    C = pd.read_csv(OUT / "constraint_chain_attribution.csv")
    num = [c for c in Lc.columns if c not in ("season", "region", "model")]
    print(Lc.groupby(["season", "region"])[num].agg(lambda v: np.nanmedian(np.abs(v))).round(2).T.to_string())
    a = C.loc[C["ppe_id"] == "AeroCom"]
    print(a.groupby(["season", "region"])[["E_hat", "tau_hat", "MAC_hat", "rBC_a_hat", "rBC_e_hat", "E_BC_hat",
                                           "E_OA_hat", "MAC_rbc_hat", "AOD_obs", "AOD_BB_hat", "AOD_rest_hat",
                                           "AOD_BB_hat_phys"]].first().T.to_string())
    print(C.groupby(["season", "ppe_id", "region"])[["dAAOD", "dE", "dtau", "dMAC", "dE_BC", "dE_OA", "dAOD",
                                                     "dAOD_BB", "dAOD_rest", "rBC_a_model"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
    summary_chain()
