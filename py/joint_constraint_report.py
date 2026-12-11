#!/usr/bin/env python
"""[2026-12-01] Report for the joint fire constraint: outflow validation, AOD split vs Zhong et al.
(2022, Nat. Commun.), lifetime diagnostics, the constraint applied to the PPEs, and the PDF
figure/fire_constraint/AEROCOM_PPE_BB.pdf (with the comparison tables and the critical notes).

Needs the outputs of py/fire_constraint_check.py and py/joint_constraint.py.
Run:  PYTHONPATH=py:. .venv-1/bin/python py/joint_constraint_report.py   (~1 min)
"""
from __future__ import annotations

import json
import textwrap
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

import PPE_set as cfg  # noqa: E402
import figure_book as fb  # noqa: E402
import fire_constraint_check as fcc  # noqa: E402
import joint_constraint as jc  # noqa: E402
import ppe_plots as pp  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = jc.OUT_FIRE
PDF = OUT / "AEROCOM_PPE_BB.pdf"
NB_EXEC = cfg.PROJECT_ROOT / "notebooks" / "AAOD_error_attribution.ipynb"
# Zhong et al. 2022 Nat. Commun. Fig. 5 (read from the figure, approximate): African outflow AOD
Z22_OUTFLOW = {"Default median": 0.33, "EC median": 0.58, "MFC": 0.48, "POLDER median": 0.43}
Z22_R_POOLED = {"MEC (5 regions pooled)": 0.72, "1/τ (5 regions pooled)": 0.78}   # Fig. 2c, d (text)
Z23_R2_MAC = {"africa": 0.62, "amazon": 0.73}                                    # Sci. Adv. Fig. 2 (text)


# ---------------------------------------------------------------------------
def outflow_validation(m, om, obs_reg, R):
    """Zhong 2022 Eq. 6 meta-model (and its AAOD form, Zhong 2023 Text S2), African source predictors."""
    rows, pred = [], []
    seasons = {"pipeline": {"africa": (6, 7, 8, 9), "outflow_af": (6, 7, 8, 9)},
               "optimised": {"africa": (7, 8, 9), "outflow_af": (7, 8, 9)}}
    for season, months in seasons.items():
        S = jc.season_means(m, months, "fire", season)
        a = S.loc[S["ppe_id"] == "AeroCom"]
        src = a.loc[a["region"] == "africa", ["model", "E", "tau", "MAC", "MEC", "od550aer", "abs550aer"]]
        out = a.loc[a["region"] == "outflow_af", ["model", "od550aer", "abs550aer"]].rename(
            columns={"od550aer": "AOD_out", "abs550aer": "AAOD_out"})
        meta = src.merge(out, on="model").replace([np.inf, -np.inf], np.nan).dropna()
        if season == "pipeline":
            O = jc.obs_homogenised(obs_reg, ["africa", "outflow_af"])
            C = R["Ah"]
        else:
            O = jc.obs_means(om, months, season)
            C = R["A"]
        O = O.loc[O["ppe_id"] == "AeroCom"].set_index("region")
        c = C.loc[(C["ppe_id"] == "AeroCom") & (C["region"] == "africa") & (C["season"] == season)].iloc[0]
        for target, X, Xc in (("AAOD", "MAC", c["MAC_c"]), ("AOD", "MEC", c["MEC_c"])):
            y = meta[f"{target}_out"].to_numpy()
            et = (meta["E"] * 1e3 * 86400 * meta["tau"]).to_numpy()
            Xm = meta[X].to_numpy()
            D = np.column_stack([et * Xm, et, Xm, np.ones(len(meta))])
            coef, *_ = np.linalg.lstsq(D, y, rcond=None)
            fit = D @ coef
            r2 = 1 - np.sum((y - fit) ** 2) / np.sum((y - y.mean()) ** 2)
            ysrc_m = meta["abs550aer" if target == "AAOD" else "od550aer"].to_numpy()
            ysrc_o = O.loc["africa", target]
            e_ec = meta["E"].to_numpy() * ysrc_o / ysrc_m
            et_ec = e_ec * 1e3 * 86400 * meta["tau"].to_numpy()
            ec = np.column_stack([et_ec * Xm, et_ec, Xm, np.ones(len(meta))]) @ coef
            et_c = c["E_c"] * 1e3 * 86400 * c["tau_c"]
            mfc = float(np.array([et_c * Xc, et_c, Xc, 1.0]) @ coef)
            rows.append(dict(season=season, target=target, n=len(meta), r2_meta=r2, obs_out=O.loc["outflow_af", target],
                             obs_kind="homogenised" if season == "pipeline" else "raw", default_median=np.median(y),
                             EC_median=np.median(ec), MFC=mfc, coef=json.dumps([float(v) for v in coef])))
            for mdl, yd, yf, ye in zip(meta["model"], y, fit, ec):
                pred.append(dict(season=season, target=target, model=mdl, default=yd, meta_fit=yf, EC=ye, MFC=mfc,
                                 obs=O.loc["outflow_af", target]))
    return pd.DataFrame(rows), pd.DataFrame(pred)


def fig_outflow(V, P):
    fig, axes = plt.subplots(2, 2, figsize=(22, 10))
    for i, season in enumerate(("pipeline", "optimised")):
        for j, target in enumerate(("AOD", "AAOD")):
            ax = axes[i, j]
            p = P.loc[(P["season"] == season) & (P["target"] == target)].sort_values("model")
            v = V.loc[(V["season"] == season) & (V["target"] == target)].iloc[0]
            x = np.arange(len(p)) + 2
            ax.bar(x - 0.2, p["default"], 0.38, color="#90da4b", edgecolor="black", lw=0.5, label="Default (model)")
            ax.bar(x + 0.2, p["EC"], 0.38, color="#f4a15d", edgecolor="black", lw=0.5,
                   label="EC (source emission scaled to the observed source " + target + ")")
            for k, (col, val, lab) in enumerate((("#90da4b", p["default"], "Default median"),
                                                 ("#f4a15d", p["EC"], "EC median"))):
                q = np.nanpercentile(val, [25, 50, 75])
                ax.errorbar(0 + k * 0.35, q[1], yerr=[[q[1] - q[0]], [q[2] - q[1]]], fmt="o", color=col, mec="black",
                            ms=8, capsize=0, elinewidth=4, zorder=5)
            ax.plot(0.7, v["MFC"], "o", color="#2c7bb6", mec="black", ms=10, zorder=6, label="MFC (constrained E, τ, X)")
            ax.axhline(v["obs_out"], color="#444444", ls="--", lw=1.5, label=f"POLDER outflow ({v['obs_kind']})")
            ax.axvspan(-0.5, 1.2, color="#eeeeee", zorder=0)
            ax.set_xticks(list(x), [jc.short_model_name(mm) for mm in p["model"]], rotation=90, fontsize=7)
            ax.set_xlim(-0.6, x.max() + 0.6)
            ax.set_ylabel(f"African outflow {target}")
            txt = (f"meta-model R² = {v['r2_meta']:.2f} (n = {v['n']}); MFC {v['MFC']:.3f} vs POLDER {v['obs_out']:.3f}; "
                   f"Default median {v['default_median']:.3f}, EC median {v['EC_median']:.3f}")
            if target == "AOD":
                txt += ("\nZhong 2022 Fig. 5 (read from figure): Default ≈ 0.33, EC ≈ 0.58, MFC ≈ 0.48, POLDER ≈ 0.43")
            ax.set_title(f"{season} season ({'JJAS, homogenised POLDER, τ-first' if season == 'pipeline' else 'JAS, raw POLDER, joint'}): "
                         f"{target}\n{txt}", fontsize=8.5, loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0 and j == 0:
                ax.legend(fontsize=7.5, loc="upper right")
    fig.suptitle("FC17  Validation in the African outflow: meta-model Y_out = a(E τ X) + b(E τ) + c X + d with African "
                 "source E, τ, X (X = MEC_eff for AOD, MAC for AAOD; Zhong 2022 Eq. 6 / Zhong 2023 Text S2)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_aod_vs_natcomm(R, S):
    """AOD error shares and sign pattern vs Zhong 2022 (Nat. Commun.) Fig. 4, plus the MEC question."""
    fig, axes = plt.subplots(1, 3, figsize=(23, 6.5), gridspec_kw=dict(width_ratios=(1.2, 1, 1.1)))
    ax = axes[0]
    keys = [("pE", "E"), ("pT", "τ"), ("pX", "MEC"), ("pC", "cross")]
    series = [("Zhong 2022 (5 regions)", {"pE": 38, "pT": 22, "pX": 27, "pC": 13},
               {"pE": 19, "pT": 15, "pX": 19, "pC": 9}, "#444444")]
    for label, A, season in (("africa, JJAS homog. τ-first", R["Ah"], "pipeline"), ("amazon, JASO homog. τ-first", R["Ah"], "pipeline"),
                             ("africa, JAS joint", R["A"], "optimised"), ("amazon, ASO joint", R["A"], "optimised")):
        reg_ = label.split(",")[0]
        a = A.loc[(A["ppe_id"] == "AeroCom") & (A["region"] == reg_) & (A["season"] == season)]
        series.append((label, {k: a[f"aod_{k}"].mean() for k, _ in keys}, {k: a[f"aod_{k}"].std() for k, _ in keys}, None))
    w = 0.8 / len(series)
    hatches = ["", "..", "oo", "//", "xx"]
    for i, (label, mean, sd, col) in enumerate(series):
        xs = np.arange(4) + (i - (len(series) - 1) / 2) * w
        colors = [col] * 4 if col else [jc.NB[k] for k in ("E", "tau", "X", "cross")]
        ax.bar(xs, [mean[k] for k, _ in keys], w * 0.92, yerr=[sd[k] for k, _ in keys], capsize=2, color=colors,
               edgecolor="black", lw=0.6, hatch=hatches[i], label=label)
    ax.set_xticks(range(4), [lab for _, lab in keys])
    ax.set_ylabel("mean share of |AOD error| (%)")
    ax.set_title("(a) AOD error shares vs Zhong 2022 (mean ± sd over models)", fontsize=10)
    ax.legend(fontsize=7.5)
    ax = axes[1]
    rows = []
    for label, A, season in (("JJAS/JASO homog.", R["Ah"], "pipeline"), ("JAS/ASO joint", R["A"], "optimised")):
        for region in ("africa", "amazon"):
            a = A.loc[(A["ppe_id"] == "AeroCom") & (A["region"] == region) & (A["season"] == season)]
            rows.append([f"{region} {label}"] + [f"{(a[f'aod_{c}'] < 0).mean() * 100:.0f}%" for c in ("dE", "dT", "dX", "cross")]
                        + [f"{(a['aod_total'] < 0).mean() * 100:.0f}%"])
    rows.append(["Zhong 2022 Fig. 4 (S. Hem. Africa)", "most −", "mixed, small", "most −", "−", "all −"])
    rows.append(["Zhong 2022 Fig. 4 (Amazon)", "mixed", "mixed", "most −", "mixed", "mixed"])
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=["", "E < 0", "τ < 0", "MEC < 0", "cross < 0", "AOD err < 0"],
                 loc="center", cellLoc="center", colWidths=[0.36, 0.12, 0.14, 0.13, 0.12, 0.14])
    t.auto_set_font_size(False)
    for _, cell in t.get_celld().items():
        cell.set_fontsize(8)
        cell.set_height(0.09)
    ax.set_title("(b) sign of the AOD error components (share of AeroCom models)", fontsize=10)
    ax = axes[2]
    txt = []
    for pid in fb.SOURCES:
        g = S.loc[(S["ppe_id"] == pid) & (S["season"] == "pipeline")]
        st = fb._style(pid)
        mec_tot = g["od550aer"] / (g["load_total"] * 1e3)
        ae440 = -np.log(g["od550aer"] / g["od440aer"]) / np.log(550 / 440)
        if pid == "AeroCom":
            ax.scatter(ae440, mec_tot, **pp.AEROCOM_STYLE)
        else:
            ax.scatter(ae440, mec_tot, s=4, color=st["color"], alpha=0.3, lw=0)
        for region in ("africa", "amazon"):
            q = g["region"] == region
            r = pd.Series(ae440[q]).corr(pd.Series(mec_tot[q]))
            txt.append(f"{pp.SHORT_LABEL.get(pid, 'AeroCom'):11s} {region:6s} r(MEC_tot, AE440–550) = {r:+.2f}")
    ax.set_xlabel("AE 440–550 (Zhong 2022 predictor)")
    ax.set_ylabel("MEC_tot = AOD / total burden [m² g⁻¹]")
    ax.set_title("(c) Zhong 2022 MEC predictor in our tables (pipeline season)\n"
                 "paper: constrained MEC 5.9 (both regions), models 5.0–5.2", fontsize=10)
    ax.text(1.02, 0.98, "\n".join(txt), transform=ax.transAxes, va="top", fontsize=7.5, family="monospace")
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("FC20  AOD error split compared with Zhong et al. 2022 (Nat. Commun.)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def lifetime_diag(S: pd.DataFrame):
    """R² of 1/tau regressions within each region and pooled over africa + amazon."""
    rows = []
    for season in ("pipeline", "optimised"):
        for pid in fb.SOURCES:
            g = S.loc[(S["ppe_id"] == pid) & (S["season"] == season)].replace([np.inf, -np.inf], np.nan)
            for name, preds in jc.TAU_SETS.items():
                for scope, sub in (("africa", g.loc[g["region"] == "africa"]), ("amazon", g.loc[g["region"] == "amazon"]),
                                   ("pooled", g)):
                    X = jc.design(sub, preds)
                    y = 1 / sub["tau"].to_numpy(float)
                    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
                    if ok.sum() < len(preds) + 4:
                        continue
                    coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
                    r2 = 1 - np.sum((y[ok] - X[ok] @ coef) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2)
                    rows.append(dict(season=season, ppe_id=pid, predictors=name, scope=scope, n=int(ok.sum()), r2=r2,
                                     cv_tau=float(np.nanstd(sub["tau"]) / np.nanmean(sub["tau"]))))
    return pd.DataFrame(rows)


def fig_lifetime(D: pd.DataFrame, S: pd.DataFrame, skill: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(23, 6.5), gridspec_kw=dict(width_ratios=(1.5, 1, 1)))
    ax = axes[0]
    d = D.loc[D["season"] == "optimised"]
    preds = list(jc.TAU_SETS)
    groups = [(pid, scope) for pid in fb.SOURCES for scope in ("africa", "amazon", "pooled")]
    w = 0.8 / len(preds)
    for i, pr in enumerate(preds):
        vals = [d.loc[(d["ppe_id"] == pid) & (d["scope"] == sc) & (d["predictors"] == pr), "r2"].max() for pid, sc in groups]
        ax.bar(np.arange(len(groups)) + (i - (len(preds) - 1) / 2) * w, vals, w * 0.9, label=pr,
               color=["#90da4b", "#f1abed", "#f4b238", "#ebe27f", "#7fa7d9"][i], edgecolor="black", lw=0.4)
    ax.axhline(0.78 ** 2, color="#444444", ls="--", lw=1.2)
    ax.text(len(groups) - 0.5, 0.78 ** 2 + 0.01, "Zhong 2022: R = 0.78 (R² 0.61), 5 regions pooled", ha="right", fontsize=8)
    ax.set_xticks(range(len(groups)), [f"{pp.SHORT_LABEL.get(p, 'AeroCom')}\n{s}" for p, s in groups], fontsize=7.5)
    ax.set_ylabel("R² of 1/τ regression (in-sample)")
    ax.set_title("(a) within-region vs pooled R² (JAS / ASO); pooling adds the between-region contrast", fontsize=10)
    ax.legend(fontsize=7.5, ncol=2)
    ax = axes[1]
    a = S.loc[(S["ppe_id"] == "AeroCom") & (S["season"] == "optimised")]
    for region, col in (("africa", "#d62728"), ("amazon", "#2ca02c")):
        q = a.loc[a["region"] == region]
        ax.scatter(q["precip_x"], 1 / q["tau"], color=col, edgecolor="black", s=40, label=region)
        f = jc.fcr.fit(q["precip_x"], 1 / q["tau"])
        if np.isfinite(f["slope"]):
            xs = np.linspace(q["precip_x"].min(), q["precip_x"].max(), 10)
            ax.plot(xs, f["intercept"] + f["slope"] * xs, color=col, label=f"{region}: r = {f['r']:.2f}")
    f = jc.fcr.fit(a["precip_x"], 1 / a["tau"])
    xs = np.linspace(a["precip_x"].min(), a["precip_x"].max(), 10)
    ax.plot(xs, f["intercept"] + f["slope"] * xs, color="black", ls="--", label=f"pooled: r = {f['r']:.2f}")
    ax.set_xlabel("model precipitation [mm d⁻¹]")
    ax.set_ylabel("1/τ$_{BC+OA}$ [d⁻¹]")
    ax.set_title("(b) AeroCom: 1/τ vs precipitation per region and pooled", fontsize=10)
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[2]
    sk = skill.loc[(skill["target"] == "tau") & (skill["season"] == "optimised")]
    lab, loo, prior = [], [], []
    for (pid, region), g in sk.groupby(["ppe_id", "region"]):
        best = g.sort_values("loo_mad").iloc[0]
        lab.append(f"{pp.SHORT_LABEL.get(pid, 'AeroCom')} {region}\n{best['predictors']}")
        loo.append(best["loo_mad"])
        prior.append(best["prior_mad"])
    y = np.arange(len(lab))
    ax.barh(y - 0.2, loo, 0.38, color="#257de0", label="best regression (LOO)")
    ax.barh(y + 0.2, prior, 0.38, color="#f2a600", label="no constraint (median)")
    ax.set_yticks(y, lab, fontsize=7)
    ax.set_xlabel("median |ln(τ̂ / τ)|")
    ax.set_title("(c) out-of-sample lifetime error: small because τ varies little", fontsize=10)
    ax.legend(fontsize=8)
    fig.suptitle("FC19  Lifetime constraint: low R² within a region, but also a small spread to constrain",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def ppe_application(R, L):
    """The constraint applied to the PPE members (own-trained chain vs AeroCom-trained), JAS / ASO."""
    tol = {}
    lo = L.loc[(L["chain"] == "joint (selected)") & (L["season"] == "optimised")]
    for region in ("africa", "amazon"):
        q = lo.loc[lo["region"] == region]
        tol[region] = {k: float(np.nanmedian(np.abs(q[c]))) for k, c in (("E", "E_joint"), ("tau", "tau_joint"), ("MAC", "MAC"))}
    rows = []
    for key, label in (("Aown", "own-trained"), ("A", "AeroCom-trained")):
        A = R[key].loc[(R[key]["season"] == "optimised")]
        for (pid, region), g in A.groupby(["ppe_id", "region"]):
            t = tol[region]
            inside = ((np.abs(np.log(g["E_m"] / g["E_c"])) < t["E"]) & (np.abs(np.log(g["tau_m"] / g["tau_c"])) < t["tau"])
                      & (np.abs(np.log(g["MAC_m"] / g["MAC_c"])) < t["MAC"]))
            rows.append(dict(chain=label, ppe_id=pid, region=region, n=len(g), E_c=g["E_c"].iloc[0], tau_c=g["tau_c"].iloc[0],
                             MAC_c=g["MAC_c"].iloc[0], MEC_c=g["MEC_c"].iloc[0], SSA_obs=g["SSA_o"].iloc[0],
                             obs=g["obs"].iloc[0], E_model_med=g["E_m"].median(), tau_model_med=g["tau_m"].median(),
                             MAC_model_med=g["MAC_m"].median(),
                             **{f"aaod_{k}": g[f"aaod_{k}"].mean() for k in ("pE", "pT", "pX", "pC")},
                             **{f"aod_{k}": g[f"aod_{k}"].mean() for k in ("pE", "pT", "pX", "pC")},
                             frac_within_E=float((np.abs(np.log(g["E_m"] / g["E_c"])) < t["E"]).mean()),
                             frac_within_tau=float((np.abs(np.log(g["tau_m"] / g["tau_c"])) < t["tau"]).mean()),
                             frac_within_MAC=float((np.abs(np.log(g["MAC_m"] / g["MAC_c"])) < t["MAC"]).mean()),
                             frac_within_all=float(inside.mean())))
    return pd.DataFrame(rows), tol


def fig_ppe(R, T: pd.DataFrame, tol):
    A = R["Aown"].loc[R["Aown"]["season"] == "optimised"]
    sets = [p for p in ("pd2024", "icon2025", "pd2010") if p in set(A["ppe_id"])]
    fig, axes = plt.subplots(len(sets) * 2, 3, figsize=(22, 4.2 * len(sets) * 2),
                             gridspec_kw=dict(width_ratios=(1, 1, 0.9)))
    comps = [("dE", "E", jc.NB["E"]), ("dT", "τ", jc.NB["tau"]), ("dX", "X", jc.NB["X"]), ("cross", "cross", jc.NB["cross"])]
    for i, (pid, region) in enumerate([(p, r) for p in sets for r in ("africa", "amazon")]):
        g = A.loc[(A["ppe_id"] == pid) & (A["region"] == region)]
        if g.empty:
            continue
        for j, pre in enumerate(("aaod", "aod")):
            ax = axes[i, j]
            data = [g[f"{pre}_{c}"].dropna() for c, _, _ in comps] + [g[f"{pre}_total"].dropna()]
            bp = ax.boxplot(data, widths=0.6, showfliers=False, patch_artist=True, whis=(5, 95))
            for patch, col in zip(bp["boxes"], [c for _, _, c in comps] + ["#bbbbbb"]):
                patch.set_facecolor(col)
            for med in bp["medians"]:
                med.set_color("k")
            shares = [g[f"{pre}_p{k}"].mean() for k in ("E", "T", "X", "C")]
            lab = [f"{n}\n{s:.0f}%" for (_, n, _), s in zip(comps, shares)] + ["model − obs"]
            lab[2] = lab[2].replace("X", "MAC" if pre == "aaod" else "MEC_eff")
            ax.set_xticks(range(1, 6), lab, fontsize=8)
            ax.axhline(0, color="black", lw=0.8)
            ax.set_ylabel(f"{pp.SHORT_LABEL[pid]} {region}\n{pre.upper()} error", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(f"{pre.upper()} error split over members (box 5–95 %; mean share below)", fontsize=10)
        ax = axes[i, 2]
        ax.axis("off")
        r_own = T.loc[(T["chain"] == "own-trained") & (T["ppe_id"] == pid) & (T["region"] == region)].iloc[0]
        r_aer = T.loc[(T["chain"] == "AeroCom-trained") & (T["ppe_id"] == pid) & (T["region"] == region)]
        lines = [f"{pp.SHORT_LABEL[pid]} {region} vs {r_own['obs']} (SSA_obs {r_own['SSA_obs']:.3f})",
                 f"constrained (own PPE)   E {r_own['E_c']:.2e}  τ {r_own['tau_c']:.2f} d  MAC {r_own['MAC_c']:.2f}",
                 ]
        if len(r_aer):
            r_aer = r_aer.iloc[0]
            lines.append(f"constrained (AeroCom)   E {r_aer['E_c']:.2e}  τ {r_aer['tau_c']:.2f} d  MAC {r_aer['MAC_c']:.2f}")
        lines += [f"member median           E {r_own['E_model_med']:.2e}  τ {r_own['tau_model_med']:.2f} d  "
                  f"MAC {r_own['MAC_model_med']:.2f}",
                  f"members within the LOO error (own chain): E {r_own['frac_within_E'] * 100:.0f}%,",
                  f"  τ {r_own['frac_within_tau'] * 100:.0f}%, MAC {r_own['frac_within_MAC'] * 100:.0f}%, "
                  f"all three {r_own['frac_within_all'] * 100:.0f}%",
                  f"  (tolerance |ln| < E {tol[region]['E']:.2f}, τ {tol[region]['tau']:.2f}, MAC {tol[region]['MAC']:.2f})"]
        ax.text(0, 0.95, "\n".join(lines), va="top", fontsize=8.5, family="monospace", transform=ax.transAxes)
    fig.suptitle("FC18  The constraint applied to the PPEs (own-trained chain, matched SPEXone / POLDER, JAS / ASO)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
CRITIQUE = [
    ("What matches the papers",
     "With the paper's choices (fire season, homogenised POLDER, emission lifetime, 1/τ ~ Pr + AE) the AAOD error "
     "shares are within 1–6 percentage points of Zhong et al. 2023 Fig. 3, and so does the updated notebook "
     "(USE_DEPOSITION_FOR_LIFETIME = False: africa 39/16/31/14, amazon 24/23/41/12). The constrained MAC (0.91–0.95 / "
     "0.50–0.54), the BC emission in Africa (24–25 vs 27.5·10⁻¹² kg m⁻² s⁻¹) and the OA emission in the Amazon (18.1 vs "
     "18.8·10⁻¹¹) agree with Fig. 2 and Fig. 4. The deposition lifetime was the reason the notebook used to disagree "
     "(τ_C 8.7 / 10.1 d, 40 % cross term)."),
    ("Effective MEC fixed by construction",
     "MAC = k(1 − SSA) through the origin makes the constrained effective MEC equal to the ensemble slope k. A MEC "
     "bias shared by all models (Zhong 2022: 'negative errors due to MEC in most models … modelled particle sizes "
     "that are too small'; constrained MEC 5.9 vs models 5.0–5.2) cannot show up in our AOD split: any common "
     "offset goes to E and τ instead. The paper's AE route can, in principle, see it (AE_obs vs the model AE range). "
     "Our MEC–AE correlation is weaker (|r| 0.30–0.57) than the one shown in Zhong 2022 Fig. 2a, partly because we use "
     "AE 550–865/870 and a BC+OA burden; with their definition (MEC_tot vs AE 440–550) see FC20c."),
    ("Correlations: pooled vs within region",
     "The validation correlations in Zhong 2022 (R = 0.72 for MEC, 0.78 for 1/τ) are pooled over five regions, so they "
     "include the contrast between regions. Within one region our AeroCom R² is 0.39–0.53 (1/τ ~ Pr + AE) and 0.40–0.57 "
     "(MAC vs 1 − SSA through the origin; Zhong 2023 Fig. 2: 0.62 / 0.73 with intercept and SSA). Pooling africa + "
     "amazon does not help AeroCom (R² 0.28) but lifts the ECHAM 24-25 PPE from 0.02–0.05 to 0.49 and ICON to 0.57: "
     "that is the between-region contrast, not skill within a region (FC19a). Leave-one-model-out errors are the "
     "honest measure (FC16)."),
    ("Lifetime",
     "The 1/τ regressions explain little within a region (AeroCom R² 0.4–0.5; ECHAM 24-25 ≈ 0 with precipitation, "
     "because its lifetime spread comes from perturbed removal parameters, not from precipitation). But the spread "
     "of τ is also small (median deviation 14–20 % in AeroCom), so the lifetime contributes only 15–28 % of the AAOD "
     "error either way. Adding ln AOD and ln AAOD to the regression lowers the Africa error from 0.13 to 0.08; in the "
     "Amazon nothing beats the ensemble median. The emission box-budget lifetime also contains export from the box, "
     "which no column observable sees."),
    ("Emission and the AOD split",
     "Emission from AOD / AAOD alone has no out-of-sample skill in AeroCom (0.25–0.31 vs 0.26–0.28 unconstrained); "
     "it only improves through the burden closure (joint E 0.18–0.24 vs 0.23–0.33). AOD_BC+OA predicted from the "
     "constrained emission is no better than the ensemble median (0.20–0.25), so the AOD_BC+OA / AOD_rest split is "
     "indicative only; AeroCom species-AOD conventions differ (OsloCTM3, GISS-OMA look dry-only; HadGEM3 has none)."),
    ("Outflow validation",
     "With the constrained African E, τ, X the meta-model gives outflow AAOD 0.071 vs POLDER 0.069 (JJAS, homogenised) "
     "and 0.082 vs 0.073 (JAS, raw); the default models give 0.028–0.031. For AAOD the emission-only correction (EC) "
     "reaches POLDER as well (0.072 / 0.083), so AAOD alone cannot tell the two apart. For AOD it can: MFC 0.50 / 0.57 vs "
     "POLDER 0.52 / 0.51, while EC overshoots (0.56 / 0.62), as in Zhong 2022 Fig. 5 (EC ≈ 0.58, MFC ≈ 0.48, POLDER "
     "≈ 0.43). The AOD meta-model is weaker (R² 0.55–0.61 vs 0.90–0.92 for AAOD), fitted on 18 models."),
    ("PPEs",
     "Applied to the PPE members with their own regressions, the AAOD error is dominated by MAC over the Amazon "
     "(ECHAM 24-25 62 %, ICON 56 %): member MAC 1.0–1.1 m² g⁻¹ vs 0.20–0.24 constrained from SPEXone SSA 0.966. Only "
     "0–13 % of members fall within the leave-one-out error of the constraint for E, τ and MAC together (ECHAM 2010 "
     "africa 13 %, ECHAM 24-25 africa 2 %), mostly limited by MAC. AeroCom-trained relations transfer poorly to the "
     "PPEs (lifetime regressions differ), so the own-trained chain is used."),
    ("Other differences to keep in mind",
     "Boxes: ours are fixed land boxes (africa 15–37°E, 15°S–0; amazon 73–43°W, 17–3°S) vs the paper's emission-"
     "defined regions. AE: 865/870 nm first vs 440–550 nm. Additive split with cross term depends on the reference "
     "values; the log split (FC9) has no cross term. Small n (13–20 AeroCom models) makes the regression choice and "
     "the joint weights noisy. 2024 SPEXone vs 2010 POLDER mixes instrument and year; SPEXone Amazon SSA 0.966 "
     "breaks the rBC route (FC15)."),
]


def text_page(pdf, title, paragraphs, fontsize=10):
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.text(0.05, 0.95, title, fontsize=15, fontweight="bold", va="top")
    y = 0.89
    for head, body in paragraphs:
        fig.text(0.05, y, head, fontsize=fontsize + 1, fontweight="bold", va="top")
        y -= 0.03
        for line in textwrap.wrap(body, 150):
            fig.text(0.06, y, line, fontsize=fontsize, va="top")
            y -= 0.024
        y -= 0.015
    pdf.savefig(fig)
    plt.close(fig)


def table_page(pdf, title, df, note="", col_widths=None, fontsize=8):
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.text(0.05, 0.95, title, fontsize=14, fontweight="bold", va="top")
    ax = fig.add_axes([0.03, 0.08, 0.94, 0.82])
    ax.axis("off")
    t = ax.table(cellText=df.values, colLabels=list(df.columns), loc="upper center", cellLoc="center",
                 colWidths=col_widths)
    t.auto_set_font_size(False)
    for _, cell in t.get_celld().items():
        cell.set_fontsize(fontsize)
        cell.set_height(0.045)
    if note:
        fig.text(0.05, 0.04, "\n".join(textwrap.wrap(note, 170)), fontsize=8, va="bottom")
    pdf.savefig(fig)
    plt.close(fig)


def image_page(pdf, path, caption):
    img = plt.imread(path)
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(11.7, 8.3))
    ax = fig.add_axes([0.02, 0.12, 0.96, 0.86])
    ax.imshow(img)
    ax.axis("off")
    ax.set_aspect("equal")
    fig.text(0.03, 0.02, "\n".join(textwrap.wrap(caption, 175)), fontsize=8, va="bottom")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def main():
    om = pd.read_parquet(cfg.REGIONAL_DIR / "obs_monthly.parquet")
    obs_reg = pd.read_parquet(cfg.REGIONAL_DIR / "obs_regional.parquet")
    m = fcc.load_monthly(["africa", "amazon", "outflow_af"])
    jc._ALL_AEROCOM.extend(sorted(set(m.loc[m["ppe_id"] == "AeroCom", "model"])))
    R = jc.run_case("fire", m.loc[m["region"] != "outflow_af"], om, obs_reg)
    V, P = outflow_validation(m, om, obs_reg, R)
    V.to_csv(OUT / "joint_fire_outflow_validation.csv", index=False)
    P.to_csv(OUT / "joint_fire_outflow_models.csv", index=False)
    D = lifetime_diag(R["S"])
    D.to_csv(OUT / "joint_fire_lifetime_r2.csv", index=False)
    T, tol = ppe_application(R, R["L"])
    T.to_csv(OUT / "joint_fire_ppe_application.csv", index=False)
    figs = {"FC17_outflow_validation": fig_outflow(V, P), "FC18_ppe_application": fig_ppe(R, T, tol),
            "FC19_lifetime_diagnostics": fig_lifetime(D, R["S"], R["skill"]),
            "FC20_aod_split_vs_zhong2022": fig_aod_vs_natcomm(R, R["S"])}
    for name, fig in figs.items():
        fig.savefig(OUT / f"{name}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

    # notebook (updated: emission lifetime) numbers
    nb = json.load(open(NB_EXEC))
    nbtxt = "".join("".join(o.get("text", [])) for c in nb["cells"][30:40] for o in c.get("outputs", [])
                    if o.get("output_type") == "stream")
    nb_lines = [l.strip() for l in nbtxt.splitlines() if l.strip().startswith(("africa  ", "amazon  ", "africa:", "amazon:",
                                                                               "MFC prediction", "POLDER outflow", "Fit:", "Diagnostics"))]
    shares = []
    for region in ("africa", "amazon"):
        p = jc.PAPER["share"][region]
        nb_old = jc.PAPER["notebook"][region]
        row_nb = next((l for l in nb_lines if l.startswith(region + "  ")), "")
        vals = [float(v) for v in row_nb.split()[1:5]] if row_nb else [np.nan] * 4
        ah = R["Ah"].loc[(R["Ah"]["ppe_id"] == "AeroCom") & (R["Ah"]["region"] == region)]
        a = R["A"].loc[(R["A"]["ppe_id"] == "AeroCom") & (R["A"]["region"] == region) & (R["A"]["season"] == "optimised")]
        fmt = lambda d, pre: " / ".join(f"{d[f'{pre}_{k}'].mean():.0f}" for k in ("pE", "pT", "pX", "pC"))
        shares.append([region, f"{p['E']} / {p['tau']} / {p['X']} / {p['cross']}",
                       f"{nb_old['E']:.0f} / {nb_old['tau']:.0f} / {nb_old['X']:.0f} / {nb_old['cross']:.0f}",
                       " / ".join(f"{v:.0f}" for v in vals), fmt(ah, "aaod"), fmt(a, "aaod"),
                       "38 / 22 / 27 / 13", fmt(ah, "aod"), fmt(a, "aod")])
    shares = pd.DataFrame(shares, columns=["region", "Zhong 2023 AAOD", "notebook (dep. τ)", "notebook (emission τ)",
                                           "this, paper set-up", "this, joint JAS/ASO", "Zhong 2022 AOD (5 reg.)",
                                           "AOD, paper set-up", "AOD, joint JAS/ASO"])
    shares.to_csv(OUT / "joint_fire_shares_vs_papers.csv", index=False)
    consts = pd.read_csv(OUT / "joint_fire_vs_published.csv")
    ppe_tab = T.loc[T["chain"] == "own-trained", ["ppe_id", "region", "obs", "SSA_obs", "E_c", "tau_c", "MAC_c", "aaod_pE",
                                                  "aaod_pT", "aaod_pX", "aaod_pC", "frac_within_all"]].copy()
    for c in ("E_c",):
        ppe_tab[c] = ppe_tab[c].map(lambda v: f"{v:.2e}")
    for c in ("SSA_obs", "tau_c", "MAC_c"):
        ppe_tab[c] = ppe_tab[c].map(lambda v: f"{v:.3f}")
    for c in ("aaod_pE", "aaod_pT", "aaod_pX", "aaod_pC", "frac_within_all"):
        ppe_tab[c] = ppe_tab[c].map(lambda v: f"{v * (100 if c == 'frac_within_all' else 1):.0f}")
    vtab = V[["season", "target", "obs_kind", "n", "r2_meta", "default_median", "EC_median", "MFC", "obs_out"]].copy()
    for c in ("r2_meta", "default_median", "EC_median", "MFC", "obs_out"):
        vtab[c] = vtab[c].map(lambda v: f"{v:.3f}")

    figs_in_pdf = [
        ("FC12b_error_split_notebook_style_pipeline_homogenised.png",
         "AeroCom AAOD (top) and AOD (middle) error split with the paper's choices (JJAS / JASO, homogenised POLDER, emission "
         "lifetime, 1/τ ~ Pr + AE); bottom: AOD_BC+OA from the constrained emission vs AOD_rest. Colours as the notebook."),
        ("FC12_error_split_notebook_style.png",
         "Joint AAOD + AOD constraint (JAS / ASO, raw POLDER): E and τ from regressions with ln AOD and ln AAOD, split of "
         "B_C = AAOD/MAC_C = AOD/MEC_eff,C by the cross-validated errors."),
        ("FC13_compare_published.png", "AAOD error shares and constrained values vs Zhong 2023 (Fig. 2–4), Zhong 2022 "
         "(Table 1) and the notebook before the lifetime switch."),
        ("FC20_aod_split_vs_zhong2022.png", "AOD error split vs Zhong 2022 (Nat. Commun.) Fig. 4 and the MEC–AE predictor."),
        ("FC17_outflow_validation.png", "Outflow validation: meta-model with African source E, τ and MEC_eff (AOD) or MAC (AAOD); "
         "Default, emission-corrected (EC) and multi-factor-corrected (MFC) cases vs POLDER, as Zhong 2022 Fig. 5."),
        ("FC14_mec_eff_explained.png", "Effective MEC = MAC/(1 − SSA): the MAC–(1 − SSA) slope through the origin is the "
         "ensemble MEC; AAOD and AOD give the same burden; SSA only decides MAC vs MEC_eff."),
        ("FC19_lifetime_diagnostics.png", "Lifetime: R² within region vs pooled, AeroCom 1/τ vs precipitation, and the "
         "out-of-sample lifetime error compared with no constraint."),
        ("FC16_chain_loo.png", "Leave-one-model-out recovery of every constrained quantity (AeroCom)."),
        ("FC18_ppe_application.png", "The constraint applied to the PPE members (own-trained chain): error components over "
         "members, constrained values and the share of members within the LOO error of the constraint."),
        ("FC15_rbc_amazon_ssa.png", "The rBC route over the Amazon: SPEXone SSA at Brown's intercept."),
        ("FC9_aaod_error_split.png", "Log split (no cross term) of the AAOD error, route U (for reference)."),
    ]
    with PdfPages(PDF) as pdf:
        text_page(pdf, "AeroCom + PPE biomass-burning constraint (AAOD and AOD): comparison and critical notes",
                  [("Contents", "1. critical notes vs Zhong et al. 2022 / 2023; 2. comparison tables (shares, constrained "
                                "values, outflow, PPE); 3. figures FC12–FC20. Code: py/joint_constraint.py, "
                                "py/joint_constraint_report.py; notebook: notebooks/AAOD_error_attribution.ipynb "
                                "(USE_DEPOSITION_FOR_LIFETIME = False). Plans: docs/FIRE_CONSTRAINT_PLAN.md §8–9.")]
                  + CRITIQUE[:3], fontsize=9)
        text_page(pdf, "Critical notes (continued)", CRITIQUE[3:], fontsize=9)
        table_page(pdf, "Error shares E / τ / MAC (or MEC) / cross [%] vs the papers", shares,
                   "Zhong 2023 Fig. 3 legend (AeroCom, 17 models); Zhong 2022 text (AOD, whole ensemble, 5 regions, total "
                   "aerosol). 'paper set-up' = JJAS / JASO, homogenised POLDER, emission lifetime, 1/τ ~ Pr + AE; 'joint' = "
                   "JAS / ASO, raw POLDER, regressions with ln AOD / ln AAOD.",
                   col_widths=[0.07, 0.11, 0.11, 0.12, 0.12, 0.12, 0.12, 0.11, 0.12], fontsize=8)
        table_page(pdf, "Constrained values vs the papers (AeroCom vs POLDER 2010)", consts,
                   "Z23 = Zhong et al. 2023 (Fig. 2 MAC and Fig. 4 emissions read from the figures, ±5 %); Z22 = Zhong et al. "
                   "2022 Table 1 (total aerosol: not the same quantity as our BC+OA MEC_eff / lifetime).",
                   col_widths=[0.08, 0.22, 0.24, 0.12, 0.17, 0.17])
        table_page(pdf, "Outflow validation (African outflow, AeroCom)", vtab,
                   "MFC = meta-model with constrained African E, τ, X; EC = source emission scaled to the observed source "
                   "AOD (AOD row) or AAOD (AAOD row). Zhong 2022 Fig. 5 (AOD, read from figure): Default ≈ 0.33, EC ≈ 0.58, "
                   "MFC ≈ 0.48, POLDER ≈ 0.43. Updated notebook (AAOD, JJAS): " + "; ".join(nb_lines[-4:]))
        table_page(pdf, "The constraint applied to the PPEs (own-trained chain, JAS / ASO)", ppe_tab,
                   "aaod_p*: mean share (%) of E / τ / MAC / cross over members; frac_within_all: % of members within the "
                   "leave-one-out error of the constraint for E, τ and MAC together.", fontsize=8)
        for name, cap in figs_in_pdf:
            if (OUT / name).exists():
                image_page(pdf, OUT / name, f"{name.split('_')[0]}: {cap}")
    print(shares.to_string(index=False))
    print(V.drop(columns="coef").round(3).to_string(index=False))
    print(D.loc[(D["season"] == "optimised") & D["predictors"].isin(["Pr+AE (Zhong)", "Pr+lnAOD+lnAAOD"])]
          .pivot_table(index=["ppe_id", "predictors"], columns="scope", values="r2").round(2).to_string())
    print(T.round(3).to_string(index=False))
    print("PDF:", PDF)


if __name__ == "__main__":
    main()
