#!/usr/bin/env python
"""[2026-11-30] Sea-salt constraint, built like the combined fire chain (py/fire_constraint_run.py).

Sea salt does not absorb, so the AAOD route of the fire chain has no counterpart.
The sea-salt-specific information in the column is its size: coarse sea salt
lowers AE. The chain (Zhong et al. 2022 for AOD, per species):

    AOD_SS = E_SS * tau_SS * MEC_SS                (exact, region / season means)
    f^      = h(AE_0)            share of AOD from sea salt, regression over AeroCom
    AOD_SS^ = f^ * AOD_0,        AOD_rest^ = AOD_0 - AOD_SS^
    1/tau^  = A + alpha Pr_0 + beta AE_0          (source box = the sea-salt box itself)
    MEC^    = c0 + c1 AE_0
    E^      = AOD_SS^ / (MEC^ tau^)               (route F: share from AE)
    E^_dir  = exp(a + b ln AOD_0)                 (route D: emission straight from AOD)

Error split per model:  ln(AOD_SS,m / AOD_SS^) = dE + dtau + dMEC   and
                        AOD_m - AOD_0 = (AOD_SS,m - AOD_SS^) + (AOD_rest,m - AOD_rest^).

HAM species AODs exclude water; sea salt takes most of it (kappa 1.1), so the HAM
sea-salt AOD is the dry component plus its kappa x volume share of the water
(fire_constraint_check.KAPPA / RHO). AeroCom species AODs include their water.
Observations: same months and years as each model set (raw regional means).

Run:  PYTHONPATH=py:. .venv-1/bin/python py/seasalt_constraint_run.py   (~20 s)
Out:  figure/seasalt_constraint/SC1..SC3 PNGs + CSVs
"""
from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import PPE_set as cfg  # noqa: E402
import ae_pair as ap  # noqa: E402
import figure_book as fb  # noqa: E402
import fire_constraint_check as fcc  # noqa: E402
import fire_constraint_run as fcr  # noqa: E402
import ppe_io  # noqa: E402
import ppe_plots as pp  # noqa: E402
import regions as reg  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

# OUT = cfg.PROJECT_ROOT / "figure" / "seasalt_constraint"  # [2026-12-16, old]
OUT = ap.OUT
# REGIONS = ["SAO_SOND", "SPO_DJF", "STPO_AMJ"]  # [2026-12-10, old]
# [2026-12-10] clean boxes SSPO_AMJ / STPO_W_AMJ / SIO_DJF added (docs/SEASALT_CONSTRAINT_PLAN.md 6.3)
REGIONS = ["SAO_SOND", "SPO_DJF", "STPO_AMJ", "SSPO_AMJ", "STPO_W_AMJ", "SIO_DJF"]
SETS = fb.SOURCES
TAU_OK = (0.05, 20.0)   # AeroCom sea-salt lifetime window (d)
# ADD = fcr.ADD + ["emiss", "loadss"]  # [2026-12-16, old]
ADD = fcr.ADD + ["emiss", "loadss", "ANG_440nm_670nm_f"]


def season_frame(m: pd.DataFrame) -> pd.DataFrame:
    keep = [m.loc[(m["region"] == r) & m["month"].isin(reg.REGIONS[r]["season_months"])] for r in REGIONS]
    sub = pd.concat(keep)
    cols = list(dict.fromkeys(c for c in ADD if c in sub))
    s = sub.groupby(["ppe_id", "model", "region"], sort=False)[cols].mean(numeric_only=True).reset_index()
    s = ppe_io.add_lifetime_drivers(ppe_io.add_budget_columns(s, mask_outflow_lifetimes=False))
    s["precip_x"] = s["precip_acc"].where(s["precip_acc"].notna(), s["precip"])
    ham = s["ppe_id"].isin(fcc.HAM).to_numpy()
    spec = s[fcc.SPECIES_AOD].sum(axis=1, min_count=len(fcc.SPECIES_AOD))
    rest_w = (s["od550aer"] - spec).clip(lower=0)
    vol = {k: s[f"load{k}"] / fcc.RHO[k] for k in fcc.KAPPA}
    kv = sum(fcc.KAPPA[k] * vol[k] for k in fcc.KAPPA)
    w_ss = (fcc.KAPPA["ss"] * vol["ss"] / kv).where(kv > 0)
    s["AOD_SS"] = s["od550ss"] + np.where(ham, rest_w * w_ss, 0.0)
    s["AOD_rest"] = s["od550aer"] - s["AOD_SS"]
    s["f_SS"] = s["AOD_SS"] / s["od550aer"]
    s["E"] = s["emiss"]
    s["MEC_SS"] = s["AOD_SS"] / (s["loadss"] * 1e3)
    s["tau"] = s["loadss"] / s["emiss"] / 86400.0
    aer = s["ppe_id"] == "AeroCom"
    s.loc[aer & ~s["tau"].between(*TAU_OK), "tau"] = np.nan
    s.loc[aer & s["tau"].isna(), "E"] = np.nan
    s["inv_tau"] = 1 / s["tau"]
    # ae865 = -np.log(s["od550aer"] / s["od865aer"]) / np.log(550 / 865)  # [2026-12-16, old] now in ae_pair.model
    # ae870 = -np.log(s["od550aer"] / s["od870aer"]) / np.log(550 / 870)
    # s["AE"] = ae865.where(np.isfinite(ae865), ae870)
    # if "ANG_550nm_865nm_f" in s:
    #     s["AE"] = s["AE"].where(np.isfinite(s["AE"]), s["ANG_550nm_865nm_f"])
    s["AE"] = ap.model(s)
    s["SSA"] = 1 - s["abs550aer"] / s["od550aer"]
    # QC (AeroCom reporting conventions, not physics): AE outside -0.5..2.5 (od870 / od550 mismatch),
    # precipitation exactly 0 (field missing), sea-salt AOD share < 0.1 over these open-ocean boxes
    # (species AOD without water). Flags are kept in qc_flag; the values are set to NaN.
    s["qc_flag"] = ""
    bad_ae = aer & ~s["AE"].between(-0.5, 2.5)
    if ap.new():
        # [2026-12-16] CAM5_CTRL2016: od440 and od550 do not belong together (AE -1.3 to +2 between sea-salt boxes). It fails the
        # range in 4 of 6 boxes and would pass in 2 with a wrong value, so a model that fails in a third of the boxes loses all AE.
        fail = (bad_ae & s["AE"].notna()).groupby(s["model"]).transform("mean")
        bad_ae |= aer & (fail >= 1 / 3)
    bad_pr = aer & (s["precip_x"] <= 0)
    bad_f = aer & (s["f_SS"] < 0.1)
    for mask, col, tag in ((bad_ae, ["AE"], "AE"), (bad_pr, ["precip_x"], "precip"),
                           (bad_f, ["AOD_SS", "f_SS", "MEC_SS", "AOD_rest"], "AOD_SS")):
        s.loc[mask, col] = np.nan
        s.loc[mask, "qc_flag"] += tag + " "
    return s


def obs_season(om: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pid, region), g in om.loc[om["region"].isin(REGIONS)].groupby(["ppe_id", "region"]):
        g = g.loc[g["month"].isin(reg.REGIONS[region]["season_months"])]
        piv = g.pivot_table(index=["year", "month"], columns="variable", values="mean")
        # ae = "AE_550_865" if fcr.OBS_FOR[pid] == "SPEXone" else "AE_550_870"  # [2026-12-16, old]
        ae = ap.sat_var(fcr.OBS_FOR[pid])
        n = g.loc[g["variable"] == "AOD", "n"].sum()
        rows.append(dict(ppe_id=pid, region=region, obs=fcr.OBS_FOR[pid],
                         months=" ".join(f"{y}-{mo:02d}" for y, mo in piv.index), n_retrievals=int(n),
                         AOD=float(piv["AOD"].mean()), AE=float(piv[ae].mean()) if ae in piv else np.nan,
                         precip=float(piv["precip"].mean()) if "precip" in piv else np.nan))
    return pd.DataFrame(rows)


fit = fcr.fit
plane = fcr.plane


def relation_table(S):
    rows = []
    for (pid, region), g in S.groupby(["ppe_id", "region"], sort=False):
        row = dict(ppe_id=pid, region=region)
        for name, (x, y, logs) in {
            "AOD~E_SS": ("E", "od550aer", False), "lnAOD~lnE_SS": ("E", "od550aer", True),
            "AOD~AOD_SS": ("AOD_SS", "od550aer", False), "AOD_SS~E_SS": ("E", "AOD_SS", False),
            "f_SS~AE": ("AE", "f_SS", False), "MEC_SS~AE": ("AE", "MEC_SS", False),
            "1/tau_SS~Pr": ("precip_x", "inv_tau", False), "1/tau_SS~AE": ("AE", "inv_tau", False),
        }.items():
            xx, yy = g[x], g[y]
            if logs:
                xx, yy = np.log(xx.where(xx > 0)), np.log(yy.where(yy > 0))
            s = fit(xx, yy)
            row[f"r[{name}]"], row[f"R2[{name}]"], row[f"n[{name}]"] = s["r"], s["r2"], s["n"]
        p = plane(g)
        row["R2[1/tau_SS~Pr+AE]"] = p["r2"] if p else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def train(g):
    d = g.replace([np.inf, -np.inf], np.nan)
    e = d.loc[(d["E"] > 0) & (d["od550aer"] > 0)]
    return dict(fss=fit(d["AE"], d["f_SS"]), mec=fit(d["AE"], d["MEC_SS"]), tau=plane(d),
                ed=fit(np.log(e["od550aer"]), np.log(e["E"])))


# def apply(t, o):  # [2026-12-15, old] MEC only from the AeroCom AE relation
def apply(t, o, mec_obs=None):
    """[2026-12-15] mec_obs: measured ambient MEC_SS (m2 g-1, ATom) used instead of the AE relation."""
    ae, aod = np.asarray(o["AE"], float), np.asarray(o["AOD"], float)
    f = np.clip(t["fss"]["intercept"] + t["fss"]["slope"] * ae, 0.02, 1.0)
    mec = t["mec"]["intercept"] + t["mec"]["slope"] * ae
    if mec_obs is not None:
        mec = np.full_like(mec, float(mec_obs))
    tp = t["tau"]
    inv = tp["A"] + tp["alpha"] * np.asarray(o["precip"], float) + tp["beta"] * ae
    tau = np.where(inv > 0, 1 / np.where(inv > 0, inv, 1), np.nan)
    aod_ss = f * aod
    e = aod_ss / (mec * tau * 86400.0 * 1e3)
    e_dir = np.exp(t["ed"]["intercept"] + t["ed"]["slope"] * np.log(aod))
    return dict(f_SS=f, AOD_SS=aod_ss, AOD_rest=aod - aod_ss, MEC=mec, tau=tau, E=e, E_dir=e_dir)


def loo(S):
    rows = []
    a = S.loc[S["ppe_id"] == "AeroCom"]
    need = ["E", "od550aer", "AOD_SS", "MEC_SS", "tau", "precip_x", "AE"]
    for region, g in a.groupby("region"):
        g = g.replace([np.inf, -np.inf], np.nan)
        for _, t in g.dropna(subset=need).iterrows():
            others = g.loc[g["model"] != t["model"]]
            c = apply(train(others), dict(AOD=t["od550aer"], AE=t["AE"], precip=t["precip_x"]))
            L = fcr._ln
            rows.append(dict(region=region, model=t["model"],
                             E=float(L(c["E"], t["E"])), E_dir=float(L(c["E_dir"], t["E"])),
                             tau=float(L(c["tau"], t["tau"])), MEC=float(L(c["MEC"], t["MEC_SS"])),
                             AOD_SS=float(L(c["AOD_SS"], t["AOD_SS"])),
                             AOD_rest=float(c["AOD_rest"] - t["AOD_rest"]),
                             prior_E=float(L(others["E"].median(), t["E"])),
                             prior_tau=float(L(others["tau"].median(), t["tau"])),
                             prior_MEC=float(L(others["MEC_SS"].median(), t["MEC_SS"])),
                             prior_AOD_SS=float(L(others["AOD_SS"].median(), t["AOD_SS"])),
                             prior_AOD_rest=float(others["AOD_rest"].median() - t["AOD_rest"])))
    return pd.DataFrame(rows)


# def attribution(S, O):  # [2026-12-15, old]
def attribution(S, O, mec_obs=None):
    rows = []
    for region, g in S.groupby("region"):
        tr = train(g.loc[g["ppe_id"] == "AeroCom"])
        for pid in SETS:
            ob = O.loc[(O["region"] == region) & (O["ppe_id"] == pid)]
            if ob.empty:
                continue
            ob = ob.iloc[0]
            # c = apply(tr, dict(AOD=ob["AOD"], AE=ob["AE"], precip=ob["precip"]))  # [2026-12-15, old]
            c = apply(tr, dict(AOD=ob["AOD"], AE=ob["AE"], precip=ob["precip"]), mec_obs=mec_obs)
            L = fcr._ln
            for _, m in g.loc[g["ppe_id"] == pid].iterrows():
                rows.append(dict(region=region, ppe_id=pid, model=m["model"], obs=ob["obs"],
                                 dAOD_SS=float(L(m["AOD_SS"], c["AOD_SS"])), dE=float(L(m["E"], c["E"])),
                                 dtau=float(L(m["tau"], c["tau"])), dMEC=float(L(m["MEC_SS"], c["MEC"])),
                                 dE_dir=float(L(m["E"], c["E_dir"])),
                                 dAOD=m["od550aer"] - ob["AOD"], dAOD_SSabs=m["AOD_SS"] - float(c["AOD_SS"]),
                                 dAOD_rest=m["AOD_rest"] - float(c["AOD_rest"]),
                                 f_hat=float(c["f_SS"]), AOD_SS_hat=float(c["AOD_SS"]), E_hat=float(c["E"]),
                                 E_dir_hat=float(c["E_dir"]), tau_hat=float(c["tau"]), MEC_hat=float(c["MEC"]),
                                 AOD_obs=ob["AOD"], AE_obs=ob["AE"], Pr_obs=ob["precip"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def fig_relations(S, O, numbers):
    panels = [("E", "od550aer", "E$_{SS}$ [kg m⁻² s⁻¹]", "AOD₅₅₀ (total)", "AOD"),
              ("AE", "f_SS", "AE", "AOD$_{SS}$ / AOD", "AE"),
              ("AE", "MEC_SS", "AE", "MEC$_{SS}$ [m² g⁻¹]", "AE"),
              ("precip_x", "inv_tau", "precipitation [mm d⁻¹]", "1/τ$_{SS}$ [d⁻¹]", "precip")]
    # fig, axes = plt.subplots(len(REGIONS), len(panels), figsize=(20, 13), constrained_layout=True)  # [2026-12-10, old]
    fig, axes = plt.subplots(len(REGIONS), len(panels), figsize=(20, 4.3 * len(REGIONS)), constrained_layout=True)
    for i, region in enumerate(REGIONS):
        for j, (x, y, xl, yl, ocol) in enumerate(panels):
            ax = axes[i, j]
            txt = []
            for pid in SETS:
                g = S.loc[(S["ppe_id"] == pid) & (S["region"] == region), [x, y, "model"]]
                g = g.replace([np.inf, -np.inf], np.nan).dropna()
                if len(g) < 3:
                    continue
                st = fb._style(pid)
                if pid == "AeroCom":
                    ax.scatter(g[x], g[y], **pp.AEROCOM_STYLE)
                    for _, r in g.iterrows():
                        k = numbers.get(r["model"])
                        if k:
                            ax.annotate(str(k), (r[x], r[y]), xytext=(3, 2), textcoords="offset points",
                                        fontsize=6.5, color="dodgerblue", fontweight="bold")
                else:
                    ax.scatter(g[x], g[y], s=4, color=st["color"], alpha=0.25, lw=0)
                s = fit(g[x], g[y])
                if np.isfinite(s["slope"]):
                    xs = np.linspace(g[x].min(), g[x].max(), 20)
                    ax.plot(xs, s["slope"] * xs + s["intercept"], color=st["color"],
                            lw=2 if pid == "AeroCom" else 1.2, ls="--" if pid == "AeroCom" else "-")
                    txt.append((f"{pp.SHORT_LABEL.get(pid, 'AeroCom')}: r={s['r']:.2f} R²={s['r2']:.2f} n={s['n']}",
                                st["color"]))
            for pid in SETS:
                ob = O.loc[(O["ppe_id"] == pid) & (O["region"] == region)]
                if not ob.empty and np.isfinite(ob[ocol].iloc[0]):
                    v, name = ob[ocol].iloc[0], ob["obs"].iloc[0]
                    (ax.axhline if ocol == "AOD" else ax.axvline)(v, color=fb.OBS_COLOR[name], ls=":", lw=1.2)
            for k, (t, c) in enumerate(txt):
                ax.text(0.02, 0.98 - 0.075 * k, t, transform=ax.transAxes, fontsize=7, color=c, va="top",
                        bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
            ax.set_xlabel(xl)
            ax.set_ylabel((f"{region}\n" if j == 0 else "") + yl)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("SC1  Sea-salt relations for the constraint (dotted: SPEXone orange / POLDER purple, same months "
                 "and years). HAM AOD$_{SS}$ includes its κ-share of the aerosol water", fontsize=11)
    return fig


def fig_loo(L):
    qs = [("E", "prior_E", "E (AOD·f(AE) / (MEC τ))"), ("E_dir", "prior_E", "E (from AOD directly)"),
          ("tau", "prior_tau", "τ (Pr, AE)"), ("MEC", "prior_MEC", "MEC (AE)"),
          ("AOD_SS", "prior_AOD_SS", "AOD_SS (f(AE)·AOD)")]
    # fig, axes = plt.subplots(1, len(REGIONS), figsize=(18, 5), constrained_layout=True, sharey=True)  # [2026-12-10, old]
    fig, axes = plt.subplots(1, len(REGIONS), figsize=(6 * len(REGIONS), 5), constrained_layout=True, sharey=True)
    for ax, region in zip(axes, REGIONS):
        g = L.loc[L["region"] == region]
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
        ax.set_title(f"{region}: AeroCom leave-one-model-out (n={g['model'].nunique()})", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("|ln(estimate / truth)|")
    h = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.7) for c in ("#257de0", "#f2a600")]
    fig.legend(h, ["constrained", "no constraint (median of other models)"], loc="outside upper right",
               frameon=False, fontsize=8)
    fig.suptitle("SC2  Sea-salt chain: recovery of E, τ, MEC and AOD$_{SS}$ for an unseen AeroCom model", fontsize=11)
    return fig


def fig_attr(A, numbers):
    a = A.loc[A["ppe_id"] == "AeroCom"]
    # fig, axes = plt.subplots(len(REGIONS), 2, figsize=(19, 12), constrained_layout=True,  # [2026-12-10, old]
    fig, axes = plt.subplots(len(REGIONS), 2, figsize=(19, 4 * len(REGIONS)), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=(1.25, 1)))
    for i, region in enumerate(REGIONS):
        g = a.loc[a["region"] == region].dropna(subset=["dE", "dtau", "dMEC"]).sort_values("dAOD_SS")
        x = np.arange(len(g))
        ax, w = axes[i, 0], 0.27
        ax.bar(x - w, g["dE"], w, color="#257de0", label="E$_{SS}$")
        ax.bar(x, g["dtau"], w, color="#f2a600", label="τ$_{SS}$ (Pr, AE)")
        ax.bar(x + w, g["dMEC"], w, color="#00b894", label="MEC$_{SS}$ (AE)")
        ax.plot(x, g["dAOD_SS"], "kD", ms=5, label="AOD$_{SS}$ (= sum)")
        ax.axhline(0, color="#666", lw=0.8)
        ax.set_xticks(x, [str(numbers.get(mm, mm)) for mm in g["model"]], fontsize=8)
        ax.set_ylabel(f"{region}\nln(model / constrained)")
        if len(g):
            r = g.iloc[0]
            ax.set_title(f"{region} ({r['obs']}): AE = {r['AE_obs']:.2f} → f$_{{SS}}$ = {r['f_hat']:.2f}, "
                         f"Ê = {r['E_hat']:.2e} kg m⁻² s⁻¹ (direct from AOD {r['E_dir_hat']:.2e}), "
                         f"τ̂ = {r['tau_hat']:.2f} d, MEĈ = {r['MEC_hat']:.2f} m² g⁻¹", fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax2 = axes[i, 1]
        g2 = a.loc[a["region"] == region].dropna(subset=["dAOD"]).sort_values("dAOD")
        x2 = np.arange(len(g2))
        ax2.bar(x2 - 0.2, g2["dAOD_SSabs"], 0.38, color="#f2a600", label="AOD$_{SS}$ − AÔD$_{SS}$")
        ax2.bar(x2 + 0.2, g2["dAOD_rest"], 0.38, color="#b4b4b4", label="AOD$_{rest}$ − AÔD$_{rest}$")
        ax2.plot(x2, g2["dAOD"], "kD", ms=5, label="AOD − AOD$_{obs}$")
        ax2.axhline(0, color="#666", lw=0.8)
        ax2.set_xticks(x2, [str(numbers.get(mm, mm)) for mm in g2["model"]], fontsize=8)
        if len(g2):
            r2 = g2.iloc[0]
            ax2.set_title(f"AOD$_{{obs}}$ = {r2['AOD_obs']:.3f} = AÔD$_{{SS}}$ {r2['AOD_SS_hat']:.3f} + "
                          f"AÔD$_{{rest}}$ {r2['AOD_obs'] - r2['AOD_SS_hat']:.3f}", fontsize=9, loc="left")
        ax2.set_ylabel("AOD₅₅₀ error (absolute)")
        ax2.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=8, frameon=False, ncol=4)
    axes[0, 1].legend(fontsize=8, frameon=False)
    axes[-1, 0].set_xlabel("AeroCom model number (key: figure book), sorted by AOD$_{SS}$ error")
    axes[-1, 1].set_xlabel("AeroCom model number, sorted by AOD error")
    fig.suptitle("SC3  Sea-salt error split per AeroCom model vs POLDER 2010 (season of each box)", fontsize=11)
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = fcc.load_monthly(REGIONS)
    om = pd.read_parquet(cfg.REGIONAL_DIR / "obs_monthly.parquet")
    S = season_frame(m)
    O = obs_season(om)
    rel, L, A = relation_table(S), loo(S), attribution(S, O)
    for name, t in (("ss_obs_seasons", O), ("ss_relations", rel), ("ss_loo_aerocom", L), ("ss_attribution", A)):
        t.to_csv(OUT / f"{name}.csv", index=False)
    numbers = {mm: i + 1 for i, mm in enumerate(sorted(S.loc[S["ppe_id"] == "AeroCom", "model"].unique()))}
    for name, fig in (("SC1_relations", fig_relations(S, O, numbers)), ("SC2_loo", fig_loo(L)),
                      ("SC3_error_split", fig_attr(A, numbers))):
        fig.savefig(OUT / f"{name}.png", dpi=150)
        plt.close(fig)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(O.round(3).to_string(index=False))
    print(rel.round(2).to_string(index=False))
    num = [c for c in L.columns if c not in ("region", "model")]
    print(L.groupby("region")[num].agg(lambda v: np.nanmedian(np.abs(v))).round(2).T.to_string())
    a = A.loc[A["ppe_id"] == "AeroCom"]
    print(a.groupby("region")[["f_hat", "AOD_SS_hat", "E_hat", "E_dir_hat", "tau_hat", "MEC_hat", "AOD_obs"]].first().to_string())
    print(A.groupby(["ppe_id", "region"])[["dAOD_SS", "dE", "dtau", "dMEC", "dAOD", "dAOD_SSabs", "dAOD_rest"]]
          .median().round(3).to_string())
    print(S.loc[S["qc_flag"] != "", ["region", "model", "qc_flag"]].to_string(index=False))
    print("AeroCom species-AOD sea salt share (median):", S.loc[S.ppe_id == "AeroCom"].groupby("region")["f_SS"].median().round(2).to_dict())


if __name__ == "__main__":
    main()
