#!/usr/bin/env python
"""[2026-11-30] Assumption checks for the fire-aerosol constraint exercise.

Background: AAOD = E * tau * MAC and AOD = E * tau * MEC (Zhong et al. 2022 Nat.
Commun.; 2023 Sci. Adv.), with E, tau, MAC for BC+OA. The plan
(docs/FIRE_CONSTRAINT_PLAN.md) uses AOD for the BB burden / emission and
SPEXone (POLDER) 1 - SSA for MAC. This script puts numbers on the assumptions:

  FC1  composition of AOD, AAOD and burden in the fire regions (fire season)
  FC2  BC+OA share of AOD / AAOD / burden over every member and model
  FC3  the same shares per calendar month (is another month better?)
  FC4  MAC_BC+OA (species absorption) vs MAC used so far vs MAC_total, and
       which MAC follows the column 1 - SSA
  FC5  which of E, tau, MEC / MAC carries the spread of ln AOD and ln AAOD
  FC6  rBC (Brown et al. 2021, carbon basis) vs SSA, and the MAC mixing law

All ratios are ratios of regional (season or month) means, not the per-cell
means of the pipeline columns (MAC_BC_OA, SSA, ...); both are compared in
mac_representativeness.csv.

Water: the HAM species AODs (TAU_COMP_*) exclude aerosol water, which is a
separate component (TAU_COMP_WAT, 30-45 % of AOD in the fire boxes). The BC+OA
AOD share is therefore given as a range:
    lower  = AOD_BC+OA / AOD                (all water to the other species)
    upper  = AOD_BC+OA / sum species AOD    (water shared like the dry AOD)
    central: water shared by kappa * dry volume (OA kappa 0.1, SO4 0.6, SS 1.1)
AeroCom species AODs include their water (protocol), so the three nearly agree.

Run:  PYTHONPATH=py:. .venv-1/bin/python py/fire_constraint_check.py   (< 1 min)
Out:  figure/fire_constraint/FC*.png, *.csv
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
import ifs_dry  # noqa: E402
import ppe_io  # noqa: E402
import ppe_plots as pp  # noqa: E402
import regions as reg  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

OUT = cfg.PROJECT_ROOT / "figure" / "fire_constraint"
SRC = ["africa", "amazon"]
REGIONS = SRC + ["outflow_af"]
SETS = fb.SOURCES                       # pd2024, icon2025, pd2010, AeroCom
HAM = set(fb.PPES)                      # species AOD without water
SPECIES_AOD = ["od550bc", "od550oa", "od550so4", "od550ss", "od550dust"]
# hygroscopicity and density (g cm-3), only to share the HAM water between species
KAPPA = {"bc": 0.0, "oa": 0.1, "so4": 0.6, "ss": 1.1, "dust": 0.0}
RHO = {"bc": 1.8, "oa": 1.3, "so4": 1.84, "ss": 2.17, "dust": 2.65}
# OA/OC used for BB emissions (Zhong et al. 2023 SM Table S1); HAM = 1.4
OA_OC = [("CAM5.3-Oslo", 2.6), ("CAM5-ATRAS", 1.4), ("CAM5_CTRL", 1.4), ("EC-Earth3", 1.6),
         ("ECHAM", 1.4), ("ECMWF-IFS", 1.8), ("GEOS-i33p2", 1.8), ("GFDL-AM4", 1.4),
         ("GISS-ModelE2p1p1-OMA", 1.4), ("INCA", 1.4), ("SPRINTARS", 2.6), ("TM5", 1.6)]
OA_OC_HAM, OA_OC_DEFAULT = 1.4, 1.8
# Brown et al. (2021) SM Table 9: in-situ BB aerosol (>= 85 % BC+OA mass)
BROWN_A, BROWN_B = 0.969, 0.779          # SSA550 = A - B * BC/(BC+OC)
BB_DOMINANT = 0.85
SPEC_COL = {"BC": "#257de0", "OA": "#f47230", "SO4": "#00b894", "SS": "#f2a600", "DU": "#ee7fac",
            "water / other": "#b4b4b4"}
TERM_COL = {"E": "#257de0", "τ": "#f47230", "MEC / MAC": "#00b894", "−f_AOD": "#f2a600"}


def short(pid: str) -> str:
    return "AeroCom" if pid == "AeroCom" else pp.SHORT_LABEL.get(pid, pid)


def oa_oc(pid: str, model: str) -> tuple[float, bool]:
    if pid in HAM:
        return OA_OC_HAM, True
    for key, k in OA_OC:
        if key in model:
            return k, True
    return OA_OC_DEFAULT, False


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def derive(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    ham = d["ppe_id"].isin(HAM).to_numpy()
    d["aod_bb"] = d["od550bc"] + d["od550oa"]
    d["aod_spec"] = d[SPECIES_AOD].sum(axis=1, min_count=len(SPECIES_AOD))
    d["aod_rest"] = d["od550aer"] - d["aod_spec"]          # HAM: water; AeroCom: nitrate etc.
    vol = {s: d[f"load{s}"] / RHO[s] for s in KAPPA}
    kv = sum(KAPPA[s] * vol[s] for s in KAPPA)
    w_bb = (KAPPA["oa"] * vol["oa"] / kv).where(kv > 0)
    d["aod_bb_wet"] = d["aod_bb"] + np.where(ham, d["aod_rest"].clip(lower=0) * w_bb, 0.0)
    d["fA_lo"] = d["aod_bb"] / d["od550aer"]
    d["fA_hi"] = d["aod_bb"] / d["aod_spec"]
    d["fA"] = d["aod_bb_wet"] / d["od550aer"]
    for s, col in (("bc", "od550bc"), ("oa", "od550oa"), ("so4", "od550so4"), ("ss", "od550ss"),
                   ("du", "od550dust")):
        d[f"sA_{s}"] = d[col] / d["od550aer"]
    d["sA_rest"] = d["aod_rest"] / d["od550aer"]
    for s in ("bc", "oa", "dust", "ss"):
        d[f"sa_{s}"] = d[f"abs550{s}"] / d["abs550aer"] if f"abs550{s}" in d else np.nan
    d["fa"] = d["sa_bc"] + d["sa_oa"]
    d["fa_du"] = d["sa_dust"]
    d["fB"] = d["load_BC_OA"] / d["load_total"]
    for s in ("bc", "oa", "so4", "ss", "dust"):
        d[f"sB_{s}"] = d[f"load{s}"] / d["load_total"]
    emi = d[["emibc", "emioa", "emiso2", "emiss", "emidust"]]
    d["fE"] = (d["emibc"] + d["emioa"]) / emi.sum(axis=1, min_count=5)
    B = d["load_BC_OA"] * 1e3                                 # g m-2
    d["MEC_BB"] = d["aod_bb_wet"] / B
    d["MAC_Z"] = d["abs550aer"] / B                           # Zhong: AAOD / (BC+OA)
    d["MAC_BB"] = (d["abs550bc"] + d["abs550oa"]) / B         # species absorption (ECHAM only)
    d["MAC_tot"] = d["abs550aer"] / (d["load_total"] * 1e3)
    d["MAC_BC"] = d["abs550bc"] / (d["loadbc"] * 1e3)
    d["MAC_OA"] = d["abs550oa"] / (d["loadoa"] * 1e3)
    d["omSSA"] = d["abs550aer"] / d["od550aer"]
    d["SSA_rm"] = 1.0 - d["omSSA"]
    d["omSSA_BB"] = (d["abs550bc"] + d["abs550oa"]) / d["aod_bb_wet"]
    d["rBC_m"] = d["loadbc"] / d["load_BC_OA"]
    k = np.array([oa_oc(p, m)[0] for p, m in zip(d["ppe_id"], d["model"].astype(str))])
    d["oa_oc"] = k
    d["oa_oc_known"] = [oa_oc(p, m)[1] for p, m in zip(d["ppe_id"], d["model"].astype(str))]
    d["BC_TC"] = d["rBC_m"] / (d["rBC_m"] + (1.0 - d["rBC_m"]) / k)
    d["tau_E"] = d["lifetime_BC_OA"]                          # days, = B / E
    outflow = d["region"].map(lambda r: reg.REGIONS[r].get("role") == "outflow")
    d.loc[outflow, "tau_E"] = np.nan                          # no local source
    return d


def load_seasonal():
    df, obs = fb.load(REGIONS)
    return derive(df), obs


# def load_monthly() -> pd.DataFrame:  # [2026-11-30, old] fire regions only
def load_monthly(regions=None) -> pd.DataFrame:
    """[2026-11-30] ``regions`` (default: the fire regions) so the sea-salt constraint can reuse it."""
    REGIONS_ = list(regions) if regions is not None else REGIONS
    parts = []
    for path, pid in ((cfg.REGIONAL_MONTHLY, None),
                      (cfg.REGIONAL_DIR / "icon2025_regional_monthly.parquet", None),
                      (cfg.PROJECT_ROOT / "Data" / "tables" / "aerocom_regional_monthly.parquet", "AeroCom")):
        t = pd.read_parquet(path)
        t = t.loc[t["region"].isin(REGIONS_)].copy()
        if pid:
            t["ppe_id"] = pid
            t = ifs_dry.to_dry(t)  # [2026-12-17] IFS sea salt is reported at 80 % RH
        parts.append(t)
    m = pd.concat(parts, ignore_index=True, sort=False)
    m = ppe_io.add_budget_columns(m, mask_outflow_lifetimes=False)
    m["model"] = m["model"].astype(str)
    m["month"] = pd.to_datetime(m["time"]).dt.month
    aer = m["ppe_id"] == "AeroCom"
    m.loc[aer & ~m["lifetime_BC_OA"].between(0.3, 50.0), "lifetime_BC_OA"] = np.nan
    return derive(m)


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
SHARE_COLS = ["fA_lo", "fA", "fA_hi", "fa", "fa_du", "fB", "fE", "od550aer", "abs550aer", "SSA_rm",
              "MAC_Z", "MAC_BB", "MAC_tot", "MEC_BB", "tau_E", "rBC_m", "BC_TC"]


def q(s: pd.Series, p: float) -> float:
    s = s.dropna()
    return float(s.quantile(p)) if len(s) else np.nan


def share_table(d: pd.DataFrame, keys) -> pd.DataFrame:
    rows = []
    for key, g in d.groupby(keys, sort=False):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        row["n"] = int(g["od550aer"].notna().sum())
        for c in SHARE_COLS:
            row[f"{c}_med"] = q(g[c], 0.5)
            row[f"{c}_p05"] = q(g[c], 0.05)
            row[f"{c}_p95"] = q(g[c], 0.95)
        row["frac_fB_ge_0.85"] = float((g["fB"] >= BB_DOMINANT).mean()) if g["fB"].notna().any() else np.nan
        row["frac_fA_ge_0.85"] = float((g["fA"] >= BB_DOMINANT).mean()) if g["fA"].notna().any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def rstat(x, y, through_origin=False) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return dict(n=int(ok.sum()), r=np.nan, r2=np.nan, slope=np.nan, p=np.nan)
    s = pp.fit_stats(x[ok], y[ok], through_origin=through_origin)
    return dict(n=int(s["n"]), r=s["r"], r2=s["r2"], slope=s["slope"], p=s["p"])


def mac_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pid, region), g in d.groupby(["ppe_id", "region"], sort=False):
        row = dict(ppe_id=pid, region=region, n=len(g),
                   MAC_tot_over_MAC_Z_med=q(g["MAC_tot"] / g["MAC_Z"], 0.5),
                   MAC_BB_over_MAC_Z_med=q(g["MAC_BB"] / g["MAC_Z"], 0.5),
                   MAC_Z_cv=float(g["MAC_Z"].std() / g["MAC_Z"].mean()),
                   fB_cv=float(g["fB"].std() / g["fB"].mean()))
        for name, (x, y, o) in {
            "MAC_Z~MAC_tot": ("MAC_Z", "MAC_tot", False),
            "MAC_Z~MAC_BB": ("MAC_Z", "MAC_BB", False),
            "MAC_Z~pipeline_MAC_BC_OA": ("MAC_Z", "MAC_BC_OA", False),
            "1-SSA~MAC_Z": ("omSSA", "MAC_Z", False),
            "1-SSA~MAC_tot": ("omSSA", "MAC_tot", False),
            "1-SSA~MAC_BB": ("omSSA", "MAC_BB", False),
            "1-SSA~MAC_Z_origin": ("omSSA", "MAC_Z", True),
            "1-SSA_BB~MAC_BB_origin": ("omSSA_BB", "MAC_BB", True),
            "rBC~MAC_Z": ("rBC_m", "MAC_Z", False),
            "rBC~MAC_BB": ("rBC_m", "MAC_BB", False),
            "rBC~SSA": ("rBC_m", "SSA_rm", False),
        }.items():
            s = rstat(g[x], g[y], o)
            row[f"r[{name}]"] = s["r"]
            row[f"R2[{name}]"] = s["r2"]
            if o:
                row[f"slope[{name}]"] = s["slope"]
        rows.append(row)
    return pd.DataFrame(rows)


def variance_table(d: pd.DataFrame) -> pd.DataFrame:
    """Share of var(ln Y) carried by each term X of ln Y = sum X: cov(X, lnY) / var(lnY).
    The shares add to 1; a negative share means the term damps the spread."""
    rows = []
    for (pid, region), g in d.loc[d["region"].isin(SRC)].groupby(["ppe_id", "region"], sort=False):
        lnE, lnT = np.log(g["emi_BC_OA"]), np.log(g["tau_E"])
        lnMEC, lnMAC, lnf = np.log(g["MEC_BB"]), np.log(g["MAC_Z"]), np.log(g["fA"])
        # total-aerosol budget (Zhong et al. 2022): E_tot = SO4-eq. source of all species
        # (AeroCom reports no DMS / SO4 emission: plain mass sum with SO2 as SO2, "lifetime_mass")
        e_k, b_k = ("emi_total", "load_total") if pid == "AeroCom" else ("emi_lt", "load_lt")
        lnEt, lnTt = np.log(g[e_k]), np.log(g[b_k] / g[e_k])
        lnMECt, lnMACt = np.log(g["od550aer"] / g[b_k]), np.log(g["abs550aer"] / g[b_k])
        targets = {
            "ln AOD_BC+OA": (np.log(g["aod_bb_wet"]), {"E": lnE, "τ": lnT, "MEC / MAC": lnMEC}),
            "ln AOD": (np.log(g["od550aer"]), {"E": lnE, "τ": lnT, "MEC / MAC": lnMEC, "−f_AOD": -lnf}),
            "ln AAOD": (np.log(g["abs550aer"]), {"E": lnE, "τ": lnT, "MEC / MAC": lnMAC}),
            "ln AOD (total)": (np.log(g["od550aer"]), {"E": lnEt, "τ": lnTt, "MEC / MAC": lnMECt}),
            "ln AAOD (total)": (np.log(g["abs550aer"]), {"E": lnEt, "τ": lnTt, "MEC / MAC": lnMACt}),
        }
        for tname, (y, terms) in targets.items():
            frame = pd.concat([y.rename("y")] + [v.rename(k) for k, v in terms.items()], axis=1)
            frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
            if len(frame) < 5:
                continue
            vy = frame["y"].var()
            row = dict(ppe_id=pid, region=region, target=tname, n=len(frame), sd_lnY=float(np.sqrt(vy)),
                       closure=float((frame[list(terms)].sum(axis=1) - frame["y"]).std()))
            for k in terms:
                row[f"share_{k}"] = float(frame[k].cov(frame["y"]) / vy)
                row[f"sd_{k}"] = float(frame[k].std())
                row[f"r_{k}"] = float(np.corrcoef(frame[k], frame["y"])[0, 1])
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def _bar_stack(ax, x, parts: dict, width=0.8, label_min=0.08):
    bottom = np.zeros(len(x))
    for name, vals in parts.items():
        vals = np.nan_to_num(np.asarray(vals, float))
        ax.bar(x, vals, width, bottom=bottom, color=SPEC_COL[name], edgecolor="white", linewidth=1.5,
               label=name)
        for xi, b, v in zip(x, bottom, vals):
            if v >= label_min:
                ax.text(xi, b + v / 2, f"{v:.0%}", ha="center", va="center", fontsize=7, color="#222")
        bottom = bottom + vals


def fig_composition(d: pd.DataFrame):
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), constrained_layout=True)
    groups = [(r, p) for r in REGIONS for p in SETS]
    x = np.arange(len(groups)) + np.repeat(np.arange(len(REGIONS)), len(SETS)) * 0.8
    med = d.groupby(["region", "ppe_id"]).median(numeric_only=True)

    def col(c):
        return [med.loc[(r, p), c] if (r, p) in med.index and c in med else np.nan for r, p in groups]

    def norm(parts):
        tot = np.nansum(np.vstack([np.nan_to_num(np.asarray(v, float)) for v in parts.values()]), axis=0)
        return {k: np.asarray(v, float) / np.where(tot > 0, tot, np.nan) for k, v in parts.items()}

    parts = {"BC": col("sA_bc"), "OA": col("sA_oa"), "SO4": col("sA_so4"), "SS": col("sA_ss"),
             "DU": col("sA_du"), "water / other": np.clip(np.nan_to_num(col("sA_rest")), 0, None)}
    _bar_stack(axes[0], x, norm(parts))
    axes[0].set_title("a  AOD₅₅₀ by component (ensemble median of each share). HAM species AODs exclude water: "
                      "grey = aerosol water (ECHAM, ICON) or unreported species (AeroCom)", loc="left", fontsize=10, pad=16)
    parts = {"BC": col("sa_bc"), "OA": col("sa_oa"), "SS": col("sa_ss"), "DU": col("sa_dust")}
    parts["water / other"] = 1 - np.nansum(np.vstack([np.nan_to_num(v) for v in parts.values()]), axis=0)
    parts = {k: np.where(np.isnan(col("sa_bc")), np.nan, v) for k, v in parts.items()}
    _bar_stack(axes[1], x, parts)
    axes[1].set_title("b  AAOD₅₅₀ by component (ECHAM species absorption; ICON and AeroCom tables have total AAOD only)",
                      loc="left", fontsize=10, pad=16)
    parts = {"BC": col("sB_bc"), "OA": col("sB_oa"), "SO4": col("sB_so4"), "SS": col("sB_ss"), "DU": col("sB_dust")}
    _bar_stack(axes[2], x, norm(parts))
    axes[2].set_title("c  Dry column burden by species", loc="left", fontsize=10, pad=16)
    for ax in axes:
        ax.set_xticks(x, [short(p) for _, p in groups], fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("share")
        ax.spines[["top", "right"]].set_visible(False)
        for i, r in enumerate(REGIONS):
            xc = x[i * len(SETS):(i + 1) * len(SETS)].mean()
            ax.text(xc, 1.02, f"{r} ({season(r)})",
                    ha="center", fontsize=9, transform=ax.get_xaxis_transform())
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside right center", frameon=False)
    fig.suptitle("FC1  What makes up AOD, AAOD and burden in the fire regions (fire season)", fontsize=12)
    return fig


def season(region: str) -> str:
    return "".join(fb.MONTH[m - 1] for m in reg.REGIONS[region]["season_months"])


def _boxes(ax, d, col, region, ylabel, ref=None):
    data, labels, pos = [], [], []
    for i, pid in enumerate(SETS):
        v = d.loc[(d["region"] == region) & (d["ppe_id"] == pid), col].dropna()
        if len(v):
            data.append(v.to_numpy())
            labels.append(short(pid))
            pos.append(i)
    if not data:
        ax.text(0.5, 0.5, "not available", ha="center", va="center", transform=ax.transAxes, color="#777")
        ax.set_xticks([])
        return
    bp = ax.boxplot(data, positions=pos, widths=0.55, whis=(5, 95), showfliers=False, patch_artist=True)
    for patch, i in zip(bp["boxes"], pos):
        patch.set_facecolor(fb._style(SETS[i])["color"])
        patch.set_alpha(0.35)
    for med in bp["medians"]:
        med.set_color("k")
    if col == "fA":
        for i, pid in zip(pos, labels):
            g = d.loc[(d["region"] == region) & (d["ppe_id"] == SETS[i])]
            lo, hi = g["fA_lo"].median(), g["fA_hi"].median()
            ax.plot([i + 0.36] * 2, [lo, hi], color="#555", lw=2)
            ax.plot(i + 0.36, lo, "v", color="#555", ms=5)
            ax.plot(i + 0.36, hi, "^", color="#555", ms=5)
    if ref is not None:
        ax.axhline(ref, color="#999", ls="--", lw=1)
    ax.set_xticks(pos, labels, fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)


def fig_distributions(d):
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
    rows = [("fA", "AOD$_{BC+OA}$ / AOD"), ("fa", "AAOD$_{BC+OA}$ / AAOD"), ("fB", "burden$_{BC+OA}$ / total")]
    for i, (col, lab) in enumerate(rows):
        for j, region in enumerate(REGIONS):
            _boxes(axes[i, j], d, col, region, lab, ref=BB_DOMINANT)
            if i == 0:
                axes[i, j].set_title(f"{region} ({season(region)})", fontsize=10)
    axes[0, 0].text(0.02, 0.04, "box: 5–25–50–75–95 %, κ-shared water\n▼▲ water to others / water ∝ dry AOD",
                    transform=axes[0, 0].transAxes, fontsize=7, color="#444")
    axes[0, 2].text(0.98, BB_DOMINANT + 0.01, "0.85 (Brown 2021 BB criterion)", ha="right", va="bottom",
                    fontsize=7, color="#777", transform=axes[0, 2].get_yaxis_transform())
    fig.suptitle("FC2  BC+OA share of AOD, AAOD and burden over members (ECHAM, ICON) and models (AeroCom)",
                 fontsize=12)
    return fig


def fig_monthly(m, om):
    fig, axes = plt.subplots(3, 3, figsize=(14, 10.5), constrained_layout=True, sharex=True)
    med = m.groupby(["ppe_id", "region", "month"]).median(numeric_only=True)
    months = np.arange(1, 13)
    for j, region in enumerate(REGIONS):
        for ax in axes[:, j]:
            for mo in reg.REGIONS[region]["season_months"]:
                ax.axvspan(mo - 0.5, mo + 0.5, color="#f0f0f0", zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
        for pid in SETS:
            st = fb._style(pid)
            if (pid, region) not in med.index.droplevel(2):
                continue
            g = med.loc[(pid, region)].reindex(months)
            axes[0, j].fill_between(months, g["fA_lo"], g["fA_hi"], color=st["color"], alpha=0.15, lw=0)
            axes[0, j].plot(months, g["fA"], marker=st["marker"], color=st["color"], ms=4, lw=1.5, label=short(pid))
            if g["fa"].notna().any():
                axes[1, j].plot(months, g["fa"], marker=st["marker"], color=st["color"], ms=4, lw=1.5,
                                label=f"{short(pid)} BC+OA")
                axes[1, j].plot(months, g["fa_du"], marker=st["marker"], color=st["color"], ms=3, lw=1,
                                ls=":", label=f"{short(pid)} dust")
            axes[2, j].plot(months, g["od550aer"], marker=st["marker"], color=st["color"], ms=4, lw=1.5,
                            label=f"{short(pid)} AOD")
        for obs_pid in ("pd2024", "pd2010"):
            o = om.loc[(om["region"] == region) & (om["ppe_id"] == obs_pid) & (om["variable"] == "AOD")]
            if len(o):
                name = o["obs"].iloc[0]
                o = o.groupby("month")["mean"].mean().reindex(months)
                axes[2, j].plot(months, o.values, "s--", color=fb.OBS_COLOR[name], ms=5, lw=1,
                                label=f"{name} AOD")
        axes[0, j].axhline(BB_DOMINANT, color="#999", ls="--", lw=1)
        axes[0, j].set_ylim(0, 1)
        axes[1, j].set_ylim(0, 1.02)
        axes[0, j].set_title(f"{region} (grey: current season {season(region)})", fontsize=10)
        axes[2, j].set_xticks(months, list(fb.MONTH))
    axes[0, 0].set_ylabel("AOD$_{BC+OA}$ / AOD\n(band: water attribution range)")
    axes[1, 0].set_ylabel("share of AAOD (ECHAM)")
    axes[2, 0].set_ylabel("AOD₅₅₀ (median)")
    axes[0, 2].legend(fontsize=8, frameon=False)
    axes[1, 2].legend(fontsize=7, frameon=False, ncol=2)
    axes[2, 2].legend(fontsize=7, frameon=False)
    fig.suptitle("FC3  Monthly BC+OA share of AOD and AAOD, and AOD level (models: ensemble median; "
                 "ECHAM 24-25 = Aug 2024–Jul 2025)", fontsize=12)
    return fig


def _scatter(ax, d, region, x, y, sets=SETS, origin=False, one_to_one=False):
    txt = []
    for pid in sets:
        g = d.loc[(d["region"] == region) & (d["ppe_id"] == pid), [x, y]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(g) < 3:
            continue
        st = fb._style(pid)
        if pid == "AeroCom":
            ax.scatter(g[x], g[y], s=28, marker="D", facecolors="white", edgecolors="k", lw=1, zorder=4)
        else:
            ax.scatter(g[x], g[y], s=6, color=st["color"], alpha=0.45, lw=0)
        s = rstat(g[x], g[y], origin)
        if np.isfinite(s["r"]):
            xx = np.linspace(0 if origin else g[x].min(), g[x].max(), 20)
            if origin:
                ax.plot(xx, s["slope"] * xx, color=st["color"], lw=1.2)
            txt.append(f"{short(pid)}: r={s['r']:.2f}" + (f", k={s['slope']:.1f}" if origin else ""))
    if one_to_one:
        lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.plot(lim, lim, color="#999", ls="--", lw=1)
    ax.text(0.02, 0.98, "\n".join(txt), transform=ax.transAxes, va="top", fontsize=7,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    ax.spines[["top", "right"]].set_visible(False)


def fig_mac(d):
    fig, axes = plt.subplots(3, 4, figsize=(16, 11), constrained_layout=True)
    for i, region in enumerate(REGIONS):
        _scatter(axes[i, 0], d, region, "MAC_Z", "MAC_BB", sets=("pd2024", "pd2010"), one_to_one=True)
        _scatter(axes[i, 1], d, region, "MAC_Z", "MAC_tot")
        _scatter(axes[i, 2], d, region, "omSSA", "MAC_Z", origin=True)
        _scatter(axes[i, 3], d, region, "omSSA", "MAC_tot", origin=True)
        axes[i, 0].set_ylabel(f"{region}\nMAC$_{{BC+OA}}$ species [m² g⁻¹]")
        axes[i, 1].set_ylabel("MAC$_{total}$ = AAOD / total burden")
        axes[i, 2].set_ylabel("MAC$_Z$ = AAOD / (BC+OA)")
        axes[i, 3].set_ylabel("MAC$_{total}$")
    for ax, lab in zip(axes[-1], ["MAC$_Z$ = AAOD / (BC+OA) burden", "MAC$_Z$", "1 − SSA (column)", "1 − SSA (column)"]):
        ax.set_xlabel(lab)
    axes[0, 0].set_title("a  species MAC vs MAC$_Z$ (ECHAM, 1:1)", fontsize=10, loc="left")
    axes[0, 1].set_title("b  MAC$_{total}$ vs MAC$_Z$ (ratio = f$_B$)", fontsize=10, loc="left")
    axes[0, 2].set_title("c  MAC$_Z$ vs 1 − SSA, through origin", fontsize=10, loc="left")
    axes[0, 3].set_title("d  MAC$_{total}$ vs 1 − SSA, through origin", fontsize=10, loc="left")
    fig.suptitle("FC4  Is MAC of BC+OA representative of MAC_total, and which MAC does 1 − SSA constrain? "
                 "(ratio of regional fire-season means)", fontsize=12)
    return fig


def fig_variance(vt):
    tnames = ["ln AOD_BC+OA", "ln AOD", "ln AAOD", "ln AOD (total)", "ln AAOD (total)"]
    fig, axes = plt.subplots(len(SRC), len(tnames), figsize=(23, 7.5), constrained_layout=True, sharey=True)
    terms = list(TERM_COL)
    for i, region in enumerate(SRC):
        for j, t in enumerate(tnames):
            ax = axes[i, j]
            sub = vt.loc[(vt["region"] == region) & (vt["target"] == t)].set_index("ppe_id").reindex(SETS)
            w = 0.2
            for k, term in enumerate(terms):
                col = f"share_{term}"
                if col not in sub or sub[col].isna().all():
                    continue
                ax.bar(np.arange(len(SETS)) + (k - 1.5) * w, sub[col], w * 0.9, color=TERM_COL[term],
                       label=term if (i == 0 and j == 1) else None)
            for n, pid in enumerate(SETS):
                if pid in sub.index and np.isfinite(sub.loc[pid, "sd_lnY"]):
                    ax.text(n, 1.30, f"σ={sub.loc[pid, 'sd_lnY']:.2f}\nr_E={sub.loc[pid, 'r_E']:.2f}",
                            ha="center", fontsize=7)
            ax.axhline(0, color="#666", lw=0.8)
            ax.set_xticks(np.arange(len(SETS)), [short(p) for p in SETS], fontsize=8)
            ax.set_ylim(-0.65, 1.5)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title({"ln AOD_BC+OA": "ln AOD$_{BC+OA}$ = ln E + ln τ + ln MEC$_{BB}$",
                              "ln AOD": "ln AOD = ln E + ln τ + ln MEC$_{BB}$ − ln f$_{AOD}$",
                              "ln AAOD": "ln AAOD = ln E + ln τ + ln MAC$_Z$",
                              "ln AOD (total)": "total budget: ln AOD = ln E$_{tot}$ + ln τ$_{tot}$ + ln MEC$_{tot}$",
                              "ln AAOD (total)": "total budget: ln AAOD = ln E$_{tot}$ + ln τ$_{tot}$ + ln MAC$_{tot}$",
                              }[t], fontsize=10)
        axes[i, 0].set_ylabel(f"{region}\nshare of var(ln Y)")
    fig.legend(loc="outside right center", frameon=False)
    fig.suptitle("FC5  Which term carries the model spread? cov(ln X, ln Y) / var(ln Y); shares add to 1 "
                 "(σ = sd of ln Y, r_E = corr(ln E, ln Y))", fontsize=12)
    return fig


def fig_rbc(d, obs):
    fig, axes = plt.subplots(len(REGIONS), 2, figsize=(12, 11), constrained_layout=True)
    xx = np.linspace(0, 0.3, 20)
    for i, region in enumerate(REGIONS):
        ax = axes[i, 0]
        _scatter(ax, d, region, "BC_TC", "SSA_rm")
        ax.plot(xx, BROWN_A - BROWN_B * xx, color="#6a4ce2", lw=2, label="Brown 2021 in situ (BB ≥ 85 % BC+OA)")
        for pid, name in (("pd2024", "SPEXone"), ("pd2010", "POLDER")):
            v = fb.obs_value(obs, region, pid, "1-SSA")
            if v:
                ax.axhline(1 - v["used"], color=fb.OBS_COLOR[name], ls=":", lw=1.2, label=f"{name} SSA")
        ax.set_ylabel(f"{region}\nSSA₅₅₀ column")
        ax.legend(fontsize=7, frameon=False, loc="lower left")
        ax2 = axes[i, 1]
        _scatter(ax2, d, region, "rBC_m", "MAC_Z")
        g = d.loc[(d["region"] == region) & d["ppe_id"].isin(["pd2024", "pd2010"])]
        if g["MAC_BC"].notna().any():
            mbc, moa = g["MAC_BC"].median(), g["MAC_OA"].median()
            r = np.linspace(0, max(0.2, g["rBC_m"].max()), 20)
            ax2.plot(r, r * mbc + (1 - r) * moa, color="#6a4ce2", lw=2,
                     label=f"ECHAM mixing: r·{mbc:.1f} + (1−r)·{moa:.2f}")
            ax2.legend(fontsize=7, frameon=False, loc="lower right")
        ax2.set_ylabel("MAC$_Z$ [m² g⁻¹]")
    axes[-1, 0].set_xlabel("BC / (BC + OC)  (carbon basis, model OA/OC)")
    axes[-1, 1].set_xlabel("rBC = BC / (BC + OA)  (mass basis)")
    axes[0, 0].set_title("a  column SSA vs BC:TC with the Brown et al. relation", fontsize=10, loc="left")
    axes[0, 1].set_title("b  MAC$_Z$ vs rBC; line = MAC$_{BC}$ and MAC$_{OA}$ mixing (ECHAM medians)",
                         fontsize=10, loc="left")
    fig.suptitle("FC6  rBC as a route to MAC (Brown et al. 2021; Zhong et al. 2023 F3)", fontsize=12)
    return fig


def rbc_table(d, obs) -> pd.DataFrame:
    """Model SSA against the Brown et al. relation at the model's own BC:TC, and the
    BC:TC / rBC that the observed SSA implies through that relation."""
    rows = []
    for (pid, region), g in d.groupby(["ppe_id", "region"], sort=False):
        btc = g["BC_TC"].median()
        row = dict(ppe_id=pid, region=region, BC_TC_med=btc, rBC_med=g["rBC_m"].median(),
                   oa_oc_med=g["oa_oc"].median(), oa_oc_known=float(np.mean(g["oa_oc_known"])),
                   SSA_model_med=g["SSA_rm"].median(), SSA_brown_at_model_BC_TC=BROWN_A - BROWN_B * btc,
                   MAC_BC_med=g["MAC_BC"].median(), MAC_OA_med=g["MAC_OA"].median(),
                   frac_fB_ge_0_85=float((g["fB"] >= BB_DOMINANT).mean()))
        row["dSSA_model_minus_brown"] = row["SSA_model_med"] - row["SSA_brown_at_model_BC_TC"]
        v = fb.obs_value(obs, region, pid, "1-SSA")
        if v:
            ssa_o = 1.0 - v["used"]
            btc_o = (BROWN_A - ssa_o) / BROWN_B
            k = row["oa_oc_med"]
            row.update(obs=v["obs"], SSA_obs=ssa_o, BC_TC_from_obs=btc_o,
                       rBC_from_obs=btc_o / (btc_o + (1.0 - btc_o) * k))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d, obs = load_seasonal()
    m = load_monthly()
    om = pd.read_parquet(cfg.REGIONAL_DIR / "obs_monthly.parquet")
    om = om.loc[om["region"].isin(REGIONS)].copy()

    st = share_table(d, ["ppe_id", "region"])
    st.to_csv(OUT / "shares_seasonal.csv", index=False)
    mt = share_table(m, ["ppe_id", "region", "month"])
    ob = (om.loc[om["variable"].isin(["AOD", "SSA"])]
          .pivot_table(index=["ppe_id", "region", "month"], columns="variable", values=["mean", "n"], aggfunc="mean"))
    ob.columns = [f"obs_{v}_{s}" for s, v in ob.columns]
    mt = mt.merge(ob.reset_index(), on=["ppe_id", "region", "month"], how="left")
    mt.to_csv(OUT / "shares_monthly.csv", index=False)
    mac = mac_table(d)
    mac.to_csv(OUT / "mac_representativeness.csv", index=False)
    vt = variance_table(d)
    vt.to_csv(OUT / "variance_decomposition.csv", index=False)
    rt = rbc_table(d, obs)
    rt.to_csv(OUT / "rbc_brown.csv", index=False)

    figs = {"FC1_composition": fig_composition(d), "FC2_bb_share_distributions": fig_distributions(d),
            "FC3_monthly_bb_share": fig_monthly(m, om), "FC4_mac_representativeness": fig_mac(d),
            "FC5_variance_decomposition": fig_variance(vt), "FC6_rbc_brown": fig_rbc(d, obs)}
    for name, fig in figs.items():
        fig.savefig(OUT / f"{name}.png", dpi=150)
        plt.close(fig)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    print(st[["ppe_id", "region", "n", "fA_lo_med", "fA_med", "fA_hi_med", "fa_med", "fa_p05", "fa_du_med",
              "fB_med", "fE_med", "frac_fA_ge_0.85", "frac_fB_ge_0.85"]].round(3).to_string(index=False))
    print(mac[["ppe_id", "region", "MAC_tot_over_MAC_Z_med", "MAC_BB_over_MAC_Z_med", "r[MAC_Z~MAC_tot]",
               "r[MAC_Z~MAC_BB]", "r[MAC_Z~pipeline_MAC_BC_OA]", "r[1-SSA~MAC_Z]", "r[1-SSA~MAC_tot]",
               "r[1-SSA~MAC_BB]", "R2[1-SSA~MAC_Z_origin]", "slope[1-SSA~MAC_Z_origin]"]].round(2).to_string(index=False))
    print(vt[["ppe_id", "region", "target", "n", "sd_lnY", "share_E", "share_τ", "share_MEC / MAC",
              "share_−f_AOD", "r_E"]].round(2).to_string(index=False))
    print("written to", OUT)


if __name__ == "__main__":
    main()
