"""Species figure book: density panels with regressions, R², obs constraints, captions.

[2026-11-24] One ordered set of figures per species (bb, du, ss), written to
``figure/species_book/<species>/`` with a CAPTIONS.md, so the many notebook
figures do not have to be searched. Nothing here changes a table; it reads

* Data/PPE_regional/ppe_regional_seasonal.parquet      (pd2024, pd2010)
* Data/PPE_regional/icon2025_regional_seasonal.parquet (icon2025, last 12 months)
* tables/aerocom_regional_seasonal.parquet             (AeroCom AP3 2010)
* Data/PPE_regional/obs_regional.parquet               (SPEXone, POLDER, GPCP)

Each point is one PPE member or one AeroCom model, averaged over the region's
season (``regions.REGIONS[r]['season_months']``) - the unit of Zhong et al.
2022 (Nat. Commun. 13:5914) and 2023 (Sci. Adv. 9:eadi3568).

Figure order per species
  A  optics      MAC vs 1-SSA (species, then columnar), MEC vs AE (species,
                 then columnar)
  B  lifetime    1/tau vs AE, 1/tau vs Pr, plane 1/tau = a*Pr + b*AE + c
                 (Zhong 2022 Eq. 2 / Zhong 2023 Eq. 3), species then columnar
  C  screen      R² of every candidate predictor for MAC, MEC and 1/tau, per
                 source and region, to find the strongest relationships

Fits are least squares across the members of one source in one region, with
an intercept, except MAC vs 1-SSA, which goes through the origin: AAOD =
AOD*(1-SSA) gives MAC = MEC*(1-SSA), so the slope is an effective MEC (as in
the notebooks). Goodness of fit from the residuals: R² = 1 - SS_res/SS_tot
(SS_tot about the mean, also for the origin fit) and RMSE = sqrt(SS_res/n).
A fit with slope p >= 0.05 is labelled n.s. and gives no constrained value.

The whole book is also written as one PDF (figure_book.pdf): title page with
conventions, then per species each figure with its caption and fit table.

[2026-11-27] One AE for all species: per point the first available of
  AE_550_865 (from AODs) > AE_550_870 > ANG_550nm_865nm_f (archived) >
  AE_440_550 > ANG_440nm_670nm_f
so ECHAM uses 550-865 from AODs, ICON its archived 550-865, AeroCom 550-865
(4 models), else 550-870, else 440-550. The statistics block lists how many
points came from each pair. Observations: SPEXone 550-865 for the 2024-25
PPEs, POLDER 550-870 for ECHAM 2010 and AeroCom (POLDER has no 865 nm). ICON
(archived AE) gets no constrained value.

Usage:  PYTHONPATH=py:. python py/figure_book.py [--species bb du ss]
"""

from __future__ import annotations

import argparse
import itertools
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from scipy.stats import gaussian_kde, linregress  # noqa: E402

import PPE_set as cfg  # noqa: E402
import ifs_dry  # noqa: E402
import ppe_io  # noqa: E402
import ppe_plots as pp  # noqa: E402
import regions as reg  # noqa: E402

ROOT = cfg.PROJECT_ROOT
OUT = ROOT / "figure" / "species_book"
# [2026-11-24 storage, old] AEROCOM_SEASONAL = ROOT / "tables" / "aerocom_regional_seasonal.parquet"
AEROCOM_SEASONAL = ROOT / "Data" / "tables" / "aerocom_regional_seasonal.parquet"
ICON_SEASONAL = cfg.REGIONAL_DIR / "icon2025_regional_seasonal.parquet"
OBS_REGIONAL = cfg.REGIONAL_DIR / "obs_regional.parquet"

SOURCES = ("pd2024", "icon2025", "pd2010", "AeroCom")
PPES = ("pd2024", "icon2025", "pd2010")
PAIR = {"pd2024": "SPEXone", "icon2025": "SPEXone", "pd2010": "POLDER", "AeroCom": "POLDER"}
OBS_COLOR = {"SPEXone": "#e6550d", "POLDER": "#756bb1", "GPCP": "#3182bd"}
P_MAX = 0.05
SCREEN_MIN_N = 8  # the screen ignores fits over fewer members / models (AeroCom 865 nm: 4 models)
MONTH = "JFMAMJJASOND"

AE_SETS = {
    "440_550": {"pd2024": "AE_440_550", "pd2010": "AE_440_550", "icon2025": "ANG_440nm_670nm_f",
                "AeroCom": "AE_440_550"},
    "550_865": {"pd2024": "AE_550_865", "pd2010": "AE_550_865", "icon2025": "ANG_550nm_865nm_f",
                "AeroCom": "AE_550_870"},
}
# [2026-11-27] one AE per point: first available pair in this order (865 nm first)
AE_PRIORITY = ["AE_550_865", "AE_550_870", "ANG_550nm_865nm_f", "AE_440_550", "ANG_440nm_670nm_f"]
AE_SETS["combined"] = {p: "AE" for p in ("pd2024", "pd2010", "icon2025", "AeroCom")}
# observation paired with the combined AE: SPEXone has 865 nm, POLDER only 870 nm
AE_OBS_FOR = {"pd2024": "AE_550_865", "icon2025": "AE_550_865", "pd2010": "AE_550_870", "AeroCom": "AE_550_870"}
AE_NAME = {"AE": "865 nm first", "AE_440_550": "440–550", "AE_550_865": "550–865", "AE_550_870": "550–870",
           "ANG_440nm_670nm_f": "440–670 archived", "ANG_550nm_865nm_f": "550–865 archived"}
# observation variable for an x column (None: not observed)
OBS_VAR = {"1-SSA": "SSA", "AE_440_550": "AE_440_550", "AE_550_865": "AE_550_865",
           "AE_550_870": "AE_550_870", "precip_acc": "precip", "od550aer": "AOD", "abs550aer": "AAOD"}

SPECIES = {
    "bb": dict(
        name="Biomass burning (BC+OA)", regions=["africa", "amazon", "outflow_af"], ae="combined",
        mac="MAC_BC_OA", mac_x="1-SSA", mec=None, lifetime="lifetime_BC_OA",
        model_only=["rBC", "dust_frac", "ustar_acrit"],
        mec_note="BB has no species MEC in the tables (MEC_BC_OA is not built); the columnar MEC is shown."),
    "du": dict(
        name="Mineral dust", regions=["sahara", "australia", "atacama", "outflow_sahara"], ae="combined",
        mac="MAC_du", mac_x="1-SSA", mec="MEC_du", lifetime="lifetime_du",
        model_only=["dust_frac", "ustar_acrit", "SSA_du"],
        mac_note="MAC_du exists for the ECHAM PPEs only (no species absorption in ICON / AeroCom tables)."),
    "ss": dict(
        # name="Sea salt", regions=["SAO_SOND", "SPO_DJF", "STPO_AMJ"], ae="combined",  # [2026-12-10, old]
        name="Sea salt", regions=["SAO_SOND", "SPO_DJF", "STPO_AMJ", "SSPO_AMJ", "STPO_W_AMJ", "SIO_DJF"], ae="combined",
        mac=None, mac_x="1-SSA", mec="MEC_ss", lifetime="lifetime_ss",
        model_only=["relhum_sfc", "stress_water", "ss_burden_frac", "SSA_ss"],
        mac_note="Sea salt is non-absorbing: no species MAC; the columnar MAC is shown."),
}
LABELS = {
    "MAC_BC_OA": "MAC$_{BC+OA}$ [m² g⁻¹]", "MAC_du": "MAC$_{DU}$ [m² g⁻¹]",
    "MAC_total": "MAC$_{total}$ [m² g⁻¹]", "MEC": "MEC$_{total}$ [m² g⁻¹]",
    "MEC_du": "MEC$_{DU}$ [m² g⁻¹]", "MEC_ss": "MEC$_{SS}$ [m² g⁻¹]",
    "1-SSA": "1 − SSA$_{550}$ (column) [–]", "precip_acc": "precipitation [mm day⁻¹]",
    "inv_lifetime_BC_OA": "1/τ$_{BC+OA}$ [day⁻¹]", "inv_lifetime_du": "1/τ$_{DU}$ [day⁻¹]",
    "inv_lifetime_ss": "1/τ$_{SS}$ [day⁻¹]", "inv_lifetime": "1/τ$_{total}$ [day⁻¹]",
    "od550aer": "AOD$_{550}$", "abs550aer": "AAOD$_{550}$", "rBC": "rBC = BC/(BC+OA)",
    "dust_frac": "dust AOD fraction", "ustar_acrit": "u* / u*$_{crit}$", "relhum_sfc": "surface RH",
    "stress_water": "wind stress over water", "ss_burden_frac": "SS / (SS+SO₄) burden",
    "SSA_du": "SSA$_{DU}$", "SSA_ss": "SSA$_{SS}$", "AE": "AE (550–865 nm first)",
    # [2026-11-24] driver figures
    "SSA": "SSA$_{550}$ (column)", "od550dust": "AOD$_{DU,550}$", "od550ss": "AOD$_{SS,550}$",
    "od550_BC_OA": "AOD$_{BC+OA,550}$", "emi_du": "DU emission [kg m⁻² s⁻¹]",
    "emi_ss": "SS emission [kg m⁻² s⁻¹]", "emi_BC_OA": "BC+OA emission [kg m⁻² s⁻¹]",
    "emi_total": "total source [kg m⁻² s⁻¹]", "load_du": "DU burden [kg m⁻²]",
    "load_ss": "SS burden [kg m⁻²]", "load_BC_OA": "BC+OA burden [kg m⁻²]",
}
PLAIN = {"MAC_BC_OA": "MAC_BC+OA", "MAC_du": "MAC_DU", "MAC_total": "MAC_total", "MEC": "MEC_total",
         "MEC_du": "MEC_DU", "MEC_ss": "MEC_SS", "inv_lifetime_BC_OA": "1/τ_BC+OA",
         "inv_lifetime_du": "1/τ_DU", "inv_lifetime_ss": "1/τ_SS", "inv_lifetime": "1/τ_total",
         "1-SSA": "1−SSA", "precip_acc": "Pr", "AE": "AE", "od550aer": "AOD", "abs550aer": "AAOD",
         "SSA": "SSA", "od550dust": "AOD_DU", "od550ss": "AOD_SS", "od550_BC_OA": "AOD_BC+OA",
         "emi_du": "E_DU", "emi_ss": "E_SS", "emi_BC_OA": "E_BC+OA", "emi_total": "E_total",
         "load_du": "B_DU", "load_ss": "B_SS", "load_BC_OA": "B_BC+OA", "dust_frac": "dust_frac",
         "rBC": "rBC", "ss_burden_frac": "SS/(SS+SO4)", "ustar_acrit": "u*/u*crit",
         "relhum_sfc": "RH_sfc", "stress_water": "wind stress",
         "f_so4_burden": "SO4/(SS+SO4) burden", "f_so4_dep": "SO4/(SS+SO4) dep",
         "f_marine_burden": "(SO4+SS)/total burden", "f_marine_dep": "(SO4+SS)/total dep"}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def _style(pid: str) -> dict:
    if pid == "AeroCom":
        return {"color": "k", "marker": "D", "label": "AeroCom AP3 2010"}
    return ppe_io.ppe_style(pid)


# ---------------------------------------------------------------------------
# [2026-11-30] sulfate / sea-salt fractions (section E of the sea-salt book)
# ---------------------------------------------------------------------------
# AeroCom deposition per species: total "dep" file, else dry + wet (AeroCom only;
# the ECHAM PPE extract has no deposition, ICON only dry deposition)
DEP_VARS = {"ss": ("depss", "dryss", "wetss"), "so4": ("depso4", "dryso4", "wetso4"),
            "bc": ("depbc", "drybc", "wetbc"), "oa": ("depoa", "dryoa", "wetoa"),
            "du": ("depdust", "drydu", "wetdu")}
# FRACTION_REGIONS = ["SAO_SOND", "SPO_DJF", "STPO_AMJ", "outflow_af", "outflow_sahara"]  # [2026-12-10, old]
FRACTION_REGIONS = ["SAO_SOND", "SPO_DJF", "STPO_AMJ", "SSPO_AMJ", "STPO_W_AMJ", "SIO_DJF", "outflow_af", "outflow_sahara"]
FRACTIONS = {
    "f_so4_burden": "SO₄/(SS+SO₄), burden",
    "f_so4_dep": "SO₄/(SS+SO₄), deposition",
    "f_marine_burden": "(SO₄+SS)/total, burden",
    "f_marine_dep": "(SO₄+SS)/total, deposition",
}
# [2026-11-30] further fractions for the lifetime screen (frac_ss = SS/marine etc.); only the four
# above get the E1-E4 grid figures, all of them enter the lifetime ranking (section E)
FRACTIONS_EXTRA = {
    "f_ss_burden": "SS/(SS+SO₄), burden",
    "f_ss_total_burden": "SS/total, burden",
    "f_so4_total_burden": "SO₄/total, burden",
    "f_du_total_burden": "DU/total, burden",
    "f_bcoa_total_burden": "(BC+OA)/total, burden",
    "f_ss_dep": "SS/(SS+SO₄), deposition",
    "f_ss_total_dep": "SS/total, deposition",
    "f_so4_total_dep": "SO₄/total, deposition",
    "f_du_total_dep": "DU/total, deposition",
    "f_bcoa_total_dep": "(BC+OA)/total, deposition",
}
FRACTIONS_ALL = {**FRACTIONS, **FRACTIONS_EXTRA}
LABELS.update(FRACTIONS_ALL)
PLAIN.update({k: v.replace("₄", "4") for k, v in FRACTIONS_ALL.items()})
# removal-rate targets of the lifetime screen; AeroCom total / marine use the SO2-only source
LIFETIME_TARGETS = {
    "inv_lifetime_ss": "1/τ$_{SS}$",
    "inv_lifetime_marine": "1/τ$_{marine}$ (SS+SO₄)",
    "inv_lifetime": "1/τ$_{total}$ (SO₄-eq.; AeroCom SO₂ only)",
    "inv_lifetime_mass": "1/τ$_{total}$ plain mass sum",
    "inv_lifetime_marine_dep": "1/τ$_{marine}$ deposition (AeroCom)",
}
LABELS.update({k: v + " [day⁻¹]" for k, v in LIFETIME_TARGETS.items()})
PLAIN.update({"inv_lifetime_ss": "1/tau_SS", "inv_lifetime_marine": "1/tau_marine", "inv_lifetime": "1/tau_total",
              "inv_lifetime_mass": "1/tau_total(mass)", "inv_lifetime_marine_dep": "1/tau_marine(dep)"})


def add_fractions(df: pd.DataFrame) -> None:
    """Add burden and deposition fractions in place.

    Burden: every source. Deposition: |dep_X| when the model has a total
    deposition file, else |dry_X| + |wet_X| when both exist (some models store a
    negative sink, as aerocom_data.positive_deposition handles). Units cancel in
    the ratios, which only combine fluxes of the same model.
    """
    num = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)
    load_total = num("load_total")
    parts = sum(num(c) for c in ("loadbc", "loadoa", "loaddust", "loadss", "loadso4"))
    load_total = load_total.where(load_total.notna(), parts)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["f_so4_burden"] = num("loadso4") / (num("loadso4") + num("loadss"))
        df["f_marine_burden"] = (num("loadso4") + num("loadss")) / load_total
    dep = {}
    for x, (tot, dry, wet) in DEP_VARS.items():
        d = num(tot).abs()
        dw = num(dry).abs() + num(wet).abs()
        dep[x] = d.where(d.notna(), dw)
        if x == "ss":
            df["dep_source_ss"] = np.where(d.notna(), "dep", np.where(dw.notna(), "dry+wet", None))
        df[f"dep_{x}"] = dep[x]
    with np.errstate(divide="ignore", invalid="ignore"):
        df["f_so4_dep"] = dep["so4"] / (dep["so4"] + dep["ss"])
        df["f_marine_dep"] = (dep["so4"] + dep["ss"]) / sum(dep.values())
        # [2026-11-30] FRACTIONS_EXTRA
        df["f_ss_burden"] = num("loadss") / (num("loadso4") + num("loadss"))
        for sp_, cols_ in (("ss", ("loadss",)), ("so4", ("loadso4",)), ("du", ("loaddust",)),
                           ("bcoa", ("loadbc", "loadoa"))):
            df[f"f_{sp_}_total_burden"] = sum(num(c) for c in cols_) / load_total
        dep_tot = sum(dep.values())
        df["f_ss_dep"] = dep["ss"] / (dep["so4"] + dep["ss"])
        for sp_, keys_ in (("ss", ("ss",)), ("so4", ("so4",)), ("du", ("du",)), ("bcoa", ("bc", "oa"))):
            df[f"f_{sp_}_total_dep"] = sum(dep[k] for k in keys_) / dep_tot


def fraction_grid(df, regions, xcol, path: Path, title: str, numbers: Dict[str, int],
                  records: List[dict], fig_id: str, sources=SOURCES):
    """Rows: AAOD, MAC_total, 1/tau_SS, 1/tau_total; columns: regions."""
    rows = [("abs550aer", "AAOD$_{550}$"), ("MAC_total", "MAC$_{total}$ [m² g⁻¹]"),
            ("inv_lifetime_ss", "1/τ$_{SS}$ [day⁻¹]"),
            # ("inv_lifetime", "1/τ$_{total}$ [day⁻¹]")]  # [2026-11-30, old]
            ("inv_lifetime", "1/τ$_{total}$ [day⁻¹]\n(AeroCom: SO₂-only source)")]
    nr, nc = len(rows), len(regions)
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 2.9 * nr), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.93, bottom=0.12, hspace=0.42, wspace=0.28)
    used, drawn_any = {}, False
    for i, (ycol, ylab) in enumerate(rows):
        for j, region in enumerate(regions):
            ax = axes[i, j]
            texts = []
            for pid in sources:
                xx, yy, sub = points(df, pid, region, xcol, ycol)
                if not len(xx):
                    continue
                drawn_any = True
                st_ = _style(pid)
                c = st_["color"]
                if pid == "AeroCom":
                    ax.scatter(xx, yy, marker="D", s=16, facecolors="white", edgecolors="k", lw=0.8, zorder=4)
                    for _, row in sub.iterrows():
                        k = numbers.get(row["model"])
                        if k:
                            used[row["model"]] = k
                            ax.annotate(str(k), (row[xcol], row[ycol]), xytext=(2, 1), textcoords="offset points",
                                        fontsize=5, color="dodgerblue", zorder=5, clip_on=True)
                else:
                    ax.scatter(xx, yy, s=3, color=c, alpha=0.35, edgecolors="none", zorder=2)
                s_ = stats(xx, yy)
                records.append(dict(figure=fig_id, region=region, source=pid, x=xcol, y=ycol, **s_))
                if np.isfinite(s_["slope"]):
                    sig = s_["p"] < P_MAX
                    xs = np.linspace(np.min(xx), np.max(xx), 20)
                    ax.plot(xs, s_["slope"] * xs + s_["intercept"], color=c, lw=1.4 if sig else 0.8,
                            ls="--" if pid == "AeroCom" else "-", alpha=1 if sig else 0.5, zorder=6)
                    texts.append((f"{pp.SHORT_LABEL.get(pid, 'AeroCom')}: r={s_['r']:+.2f} R²={s_['r2']:.2f}"
                                  f"{'' if sig else ' n.s.'} n={s_['n']}", c))
            for k_, (t_, c_) in enumerate(texts):
                ax.text(0.02, 0.97 - 0.1 * k_, t_, transform=ax.transAxes, fontsize=5.6, color=c_, va="top",
                        bbox=dict(facecolor="white", alpha=0.6, lw=0, pad=0.5))
            if not texts:
                ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", fontsize=8, color="grey")
            if i == 0:
                ax.set_title(region_title(region), fontsize=8.5)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=8)
            if i == nr - 1:
                ax.set_xlabel(FRACTIONS[xcol], fontsize=8)
            ax.tick_params(labelsize=6.5)
            ax.grid(True, alpha=0.25)
    if not drawn_any:
        plt.close(fig)
        return None
    handles = [plt.Line2D([], [], color=_style(p)["color"], marker=_style(p)["marker"], ls="--" if p == "AeroCom" else "-",
                          mfc="white" if p == "AeroCom" else _style(p)["color"], label=_style(p)["label"])
               for p in sources]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle(f"{fig_id}  {title}", y=0.995, fontsize=12, fontweight="bold")
    if used:
        pp.model_key(fig, dict(sorted(used.items(), key=lambda kv: kv[1])), ncol=5, fontsize=6.5)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def lifetime_screen(df, regions) -> pd.DataFrame:
    """[2026-11-30] Pearson r of every removal rate in LIFETIME_TARGETS with every fraction."""
    rows = []
    for target in LIFETIME_TARGETS:
        for frac in FRACTIONS_ALL:
            for region in regions:
                for pid in SOURCES:
                    xx, yy, _ = points(df, pid, region, frac, target)
                    s_ = stats(xx, yy)
                    if s_["n"] < SCREEN_MIN_N or not np.isfinite(s_["r"]):
                        continue
                    rows.append(dict(target=target, predictor=frac, region=region, source=pid, **s_))
    return pd.DataFrame(rows)


def lifetime_rank(lscr: pd.DataFrame) -> pd.DataFrame:
    """Median |r| (and median signed r) over model sets x regions, per target and fraction."""
    if lscr.empty:
        return lscr
    g = lscr.assign(abs_r=lscr["r"].abs(), sig=lscr["p"] < P_MAX).groupby(["target", "predictor"])
    out = g.agg(median_abs_r=("abs_r", "median"), median_r=("r", "median"), n_cells=("r", "size"),
                n_sig=("sig", "sum"), max_abs_r=("abs_r", "max")).reset_index()
    out["same_sign_share"] = g["r"].apply(lambda v: max((v > 0).mean(), (v < 0).mean())).to_numpy()
    return out.sort_values(["target", "median_abs_r"], ascending=[True, False])


def lifetime_rank_figure(lscr: pd.DataFrame, rank: pd.DataFrame, path: Path, fig_id: str):
    """(a) median signed r per fraction x target over all cells; (b) r per model set x region for
    the total removal rate (the target the user asked for)."""
    if lscr.empty:
        return None
    targets = [t for t in LIFETIME_TARGETS if t in set(rank["target"])]
    fracs = list(FRACTIONS_ALL)
    med = rank.pivot_table(index="predictor", columns="target", values="median_r").reindex(index=fracs, columns=targets)
    mabs = rank.pivot_table(index="predictor", columns="target", values="median_abs_r").reindex(index=fracs, columns=targets)
    ncell = rank.pivot_table(index="predictor", columns="target", values="n_cells").reindex(index=fracs, columns=targets)
    nsig = rank.pivot_table(index="predictor", columns="target", values="n_sig").reindex(index=fracs, columns=targets)
    t2 = "inv_lifetime"
    sub = lscr.loc[lscr["target"] == t2].copy()
    sub["col"] = sub["source"].map(lambda p: pp.SHORT_LABEL.get(p, "AeroCom")) + "\n" + sub["region"]
    piv = sub.pivot_table(index="predictor", columns="col", values="r", aggfunc="first").reindex(index=fracs)
    pv = sub.pivot_table(index="predictor", columns="col", values="p", aggfunc="first").reindex(index=fracs)
    cols = sorted(piv.columns, key=lambda c: (c.split("\n")[1], [pp.SHORT_LABEL.get(p, "AeroCom") for p in SOURCES]
                                              .index(c.split("\n")[0])))
    piv, pv = piv[cols], pv[cols]
    fig, axes = plt.subplots(1, 2, figsize=(5.5 + 0.55 * len(cols), 7.2),
                             gridspec_kw=dict(width_ratios=(1.4 * len(targets), len(cols))))
    for ax, data, xt, sig in ((axes[0], med, [LIFETIME_TARGETS[t].replace("$", "").replace("_", "") for t in targets], None),
                              (axes[1], piv, cols, pv)):
        arr = data.to_numpy(float)
        im = ax.imshow(arr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(arr):
            if not np.isfinite(v):
                continue
            if sig is None:
                txt = f"{v:+.2f}\n|r|̃ {mabs.to_numpy(float)[i, j]:.2f}\n{int(nsig.to_numpy(float)[i, j])}/{int(ncell.to_numpy(float)[i, j])}"
            else:
                txt = f"{v:+.2f}" if sig.to_numpy(float)[i, j] < P_MAX else "·"
            ax.text(j, i, txt, ha="center", va="center", fontsize=5.6 if sig is None else 6,
                    color="white" if abs(v) > 0.6 else "black")
        ax.set_xticks(range(len(xt)), xt, fontsize=6.5, rotation=90)
        ax.set_yticks(range(len(fracs)), [FRACTIONS_ALL[f] for f in fracs], fontsize=7)
    axes[1].set_yticklabels([])
    axes[0].set_title("a  median r over model sets × regions\n(|r|̃ median |r|; significant / cells)", fontsize=9)
    axes[1].set_title("b  1/τ_total: r per model set and region\n(·: p ≥ 0.05; AeroCom: SO₂-only source)", fontsize=9)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="Pearson r")
    fig.suptitle(f"{fig_id}  Which fraction follows the removal rate? (sea-salt and ocean outflow boxes)",
                 fontsize=11, fontweight="bold")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fraction_screen(df, regions) -> pd.DataFrame:
    rows = []
    for target in ("abs550aer", "MAC_total", "inv_lifetime_ss", "inv_lifetime"):
        for frac in FRACTIONS:
            for region in regions:
                for pid in SOURCES:
                    xx, yy, _ = points(df, pid, region, frac, target)
                    s_ = stats(xx, yy)
                    if s_["n"] < SCREEN_MIN_N or not np.isfinite(s_["r"]):
                        continue
                    rows.append(dict(target=target, predictor=frac, column=frac, observable=False,
                                     shares_numerator=False, region=region, source=pid, **s_))
    return pd.DataFrame(rows)


def load(regions: Sequence[str]):
    parts = []
    for path in (cfg.REGIONAL_SEASONAL, ICON_SEASONAL, AEROCOM_SEASONAL):
        t = pd.read_parquet(path)
        t = t.loc[t["region"].isin(regions)].copy()
        if path == AEROCOM_SEASONAL:
            t["ppe_id"] = "AeroCom"
            t = ifs_dry.to_dry(t)  # [2026-12-17] IFS sea salt is reported at 80 % RH
        parts.append(t)
    df = pd.concat(parts, ignore_index=True, sort=False)
    # df = ppe_io.add_lifetime_drivers(ppe_io.add_budget_columns(df))  # [2026-11-30, old]
    # Outflow boxes keep their lifetimes here: sea salt is emitted over these ocean boxes
    # (section E). Sections B, C and D still leave outflow regions out of every lifetime fit.
    df = ppe_io.add_lifetime_drivers(ppe_io.add_budget_columns(df, mask_outflow_lifetimes=False))
    df["model"] = df["model"].astype(str)
    df["1-SSA"] = 1.0 - df["SSA"]
    df["od550_BC_OA"] = df["od550bc"] + df["od550oa"]  # [2026-11-24] BB species AOD (driver figures)
    add_fractions(df)  # [2026-11-30] SO4/(SS+SO4) and (SO4+SS)/total from burden and deposition
    # [2026-11-27] combined AE: per row the first available pair of AE_PRIORITY; AE_src names it
    df["AE"], df["AE_src"] = np.nan, None
    for c in reversed(AE_PRIORITY):
        if c in df:
            ok = df[c].notna()
            df.loc[ok, "AE"] = df.loc[ok, c]
            df.loc[ok, "AE_src"] = c
    for c in ("SSA_du", "SSA_ss"):
        if c in df:
            df[f"1-{c}"] = 1.0 - df[c]
    # same plausibility window as notebooks/AAOD_error_attribution_PPE.py (AeroCom BC+OA
    # load/emission lifetime kept within 0.3-50 d; CAM5_CTRL2016 gives ~100 d)
    aer = df["ppe_id"] == "AeroCom"
    bad = aer & ~df["lifetime_BC_OA"].between(0.3, 50.0)
    df.loc[bad, "lifetime_BC_OA"] = np.nan
    # [2026-11-30] same check for the AeroCom total / marine lifetimes (CAM5_CTRL2016 gives ~0 d-1);
    # 0.1 d lower bound because sea salt dominated boxes have 1/tau of up to ~4 d-1
    for c in ("lifetime", "lifetime_mass", "lifetime_marine", "lifetime_marine_dep"):
        if c in df:
            df.loc[aer & ~df[c].between(0.1, 50.0), c] = np.nan
    # for c in ("lifetime_BC_OA", "lifetime_du", "lifetime_ss", "lifetime"):  # [2026-11-30, old]
    for c in ("lifetime_BC_OA", "lifetime_du", "lifetime_ss", "lifetime", "lifetime_mass", "lifetime_marine",
              "lifetime_marine_dep"):
        if c not in df:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            df[f"inv_{c}"] = 1.0 / df[c].where(df[c] > 0)
    obs = pd.read_parquet(OBS_REGIONAL)
    return df, obs.loc[obs["region"].isin(regions)]


def obs_value(obs: pd.DataFrame, region: str, pid: str, xcol: str) -> Optional[dict]:
    var = AE_OBS_FOR.get(pid) if xcol == "AE" else OBS_VAR.get(xcol)
    if var is None:
        return None
    q = obs.loc[(obs["region"] == region) & (obs["ppe_id"] == pid) & (obs["variable"] == var)]
    if q.empty or not np.isfinite(q["raw_mean"].iloc[0]):
        return None
    r = q.iloc[0]
    raw, hom, unc = float(r["raw_mean"]), float(r["homogenized"]), float(r.get("obs_unc", np.nan))
    if xcol == "1-SSA":
        raw, hom = 1.0 - raw, 1.0 - hom
    return dict(obs=str(r["obs"]), raw=raw, homog=hom, unc=unc,
                used=hom if np.isfinite(hom) else raw,
                used_kind="homogenised" if np.isfinite(hom) else "raw")


def ae_mix(sub: pd.DataFrame) -> str:
    """Which wavelength pairs the combined AE of these rows came from, e.g. '550–865 ×251'."""
    if "AE_src" not in sub or sub["AE_src"].isna().all():
        return "–"
    c = sub["AE_src"].dropna().value_counts()
    short = {"AE_550_865": "865", "AE_550_870": "870", "ANG_550nm_865nm_f": "865 arch.",
             "AE_440_550": "440–550", "ANG_440nm_670nm_f": "440–670 arch."}
    return " ".join(f"{short.get(k, k)}×{v}" for k, v in c.items())


def region_title(region: str) -> str:
    r = reg.REGIONS.get(region, {})
    months = r.get("season_months", ())
    tag = "".join(MONTH[m - 1] for m in months) if months else ""
    extra = ", dashboard box" if r.get("origin") == "dashboard" else ""
    return f"{region}  ({tag}, {r.get('surface_type', '')}{extra})"


def xcol_for(x, pid):
    return x[pid] if isinstance(x, dict) else x


# [2026-11-24] moved to ppe_plots.fit_stats (one implementation for all plots)
# def stats(x, y, through_origin: bool = False) -> dict:
#     """Least-squares fit and its goodness of fit from the residuals y - y_hat.
#
#     R² = 1 - SS_res / SS_tot with SS_res = sum (y - y_hat)², SS_tot = sum (y - mean y)².
#     With an intercept this equals Pearson r². Through the origin it is the same
#     formula (the share of the spread about the mean explained by y = k x), not the
#     uncentred 1 - SS_res / sum y², which is always close to 1; it can be negative
#     when the line through the origin does worse than the mean. RMSE = sqrt(SS_res / n),
#     in the units of y. p is the two-sided t test of the slope.
#     """
#     from scipy.stats import t as tdist
#     x, y = np.asarray(x, float), np.asarray(y, float)
#     out = dict(n=len(x), slope=np.nan, intercept=np.nan, r=np.nan, r2=np.nan, p=np.nan,
#                rmse=np.nan, through_origin=through_origin)
#     if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
#         return out
#     if through_origin:
#         k = float(np.sum(x * y) / np.sum(x * x))
#         b = 0.0
#         dof = len(x) - 1
#         res = y - k * x
#         se = np.sqrt(np.sum(res ** 2) / dof / np.sum(x * x))
#     else:
#         lr = linregress(x, y)
#         k, b, dof = float(lr.slope), float(lr.intercept), len(x) - 2
#         res = y - (k * x + b)
#         se = float(lr.stderr)
#     ss_res, ss_tot = float(np.sum(res ** 2)), float(np.sum((y - y.mean()) ** 2))
#     out.update(slope=k, intercept=b, r=float(np.corrcoef(x, y)[0, 1]),
#                r2=1.0 - ss_res / ss_tot, p=float(2 * tdist.sf(abs(k / se), dof)) if se > 0 else 0.0,
#                rmse=float(np.sqrt(ss_res / len(x))))
#     return out


def stats(x, y, through_origin: bool = False) -> dict:
    """``ppe_plots.fit_stats`` (centred R², RMSE, slope p); no fit below 4 points."""
    s_ = pp.fit_stats(x, y, through_origin)
    if s_["n"] < 4:
        s_.update(slope=np.nan, intercept=np.nan, r=np.nan, r2=np.nan, p=np.nan, rmse=np.nan)
    return s_


def points(df, pid, region, xcol, ycol):
    if xcol not in df.columns or ycol not in df.columns:
        return np.array([]), np.array([]), df.iloc[:0]
    sub = df.loc[(df["ppe_id"] == pid) & (df["region"] == region)]
    ok = np.isfinite(sub[xcol].astype(float)) & np.isfinite(sub[ycol].astype(float))
    sub = sub.loc[ok]
    return sub[xcol].to_numpy(float), sub[ycol].to_numpy(float), sub


def pfmt(p):
    return "p<0.001" if p < 1e-3 else f"p={p:.2g}"


# ---------------------------------------------------------------------------
# density figure (one column per region, marginals, fits, obs, constraint)
# ---------------------------------------------------------------------------
def density_figure(df, obs, regions, x, ycol, path: Path, title: str, xlabel: str,
                   numbers: Dict[str, int], records: List[dict], fig_id: str,
                   through_origin: bool = False, slope_ref: Optional[str] = None):
    regions = [r for r in regions if any(len(points(df, p, r, xcol_for(x, p), ycol)[0]) for p in SOURCES)]
    if not regions:
        return None
    n = len(regions)
    fig = plt.figure(figsize=(5.0 * n, 7.4))
    outer = GridSpec(1, n, figure=fig, wspace=0.32, left=0.06, right=0.98, top=0.90, bottom=0.36)
    used_numbers = {}
    for i, region in enumerate(regions):
        inner = outer[i].subgridspec(2, 2, height_ratios=(1, 4), width_ratios=(4, 1), hspace=0.04, wspace=0.04)
        ax_t, ax, ax_r = fig.add_subplot(inner[0, 0]), fig.add_subplot(inner[1, 0]), fig.add_subplot(inner[1, 1])
        data = {}
        for pid in SOURCES:
            xx, yy, sub = points(df, pid, region, xcol_for(x, pid), ycol)
            if len(xx):
                data[pid] = (xx, yy, sub)
        allx = np.concatenate([d[0] for d in data.values()])
        ally = np.concatenate([d[1] for d in data.values()])
        ov = {pid: obs_value(obs, region, pid, xcol_for(x, pid)) for pid in data}
        obs_x = [v["used"] for v in ov.values() if v] + [v["raw"] for v in ov.values() if v]
        lo_x, hi_x = np.nanpercentile(np.concatenate([allx, obs_x]) if obs_x else allx, [0, 100])
        lo_y, hi_y = np.nanpercentile(ally, [0, 100])
        px, py = 0.08 * (hi_x - lo_x or 1), 0.08 * (hi_y - lo_y or 1)
        xlim, ylim = (lo_x - px, hi_x + px), (lo_y - py, hi_y + py)
        if through_origin:  # show the origin the line goes through
            xlim, ylim = (min(0.0, xlim[0]), xlim[1]), (min(0.0, ylim[0]), ylim[1])
        gx, gy = np.linspace(*xlim, 200), np.linspace(*ylim, 200)
        lines = []
        for pid, (xx, yy, sub) in data.items():
            st = _style(pid)
            c = st["color"]
            if pid == "AeroCom":
                ax.scatter(xx, yy, **pp.AEROCOM_STYLE)
                for _, row in sub.iterrows():
                    k = numbers.get(row["model"])
                    if k:
                        used_numbers[row["model"]] = k
                        ax.annotate(str(k), (row[xcol_for(x, pid)], row[ycol]), xytext=(3, 2),
                                    textcoords="offset points", fontsize=7, fontweight="bold",
                                    color="dodgerblue", zorder=9, clip_on=True)
            else:
                if len(xx) >= 8 and np.std(xx) > 0 and np.std(yy) > 0:
                    kde = gaussian_kde(np.vstack([xx, yy]))
                    X, Y = np.meshgrid(np.linspace(*xlim, 70), np.linspace(*ylim, 70))
                    Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
                    lev = np.linspace(Z.max() * 0.12, Z.max(), 4)
                    ax.contourf(X, Y, Z, levels=lev, colors=[matplotlib.colors.to_rgba(c, a) for a in (0.12, 0.25, 0.4)], zorder=1)
                    ax.contour(X, Y, Z, levels=lev, colors=c, linewidths=0.9, zorder=2)
                ax.scatter(xx, yy, s=4, color=c, alpha=0.25, edgecolors="none", zorder=2)
                if len(xx) >= 8 and np.std(xx) > 0:
                    k_ = gaussian_kde(xx)(gx)
                    ax_t.fill_between(gx, k_, color=c, alpha=0.2)
                    ax_t.plot(gx, k_, color=c, lw=1.1)
                if len(yy) >= 8 and np.std(yy) > 0:
                    k_ = gaussian_kde(yy)(gy)
                    ax_r.fill_betweenx(gy, k_, color=c, alpha=0.2)
                    ax_r.plot(k_, gy, color=c, lw=1.1)
            s = stats(xx, yy, through_origin)
            sig = np.isfinite(s["p"]) and s["p"] < P_MAX
            if np.isfinite(s["slope"]):
                xs = np.linspace(0.0 if through_origin else np.min(xx), np.max(xx), 40)
                ax.plot(xs, s["slope"] * xs + s["intercept"], color=c, lw=1.8 if sig else 1.0,
                        ls="--" if pid == "AeroCom" else "-", alpha=1 if sig else 0.5, zorder=6)
            name = pp.SHORT_LABEL.get(pid, "AeroCom")
            xc = xcol_for(x, pid)
            ae_tag = f" [AE {ae_mix(sub)}]" if xc == "AE" else (f" [AE {AE_NAME[xc]}]" if xc in AE_NAME else "")
            rec = dict(figure=fig_id, region=region, source=pid, x=xc, y=ycol, **s)
            if np.isfinite(s["slope"]):
                eq = f"y={s['slope']:.3g}x" if through_origin else f"y={s['slope']:.3g}x{s['intercept']:+.3g}"
                line = (f"{name}{ae_tag}: {eq}  r={s['r']:.2f}  R²={s['r2']:.2f}  RMSE={s['rmse']:.2g}"
                        f"{'' if sig else ' (n.s.)'}  n={s['n']}")
                if slope_ref and slope_ref in sub.columns and sub[slope_ref].notna().any():
                    ref = float(sub[slope_ref].median())
                    rec["slope_ref_median"] = ref
                    line += f"\n    slope vs median {PLAIN.get(slope_ref, slope_ref)} = {ref:.3g} (ratio {s['slope'] / ref:.2f})"
            else:
                line = f"{name}{ae_tag}: n={s['n']} (too few points for a fit)"
            v = ov.get(pid)
            if v:
                rec.update(obs=v["obs"], obs_raw=v["raw"], obs_homog=v["homog"], obs_unc=v["unc"], obs_used=v["used_kind"])
                if sig:
                    fit = pp.fit_line_cov(xx, yy, through_origin=through_origin)
                    cmc = pp.constrain_mc(fit, v["used"], v["unc"])
                    if np.isfinite(cmc["y"]):
                        ax.errorbar([v["used"]], [cmc["median"]],
                                    yerr=[[cmc["median"] - cmc["lo"]], [cmc["hi"] - cmc["median"]]],
                                    xerr=[[v["unc"]], [v["unc"]]] if np.isfinite(v["unc"]) else None,
                                    fmt="*", ms=13, color=c, mec="k", ecolor=c, capsize=3, zorder=10)
                        rec.update(y_constrained=cmc["median"], y_lo=cmc["lo"], y_hi=cmc["hi"])
                        line += f"\n    → {v['obs']} {v['used_kind'][:5]}. x={v['used']:.3g}: y={cmc['median']:.3g} [{cmc['lo']:.3g}, {cmc['hi']:.3g}]"
            lines.append((line, c))
            records.append(rec)
        drawn = set()
        for pid, v in ov.items():
            if not v:
                continue
            oc = OBS_COLOR.get(v["obs"], "grey")
            if (v["obs"], round(v["raw"], 6)) not in drawn:
                drawn.add((v["obs"], round(v["raw"], 6)))
                if np.isfinite(v["unc"]):
                    ax.axvspan(v["raw"] - v["unc"], v["raw"] + v["unc"], color=oc, alpha=0.08, zorder=0)
                ax.axvline(v["raw"], color=oc, lw=1.3, zorder=3)
                ax_t.axvline(v["raw"], color=oc, lw=1.3)
                per = {"pd2024": "Aug 2024–Jul 2025", "icon2025": "Sep 2024–Aug 2025"}.get(pid, "2010")
                if v["obs"] == "ATom":            # [2026-12-16] aircraft value, not tied to the model year
                    per = "2016–2018"
                lines.append((f"{v['obs']} raw ({per} months) = {v['raw']:.3g} ± {v['unc']:.2g}", oc))
            if np.isfinite(v["homog"]):
                ax.axvline(v["homog"], color=_style(pid)["color"], lw=1.0, ls=":", zorder=3)
        ax.set_xlim(xlim); ax.set_ylim(ylim); ax_t.set_xlim(xlim); ax_r.set_ylim(ylim)
        ax.set_xlabel(xlabel, fontsize=9); ax.set_ylabel(LABELS.get(ycol, ycol), fontsize=9)
        ax.grid(True, alpha=0.25)
        ax_t.set_title(region_title(region), fontsize=10)
        for a, keep in ((ax_t, "bottom"), (ax_r, "left")):
            for side in ("top", "right", "left", "bottom"):
                a.spines[side].set_visible(False)
            a.set_xticks([]) if a is ax_r else a.set_yticks([])
            a.tick_params(labelbottom=False, labelleft=False, length=0)
        # statistics block under the panel, coloured per source
        yy0 = -0.16
        for text, color in lines:
            ax.text(-0.02, yy0, text, transform=ax.transAxes, fontsize=6.6, color=color, va="top",
                    ha="left", family="DejaVu Sans")
            yy0 -= 0.052 * (1 + text.count("\n"))
    handles = [plt.Line2D([], [], color=_style(p)["color"], marker=_style(p)["marker"], lw=1.5,
                          mfc="white" if p == "AeroCom" else _style(p)["color"], ls="--" if p == "AeroCom" else "-",
                          label=_style(p)["label"]) for p in SOURCES]
    handles += [plt.Line2D([], [], color=OBS_COLOR[o], lw=1.3, label=f"{o} raw ± unc.") for o in ("SPEXone", "POLDER", "GPCP")]
    handles += [plt.Line2D([], [], color="grey", ls=":", label="homogenised obs (source colour)"),
                plt.Line2D([], [], color="grey", marker="*", ms=10, ls="", mec="k", label="constrained value (p<0.05)")]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle(f"{fig_id}  {title}", y=0.995, fontsize=12, fontweight="bold")
    if used_numbers:
        pp.model_key(fig, dict(sorted(used_numbers.items(), key=lambda kv: kv[1])),
                     ncol=max(2, min(5, int(fig.get_size_inches()[0] // 4.6))), fontsize=7)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# plane figure: 1/tau = a*Pr + b*AE + c
# ---------------------------------------------------------------------------
def plane_figure(df, obs, regions, ae, ycol, path, title, records, fig_id):
    n = len(regions)
    fig, axes = plt.subplots(1, n, figsize=(5.0 * n, 6.4), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.40, wspace=0.28)
    any_ = False
    for ax, region in zip(axes.ravel(), regions):
        lines, lo, hi = [], np.inf, -np.inf
        for pid in SOURCES:
            aec = ae[pid]
            if not {aec, "precip_acc", ycol} <= set(df.columns):
                continue
            sub = df.loc[(df["ppe_id"] == pid) & (df["region"] == region), [aec, "precip_acc", ycol]].dropna()
            st = _style(pid)
            name = pp.SHORT_LABEL.get(pid, "AeroCom")
            if len(sub) < 6:
                if pid == "pd2010":
                    lines.append((f"{name}: no precipitation in the pd2010 output", st["color"]))
                elif len(sub):
                    lines.append((f"{name}: n={len(sub)} (too few for a plane)", st["color"]))
                continue
            plane = pp.plane_fit(sub["precip_acc"], sub[aec], sub[ycol])
            if plane.get("cov") is None:
                continue
            any_ = True
            se = np.sqrt(np.diag(plane["cov"]))
            # slope significance of each predictor (t test)
            from scipy.stats import t as tdist
            pv = 2 * tdist.sf(np.abs(plane["coef"] / se), plane["n"] - 3)
            from scipy.stats import f as fdist
            r2_ = plane["r2"]
            p_f = float(fdist.sf((r2_ / 2) / ((1 - r2_) / (plane["n"] - 3)), 2, plane["n"] - 3)) if r2_ < 1 else 0.0
            kw = (dict(marker="D", s=30, facecolors="white", edgecolors="k", zorder=4) if pid == "AeroCom"
                  else dict(marker=st["marker"], s=8, color=st["color"], alpha=0.4, edgecolors="none"))
            ax.scatter(plane["observed"], plane["predicted"], **kw)
            lo, hi = min(lo, plane["observed"].min(), plane["predicted"].min()), max(hi, plane["observed"].max(), plane["predicted"].max())
            a, b, c = plane["coef"]
            rmse = float(np.sqrt(np.mean((plane["observed"] - plane["predicted"]) ** 2)))
            r_pl = float(np.corrcoef(plane["observed"], plane["predicted"])[0, 1])  # multiple correlation R
            line = (f"{name} [AE {ae_mix(df.loc[(df['ppe_id'] == pid) & (df['region'] == region) & df[aec].notna()]) if aec == 'AE' else AE_NAME[aec]}]: 1/τ={a:.3g}·Pr{b:+.3g}·AE{c:+.3g}\n"
                    f"    R={r_pl:.2f}  R²={plane['r2']:.2f}  RMSE={rmse:.2g}  n={plane['n']}  p(Pr)={pv[0]:.2g}  p(AE)={pv[1]:.2g}")
            rec = dict(figure=fig_id, region=region, source=pid, x=f"precip_acc+{aec}", y=ycol, n=plane["n"],
                       a_pr=a, b_ae=b, c=c, r=r_pl, r2=plane["r2"], rmse=rmse, p_pr=pv[0], p_ae=pv[1], p=p_f)
            v_ae, v_pr = obs_value(obs, region, pid, aec), obs_value(obs, region, pid, "precip_acc")
            if v_ae and v_pr and p_f >= P_MAX:
                line += f"\n    (plane not significant, F-test p={p_f:.2g}: no constraint)"
            elif v_ae and v_pr:
                cm = pp.plane_constrain_mc(plane, v_pr["used"], v_pr["unc"], v_ae["used"], v_ae["unc"])
                if np.isfinite(cm["y"]) and cm["median"] > 0:
                    ax.axhspan(cm["lo"], cm["hi"], color=st["color"], alpha=0.10)
                    ax.axhline(cm["median"], color=st["color"], ls=":", lw=1.2)
                    # weak = "  [weak: R²<0.3, ≈ ensemble mean]" if plane["r2"] < 0.3 else ""  # [2026-12-16, old] ran into the next panel
                    weak = "\n    [weak: R²<0.3, ≈ ensemble mean]" if plane["r2"] < 0.3 else ""
                    line += (f"\n    → GPCP {v_pr['used']:.2f} mm/d, {v_ae['obs']} AE {v_ae['used']:.2f}: "
                             f"1/τ={cm['median']:.3g} [{cm['lo']:.3g}, {cm['hi']:.3g}] (τ={1 / cm['median']:.2f} d){weak}")
                    rec.update(pr_obs=v_pr["used"], ae_obs=v_ae["used"], y_constrained=cm["median"],
                               y_lo=cm["lo"], y_hi=cm["hi"])
            elif aec.startswith("ANG_") or (aec == "AE" and pid == "icon2025"):
                line += "\n    (archived AE: no matching observation, no constraint)"
            lines.append((line, st["color"]))
            records.append(rec)
        if np.isfinite(lo):
            ax.plot([lo, hi], [lo, hi], color="grey", lw=0.8, ls="--")
        ax.set_title(region_title(region), fontsize=10)
        ax.set_xlabel(f"model {LABELS.get(ycol, ycol)}", fontsize=9)
        ax.set_ylabel("plane prediction a·Pr + b·AE + c [day⁻¹]", fontsize=9)
        ax.grid(True, alpha=0.3)
        y0 = -0.15
        for text, color in lines:
            ax.text(-0.02, y0, text, transform=ax.transAxes, fontsize=6.6, color=color, va="top")
            y0 -= 0.058 * (1 + text.count("\n"))
    fig.suptitle(f"{fig_id}  {title}", fontsize=12, fontweight="bold")
    if not any_:
        plt.close(fig)
        return None
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# correlation screen
# ---------------------------------------------------------------------------
def screen(df, regions, sp: dict, ae: dict) -> pd.DataFrame:
    # [2026-11-27] AAOD added as a target; one combined AE instead of every pair
    targets = [t for t in ("abs550aer", sp["mac"], "MAC_total", sp["mec"], "MEC",
                           f"inv_{sp['lifetime']}", "inv_lifetime") if t]
    observable = ["1-SSA", "AE", "od550aer", "abs550aer", "precip_acc"]
    # numerator of the target is the same field: AAOD in MAC, AOD in MEC
    overlap = {"MAC": {"abs550aer"}, "MEC": {"od550aer"}}
    rows = []
    for target, region, pid in itertools.product(targets, regions, SOURCES):
        if target.startswith("inv_") and reg.REGIONS[region].get("role") == "outflow":
            continue
        sub = df.loc[(df["ppe_id"] == pid) & (df["region"] == region)]
        if target not in sub or sub[target].notna().sum() < 4:
            continue
        for pred in observable + sp["model_only"]:
            col = ae[pid] if pred == "AE" else pred
            if col not in sub:
                continue
            ok = sub[[col, target]].replace([np.inf, -np.inf], np.nan).dropna()
            s = stats(ok[col], ok[target])
            if not np.isfinite(s["r2"]) or s["n"] < SCREEN_MIN_N:
                continue
            if col == target:
                continue
            kind = ("AAOD" if target == "abs550aer" else "MAC" if target.startswith("MAC")
                    else ("MEC" if target.startswith("MEC") else "1/tau"))
            rows.append(dict(species=None, target=target, kind=kind, predictor=pred, column=col,
                             observable=pred in observable, shares_numerator=col in overlap.get(kind, set()),
                             region=region, source=pid, **s))
    return pd.DataFrame(rows)


def plane_screen(df, regions, sp, ae) -> pd.DataFrame:
    """Two-predictor planes for 1/tau among observable predictors (Pr+AE is Zhong's)."""
    target = f"inv_{sp['lifetime']}"
    preds = ["precip_acc", "AE", "1-SSA", "od550aer", "abs550aer"]
    rows = []
    for region, pid in itertools.product(regions, SOURCES):
        if reg.REGIONS[region].get("role") == "outflow":
            continue
        sub = df.loc[(df["ppe_id"] == pid) & (df["region"] == region)]
        for p1, p2 in itertools.combinations(preds, 2):
            c1, c2 = (ae[pid] if p == "AE" else p for p in (p1, p2))
            if not {c1, c2, target} <= set(sub.columns):
                continue
            ok = sub[[c1, c2, target]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(ok) < 8:
                continue
            f = pp.plane_fit(ok[c1], ok[c2], ok[target])
            if f.get("cov") is None:
                continue
            n = f["n"]
            adj = 1 - (1 - f["r2"]) * (n - 1) / (n - 3)
            rows.append(dict(target=target, predictors=f"{p1} + {p2}", region=region, source=pid, n=n,
                             r2=f["r2"], r2_adj=adj, a=f["coef"][0], b=f["coef"][1], c=f["coef"][2]))
    return pd.DataFrame(rows)


def screen_figure(scr: pd.DataFrame, path: Path, title: str, fig_id: str):
    if scr.empty:
        return None
    scr = scr.loc[~scr["shares_numerator"]].copy()
    scr["col"] = scr["source"].map(lambda p: pp.SHORT_LABEL.get(p, "AeroCom")) + "\n" + scr["region"]
    scr["row"] = scr["target"].map(lambda t: PLAIN.get(t, t)) + "  ~  " + scr["predictor"].map(
        lambda p: PLAIN.get(p, AE_NAME.get(p, p)) + ("" if p in OBS_VAR or p == "AE" or p.startswith(("AE_", "ANG_")) else " (model)"))
    # scr["signed"] = np.sign(scr["r"]) * scr["r2"]  # [2026-11-24] old: sign(r)·R²
    scr["signed"] = scr["r"]  # Pearson r
    piv = scr.pivot_table(index="row", columns="col", values="signed", aggfunc="first")
    pv = scr.pivot_table(index="row", columns="col", values="p", aggfunc="first")
    order = list(dict.fromkeys(scr.sort_values(["target", "observable"], ascending=[True, False])["row"]))
    cols = sorted(piv.columns, key=lambda c: (c.split("\n")[1], [*SOURCES].index(
        {pp.SHORT_LABEL.get(p, "AeroCom"): p for p in SOURCES}[c.split("\n")[0]])))
    piv, pv = piv.reindex(index=order, columns=cols), pv.reindex(index=order, columns=cols)
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(cols), 1.2 + 0.26 * len(order)))
    im = ax.imshow(piv.to_numpy(float), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(piv.to_numpy(float)):
        if np.isfinite(v):
            p = pv.to_numpy(float)[i, j]
            ax.text(j, i, f"{v:+.2f}" if p < P_MAX else "·", ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.6 else "black")
    ax.set_xticks(range(len(cols)), cols, fontsize=6.5, rotation=90)
    ax.set_yticks(range(len(order)), order, fontsize=6.8)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="Pearson r")
    ax.set_title(f"{fig_id}  {title}\nnumbers: Pearson r (slope p<0.05); ·: not significant; blank: not available",
                 fontsize=10)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# captions
# ---------------------------------------------------------------------------
def fit_summary(recs: List[dict], fig_id: str) -> str:
    rs = [r for r in recs if r["figure"] == fig_id]
    if not rs:
        return ""
    out = ["| region | source | x | fit | r | R² | RMSE | n | constrained y |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        name = pp.SHORT_LABEL.get(r["source"], "AeroCom")
        if "a_pr" in r:
            fit = f"{r['a_pr']:.3g}·Pr {r['b_ae']:+.3g}·AE {r['c']:+.3g}"
        elif np.isfinite(r.get("slope", np.nan)):
            fit = (f"{r['slope']:.3g}x" + ("" if r.get("through_origin") else f" {r['intercept']:+.3g}")
                   + ("" if r["p"] < P_MAX else " (n.s.)"))
        else:
            fit = "–"
        con = (f"{r['y_constrained']:.3g} [{r['y_lo']:.3g}, {r['y_hi']:.3g}]" if np.isfinite(r.get("y_constrained", np.nan)) else "–")
        r2 = f"{r['r2']:.2f}" if np.isfinite(r.get("r2", np.nan)) else "–"
        xs = " + ".join(AE_NAME.get(c, PLAIN.get(c, c)) for c in str(r["x"]).split("+"))
        rm = f"{r['rmse']:.2g}" if np.isfinite(r.get("rmse", np.nan)) else "–"
        rr = f"{r['r']:+.2f}" if np.isfinite(r.get("r", np.nan)) else "–"
        out.append(f"| {r['region']} | {name} | {xs} | {fit} | {rr} | {r2} | {rm} | {r['n']} | {con} |")
    return "\n".join(out)


MACTXT = ("MAC is fitted through the origin, MAC = k·(1 − SSA): since AAOD = AOD·(1 − SSA), MAC = AAOD / "
          "burden = MEC·(1 − SSA), so a non-absorbing aerosol (SSA = 1) has MAC = 0 and k is an effective MEC "
          "(for the columnar MAC the statistics compare k with the median MEC_total of that source). ")
AE_TXT = ("AE is one value per point, the first available of 550–865 nm from AODs, 550–870 nm, archived "
          "550–865 nm (ICON), 440–550 nm; the statistics block lists how many points came from each pair. The "
          "observation is SPEXone 550–865 nm for the 2024-25 PPEs and POLDER 550–870 nm for ECHAM 2010 and "
          "AeroCom; ICON's archived AE gets no constrained value. ")
STATS_TXT = ("Goodness of fit for every line: R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ)², the squared residuals of the points "
             "about the fitted line relative to their spread about the mean, and RMSE = √(Σ(y − ŷ)² / n) in the "
             "units of y. With an intercept R² equals Pearson r². Through the origin the same formula is used (not "
             "the uncentred 1 − Σ(y − ŷ)²/Σy², which is close to 1 for any positive data); it is negative if the "
             "line through the origin does worse than the mean. p is the t test of the slope; n.s. = p ≥ 0.05. "
             "r is the Pearson correlation of the points (sign = direction, independent of the drawn line); for "
             "a fit with intercept R² = r², through the origin R² ≤ r². For the two-predictor planes R is the "
             "multiple correlation (r of model vs plane prediction), R² = R².")
COMMON = ("Each PPE (ECHAM-HAM 2024-25, 251 members; ICON-HAM 2024-25, last 12 months; ECHAM-HAM 2010, 221 "
          "members) is shown as a kernel-density cloud (three shades, contours) with its members as dots and "
          "marginal densities on the top and right; AeroCom AP3 2010 models are open diamonds numbered as in "
          "the key. Lines are ordinary least-squares fits across members (solid) or models (dashed); thin, faded "
          "lines have a slope with p ≥ 0.05. Vertical lines are regional observations (SPEXone paired with the "
          "2024-25 PPEs, POLDER-GRASP 2010 with ECHAM 2010 and AeroCom, GPCP V3.3 for precipitation) with their "
          "retrieval uncertainty shaded; dotted lines are the homogenised value for the source of that colour "
          "(sampled = a·regional + b, used only when the slope is significant). Stars are the constrained value "
          "where the observation meets a significant fit (Monte Carlo 16–84 % over fit covariance and observation "
          "uncertainty).")


SHORT = ("Clouds: PPE kernel densities; diamonds: numbered AeroCom models; lines: OLS fits; vertical "
         "lines: observations ± uncertainty; stars: constrained values (see Figure conventions).")


def write_captions(species: str, sp: dict, items: List[dict], recs: List[dict], planes: pd.DataFrame,
                   scr: pd.DataFrame, numbers: Dict[str, int]):
    folder = OUT / species
    lines = [f"# {sp['name']} — figure book", "",
             "**Figure conventions (all density figures).** " + COMMON, "", "**Statistics.** " + STATS_TXT, "",
             f"Regions: {', '.join(region_title(r) for r in sp['regions'])}. "
             f"Lifetime figures use the source regions only (an outflow box has no local emission).", "",
             "Built by `py/figure_book.py` from the seasonal regional tables; numbers below are recomputed "
             "every run. Fits: least squares with an intercept, except MAC vs 1 − SSA (through the origin).", ""]
    def item_md(it):
        if it["path"] is None:
            return [f"## {it['id']} — {it['title']}", "", f"*Not drawn:* {it.get('why', 'no data')}", ""]
        out = [f"## {it['id']} — {it['title']}", "", f"![{it['id']}]({it['path'].name})", "",
               f"**Figure {it['id']}.** {it['caption']}", ""]
        if it.get("table", True):
            out += [fit_summary(recs, it["id"]), ""]
        return out

    # is_d = lambda it: it["id"].split("-")[1].startswith("D")  # [2026-11-30, old]
    is_d = lambda it: it["id"].split("-")[1][0] in "DE"  # D and E come after the species summary
    for it in items:
        if not is_d(it):
            lines += item_md(it)
    # strongest relationships
    if not scr.empty:
        good = scr.loc[(scr["p"] < P_MAX) & ~scr["shares_numerator"]]
        lines += ["## Strongest relationships (from the screen)", "",
                  "Top three observable predictors per target, source and region (Pearson r, slope p<0.05). "
                  "Only observable predictors can constrain a model; model-only predictors are in the CSV.", "",
                  "| target | region | source | best predictors (r) |", "|---|---|---|---|"]
        for (t, r, s), g in good.loc[good["observable"]].groupby(["target", "region", "source"], sort=False):
            g = g.sort_values("r2", ascending=False).drop_duplicates("column").head(3)
            best = ", ".join(f"{PLAIN.get(p, AE_NAME.get(c, c))} ({rr:+.2f})"
                             for p, c, v, rr in zip(g["predictor"], g["column"], g["r2"], g["r"]))
            lines.append(f"| {PLAIN.get(t, t)} | {r} | {pp.SHORT_LABEL.get(s, 'AeroCom')} | {best} |")
        lines.append("")
    if not planes.empty:
        lines += ["## Two-predictor planes for 1/τ (observable predictors)", "",
                  "Adjusted R² of every pair; Zhong et al. use Pr + AE.", "",
                  "| region | source | best pair (adj. R²) | Pr + AE (adj. R²) |", "|---|---|---|---|"]
        for (r, s), g in planes.groupby(["region", "source"], sort=False):
            g = g.sort_values("r2_adj", ascending=False)
            z = g.loc[g["predictors"] == "precip_acc + AE"]
            zs = f"{z['r2_adj'].iloc[0]:.2f}" if len(z) else "–"
            lines.append(f"| {r} | {pp.SHORT_LABEL.get(s, 'AeroCom')} | {g['predictors'].iloc[0]} ({g['r2_adj'].iloc[0]:.2f}) | {zs} |")
        lines.append("")
    # [2026-11-24] D: model drivers, after the species summary
    d_items = [it for it in items if it["id"].split("-")[1].startswith("D")]
    if d_items:
        lines += ["# Model drivers (D)", "",
                  "Strongest relationships with model quantities that satellites do not observe (emissions, "
                  "dust fraction, rBC, burdens, meteorology); see driver_screen.csv for every pair.", ""]
        for it in d_items:
            lines += item_md(it)
    e_items = [it for it in items if it["id"].split("-")[1].startswith("E")]  # [2026-11-30]
    if e_items:
        lines += ["# Sulfate / sea-salt fractions (E)", "",
                  "SO₄/(SS+SO₄) and (SO₄+SS)/total from burden and from deposition, against AAOD, MAC and 1/τ; "
                  "see fraction_screen.csv.", ""]
        for it in e_items:
            lines += item_md(it)
    if numbers:
        lines += ["## AeroCom model numbers", "", ", ".join(f"{k} {m}" for m, k in sorted(numbers.items(), key=lambda kv: kv[1])), ""]
    (folder / "CAPTIONS.md").write_text("\n".join(lines))
    return lines


# ---------------------------------------------------------------------------
def build_species(species: str, df_all: pd.DataFrame, obs_all: pd.DataFrame, numbers: Dict[str, int]):
    sp = SPECIES[species]
    folder = OUT / species
    folder.mkdir(parents=True, exist_ok=True)
    regions = sp["regions"]
    lt_regions = [r for r in regions if reg.REGIONS[r].get("role") != "outflow"]
    df = df_all.loc[df_all["region"].isin(regions)]
    obs = obs_all.loc[obs_all["region"].isin(regions)]
    ae = AE_SETS[sp["ae"]]
    # ae_lab = "AE " + ("440–550 nm" if sp["ae"] == "440_550" else "550–865 nm") + " (pair per source, see stats)"
    ae_lab = "AE (550–865 nm first; pairs used in the stats)"  # [2026-11-27] combined AE
    recs: List[dict] = []
    items: List[dict] = []
    counter: Dict[str, int] = {}
    order = iter(range(1, 50))

    def next_id(group):
        counter[group] = counter.get(group, 0) + 1
        return f"{species.upper()}-{group}{counter[group]}"

    def add(group, title, caption, fn, *args, why=None, table=True):
        fid = next_id(group)
        slug = title.split(":")[0].replace(" ", "_").replace("/", "per").replace("−", "-")
        path = folder / f"{next(order):02d}_{fid}_{slug}.png"
        out = fn(*args, path=path, fig_id=fid) if fn else None
        items.append(dict(id=fid, title=title, caption=caption, path=out, why=why, table=table))

    dens = lambda x, y, xl, title, **kw: (lambda path, fig_id: density_figure(
        df, obs, regions if not y.startswith("inv_") else lt_regions, x, y, path, title, xl, numbers, recs, fig_id, **kw))
    # A optics
    if sp["mac"]:
        add("A", f"MAC_{species}_vs_1-SSA: species MAC vs column 1 − SSA",
            f"Species mass absorption coefficient {PLAIN[sp['mac']]} (AAOD of the species / its burden, per-cell "
            f"ratio then area mean) against column 1 − SSA at 550 nm. Zhong et al. 2023 (Eq. 3) predict MAC from "
            f"the observed SSA with this relationship. " + MACTXT + f"{sp.get('mac_note', '')} " + SHORT,
            dens("1-SSA", sp["mac"], LABELS["1-SSA"], f"{sp['name']}: {PLAIN[sp['mac']]} = k·(1 − SSA)",
                 through_origin=True))
    else:
        next(order)
        items.append(dict(id=next_id("A"), title="species MAC vs 1 − SSA", path=None,
                          why=sp.get("mac_note", "not available")))
    add("A", "MAC_total_vs_1-SSA: columnar MAC vs column 1 − SSA",
        "Columnar MAC (total AAOD / total aerosol burden) against column 1 − SSA at 550 nm. " + MACTXT + SHORT,
        dens("1-SSA", "MAC_total", LABELS["1-SSA"], f"{sp['name']} regions: MAC_total = k·(1 − SSA)",
             through_origin=True, slope_ref="MEC"))
    if sp["mec"]:
        add("A", f"MEC_{species}_vs_AE: species MEC vs AE",
            f"Species mass extinction coefficient {PLAIN[sp['mec']]} (species AOD / species burden) against the "
            f"Ångström exponent of the column. Zhong et al. 2022 relate MEC to AE (particle size). "
            + AE_TXT + SHORT,
            dens(ae, sp["mec"], ae_lab, f"{sp['name']}: {PLAIN[sp['mec']]} vs AE"))
    else:
        next(order)
        items.append(dict(id=next_id("A"), title="species MEC vs AE", path=None,
                          why=sp.get("mec_note", "not available")))
    add("A", "MEC_total_vs_AE: columnar MEC vs AE",
        "Columnar MEC (total AOD / total aerosol burden, per-cell ratio then area mean) against AE. " + AE_TXT + SHORT,
        dens(ae, "MEC", ae_lab, f"{sp['name']} regions: MEC_total vs AE"))
    # B lifetime
    lt = f"inv_{sp['lifetime']}"
    for scope, ycol in (("species", lt), ("columnar", "inv_lifetime")):
        nm = PLAIN[ycol]
        extra = ("" if scope == "species" else
                 " Total lifetime = total burden / total source (all species, sulfate as SO₄ equivalent); AeroCom "
                 "tables have no total source, so AeroCom is absent.")
        add("B", f"inv_tau_{scope}_vs_AE: {scope} 1/τ vs AE",
            f"Inverse {scope} lifetime {nm} (emission / burden, season mean) against AE. {AE_TXT}Zhong "
            f"et al. 2022 Eq. 2 use AE as the size proxy for removal efficiency.{extra} " + SHORT,
            dens(ae, ycol, ae_lab, f"{sp['name']}: {nm} vs AE"))
        add("B", f"inv_tau_{scope}_vs_Pr: {scope} 1/τ vs precipitation",
            f"Inverse {scope} lifetime {nm} against model precipitation (aprl + aprc for ECHAM, the precipitation "
            f"flux for ICON and AeroCom, season mean). ECHAM 2010 has no precipitation output. The observed value "
            f"is GPCP V3.3 over the same months.{extra} " + SHORT,
            dens("precip_acc", ycol, LABELS["precip_acc"], f"{sp['name']}: {nm} vs precipitation"))
        add("B", f"inv_tau_{scope}_plane: {scope} 1/τ = a·Pr + b·AE + c",
            f"Two-predictor regression of {nm} on precipitation and AE (Zhong et al. 2022 Eq. 2; 2023 Eq. 3), "
            f"fitted separately per source. Points are model 1/τ (x) against the plane prediction (y); the dashed "
            f"line is 1:1. The statistics give the coefficients, R², and the t-test p-value of each predictor. "
            f"Horizontal bands are the constrained 1/τ at GPCP precipitation and the paired AE observation "
            f"(Monte Carlo over the plane covariance and both observation uncertainties). ICON uses its archived "
            f"AE, so no observation matches it.{extra}",
            lambda path, fig_id, y=ycol, nm=nm: plane_figure(df, obs, lt_regions, ae, y, path,
                                                             f"{sp['name']}: {nm} = a·Pr + b·AE + c", recs, fig_id))
    # C screen
    scr = screen(df, regions, sp, ae)
    scr["species"] = species
    planes = plane_screen(df, regions, sp, ae)
    scr.to_csv(folder / "correlation_screen.csv", index=False)
    planes.to_csv(folder / "plane_screen.csv", index=False)
    add("C", "correlation_screen: Pearson r of every candidate predictor",
        "Correlation screen. Each cell is the Pearson r of one predictor with the target across the members of one "
        "source in one region (R² of the OLS line = r²; '·' slope not significant; blank: not available). Rows are target ~ "
        "predictor; '(model)' marks predictors without a satellite counterpart, which can explain a model spread "
        "but cannot constrain it. Predictors that share the numerator of the target (AAOD for MAC, AOD for MEC) "
        "are left out. For 1/τ, AOD and AAOD are burden proxies (1/τ = source / burden), so a strong AOD row "
        "mostly reflects the burden, not the removal process. Fits over fewer than 8 members or models are not "
        "shown. Full numbers: correlation_screen.csv; two-predictor planes: plane_screen.csv.",
        lambda path, fig_id: screen_figure(scr, path, f"{sp['name']}: correlation screen", fig_id), table=False)
    # D model drivers (placed after the species summary in CAPTIONS.md and the PDF)
    drv = driver_screen(df, regions, species, sp)
    drv.to_csv(folder / "driver_screen.csv", index=False)
    for target, pred, med in pick_drivers(drv, species):
        t_regions = lt_regions if target.startswith("inv_") else regions
        add("D", f"{target}_vs_{pred}: {PLAIN.get(target, target)} vs {PLAIN.get(pred, pred)}",
            f"Model driver: {PLAIN.get(target, target)} against {PLAIN.get(pred, pred)} (median |r| = {med:.2f} "
            f"over the sources and regions with ≥ {SCREEN_MIN_N} members/models). {PLAIN.get(pred, pred)} is a "
            f"model quantity without a satellite counterpart"
            + (" except GPCP precipitation" if pred == "precip_acc" else "")
            + ", so the relationship explains the spread between members and models but cannot constrain it on "
            "its own. Pairs that are the same quantity by definition (1/τ = E/B, MAC = AAOD/B, MEC = AOD/B, "
            "MAC_x = MEC_x·(1 − SSA_x), dust_frac = AOD_DU/AOD) are not considered unless requested; all pairs are "
            "in driver_screen.csv. "
            + ("Requested although partly the same quantity: 1/τ = E/B contains the emission, so the "
               "correlation shows how far the burden follows the emission across members (r near +1 would mean a "
               "burden that does not scale with E), not an independent removal driver. "
               if _definitional(target, pred, DRIVERS[species]) else "") + SHORT,
            lambda path, fig_id, t=target, p_=pred, rr=t_regions: density_figure(
                df, obs, rr, p_, t, path, f"{sp['name']}: {PLAIN.get(t, t)} vs {PLAIN.get(p_, p_)}",
                LABELS.get(p_, p_), numbers, recs, fig_id))
    # [2026-11-30] E: sulfate / sea-salt fractions (sea-salt book; ocean boxes incl. outflows)
    if species == "ss":
        fdf = df_all.loc[df_all["region"].isin(FRACTION_REGIONS)]
        fregs = [r for r in FRACTION_REGIONS if r in set(fdf["region"])]
        aer = fdf.loc[fdf["ppe_id"] == "AeroCom"]
        n_dep = int(aer["f_so4_dep"].notna().groupby(aer["model"]).any().sum())
        n_src = aer.drop_duplicates("model")["dep_source_ss"].value_counts().to_dict()
        frac_common = (
            "Rows: AAOD and columnar MAC (absorption), and 1/τ of sea salt and of the total aerosol (emission / "
            "burden; AeroCom reports no DMS or primary SO₄ emission, so its total source is the SO₂-only "
            "approximation: in the PPEs sulfate is 4–10 % of the marine source in these boxes). Columns: the sea-salt regions "
            "and the two ocean outflow boxes. Dots: PPE members; diamonds: numbered AeroCom models; lines: OLS per "
            "model set (faded: slope p ≥ 0.05) with Pearson r, R² and n in each panel. Neither fraction is seen by "
            "satellites, so these relationships explain model spread, not constrain it. ")
        dep_note = (f"Deposition: AeroCom only (the ECHAM PPE extract has no deposition, ICON only dry deposition). "
                    f"Per species the total deposition file is used, else dry + wet (absolute values, since some "
                    f"models store a negative sink); {n_dep} AeroCom models have all needed fluxes "
                    f"(sea-salt source: {', '.join(f'{k} {v}' for k, v in n_src.items() if k)}). "
                    f"Five dryss files are empty in the archive (CAM5-ATRAS, CAM5.3-Oslo, EC-Earth3-AerChem, "
                    f"ECHAM6.3-HAM2.3, ECHAM6.3-SALSA2.0). ")
        for frac in FRACTIONS:
            is_dep = frac.endswith("_dep")
            what = ("SO₄/(SS+SO₄): the sulfate share of the marine (sea salt + sulfate) aerosol"
                    if frac.startswith("f_so4") else "(SO₄+SS)/total: the marine share of all aerosol "
                    "(BC+OA+DU+SS+SO₄)")
            add("E", f"{frac}: {FRACTIONS[frac]}",
                f"{what}, computed from regional-mean {'deposition fluxes' if is_dep else 'burdens'}, against "
                f"absorption and removal. " + frac_common + (dep_note if is_dep else
                "Burden: all model sets (ECHAM 2024-25, ICON, ECHAM 2010, AeroCom). "),
                lambda path, fig_id, f=frac, dep_=is_dep: fraction_grid(
                    fdf, fregs, f, path, f"Sea salt / sulfate: {FRACTIONS[f]}", numbers, recs, fig_id,
                    sources=("AeroCom",) if dep_ else SOURCES), table=False)
        fscr = fraction_screen(fdf, fregs)
        fscr.to_csv(folder / "fraction_screen.csv", index=False)
        add("E", "fraction_screen: Pearson r of the four fractions",
            "Pearson r of AAOD, MAC_total, 1/τ_SS and 1/τ_total with the four fractions, per model set and "
            "region ('·' slope p ≥ 0.05; blank: not available or fewer than 8 members/models). "
            "Deposition fractions exist for AeroCom only. Full numbers: fraction_screen.csv.",
            lambda path, fig_id: screen_figure(fscr, path, "Sea salt / sulfate fractions: correlation screen", fig_id),
            table=False)
        # [2026-11-30] lifetime screen over all fractions + density figures of the removal rates
        lscr = lifetime_screen(fdf, fregs)
        lscr.to_csv(folder / "lifetime_fraction_screen.csv", index=False)
        lrank = lifetime_rank(lscr)
        lrank.to_csv(folder / "lifetime_fraction_rank.csv", index=False)
        aer_note = ("AeroCom total and marine removal rates use the SO₂-only sulfate source (AeroCom reports no DMS or "
                    "primary SO₄ emission); in the PPEs sulfate is 4–10 % of the marine source in these boxes, so the "
                    "approximation changes 1/τ by about that much. 1/τ_marine deposition = (dep_SS + dep_SO₄)/burden, "
                    "AeroCom only. ")
        add("E", "lifetime_fraction_rank: removal rate vs every fraction",
            "Pearson r of five removal rates (1/τ of sea salt, marine SS+SO₄, total SO₄-eq., total plain mass sum, "
            "marine deposition-based) with 14 burden and deposition fractions (SO₄/marine, SS/marine, marine/total, "
            "SS/total, SO₄/total, DU/total, BC+OA/total). Panel a: median r over every model set × region cell "
            "with ≥ 8 members/models, median |r| and the number of significant cells; panel b: the cells for "
            "1/τ_total. " + aer_note + "Full numbers: lifetime_fraction_screen.csv, ranking: lifetime_fraction_rank.csv.",
            lambda path, fig_id: lifetime_rank_figure(lscr, lrank, path, fig_id), table=False)
        dens_pairs = [("f_so4_burden", "inv_lifetime"), ("f_marine_burden", "inv_lifetime"),
                      ("f_so4_burden", "inv_lifetime_marine"), ("f_so4_burden", "inv_lifetime_ss")]
        if not lrank.empty:  # add the best burden fraction for 1/tau_total if not drawn yet
            best = lrank.loc[(lrank["target"] == "inv_lifetime") & lrank["predictor"].str.endswith("_burden")]
            if not best.empty and (best.iloc[0]["predictor"], "inv_lifetime") not in dens_pairs:
                dens_pairs.append((best.iloc[0]["predictor"], "inv_lifetime"))
        for frac, target in dens_pairs:
            add("E", f"{target}_vs_{frac}: {PLAIN.get(target, target)} vs {PLAIN.get(frac, frac)}",
                f"Density plot of {PLAIN.get(target, target)} against {FRACTIONS_ALL[frac]} in the sea-salt and ocean "
                f"outflow boxes: PPE members as density contours, AeroCom models as numbered diamonds, OLS per model "
                f"set with r, R², RMSE. The fraction is a model quantity (not observed), so the relation explains "
                f"the spread of the removal rate, it does not constrain it. " + aer_note,
                lambda path, fig_id, f=frac, t=target: density_figure(
                    fdf, obs, fregs, f, t, path, f"Sea salt / sulfate: {PLAIN.get(t, t)} vs {FRACTIONS_ALL[f]}",
                    FRACTIONS_ALL[f], numbers, recs, fig_id))
    pd.DataFrame(recs).to_csv(folder / "fits.csv", index=False)
    md = write_captions(species, sp, items, recs, planes, scr, numbers)
    for it in items:
        it["table_md"] = fit_summary(recs, it["id"]) if it.get("table", True) else ""
    return items, md

# ---------------------------------------------------------------------------
# D: model drivers with high correlation (emissions, dust fraction, rBC, ...)
# ---------------------------------------------------------------------------
# [2026-11-24] Relationships with model-side drivers that satellites do not see
# (they explain the model spread, they cannot constrain it). Pairs listed in
# "must" are always drawn when available; the rest are the strongest pairs.
DRIVERS = {
    "bb": dict(aod="od550_BC_OA", emi="emi_BC_OA", load="load_BC_OA",
               must=[("abs550aer", "emi_BC_OA"), ("SSA", "rBC")]),
    "du": dict(aod="od550dust", emi="emi_du", load="load_du",
               must=[("od550dust", "emi_du"), ("SSA", "dust_frac")]),
    "ss": dict(aod="od550ss", emi="emi_ss", load="load_ss",
               # [2026-11-30] user request: 1/tau_SS vs SS emission (partly by definition, 1/tau = E/B)
               must=[("od550ss", "emi_ss"), ("inv_lifetime_ss", "emi_ss")]),
}
DRIVER_MAX = 6          # figures per species
DRIVER_MIN_ABS_R = 0.6  # median |r| over sources and regions for a data-driven pick


def _definitional(target: str, pred: str, d: dict) -> bool:
    """Pairs that are (partly) the same quantity: 1/tau = E/B, MAC = AAOD/B,
    MEC = AOD/B, dust_frac = AOD_DU/AOD, SS fraction from the SS burden."""
    if target.startswith("inv_lifetime") and pred.startswith(("emi_", "load_")):
        return True
    if target.startswith(("MAC", "MEC")) and pred.startswith("load_"):
        return True
    if target.startswith("MAC") and pred.startswith("SSA"):  # MAC_x = MEC_x (1 - SSA_x): section A
        return True
    if (target, pred) in {(d["aod"], d["load"]), ("od550aer", "dust_frac"), ("od550dust", "dust_frac"),
                          ("load_ss", "ss_burden_frac"), ("od550ss", "ss_burden_frac")}:
        return True
    return False


def driver_screen(df, regions, species, sp) -> pd.DataFrame:
    d = DRIVERS[species]
    targets = ["od550aer", "abs550aer", "SSA", d["aod"], d["load"], sp["mac"], "MAC_total", sp["mec"], "MEC",
               f"inv_{sp['lifetime']}"]
    preds = [d["emi"], "emi_total", d["load"], "dust_frac", "rBC", "ss_burden_frac", "precip_acc"] + sp["model_only"]
    rows = []
    for target in [t for t in dict.fromkeys(targets) if t]:
        for pred in dict.fromkeys(preds):
            requested = (target, pred) in d["must"]
            if pred == target or (_definitional(target, pred, d) and not requested):
                continue  # [2026-11-30] a pair the user asked for is kept and flagged
            for region in regions:
                if target.startswith("inv_") and reg.REGIONS[region].get("role") == "outflow":
                    continue
                for pid in SOURCES:
                    sub = df.loc[(df["ppe_id"] == pid) & (df["region"] == region)]
                    if target not in sub or pred not in sub:
                        continue
                    ok = sub[[pred, target]].replace([np.inf, -np.inf], np.nan).dropna()
                    st_ = stats(ok[pred], ok[target])
                    if st_["n"] < SCREEN_MIN_N or not np.isfinite(st_["r"]):
                        continue
                    rows.append(dict(species=species, target=target, predictor=pred, region=region,
                                     source=pid, definitional=_definitional(target, pred, d), **st_))
    return pd.DataFrame(rows)


def pick_drivers(drv: pd.DataFrame, species: str) -> List[tuple]:
    if drv.empty:
        return []
    g = drv.assign(abs_r=drv["r"].abs()).groupby(["target", "predictor"])
    score = g["abs_r"].median().rename("median_abs_r").to_frame().join(g.size().rename("cells"))
    score = score.loc[score["cells"] >= 2].sort_values("median_abs_r", ascending=False)
    chosen = [m for m in DRIVERS[species]["must"] if m in score.index]
    # [2026-11-27] always one AAOD figure: its strongest driver
    if not any(c[0] == "abs550aer" for c in chosen):
        best = score.loc[[i for i in score.index if i[0] == "abs550aer"]]
        if len(best):
            chosen.append(best.index[0])
    for pair, row in score.iterrows():
        if len(chosen) >= DRIVER_MAX:
            break
        if row["median_abs_r"] < DRIVER_MIN_ABS_R:
            break
        # one figure per target: the best predictor of each target
        if pair not in chosen and pair[0] not in {c[0] for c in chosen}:
            chosen.append(pair)
    return [(t, p, float(score.loc[(t, p), "median_abs_r"])) for t, p in chosen]

# ---------------------------------------------------------------------------
# one PDF for the whole book
# ---------------------------------------------------------------------------
A4L, A4P = (11.69, 8.27), (8.27, 11.69)


def md_table_text(md: str) -> List[str]:
    """Markdown table -> fixed-width text lines."""
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in md.splitlines()
            if ln.strip().startswith("|") and not set(ln.replace("|", "").strip()) <= set("-: ")]
    if not rows:
        return []
    w = [max(len(r[i]) if i < len(r) else 0 for r in rows) for i in range(max(map(len, rows)))]
    out = ["  ".join(c.ljust(w[i]) for i, c in enumerate(r)) for r in rows]
    out.insert(1, "  ".join("-" * x for x in w))
    return out


def _wrap(text: str, width: int) -> List[str]:
    return textwrap.wrap(text, width) or [""]


def _text_pages(pdf, title: str, md_lines: List[str]):
    """Render markdown-ish lines (headings, paragraphs, tables) on portrait pages."""
    blocks, buf = [], []
    for ln in md_lines + [""]:
        if ln.startswith("|"):
            buf.append(ln)
            continue
        if buf:
            blocks += [("mono", t) for t in md_table_text("\n".join(buf))] + [("text", "")]
            buf = []
        if ln.startswith("#"):
            blocks.append(("head", ln.lstrip("# ")))
        elif ln.strip():
            blocks += [("text", t) for t in _wrap(ln.replace("**", "").replace("`", ""), 120)]
        else:
            blocks.append(("text", ""))
    step = {"head": 0.30, "text": 0.15, "mono": 0.115}
    size = {"head": 11, "text": 7.6, "mono": 5.6}
    i, page = 0, 0
    while i < len(blocks):
        fig = plt.figure(figsize=A4P)
        y = A4P[1] - 0.6
        fig.text(0.5, 1 - 0.35 / A4P[1], title + (f" (cont. {page + 1})" if page else ""), ha="center",
                 fontsize=9, color="grey")
        while i < len(blocks) and y > 0.6:
            kind, t = blocks[i]
            fig.text(0.5 / A4P[0], y / A4P[1], t, fontsize=size[kind], va="top", ha="left",
                     family="monospace" if kind == "mono" else "DejaVu Sans",
                     fontweight="bold" if kind == "head" else "normal")
            y -= step[kind]
            i += 1
        pdf.savefig(fig)
        plt.close(fig)
        page += 1


def _figure_page(pdf, it: dict):
    img = plt.imread(it["path"])
    h_px, w_px = img.shape[:2]
    tall = h_px > w_px
    W, H = A4P if tall else A4L
    cap = _wrap(f"Figure {it['id']}. " + it["caption"], 135 if tall else 205)
    tab = md_table_text(it.get("table_md", ""))
    text_h = 0.13 * len(cap) + 0.105 * len(tab) + 0.35
    avail_h, avail_w = H - 0.75 - text_h, W - 0.6
    scale = min(avail_w / w_px, avail_h / h_px)
    iw, ih = w_px * scale, h_px * scale
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([(W - iw) / 2 / W, (H - 0.45 - ih) / H, iw / W, ih / H])
    ax.imshow(img, interpolation="lanczos")
    ax.axis("off")
    y = H - 0.55 - ih
    for t in cap:
        fig.text(0.3 / W, y / H, t, fontsize=7.4, va="top")
        y -= 0.13
    y -= 0.1
    for t in tab:
        fig.text(0.3 / W, y / H, t, fontsize=5.8, va="top", family="monospace")
        y -= 0.105
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def write_pdf(books, numbers: Dict[str, int]) -> Path:
    from datetime import date
    from matplotlib.backends.backend_pdf import PdfPages
    path = OUT / "figure_book.pdf"
    with PdfPages(path) as pdf:
        md = ["# Species figure book: optics and lifetime relationships", "",
              f"PPE ECHAM-HAM 2024-25, ICON-HAM 2024-25 (last 12 months), ECHAM-HAM 2010, AeroCom AP3 2010; "
              f"SPEXone, POLDER-GRASP 2010, GPCP V3.3. Built {date.today().isoformat()} by py/figure_book.py "
              f"from the seasonal regional tables.", "",
              "## Contents", ""]
        for s, items, _ in books:
            md.append(f"{SPECIES[s]['name']}")
            md += [f"    {it['id']}  {it['title'].split(': ', 1)[-1]}" + ("" if it["path"] else "  (not available)")
                   for it in items]
            md.append("")
        md += ["## Figure conventions", "", COMMON, "", "## Statistics", "", STATS_TXT, "", MACTXT, "",
               "## AeroCom model numbers", ""]
        md += [f"{k:2d}  {m}" for m, k in sorted(numbers.items(), key=lambda kv: kv[1])]
        _text_pages(pdf, "Species figure book", md)
        for s, items, cap_md in books:
            # is_d = lambda it: it["id"].split("-")[1].startswith("D")  # [2026-11-30, old]
            is_d = lambda it: it["id"].split("-")[1][0] in "DE"
            for it in items:
                if it["path"] is not None and not is_d(it):
                    _figure_page(pdf, it)
            start = next((i for i, ln in enumerate(cap_md) if ln.startswith("## Strongest")), None)
            stop = next((i for i, ln in enumerate(cap_md) if ln.startswith(("# Model drivers", "# Sulfate"))), None)
            extra = [f"# {SPECIES[s]['name']}: summary", ""]
            extra += [f"Not available: {it['id']} {it['title']} — {it.get('why')}" for it in items if it["path"] is None]
            if start is not None:
                extra += [""] + [ln for ln in cap_md[start:stop] if not ln.startswith("## AeroCom")
                                 and not ln.startswith("1 CAM5")]
            d_items = [it for it in items if it["id"].split("-")[1].startswith("D") and it["path"] is not None]
            e_items = [it for it in items if it["id"].split("-")[1].startswith("E") and it["path"] is not None]
            if d_items:  # [2026-11-24] model drivers after the species summary
                extra += ["", f"# {SPECIES[s]['name']}: model drivers (D)", "",
                          "The next pages show the strongest relationships with model quantities that satellites "
                          "do not observe (emissions, dust fraction, rBC, burdens, meteorology).", ""]
                extra += [f"    {it['id']}  {it['title'].split(': ', 1)[-1]}" for it in d_items]
            if e_items:  # [2026-11-30] fractions after the drivers
                extra += ["", f"# {SPECIES[s]['name']}: sulfate / sea-salt fractions (E)", "",
                          "SO₄/(SS+SO₄) and (SO₄+SS)/total from burden (all model sets) and deposition (AeroCom), "
                          "against AAOD, MAC and 1/τ.", ""]
                extra += [f"    {it['id']}  {it['title'].split(': ', 1)[-1]}" for it in e_items]
            _text_pages(pdf, SPECIES[s]["name"], extra)
            for it in d_items + e_items:
                _figure_page(pdf, it)
        d = pdf.infodict()
        d["Title"] = "Species figure book"
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--species", nargs="+", default=list(SPECIES))
    args = ap.parse_args(argv)
    regions = sorted({r for s in args.species for r in SPECIES[s]["regions"]}
                     | (set(FRACTION_REGIONS) if "ss" in args.species else set()))  # [2026-11-30] E section
    df, obs = load(regions)
    numbers = pp.model_numbers(df.loc[df["ppe_id"] == "AeroCom", "model"])
    books = []
    index = ["# Species figure book", "",
             "Built by `py/figure_book.py`. One folder per species, each with CAPTIONS.md, fits.csv "
             "(every fit drawn), correlation_screen.csv and plane_screen.csv.", ""]
    for s in args.species:
        items, md = build_species(s, df, obs, numbers)
        books.append((s, items, md))
        index += [f"## {SPECIES[s]['name']} (`{s}/`)", ""]
        index += [f"- {it['id']}: {it['title']}" + ("" if it["path"] else " — not drawn") for it in items]
        index.append("")
        print(f"{s}: {sum(1 for it in items if it['path'])} figures in {OUT / s}")
    (OUT / "README.md").write_text("\n".join(index))
    print(f"PDF: {write_pdf(books, numbers)}")


if __name__ == "__main__":
    main()
