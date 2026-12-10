"""Species plots with observations: emergent constraints and model-vs-obs.

[AUDIT 2026-11 Step 4] Plots are built from the *seasonal* regional tables (one
point per PPE member or AeroCom model per region, over the region's
``season_months``), which is the unit used by Zhong et al. 2022 / 2023.

Presets (``kind``)
  mac_ssa          MAC [m2 g-1] vs 1 - SSA [-], fit through the origin
  mec_ae           MEC [m2 g-1] vs AE (selected wavelength pair)
  lifetime_ae      1/tau [day-1] (or tau [day]) vs AE
  lifetime_ae_pr   1/tau vs AE, 1/tau vs precipitation, and the plane
                   1/tau = a*Pr + b*AE + c (Zhong 2022 Eq. 2) as fit vs model
  model_obs        model vs observation for AOD, AAOD, 1-SSA, AE, precip

Observation layers (each can be switched off)
  band         observed x +- retrieval uncertainty (AOD 10 %, AAOD 27 %,
               SSA 0.022, AE 0.22, GPCP 9 %)
  homog        raw obs (solid) and homogenised obs (dashed)
  constrained  y at the observed x on each source's across-ensemble fit, with a
               Monte Carlo 16-84 % range (fit covariance + obs uncertainty)

Pairings: pd2024 and icon2025 with SPEXone, pd2010 and AeroCom with POLDER.
A source without the selected AE pair is left out and listed in the note.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import PPE_set as cfg  # noqa: E402
import ppe_io  # noqa: E402
import ppe_plots as pp  # noqa: E402
import regions as reg  # noqa: E402
from dashboard.polygons import obs_path, read_polygon, sampled_path, seasonal_path, slugify  # noqa: E402

PROJECT_ROOT = cfg.PROJECT_ROOT
FIGURE_DIR = PROJECT_ROOT / "figure" / "dashboard"
# [2026-11-24 storage, old] AEROCOM_SHARED = PROJECT_ROOT / "tables" / "aerocom_regional_seasonal.parquet"
AEROCOM_SHARED = PROJECT_ROOT / "Data" / "tables" / "aerocom_regional_seasonal.parquet"
AEROCOM_DASH = cfg.REGIONAL_DIR / "aerocom_dashboard_seasonal.parquet"
OBS_REGIONAL = cfg.REGIONAL_DIR / "obs_regional.parquet"
OBS_SAMPLED = cfg.REGIONAL_DIR / "obs_sampled.parquet"

SOURCES = ("pd2024", "icon2025", "pd2010", "AeroCom")
PAIR = {"pd2024": "SPEXone", "icon2025": "SPEXone", "pd2010": "POLDER", "AeroCom": "POLDER"}
OBS_COLOR = {"SPEXone": "#e6550d", "POLDER": "#756bb1", "GPCP": "#3182bd"}
KINDS = ("mac_ssa", "mec_ae", "lifetime_ae", "lifetime_ae_pr", "model_obs")

# Angstrom pairs a plot can use: column -> (label, obs column or None)
AE_PAIRS = {
    "AE_440_550": ("AE 440–550 nm (from AODs)", "AE_440_550"),
    "AE_550_865": ("AE 550–865 nm (from AODs)", "AE_550_865"),
    "AE_550_870": ("AE 550–870 nm (from AODs)", "AE_550_870"),
    "ANG_550nm_865nm_f": ("AE 550–865 nm (model archived)", None),
    "ANG_440nm_670nm_f": ("AE 440–670 nm (model archived, ICON)", None),
}
DEFAULT_AE = {"du": "AE_440_550", "bb": "AE_440_550", "total": "AE_440_550",
              "ss": "AE_550_865", "marine": "AE_550_865"}
MAC_COL = {"bb": "MAC_BC_OA", "ss": "MAC_total", "du": "MAC_total", "total": "MAC_total", "marine": "MAC_total"}
MEC_COL = {"bb": "MEC", "ss": "MEC_ss", "du": "MEC_du", "total": "MEC", "marine": "MEC"}
LIFETIME_COL = {"du": "lifetime_du", "ss": "lifetime_ss", "bb": "lifetime_BC_OA",
                "total": "lifetime", "marine": "lifetime_marine"}
PRECIP_COLS = {"precip_acc": "Pr accumulated (aprl+aprc; ICON/AeroCom flux) [mm day⁻¹]",
               "precip": "Pr (ECHAM: precip_na snapshots) [mm day⁻¹]"}
LABEL = {
    "MAC_BC_OA": "MAC$_{BC+OA}$ [m² g⁻¹]", "MAC_total": "MAC$_{total}$ [m² g⁻¹]",
    "MEC": "MEC$_{total}$ [m² g⁻¹]", "MEC_ss": "MEC$_{SS}$ [m² g⁻¹]", "MEC_du": "MEC$_{DU}$ [m² g⁻¹]",
    "1-SSA": "1 − SSA$_{550}$ [–]",
}
SPECIES_LABEL = {"bb": "Biomass burning", "ss": "Sea salt", "du": "Mineral dust",
                 "total": "Total aerosol", "marine": "Marine (SS+SO$_4$)"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _style(pid: str) -> dict:
    if pid == "AeroCom":
        return {"color": "k", "marker": "D", "label": "AeroCom AP3 2010"}
    return ppe_io.ppe_style(pid)


def _drawn(name: str) -> bool:
    # a polygon added to REGIONS in memory by load_seasonal is still "drawn"
    if name in reg.REGIONS and not reg.REGIONS[name].get("unregistered"):
        return False
    try:
        read_polygon(slugify(name))
        return seasonal_path(slugify(name)).is_file()
    except (FileNotFoundError, ValueError):
        return False


def _read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.is_file() else pd.DataFrame()


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = ppe_io.add_budget_columns(df)
    df = ppe_io.add_lifetime_drivers(df)
    df = pp.with_one_minus_ssa(df)
    for name, (lw, _ew, _l) in ppe_io.LIFETIME_DEFS.items():
        if name in df.columns:
            with np.errstate(divide="ignore", invalid="ignore"):
                df[f"inv_{name}"] = 1.0 / df[name]
    for name in ("lifetime_marine",):
        if name in df.columns:
            with np.errstate(divide="ignore", invalid="ignore"):
                df[f"inv_{name}"] = 1.0 / df[name]
    return df


def load_seasonal(regions: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """(model rows, obs rows, sampled rows, notes) for the chosen regions."""
    notes: List[str] = []
    drawn = [r for r in regions if _drawn(r)]
    known = [r for r in regions if r in reg.REGIONS and r != "global" and r not in drawn]
    model_parts, obs_parts, samp_parts = [], [], []
    if known:
        for path in (cfg.REGIONAL_SEASONAL, cfg.REGIONAL_DIR / "icon2025_regional_seasonal.parquet"):
            t = _read(path)
            if not t.empty:
                model_parts.append(t.loc[t["region"].isin(known)])
        aero = _read(AEROCOM_SHARED)
        if not aero.empty:
            aero = aero.loc[aero["region"].isin(known)].copy()
            aero["ppe_id"] = "AeroCom"
            model_parts.append(aero)
            notes.append(f"AeroCom: {AEROCOM_SHARED.name} (shared builder)")
        else:
            from dashboard import aggplots
            for sp in ("bb", "du", "ss"):
                old, _n = aggplots._load_aerocom_old(sp, known)
                if old is not None and not old.empty:
                    old = old.copy()
                    old["ppe_id"] = "AeroCom"
                    model_parts.append(old)
            notes.append("AeroCom: older long tables (audit #1/#11; rebuild pending)")
        dash = _read(AEROCOM_DASH)
        if not dash.empty:
            model_parts.append(dash.loc[dash["region"].isin(known) & ~dash["region"].isin(
                aero["region"].unique() if not aero.empty else [])])
        o, s = _read(OBS_REGIONAL), _read(OBS_SAMPLED)
        if not o.empty:
            obs_parts.append(o.loc[o["region"].isin(known)])
        else:
            notes.append("no obs table yet (py/obs_homogenize.py)")
        if not s.empty:
            samp_parts.append(s.loc[s["region"].isin(known)])
    for name in drawn:
        slug = slugify(name)
        model_parts.append(_read(seasonal_path(slug)))
        obs_parts.append(_read(obs_path(slug)))
        samp_parts.append(_read(sampled_path(slug)))
        try:
            spec = read_polygon(slug)
            if name not in reg.REGIONS:
                from dashboard.aggregate_box import region_def
                reg.REGIONS.update(region_def(spec))
        except Exception:
            pass
    missing = [r for r in regions if r not in known and r not in drawn]
    if missing:
        notes.append(f"no tables for {missing}")
    cat = lambda parts: (pd.concat([p for p in parts if not p.empty], ignore_index=True, sort=False)
                         if any(not p.empty for p in parts) else pd.DataFrame())
    models = _prepare(cat(model_parts))
    if not models.empty:
        models["model"] = models["model"].astype(str)
    return models, cat(obs_parts), cat(samp_parts), notes


def _obs_value(obs: pd.DataFrame, region: str, pid: str, variable: str) -> dict:
    """Raw / homogenised / uncertainty for one pairing; NaNs when absent."""
    out = {"raw": np.nan, "homog": np.nan, "unc": np.nan, "obs": PAIR.get(pid, ""), "method": ""}
    if obs.empty:
        return out
    q = obs.loc[(obs["region"] == region) & (obs["ppe_id"] == pid) & (obs["variable"] == variable)]
    if q.empty:
        return out
    r = q.iloc[0]
    out.update(raw=float(r["raw_mean"]), homog=float(r["homogenized"]),
               unc=float(r.get("obs_unc", np.nan)), obs=str(r["obs"]), method=str(r["method"]))
    return out


def _obs_for_axis(obs: pd.DataFrame, region: str, pid: str, axis: str) -> dict:
    """Obs value on the plot's x axis (1-SSA, an AE pair, precip)."""
    if axis == "1-SSA":
        v = _obs_value(obs, region, pid, "SSA")
        v["raw"], v["homog"] = 1.0 - v["raw"], 1.0 - v["homog"]
        return v
    if axis in AE_PAIRS:
        col = AE_PAIRS[axis][1]
        if col is None:
            return {"raw": np.nan, "homog": np.nan, "unc": np.nan, "obs": "", "method": "archived AE: no obs"}
        return _obs_value(obs, region, pid, col)
    if axis.startswith("precip"):
        v = _obs_value(obs, region, pid, "precip")
        v["obs"] = "GPCP"
        return v
    return _obs_value(obs, region, pid, axis)


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def _scatter_sources(ax, df, region, xcol, ycol, sources, skipped, numbers=None):
    fits = {}
    for pid in sources:
        sub = df.loc[(df["ppe_id"] == pid) & (df["region"] == region)]
        if sub.empty:
            continue
        if xcol not in sub.columns or ycol not in sub.columns or sub[xcol].notna().sum() == 0:
            skipped.add(f"{pid} (no {xcol if xcol not in sub.columns or sub[xcol].notna().sum() == 0 else ycol})")
            continue
        st = _style(pid)
        x, y = sub[xcol].to_numpy(float), sub[ycol].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.any():
            skipped.add(f"{pid} (no {ycol})")
            continue
        if pid == "AeroCom":
            ax.scatter(x[ok], y[ok], marker="D", s=34, facecolors="none", edgecolors="k",
                       lw=1.0, label=f"{st['label']} (n={ok.sum()})", zorder=4)
            if numbers:
                pp.label_models(ax, sub, xcol, ycol, numbers)
        else:
            ax.scatter(x[ok], y[ok], marker=st["marker"], s=10, color=st["color"], alpha=0.35,
                       edgecolors="none", label=f"{st['label']} (n={ok.sum()})", zorder=3)
        fits[pid] = (x[ok], y[ok])
    return fits


# [2026-11-24] statistics of every line drawn by the last render (shown as a
# table on /plots and written next to a saved PNG)
FIT_ROWS: List[dict] = []


def last_fit_stats() -> List[dict]:
    return list(FIT_ROWS)


def _draw_fit(ax, pid, x, y, through_origin, region="", xcol="", ycol=""):
    fit = pp.fit_line_cov(x, y, through_origin=through_origin)
    FIT_ROWS.append(dict(region=region, source=pid, x=xcol, y=ycol, n=fit["n"], slope=fit["slope"],
                         intercept=fit["intercept"], r=fit.get("r"), r2=fit["r2"], rmse=fit.get("rmse"),
                         p=fit.get("p"), through_origin=through_origin))
    if not np.isfinite(fit["slope"]):
        return fit
    xs = np.linspace(0 if through_origin else np.nanmin(x), np.nanmax(x) * 1.05, 50)
    ls = "--" if pid == "AeroCom" else "-"
    ax.plot(xs, fit["slope"] * xs + fit["intercept"], color=_style(pid)["color"], lw=1.4, ls=ls,
            alpha=0.9, zorder=5,
            label=f"{pid} fit: {pp.fit_label(fit['slope'], fit['intercept'], fit['r2'], fit.get('rmse'), r=fit.get('r'))}")
    return fit


def _draw_obs_x(ax, region, pid, xcol, obs, layers, drawn_obs):
    v = _obs_for_axis(obs, region, pid, xcol)
    if not np.isfinite(v["raw"]):
        return v
    key = (v["obs"], round(v["raw"], 6))
    color = OBS_COLOR.get(v["obs"], "grey")
    if key not in drawn_obs:
        drawn_obs.add(key)
        if "band" in layers and np.isfinite(v["unc"]):
            ax.axvspan(v["raw"] - v["unc"], v["raw"] + v["unc"], color=color, alpha=0.10, zorder=1)
        if "homog" in layers:
            ax.axvline(v["raw"], color=color, lw=1.4, ls="-", zorder=2,
                       label=f"{v['obs']} raw ({v['raw']:.3g})")
    if "homog" in layers and np.isfinite(v["homog"]):
        ax.axvline(v["homog"], color=_style(pid)["color"], lw=1.1, ls="--", zorder=2,
                   label=f"{v['obs']} homog. for {pid} ({v['homog']:.3g})")
    return v


def _draw_constraint(ax, pid, fit, v, layers, rows, region, ycol):
    if "constrained" not in layers or fit is None or not np.isfinite(fit.get("slope", np.nan)):
        return
    x_obs = v["homog"] if np.isfinite(v["homog"]) else v["raw"]
    if not np.isfinite(x_obs):
        return
    c = pp.constrain_mc(fit, x_obs, v["unc"])
    if not np.isfinite(c["y"]):
        return
    st = _style(pid)
    ax.errorbar([x_obs], [c["median"]], yerr=[[c["median"] - c["lo"]], [c["hi"] - c["median"]]],
                xerr=[[v["unc"]], [v["unc"]]] if np.isfinite(v["unc"]) else None,
                fmt="*", ms=14, color=st["color"], mec="k", ecolor=st["color"], capsize=3, zorder=8,
                label=f"constrained {pid}: {c['median']:.3g} [{c['lo']:.3g}, {c['hi']:.3g}]")
    rows.append(dict(region=region, source=pid, obs=v["obs"], x_obs=x_obs,
                     x_used="homogenized" if np.isfinite(v["homog"]) else "raw",
                     y=ycol, y_constrained=c["median"], y_lo=c["lo"], y_hi=c["hi"],
                     slope=fit["slope"], intercept=fit["intercept"], r2=fit["r2"], n=fit["n"]))


def _columns(kind, species, ae_pair, inverse, precip_col):
    ae = ae_pair or DEFAULT_AE[species]
    if kind == "mac_ssa":
        return "1-SSA", MAC_COL[species], True, f"{SPECIES_LABEL[species]}: MAC vs 1 − SSA"
    if kind == "mec_ae":
        return ae, MEC_COL[species], False, f"{SPECIES_LABEL[species]}: MEC vs {AE_PAIRS[ae][0]}"
    lt = LIFETIME_COL[species]
    y = f"inv_{lt}" if inverse else lt
    return ae, y, False, f"{SPECIES_LABEL[species]}: {'1/τ' if inverse else 'τ'} vs {AE_PAIRS[ae][0]}"


def _label(col, inverse=False):
    if col in LABEL:
        return LABEL[col]
    if col in AE_PAIRS:
        return AE_PAIRS[col][0] + " [–]"
    if col.startswith("inv_lifetime"):
        return f"1/τ ({col[4:]}) [day⁻¹]"
    if col.startswith("lifetime"):
        return f"τ ({col}) [day]"
    if col in PRECIP_COLS:
        return PRECIP_COLS[col]
    return col


def render(kind: str, species: str, regions: Sequence[str], ae_pair: Optional[str] = None,
           sources: Sequence[str] = SOURCES, layers: Sequence[str] = ("band", "homog", "constrained"),
           inverse: bool = True, precip_col: str = "precip_acc", save: bool = False):
    """Return (png bytes, saved path or None, note, constrained rows)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if species not in SPECIES_LABEL:
        raise ValueError("species must be bb, ss, du, total or marine")
    if ae_pair and ae_pair not in AE_PAIRS:
        raise ValueError(f"AE pair must be one of {list(AE_PAIRS)}")
    df, obs, samp, notes = load_seasonal(regions)
    if df.empty:
        raise ValueError("no seasonal rows for the chosen regions")
    names = [r for r in regions if r in set(df["region"])][:6]
    sources = [s for s in sources if s in SOURCES]
    skipped: set = set()
    rows: List[dict] = []
    FIT_ROWS.clear()
    layers = set(layers)
    aero_rows = df.loc[(df["ppe_id"] == "AeroCom") & df["region"].isin(names)] if "AeroCom" in sources else df.iloc[:0]
    numbers = {}
    if not aero_rows.empty and kind != "model_obs":
        xcol_, ycol_ = (_columns(kind, species, ae_pair, inverse, precip_col)[:2] if kind != "lifetime_ae_pr"
                        else (ae_pair or DEFAULT_AE[species], f"inv_{LIFETIME_COL[species]}"))
        if {xcol_, ycol_} <= set(aero_rows.columns):
            ok = np.isfinite(aero_rows[xcol_].astype(float)) & np.isfinite(aero_rows[ycol_].astype(float))
            numbers = pp.model_numbers(aero_rows.loc[ok, "model"])  # only models drawn
    if kind == "model_obs":
        fig = _render_model_obs(df, obs, samp, names, sources, ae_pair or DEFAULT_AE[species], precip_col, skipped)
        title = f"Model vs observation · {', '.join(names)}"
    elif kind == "lifetime_ae_pr":
        fig, rows = _render_plane(df, obs, names, species, ae_pair or DEFAULT_AE[species],
                                  sources, layers, precip_col, skipped, numbers)
        title = f"{SPECIES_LABEL[species]}: 1/τ = a·Pr + b·AE + c"
    else:
        xcol, ycol, origin, title = _columns(kind, species, ae_pair, inverse, precip_col)
        fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.6), squeeze=False)
        for ax, region in zip(axes.ravel(), names):
            fits = _scatter_sources(ax, df, region, xcol, ycol, sources, skipped, numbers)
            drawn_obs: set = set()
            for pid, (x, y) in fits.items():
                fit = _draw_fit(ax, pid, x, y, origin, region, xcol, ycol)
                v = _draw_obs_x(ax, region, pid, xcol, obs, layers, drawn_obs)
                _draw_constraint(ax, pid, fit, v, layers, rows, region, ycol)
            months = reg.REGIONS.get(region, {}).get("season_months", ())
            ax.set_title(f"{region}  (months {','.join(map(str, months))})", fontsize=10)
            ax.set_xlabel(_label(xcol))
            ax.set_ylabel(_label(ycol))
            if origin:
                ax.set_xlim(left=0)
                ax.set_ylim(bottom=0)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=6.5, loc="best")
    if skipped:
        notes.append("left out: " + "; ".join(sorted(skipped)))
    note = " · ".join(notes)
    fig.suptitle(title, fontsize=12)
    fig.text(0.01, 0.005, note, fontsize=7, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    if numbers and kind != "model_obs":
        pp.model_key(fig, numbers, ncol=4)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    png = buf.getvalue()
    saved = None
    if save:
        folder = FIGURE_DIR / species
        folder.mkdir(parents=True, exist_ok=True)
        tag = "-".join(names[:3]).replace("/", "_")
        saved = folder / f"dashboard_{species}_{kind}_{ae_pair or DEFAULT_AE[species]}_{tag}.png"
        saved.write_bytes(png)
        if rows:
            pd.DataFrame(rows).to_csv(saved.with_suffix(".csv"), index=False)
        if FIT_ROWS:
            pd.DataFrame(FIT_ROWS).to_csv(saved.with_name(saved.stem + "_fits.csv"), index=False)
    return png, saved, note, rows


def _render_plane(df, obs, names, species, ae, sources, layers, precip_col, skipped, numbers=None):
    lt = LIFETIME_COL[species]
    y = f"inv_{lt}"
    rows = []
    fig, axes = plt.subplots(len(names), 3, figsize=(15, 4.3 * len(names)), squeeze=False)
    for r_i, region in enumerate(names):
        a_ae, a_pr, a_fit = axes[r_i]
        drawn_ae, drawn_pr = set(), set()
        for pid in sources:
            sub = df.loc[(df["ppe_id"] == pid) & (df["region"] == region)]
            if sub.empty:
                continue
            need = [c for c in (ae, precip_col, y) if c not in sub.columns or sub[c].notna().sum() == 0]
            if need:
                skipped.add(f"{pid} (no {', '.join(need)})")
                continue
            st = _style(pid)
            x_ae, x_pr, yy = (sub[c].to_numpy(float) for c in (ae, precip_col, y))
            ok = np.isfinite(x_ae) & np.isfinite(x_pr) & np.isfinite(yy)
            kw = (dict(marker="D", s=34, facecolors="none", edgecolors="k") if pid == "AeroCom"
                  else dict(marker=st["marker"], s=10, color=st["color"], alpha=0.35, edgecolors="none"))
            a_ae.scatter(x_ae[ok], yy[ok], label=st["label"], **kw)
            a_pr.scatter(x_pr[ok], yy[ok], label=st["label"], **kw)
            for ax_, xv, xn in ((a_ae, x_ae[ok], ae), (a_pr, x_pr[ok], precip_col)):  # single-variable fit + R2
                _draw_fit(ax_, pid, xv, yy[ok], False, region, xn, y)
            if numbers and pid == "AeroCom":
                pp.label_models(a_ae, sub, ae, y, numbers)
                pp.label_models(a_pr, sub, precip_col, y, numbers)
            plane = pp.plane_fit(x_pr[ok], x_ae[ok], yy[ok])
            if plane.get("cov") is None:
                continue
            rmse_p = float(np.sqrt(np.mean((plane["observed"] - plane["predicted"]) ** 2)))
            r_p = float(np.corrcoef(plane["observed"], plane["predicted"])[0, 1])
            FIT_ROWS.append(dict(region=region, source=pid, x=f"{precip_col} + {ae} (plane)", y=y, n=plane["n"],
                                 slope=plane["coef"][0], intercept=plane["coef"][2], b_ae=plane["coef"][1],
                                 r=r_p, r2=plane["r2"], rmse=rmse_p, p=np.nan, through_origin=False))
            a_fit.scatter(plane["observed"], plane["predicted"],
                          label=f"{st['label']}: a={plane['coef'][0]:.3g}, b={plane['coef'][1]:.3g}, "
                                f"c={plane['coef'][2]:.3g}, r={r_p:.2f}, R²={plane['r2']:.2f}, RMSE={rmse_p:.2g}", **kw)
            v_ae = _draw_obs_x(a_ae, region, pid, ae, obs, layers, drawn_ae)
            v_pr = _draw_obs_x(a_pr, region, pid, precip_col, obs, layers, drawn_pr)
            if "constrained" in layers:
                x_ae_o = v_ae["homog"] if np.isfinite(v_ae["homog"]) else v_ae["raw"]
                c = pp.plane_constrain_mc(plane, v_pr["raw"], v_pr["unc"], x_ae_o, v_ae["unc"])
                if np.isfinite(c["y"]):
                    for ax in (a_ae, a_pr, a_fit):
                        ax.axhspan(c["lo"], c["hi"], color=st["color"], alpha=0.12, zorder=1)
                        ax.axhline(c["median"], color=st["color"], lw=1.3, ls=":", zorder=2)
                    a_fit.plot([], [], color=st["color"], ls=":",
                               label=f"constrained {pid}: 1/τ={c['median']:.3g} [{c['lo']:.3g}, {c['hi']:.3g}]"
                                     f" → τ={1 / c['median']:.3g} d")
                    rows.append(dict(region=region, source=pid, obs=f"{v_ae['obs']}+GPCP", x_obs=x_ae_o,
                                     pr_obs=v_pr["raw"], y=y, y_constrained=c["median"], y_lo=c["lo"],
                                     y_hi=c["hi"], a=plane["coef"][0], b=plane["coef"][1],
                                     c=plane["coef"][2], r2=plane["r2"], n=plane["n"]))
        lim = a_fit.get_xlim()
        a_fit.plot(lim, lim, color="grey", lw=0.8, ls="--")
        a_ae.set_xlabel(_label(ae)); a_pr.set_xlabel(_label(precip_col))
        a_fit.set_xlabel(f"model 1/τ [day⁻¹]"); a_fit.set_ylabel("plane fit a·Pr + b·AE + c [day⁻¹]")
        for ax in (a_ae, a_pr):
            ax.set_ylabel(_label(y))
        for ax in (a_ae, a_pr, a_fit):
            ax.set_title(region, fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=6, loc="best")
    return fig, rows


MO_VARS = (("AOD", "od550aer", "AOD"), ("AAOD", "abs550aer", "AAOD"), ("1-SSA", "1-SSA", "SSA"))


def _render_model_obs(df, obs, samp, names, sources, ae, precip_col, skipped):
    panels = list(MO_VARS) + [(AE_PAIRS[ae][0], ae, AE_PAIRS[ae][1]), ("Precipitation", precip_col, "precip")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.4), squeeze=False)
    for ax, (title, mcol, ovar) in zip(axes.ravel(), panels):
        lo, hi = np.inf, -np.inf
        for pid in sources:
            st = _style(pid)
            for region in names:
                sub = df.loc[(df["ppe_id"] == pid) & (df["region"] == region)]
                if sub.empty or mcol not in sub.columns or ovar is None:
                    continue
                if ovar == "SSA":
                    v = _obs_value(obs, region, pid, "SSA")
                    v["raw"], v["homog"] = 1 - v["raw"], 1 - v["homog"]
                else:
                    v = _obs_value(obs, region, pid, ovar)
                if not np.isfinite(v["raw"]):
                    skipped.add(f"{pid}/{region} (no {ovar} obs)")
                    continue
                vals = sub[mcol].to_numpy(float)
                vals = vals[np.isfinite(vals)]
                if not len(vals):
                    continue
                x_reg = v["homog"] if np.isfinite(v["homog"]) else v["raw"]
                q = np.percentile(vals, [16, 50, 84])
                ax.errorbar([x_reg], [q[1]], yerr=[[q[1] - q[0]], [q[2] - q[1]]],
                            xerr=[[v["unc"]], [v["unc"]]] if np.isfinite(v["unc"]) else None,
                            fmt=st["marker"], mfc="none", mec=st["color"], ecolor=st["color"],
                            capsize=2, label=f"{pid} regional vs {'homog.' if np.isfinite(v['homog']) else 'raw'} {v['obs']}")
                lo, hi = min(lo, x_reg, q[0]), max(hi, x_reg, q[2])
                if not samp.empty and ovar != "precip":
                    s = samp.loc[(samp["ppe_id"] == pid) & (samp["region"] == region)
                                 & (samp["variable"] == ovar)]
                    if not s.empty and s["sampled"].notna().any():
                        sv = s["sampled"].to_numpy(float)
                        sv = sv[np.isfinite(sv)]
                        if ovar == "SSA":
                            sv = 1 - sv
                        qs = np.percentile(sv, [16, 50, 84])
                        ax.errorbar([v["raw"]], [qs[1]], yerr=[[qs[1] - qs[0]], [qs[2] - qs[1]]],
                                    fmt=st["marker"], color=st["color"], ecolor=st["color"], capsize=2,
                                    label=f"{pid} sampled at {v['obs']} vs raw")
                        lo, hi = min(lo, v["raw"], qs[0]), max(hi, v["raw"], qs[2])
                ax.annotate(region, (x_reg, q[1]), fontsize=6, xytext=(3, 3), textcoords="offset points")
        if np.isfinite(lo):
            pad = 0.05 * (hi - lo + 1e-9)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="grey", lw=0.8, ls="--")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("observation")
        ax.set_ylabel("model (median, 16–84 %)")
        ax.grid(True, alpha=0.3)
        h, l = ax.get_legend_handles_labels()
        uniq = dict(zip(l, h))
        ax.legend(uniq.values(), uniq.keys(), fontsize=5.5, loc="best")
    return fig
