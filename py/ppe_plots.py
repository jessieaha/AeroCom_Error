"""Plot helpers shared by the PPE analysis notebooks (SS, AAOD, dust).

Every panel draws one cloud and one fit per PPE (style from
``ppe_io.ppe_style``), optionally AeroCom models as open diamonds and
observation lines in the PPE colour.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import linregress

import ppe_io

AEROCOM_STYLE = dict(s=55, marker="D", facecolors="white", edgecolors="black",
                     linewidths=1.2, zorder=4)
AEROCOM_LABEL = "AeroCom AP3"
SHORT_LABEL = {"pd2024": "ECHAM 24-25", "pd2010": "ECHAM 2010", "icon2025": "ICON 24-25"}


def show_inline(fig) -> bool:
    """Embed ``fig`` in the notebook output when a Jupyter frontend is running.

    Batch scripts use the Agg backend and get no display. Closing the figure
    afterwards is safe: ``display`` has already copied the PNG into the cell.
    """
    try:
        ip = get_ipython()  # noqa: F821
    except NameError:
        return False
    if ip is None or matplotlib.get_backend().lower() == "agg":
        return False
    from IPython.display import display
    display(fig)
    return True


class FigureSaver:
    """``saver(fig, name)`` writes to ``directory`` and, in a notebook, shows the figure."""

    def __init__(self, directory: Path, save: bool = True, dpi: int = 300):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.save = save
        self.dpi = dpi

    def __call__(self, fig, name: str) -> Path:
        path = self.directory / name
        if self.save:
            fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
            print(f"  Saved {path}")
        showed = show_inline(fig)
        if self.save or not showed:
            plt.close(fig)
        return path


# [2026-11-24] old version: through the origin it returned the uncentred R²
# 1 - SS_res / sum(y²), which is close to 1 for any positive data.
# def fit_line(x, y, through_origin: bool = False) -> Tuple[float, float, float]:
#     """(slope, intercept, R²). Through the origin R² is uncentered."""
#     x = np.asarray(x, dtype=float)
#     y = np.asarray(y, dtype=float)
#     if len(x) < 2 or not np.any(x):
#         return np.nan, np.nan, np.nan
#     if through_origin:
#         slope = float(np.sum(x * y) / np.sum(x * x))
#         return slope, 0.0, float(1.0 - np.sum((y - slope * x) ** 2) / np.sum(y ** 2))
#     lr = linregress(x, y)
#     return float(lr.slope), float(lr.intercept), float(lr.rvalue ** 2)


def fit_stats(x, y, through_origin: bool = False) -> dict:
    """Least-squares line and goodness of fit from the residuals y - y_hat.

    R²   = 1 - sum (y - y_hat)² / sum (y - mean y)²  (centred, also through the
           origin; equals Pearson r² with an intercept; negative when the line
           through the origin does worse than the mean)
    RMSE = sqrt(sum (y - y_hat)² / n), in the units of y
    p    = two-sided t test of the slope (dof n-1 through the origin, else n-2)
    NaN / inf pairs are dropped.
    """
    from scipy.stats import t as tdist
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    out = dict(n=n, slope=np.nan, intercept=0.0 if through_origin else np.nan, r=np.nan,
               r2=np.nan, rmse=np.nan, p=np.nan, through_origin=through_origin)
    if n < 3 or not np.any(x) or np.std(y) == 0:
        return out
    if through_origin:
        slope, intercept, dof = float(np.sum(x * y) / np.sum(x * x)), 0.0, n - 1
        sxx = float(np.sum(x * x))
    else:
        if np.std(x) == 0:
            return out
        lr = linregress(x, y)
        slope, intercept, dof = float(lr.slope), float(lr.intercept), n - 2
        sxx = float(np.sum((x - x.mean()) ** 2))
    res = y - (slope * x + intercept)
    ss_res, ss_tot = float(np.sum(res ** 2)), float(np.sum((y - y.mean()) ** 2))
    se = np.sqrt(ss_res / dof / sxx) if dof > 0 and sxx > 0 else np.nan
    out.update(slope=slope, intercept=intercept,
               r=float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 else np.nan,
               r2=1.0 - ss_res / ss_tot, rmse=float(np.sqrt(ss_res / n)),
               p=float(2 * tdist.sf(abs(slope / se), dof)) if np.isfinite(se) and se > 0 else 0.0)
    return out


def fit_line(x, y, through_origin: bool = False) -> Tuple[float, float, float]:
    """(slope, intercept, R²) with the centred R² of ``fit_stats``.

    Kept as a 3-tuple for existing callers; use ``fit_stats`` for RMSE and p.
    """
    s = fit_stats(x, y, through_origin)
    return s["slope"], s["intercept"], s["r2"]


# [2026-11-24] old version without RMSE
# def fit_label(slope: float, intercept: float, r2: float) -> str:
#     eq = f"y={slope:.3g}x" if intercept == 0 else f"y={slope:.3g}x{intercept:+.3g}"
#     return f"{eq}, R²={r2:.2f}"
def fit_label(slope: float, intercept: float, r2: float, rmse: Optional[float] = None,
              r: Optional[float] = None) -> str:
    """'y=ax+b, r=…, R²=…, RMSE=…'. r is the Pearson correlation of the points
    (independent of the fitted line); R² is the share of variance the drawn
    line explains (through the origin it can be well below r²)."""
    eq = f"y={slope:.3g}x" if intercept == 0 else f"y={slope:.3g}x{intercept:+.3g}"
    txt = f"{eq}, r={r:.2f}, R²={r2:.2f}" if r is not None and np.isfinite(r) else f"{eq}, R²={r2:.2f}"
    if rmse is not None and np.isfinite(rmse):
        txt += f", RMSE={rmse:.2g}"
    return txt


def xy(df: pd.DataFrame, region: str, xcol: str, ycol: str,
       inverse_y: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    if df is None or df.empty or xcol not in df.columns or ycol not in df.columns:
        return np.array([]), np.array([])
    sub = df.loc[df["region"] == region, [xcol, ycol]].replace([np.inf, -np.inf], np.nan).dropna()
    if inverse_y:
        sub = sub.loc[sub[ycol] > 0]
    x = sub[xcol].to_numpy(dtype=float)
    y = sub[ycol].to_numpy(dtype=float)
    return x, (1.0 / y if inverse_y else y)


def with_one_minus_ssa(df: Optional[pd.DataFrame], ssa_col: str = "SSA") -> Optional[pd.DataFrame]:
    if df is None or df.empty or ssa_col not in df.columns:
        return df
    df = df.copy()
    df[f"1-{ssa_col}"] = 1.0 - df[ssa_col]
    return df


def scatter_by_region(
    df: pd.DataFrame,
    xcol: str,
    ycol: str,
    regions: Sequence[str],
    saver: Callable,
    filename: str,
    title: str,
    ppe_ids: Optional[Sequence[str]] = None,
    labels: Optional[Mapping[str, str]] = None,
    inverse_y: bool = False,
    through_origin: bool = False,
    aerocom_df: Optional[pd.DataFrame] = None,
    aerocom_ycol: Optional[str] = None,
    obs_x: Optional[Mapping[Tuple[str, str], Tuple[float, str]]] = None,
    obs_y: Optional[Mapping[Tuple[str, str], Tuple[float, str]]] = None,
    ylabel: Optional[str] = None,
    extra: Optional[Callable] = None,
    region_titles: Optional[Mapping[str, str]] = None,
):
    """One panel per region; PPE clouds + fits, AeroCom diamonds, obs lines.

    ``obs_x`` / ``obs_y`` map (ppe_id, region) -> (value, label); use
    ppe_id "AeroCom" for lines that belong to the AeroCom year.
    """
    labels = labels or {}
    ppe_ids = list(ppe_ids or df["ppe_id"].unique())
    fig, axes = plt.subplots(1, len(regions), figsize=(5 * len(regions), 4.4), squeeze=False)
    for ax, region in zip(axes.ravel(), regions):
        n_drawn = 0
        for ppe_id in ppe_ids:
            st = ppe_io.ppe_style(ppe_id)
            x, y = xy(df.loc[df["ppe_id"] == ppe_id], region, xcol, ycol, inverse_y)
            if len(x) == 0:
                continue
            n_drawn += len(x)
            ax.scatter(x, y, s=16, alpha=0.45, color=st["color"], marker=st["marker"],
                       edgecolors="none", label=f"{st['label']} (n={len(x)})")
            if len(x) >= 3:
                # s, i, r2 = fit_line(x, y, through_origin)  # [2026-11-24] + RMSE
                f_ = fit_stats(x, y, through_origin)
                s, i, r2 = f_["slope"], f_["intercept"], f_["r2"]
                xs = np.linspace(np.nanmin(x), np.nanmax(x), 40)
                ax.plot(xs, s * xs + i, color=st["color"], lw=1.6,
                        label=f"{st['label']}: {fit_label(s, i, r2, f_['rmse'], r=f_['r'])}")
        if aerocom_df is not None and not aerocom_df.empty:
            xa, ya = xy(aerocom_df, region, xcol, aerocom_ycol or ycol, inverse_y)
            if len(xa):
                n_drawn += len(xa)
                ax.scatter(xa, ya, label=f"{AEROCOM_LABEL} (n={len(xa)})", **AEROCOM_STYLE)
                if len(xa) >= 3:
                    # s, i, r2 = fit_line(xa, ya, through_origin)  # [2026-11-24] + RMSE
                    f_ = fit_stats(xa, ya, through_origin)
                    s, i, r2 = f_["slope"], f_["intercept"], f_["r2"]
                    xs = np.linspace(np.nanmin(xa), np.nanmax(xa), 40)
                    ax.plot(xs, s * xs + i, color="black", ls="--", lw=1.4,
                            label=f"{AEROCOM_LABEL}: {fit_label(s, i, r2, f_['rmse'], r=f_['r'])}")
        for lines, axline in ((obs_x, ax.axvline), (obs_y, ax.axhline)):
            for (pid, r), (val, lab) in (lines or {}).items():
                if r != region or not np.isfinite(val):
                    continue
                color = "gray" if pid == "AeroCom" else ppe_io.ppe_style(pid)["color"]
                axline(val, color=color, ls="--" if axline == ax.axvline else ":",
                       lw=1.2, label=lab)
        if extra is not None:
            extra(ax, region)
        shown = (region_titles or {}).get(region, region)
        ax.set_title(shown if n_drawn else f"{shown}: no data", fontsize=11)
        ax.set_xlabel(labels.get(xcol, xcol))
        ax.set_ylabel(ylabel or labels.get(f"inv_{ycol}" if inverse_y else ycol, ycol))
        ax.grid(True, alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    saver(fig, filename)


def density_by_region(
    df: pd.DataFrame,
    xcol: str,
    ycol: str,
    regions: Sequence[str],
    saver: Callable,
    filename: str,
    title: str,
    ppe_ids: Sequence[str] = ("pd2024", "pd2010", "icon2025"),
    labels: Optional[Mapping[str, str]] = None,
    inverse_y: bool = False,
    aerocom_df: Optional[pd.DataFrame] = None,
    aerocom_ycol: Optional[str] = None,
    n_shades: int = 3,
    fit: bool = False,
    through_origin: bool = False,
    model_numbers: Optional[Mapping[str, int]] = None,
    legend_below: bool = False,
):
    """Joint density of the three emission-lifetime PPEs, AeroCom as points.

    Each PPE is a few filled shades plus contour lines in its own colour.
    Marginal densities sit above and to the right of each panel.
    """
    from matplotlib.gridspec import GridSpec
    from scipy.stats import gaussian_kde

    labels = labels or {}
    ylabel = labels.get(f"inv_{ycol}" if inverse_y else ycol, ycol)
    xlabel = labels.get(xcol, xcol)
    fig = plt.figure(figsize=(5.4 * len(regions), 5.2))
    outer = GridSpec(1, len(regions), figure=fig, wspace=0.42)

    def _kde_grid(x, y, xlim, ylim, nx=70, ny=70):
        if len(x) < 8 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
            return None
        kde = gaussian_kde(np.vstack([x, y]))
        xx, yy = np.meshgrid(
            np.linspace(*xlim, nx),
            np.linspace(*ylim, ny),
        )
        zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
        return xx, yy, zz

    for i, region in enumerate(regions):
        inner = outer[i].subgridspec(2, 2, height_ratios=(1.0, 4.0), width_ratios=(4.0, 1.05),
                                      hspace=0.05, wspace=0.05)
        ax_top = fig.add_subplot(inner[0, 0])
        ax = fig.add_subplot(inner[1, 0])
        ax_right = fig.add_subplot(inner[1, 1])
        clouds = []
        for ppe_id in ppe_ids:
            x, y = xy(df.loc[df["ppe_id"] == ppe_id], region, xcol, ycol, inverse_y)
            if len(x):
                clouds.append((ppe_id, x, y))
        if not clouds:
            ax.set_title(f"{region}: no PPE data")
            ax_top.axis("off")
            ax_right.axis("off")
            continue
        xa, ya = (np.array([]), np.array([]))
        if aerocom_df is not None and not aerocom_df.empty:
            xa, ya = xy(aerocom_df, region, xcol, aerocom_ycol or ycol, inverse_y)
        xs = np.concatenate([c[1] for c in clouds])
        ys = np.concatenate([c[2] for c in clouds])
        lim_x = np.concatenate([xs, xa]) if len(xa) else xs
        lim_y = np.concatenate([ys, ya]) if len(ya) else ys
        pad_x = 0.08 * (np.nanmax(lim_x) - np.nanmin(lim_x) or 1.0)
        pad_y = 0.08 * (np.nanmax(lim_y) - np.nanmin(lim_y) or 1.0)
        xlim = (np.nanmin(lim_x) - pad_x, np.nanmax(lim_x) + pad_x)
        ylim = (np.nanmin(lim_y) - pad_y, np.nanmax(lim_y) + pad_y)
        gx = np.linspace(*xlim, 200)
        gy = np.linspace(*ylim, 200)
        for ppe_id, x, y in clouds:
            st = ppe_io.ppe_style(ppe_id)
            color = st["color"]
            grid = _kde_grid(x, y, xlim, ylim)
            if grid is not None:
                xx, yy, zz = grid
                edges = np.linspace(zz.max() * 0.12, zz.max(), n_shades + 1)
                shades = [matplotlib.colors.to_rgba(color, a) for a in np.linspace(0.12, 0.42, n_shades)]
                ax.contourf(xx, yy, zz, levels=edges, colors=shades, zorder=1)
                ax.contour(xx, yy, zz, levels=edges, colors=color, linewidths=1.0, zorder=2)
            if len(x) >= 8 and np.nanstd(x) > 0:
                kx = gaussian_kde(x)(gx)
                ax_top.fill_between(gx, kx, color=color, alpha=0.2)
                ax_top.plot(gx, kx, color=color, lw=1.3, label=st["label"])
            if len(y) >= 8 and np.nanstd(y) > 0:
                ky = gaussian_kde(y)(gy)
                ax_right.fill_betweenx(gy, ky, color=color, alpha=0.2)
                ax_right.plot(ky, gy, color=color, lw=1.3)
            name_ = SHORT_LABEL.get(ppe_id, st["label"]) if legend_below else st["label"]
            if fit and len(x) >= 3:  # [AUDIT 2026-11] regression + R2 as in scatter_by_region
                # s_, i_, r2_ = fit_line(x, y, through_origin)  # [2026-11-24] + RMSE
                f_ = fit_stats(x, y, through_origin)
                s_, i_, r2_ = f_["slope"], f_["intercept"], f_["r2"]
                xs_ = np.linspace(0 if through_origin else np.nanmin(x), np.nanmax(x), 40)
                ax.plot(xs_, s_ * xs_ + i_, color=color, lw=1.6, zorder=5,
                        label=f"{name_}: {fit_label(s_, i_, r2_, f_['rmse'], r=f_['r'])}")
            else:
                ax.plot([], [], color=color, lw=1.4, label=name_)
        if len(xa):
            ax.scatter(xa, ya, label=f"{AEROCOM_LABEL} (n={len(xa)})", **AEROCOM_STYLE)
            if fit and len(xa) >= 3:
                # s_, i_, r2_ = fit_line(xa, ya, through_origin)  # [2026-11-24] + RMSE
                f_ = fit_stats(xa, ya, through_origin)
                s_, i_, r2_ = f_["slope"], f_["intercept"], f_["r2"]
                xs_ = np.linspace(0 if through_origin else np.nanmin(xa), np.nanmax(xa), 40)
                ax.plot(xs_, s_ * xs_ + i_, color="black", ls="--", lw=1.4, zorder=5,
                        label=f"{AEROCOM_LABEL}: {fit_label(s_, i_, r2_, f_['rmse'], r=f_['r'])}")
            if model_numbers:
                sub_a = aerocom_df.loc[aerocom_df["region"] == region]
                label_models(ax, sub_a, xcol, aerocom_ycol or ycol, model_numbers, inverse_y=inverse_y)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax_top.set_xlim(xlim)
        ax_right.set_ylim(ylim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax_top.set_title(region, fontsize=11)
        ax.grid(True, alpha=0.25, zorder=0)
        if legend_below:  # [2026-11-21] dashboard: legend under the panel, not over the data
            ax.legend(fontsize=6.8, loc="upper left", bbox_to_anchor=(-0.02, -0.17), frameon=False,
                      handlelength=1.6, borderaxespad=0.0)
        else:
            ax.legend(fontsize=7, loc="best")
        ax_top.tick_params(labelbottom=False, length=0)
        ax_right.tick_params(labelleft=False, length=0)
        for side in ("top", "right", "left"):
            ax_top.spines[side].set_visible(False)
        ax_top.spines["bottom"].set_visible(False)
        ax_top.set_yticks([])
        for side in ("top", "right", "bottom"):
            ax_right.spines[side].set_visible(False)
        ax_right.spines["left"].set_visible(False)
        ax_right.set_xticks([])
    fig.suptitle(title, y=0.98)
    fig.subplots_adjust(top=0.88, wspace=0.42)
    saver(fig, filename)


def lifetime_3d(
    df: pd.DataFrame,
    lifetime_col: str,
    regions: Sequence[str],
    saver: Callable,
    filename: str,
    title: str,
    labels: Optional[Mapping[str, str]] = None,
    x_col: str = "precip",
    ae_col: str = "AE",
    ppe_ids: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """1/τ vs precip and AE with an OLS plane per PPE (PPEs without precip skipped).

    Returns the fitted coefficients (one row per PPE x region).
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    labels = labels or {}
    ppe_ids = [p for p in (ppe_ids or df["ppe_id"].unique()) if ppe_io.has_precip(df, p)]
    rows = []
    if not ppe_ids:
        print(f"Skip {filename}: no PPE with precipitation")
        return pd.DataFrame()
    ncols = min(2, len(regions))
    nrows = int(np.ceil(len(regions) / ncols))
    fig = plt.figure(figsize=(6.5 * ncols, 5.2 * nrows))
    for idx, region in enumerate(regions):
        ax = fig.add_subplot(nrows, ncols, idx + 1, projection="3d")
        texts = []
        for ppe_id in ppe_ids:
            st = ppe_io.ppe_style(ppe_id)
            need = [x_col, ae_col, lifetime_col]
            sub = df.loc[(df["ppe_id"] == ppe_id) & (df["region"] == region), need]
            sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
            sub = sub.loc[sub[lifetime_col] > 0]
            if len(sub) < 4:
                continue
            x = sub[x_col].to_numpy(float)
            y = sub[ae_col].to_numpy(float)
            z = 1.0 / sub[lifetime_col].to_numpy(float)
            ax.scatter(x, y, z, s=14, color=st["color"], marker=st["marker"], alpha=0.55,
                       label=f"{st['label']} (n={len(x)})")
            A = np.column_stack([x, y, np.ones_like(x)])
            coef, *_ = np.linalg.lstsq(A, z, rcond=None)
            ss_tot = np.sum((z - z.mean()) ** 2)
            r2 = 1 - np.sum((z - A @ coef) ** 2) / ss_tot if ss_tot > 0 else np.nan
            xx, yy = np.meshgrid(np.linspace(x.min(), x.max(), 10),
                                 np.linspace(y.min(), y.max(), 10))
            ax.plot_surface(xx, yy, coef[0] * xx + coef[1] * yy + coef[2], alpha=0.2,
                            color=st["color"], linewidth=0)
            texts.append(f"{st['label']}: {coef[0]:.3g}P {coef[1]:+.3g}AE {coef[2]:+.3g}, "
                         f"R²={r2:.2f}")
            rows.append({"ppe_id": ppe_id, "region": region, "lifetime": lifetime_col,
                         "alpha_pr": coef[0], "beta_ae": coef[1], "A": coef[2], "r2": r2,
                         "n": len(x)})
        if texts:
            ax.text2D(0.02, 0.98, "\n".join(texts), transform=ax.transAxes, va="top",
                      fontsize=7, bbox=dict(facecolor="white", alpha=0.8))
            ax.legend(fontsize=7, loc="lower left")
        ax.set_xlabel(labels.get(x_col, x_col))
        ax.set_ylabel(labels.get(ae_col, ae_col))
        ax.set_zlabel(labels.get(f"inv_{lifetime_col}", f"1/{lifetime_col}"))
        ax.set_title(region)
        ax.view_init(elev=15, azim=35)
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    saver(fig, filename)
    return pd.DataFrame(rows)


def homogenization_scatter(result: dict, region: str, var_label: str, ppe_id: str,
                           obs_name: str, saver: Callable) -> None:
    if result.get("skipped") or len(result.get("x", [])) < 3:
        return
    st = ppe_io.ppe_style(ppe_id)
    x, y = result["x"], result["y"]
    a, b = result["a"], result["b"]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(x, y, s=18, alpha=0.6, color=st["color"], edgecolors="k", linewidths=0.2)
    xs = np.linspace(np.nanmin(x), np.nanmax(x), 40)
    ax.plot(xs, a * xs + b, "k-", lw=1.5, label=f"fit R$^2$={result['r2']:.2f}")
    ax.axvline(result["homogenized"], color="g", ls="--", label="homogenized")
    ax.axhline(result["raw_mean"], color="b", ls=":", label=f"{obs_name} raw")
    ax.set_xlabel(f"{st['label']} regional {var_label}")
    ax.set_ylabel(f"{st['label']} sampled at {obs_name} {var_label}")
    ax.set_title(f"{region}: {obs_name} homogenization ({var_label})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    saver(fig, f"{ppe_id}_homog_{var_label}_{region}.png")


def range_check(df: pd.DataFrame, cols: Sequence[str],
                expected: Optional[Mapping[str, Tuple[float, float]]] = None) -> pd.DataFrame:
    """Quantiles per PPE x column; prints and returns a tidy table."""
    expected = expected or {}
    rows = []
    for ppe_id, g in df.groupby("ppe_id"):
        for col in cols:
            if col not in g.columns:
                continue
            s = g[col].replace([np.inf, -np.inf], np.nan).dropna()
            if s.empty:
                rows.append({"ppe_id": ppe_id, "var": col, "n": 0})
                continue
            q = s.quantile([0.05, 0.5, 0.95])
            row = {"ppe_id": ppe_id, "var": col, "n": len(s), "q05": q.loc[0.05],
                   "median": q.loc[0.5], "q95": q.loc[0.95]}
            if col.startswith("lifetime"):
                row["inv_median_per_d"] = 1.0 / q.loc[0.5] if q.loc[0.5] > 0 else np.nan
            if col in expected:
                lo, hi = expected[col]
                row["frac_in_expected"] = float(((s >= lo) & (s <= hi)).mean())
            rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    return out


# ---------------------------------------------------------------------------
# [AUDIT 2026-11 Step 4] Emergent-constraint helpers (dashboard + notebooks)
# ---------------------------------------------------------------------------
# [AUDIT 2026-11] named fit_line_cov: an earlier version of this helper was
# called fit_line and shadowed the (slope, intercept, R2) fit_line above, which
# broke scatter_by_region and the notebooks ("too many values to unpack").
def fit_line_cov(x, y, through_origin: bool = False) -> dict:
    """OLS fit y = slope * x (+ intercept) across members / models.

    Returns slope, intercept, parameter covariance, r2 and n. NaNs dropped.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    out = {"n": n, "slope": np.nan, "intercept": 0.0 if through_origin else np.nan,
           "cov": None, "r2": np.nan, "rmse": np.nan, "r": np.nan, "p": np.nan,
           "through_origin": through_origin}
    k = 1 if through_origin else 2
    if n < k + 2:
        return out
    X = x[:, None] if through_origin else np.column_stack([x, np.ones(n)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = float(resid @ resid) / (n - k)
    cov = s2 * np.linalg.inv(X.T @ X)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    out.update(slope=float(beta[0]), intercept=0.0 if through_origin else float(beta[1]),
               cov=cov, r2=1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else np.nan,
               rmse=float(np.sqrt(float(resid @ resid) / n)))  # [2026-11-24] RMSE added
    # [2026-11-24] Pearson r and the slope t test, as in fit_stats
    from scipy.stats import t as tdist
    se = float(np.sqrt(cov[0, 0]))
    out.update(r=float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else np.nan,
               p=float(2 * tdist.sf(abs(out["slope"] / se), n - k)) if se > 0 else 0.0)
    return out


def constrain_mc(fit: dict, x_obs: float, x_unc: float, n: int = 10000, seed: int = 0) -> dict:
    """Constrained y at the observed x: Monte Carlo over the fit parameters
    (OLS covariance) and the observation (normal, sd = ``x_unc``).

    Returns median and the 16 / 84 % quantiles of y.
    """
    if fit.get("cov") is None or not np.isfinite(x_obs):
        return {"x": x_obs, "y": np.nan, "lo": np.nan, "hi": np.nan}
    rng = np.random.default_rng(seed)
    beta = [fit["slope"]] if fit["through_origin"] else [fit["slope"], fit["intercept"]]
    draws = rng.multivariate_normal(beta, fit["cov"], size=n)
    xs = rng.normal(x_obs, x_unc if np.isfinite(x_unc) else 0.0, size=n)
    ys = draws[:, 0] * xs + (0.0 if fit["through_origin"] else draws[:, 1])
    lo, med, hi = np.percentile(ys, [16, 50, 84])
    return {"x": x_obs, "y": float(fit["slope"] * x_obs + fit["intercept"]),
            "median": float(med), "lo": float(lo), "hi": float(hi)}


def plane_fit(x1, x2, y) -> dict:
    """OLS plane y = a1 * x1 + a2 * x2 + c (Zhong 2022 Eq. 2: 1/tau = a1 Pr + a2 AE + a3)."""
    x1, x2, y = (np.asarray(v, float) for v in (x1, x2, y))
    ok = np.isfinite(x1) & np.isfinite(x2) & np.isfinite(y)
    x1, x2, y = x1[ok], x2[ok], y[ok]
    n = len(y)
    out = {"n": n, "coef": np.full(3, np.nan), "cov": None, "r2": np.nan}
    if n < 6:
        return out
    X = np.column_stack([x1, x2, np.ones(n)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = float(resid @ resid) / (n - 3)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    out.update(coef=beta, cov=s2 * np.linalg.inv(X.T @ X),
               r2=1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else np.nan,
               predicted=X @ beta, observed=y)
    return out


def plane_constrain_mc(fit: dict, x1_obs, x1_unc, x2_obs, x2_unc, n: int = 10000, seed: int = 0) -> dict:
    if fit.get("cov") is None or not (np.isfinite(x1_obs) and np.isfinite(x2_obs)):
        return {"y": np.nan, "lo": np.nan, "hi": np.nan}
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(fit["coef"], fit["cov"], size=n)
    a = rng.normal(x1_obs, x1_unc if np.isfinite(x1_unc) else 0.0, size=n)
    b = rng.normal(x2_obs, x2_unc if np.isfinite(x2_unc) else 0.0, size=n)
    ys = draws[:, 0] * a + draws[:, 1] * b + draws[:, 2]
    lo, med, hi = np.percentile(ys, [16, 50, 84])
    c = fit["coef"]
    return {"y": float(c[0] * x1_obs + c[1] * x2_obs + c[2]), "median": float(med),
            "lo": float(lo), "hi": float(hi)}


# ---------------------------------------------------------------------------
# [AUDIT 2026-11] AeroCom model numbers (as in AAOD_error_attribution.ipynb)
# ---------------------------------------------------------------------------
def model_numbers(models) -> Dict[str, int]:
    """Alphabetical 1..n numbering of model names."""
    return {m: i for i, m in enumerate(sorted({str(m) for m in models if pd.notna(m)}), start=1)}


def label_models(ax, df: pd.DataFrame, xcol: str, ycol: str, numbers: Mapping[str, int],
                 color: str = "dodgerblue", inverse_y: bool = False) -> None:
    """Bold model number next to each AeroCom point."""
    if df is None or df.empty or xcol not in df.columns or ycol not in df.columns:
        return
    for _, row in df.iterrows():
        x, y = float(row[xcol]), float(row[ycol])
        if inverse_y and y:
            y = 1.0 / y
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        n = numbers.get(str(row["model"]))
        if n is None:
            continue
        ax.annotate(str(n), (x, y), xytext=(4, 3), textcoords="offset points", fontsize=8,
                    fontweight="bold", color=color, clip_on=True, zorder=9)


def model_key(fig, numbers: Mapping[str, int], ncol: int = 3, fontsize: float = 8.0,
              title: str = "AeroCom models") -> None:
    """List "N:  model" under the axes, in ``ncol`` columns."""
    if not numbers:
        return
    items = [f"{n:2d}:  {m}" for m, n in sorted(numbers.items(), key=lambda kv: kv[1])]
    rows = int(np.ceil(len(items) / ncol))
    line_h = fontsize / 72.0 / fig.get_size_inches()[1] * 1.45
    top = -0.02
    fig.text(0.01, top, title, ha="left", va="top", fontsize=fontsize + 1, fontweight="bold")
    for c in range(ncol):
        chunk = items[c * rows:(c + 1) * rows]
        fig.text(0.01 + c / ncol, top - 1.6 * line_h, "\n".join(chunk), ha="left", va="top",
                 fontsize=fontsize, family="monospace")
