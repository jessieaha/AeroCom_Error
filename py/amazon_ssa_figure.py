"""SSA over the Amazon: SPEXone and POLDER against AERONET and every model (check of the SPEXone SSA).

Input: Data/cache/amazon_ssa_*.parquet (amazon_ssa_data.py) and the monthly regional model tables.
SSA of a region or month is always 1 - sum(AAOD) / sum(AOD), for models and observations alike.
Out: figure/species_book/bb/18_BB-E1_*.png, 19_BB-E2_*.png, amazon_ssa_*.csv
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import figure_book as fb
import fire_constraint_check as fcc
import ppe_io

ROOT = ppe_io.Path(__file__).resolve().parents[1]
C, O = ROOT / "Data/cache", ROOT / "figure/species_book/bb"
ASO = (8, 9, 10)
DENSE = 40  # SPEXone pixels per 1 deg cell and overpass
COL = {"SPEXone": fb.OBS_COLOR["SPEXone"], "POLDER": fb.OBS_COLOR["POLDER"], "AERONET": "#c2188f"}
ENS = {"pd2010": "ECHAM 2010 (221)", "pd2024": "ECHAM 2024-25 (251)", "icon2025": "ICON 2024-25 (392)"}


def ssa(aaod, aod):
    return 1 - aaod.sum() / aod.sum()


def in_box(lat, lon):
    return lat.between(-17, -3) & lon.between(-73, -43)


# --- data -------------------------------------------------------------------
def load():
    s = pd.read_parquet(C / "amazon_ssa_spexone.parquet")
    s = s.loc[(s.aot_550nm > .01) & s.ssa_550nm.between(.5, 1.02)].copy()
    s["aaod"] = s.aot_550nm * (1 - s.ssa_550nm)
    cell = s.assign(X=np.floor(s.lon) + .5, Y=np.floor(s.lat) + .5, t=s.date.dt.round("3h")).groupby(["X", "Y", "t"]).agg(
        n=("aaod", "size"), aod=("aot_550nm", "mean"), aaod=("aaod", "mean"), aod865=("aot_865nm", "mean")).reset_index()
    p = pd.read_parquet(C / "amazon_ssa_polder.parquet")
    p = p.loc[(p.od550aer > .01)].rename(columns={"latitude": "Y", "longitude": "X", "od550aer": "aod", "abs550aer": "aaod"})
    a = pd.read_parquet(C / "amazon_ssa_aeronet.parquet")
    a = a.loc[(a.elev < 1000) & (a.aod440 > .4) & a.lat.between(-18.5, -1.5) & a.lon.between(-74, -42)].copy()
    a = a.loc[~a.site.isin(["Arica", "Ilo_UNAM"])].copy()  # Pacific coast, west of the Andes
    a["ym"] = a.time.dt.to_period("M")
    # level 2.0 where a site has it in that month, otherwise level 1.5
    a = a.loc[a["level"].eq(a.groupby(["site", "ym"])["level"].transform("max"))]
    return s, cell, p, a


def aeronet_means(a, by):
    """AOD-weighted SSA per site and period."""
    g = a.assign(w=a.aod440)
    out = []
    for k, q in g.groupby(by):
        r = dict(zip(by, k if isinstance(k, tuple) else (k,)))
        r.update(n=len(q), lat=q.lat.iloc[0], lon=q.lon.iloc[0], aod440=q.w.mean(), level=q["level"].max())
        for v in (440, 550, 675, 870):
            r[f"ssa{v}"] = np.average(q[f"ssa{v}"], weights=q.w)
        out.append(r)
    return pd.DataFrame(out)


def matches(s, a, radius=50.0):
    rows = []
    for (site, day), g in a.loc[a.year > 2010].groupby(["site", a.time.dt.floor("D")]):
        q = s.loc[s.date.dt.floor("D") == day]
        r = 111.2 * np.hypot(q.lat - g.lat.iloc[0], (q.lon - g.lon.iloc[0]) * np.cos(np.radians(g.lat.iloc[0])))
        q = q.loc[r < radius]
        g = g.loc[(g.time - q.date.mean()).abs() < pd.Timedelta("6h")] if len(q) >= 5 else g.iloc[:0]
        if len(g):
            rows.append(dict(site=site, day=day.date(), level=g["level"].max(), scans=len(g), pixels=len(q), aeronet_aod440=g.aod440.mean(), spexone_aod440=q.aot_440nm.mean(),
                             **{f"aeronet_{k}": g[f"ssa{k}"].mean() for k in (440, 550, 675, 870)},
                             **{f"spexone_{k}": np.average(q[f"ssa_{j}nm"], weights=q[f"aot_{j}nm"]) for k, j in ((440, 440), (550, 550), (675, 670), (870, 865))}))
    return pd.DataFrame(rows)


# --- figure 1 ---------------------------------------------------------------
def figure1(s, cell, p, a, m):
    box_c = cell.loc[in_box(cell.Y, cell.X)].assign(ym=lambda d: d.t.dt.to_period("M"))
    box_p = p.loc[in_box(p.Y, p.X)]
    box_a = a.loc[in_box(a.lat, a.lon)]
    summary = []
    fig, ax = plt.subplots(3, 2, figsize=(17, 18.5))
    plt.rcParams.update({"font.size": 10})

    def band(x, pid, col, months):
        g = m.loc[m.ppe_id == pid].groupby("ym").SSA.quantile([.05, .5, .95]).unstack().reindex(months)
        x.fill_between(range(len(months)), g[.05], g[.95], color=col, alpha=.15, lw=0)
        x.plot(range(len(months)), g[.5], color=col, lw=1.8)

    def aero(x, months, shift):
        t = aeronet_means(box_a, ["site", "ym"])
        pos = {k: i for i, k in enumerate(months)}
        t = t.loc[t.ym.isin(months)]
        x.scatter(t.ym.map(pos) + shift, t.ssa550, marker="*", s=45, color=COL["AERONET"], alpha=.45, lw=0, zorder=5)
        g = t.groupby("ym").ssa550.mean()
        x.scatter([pos[k] + shift for k in g.index], g, marker="*", s=230, color=COL["AERONET"], edgecolor="k", lw=.7, zorder=7)

    # (a) 2010
    x, mo = ax[0, 0], list(pd.period_range("2010-01", "2010-12", freq="M"))
    for _, g in m.loc[m.ppe_id == "AeroCom"].groupby("model"):
        x.plot(range(12), g.set_index("ym").SSA.reindex(mo), color="0.6", lw=.8, zorder=1)
    g = m.loc[m.ppe_id == "AeroCom"].groupby("ym").SSA.median().reindex(mo)
    x.plot(range(12), g, color="k", lw=2)
    band(x, "pd2010", fb._style("pd2010")["color"], mo)
    g = box_p.groupby("month").apply(lambda q: pd.Series({"v": ssa(q.aaod, q.aod), "n": len(q)}), include_groups=False)
    x.plot(g.index - 1, g.v, color=COL["POLDER"], lw=1.2)
    x.scatter(g.index - 1, g.v, s=np.clip(g.n / 10, 15, 170), color=COL["POLDER"], edgecolor="k", lw=.6, zorder=6)
    aero(x, mo, .12)
    x.set_title("(a) 2010: POLDER, AERONET, AeroCom models and ECHAM 2010", loc="left", fontweight="bold")
    # (b) 2024-25
    x, mo2 = ax[0, 1], list(pd.period_range("2024-06", "2025-12", freq="M"))
    for pid in ("pd2024", "icon2025"):
        band(x, pid, fb._style(pid)["color"], mo2)
    for lab, q, st in (("all", box_c, dict(ls="-", mfc=COL["SPEXone"])), ("dense", box_c.loc[box_c.n >= DENSE], dict(ls="--", mfc="white"))):
        g = q.groupby("ym").apply(lambda d: ssa(d.aaod, d.aod), include_groups=False).reindex(mo2)
        x.plot(range(len(mo2)), g, color=COL["SPEXone"], marker="s", ms=7, lw=1.3, mec=COL["SPEXone"], zorder=6, **st)
    aero(x, mo2, .15)
    x.set_title("(b) 2024-25: SPEXone, AERONET, ECHAM and ICON ensembles", loc="left", fontweight="bold")
    for x, q in ((ax[0, 0], mo), (ax[0, 1], mo2)):
        for i, k in enumerate(q):
            if k.month in ASO:
                x.axvspan(i - .5, i + .5, color="#f1f1f1", zorder=0)
        x.set_xticks(range(len(q)), [f"{fb.MONTH[k.month - 1]}" + (f"\n{k.year}" if i == 0 or k.month == 1 else "") for i, k in enumerate(q)])
        x.set_ylim(.74, 1.0)
        x.set_xlim(-.6, len(q) - .4)
        x.set_ylabel("SSA at 550 nm")
    h = lambda **k: Line2D([], [], **k)
    star = h(marker="*", ls="", ms=14, color=COL["AERONET"], mec="k", label="AERONET mean of sites (small: each site)")
    ax[0, 0].legend(handles=[h(marker="o", color=COL["POLDER"], mec="k", ms=9, label="POLDER-GRASP (size: number of pixels)"), star, h(color="0.6", lw=1, label="each AeroCom model"),
                             h(color="k", lw=2, label="AeroCom median"), h(color=fb._style("pd2010")["color"], lw=2, label=ENS["pd2010"] + ": median, 5-95 %")], loc="lower center", fontsize=8.5)
    ax[0, 1].legend(handles=[h(marker="s", color=COL["SPEXone"], label="SPEXone, 1° cells as in our pipeline"), h(marker="s", ls="--", mfc="white", color=COL["SPEXone"], label=f"SPEXone, cells with ≥ {DENSE} pixels"), star,
                             *[h(color=fb._style(k)["color"], lw=2, label=ENS[k] + ": median, 5-95 %") for k in ("pd2024", "icon2025")]], loc="lower right", fontsize=8.5)

    # (c) Aug-Oct, every source in one column of numbers
    x, rows = ax[1, 0], []
    x.grid(axis="x", color="0.92")
    sites = aeronet_means(box_a.loc[box_a.time.dt.month.isin(ASO)], ["year", "site"])
    sea = m.loc[m.month.isin(ASO)].groupby(["ppe_id", "model"])[["abs550aer", "od550aer"]].sum()
    sea = 1 - sea.abs550aer / sea.od550aer
    q = box_p.loc[box_p.month.isin(ASO)]
    rows += [("POLDER 2010", [ssa(q.aaod, q.aod)], COL["POLDER"], "o"), ("AERONET 2010", sites.loc[sites.year == 2010].ssa550, COL["AERONET"], "*"),
             ("AeroCom 2010, each model", sea["AeroCom"].dropna(), "k", "D"), ("ECHAM 2010", sea["pd2010"].dropna(), fb._style("pd2010")["color"], None)]
    for y in (2024, 2025):
        q = box_c.loc[box_c.t.dt.month.isin(ASO) & (box_c.t.dt.year == y)]
        d = q.loc[q.n >= DENSE]
        rows += [(f"SPEXone {y}", [ssa(q.aaod, q.aod)], COL["SPEXone"], "s"), (f"SPEXone {y}, ≥ {DENSE} pixels", [ssa(d.aaod, d.aod)], COL["SPEXone"], "S"),
                 (f"AERONET {y}", sites.loc[sites.year == y].ssa550, COL["AERONET"], "*")]
    rows += [(ENS[k][:-6], sea[k].dropna(), fb._style(k)["color"], None) for k in ("pd2024", "icon2025")]
    for i, (lab, v, c, mk) in enumerate(rows):
        v = np.asarray(v, float)
        yy = len(rows) - 1 - i
        if mk is None:
            lo, md, hi = np.quantile(v, [.05, .5, .95])
            x.plot([lo, hi], [yy, yy], color=c, lw=9, alpha=.3, solid_capstyle="butt")
            x.plot(md, yy, "|", color=c, ms=18, mew=3)
        else:
            md = np.median(v) if mk == "D" else v.mean()
            x.scatter(v, [yy] * len(v), s=110 if mk in "osS" else 60 if mk == "*" else 20, marker=mk.lower(), facecolor="white" if mk == "S" else c, edgecolor=c, alpha=1 if len(v) == 1 else .55, zorder=3)
            if len(v) > 1:
                x.plot(md, yy, "|", color=c, ms=18, mew=3, zorder=4)
        x.text(1.003, yy, f"{md:.3f}", transform=x.get_yaxis_transform(), va="center", fontsize=9.5)
        summary.append(dict(source=lab, n=len(v), ssa550=md, lo=np.min(v), hi=np.max(v)))
    x.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    x.set_xlim(.72, 1.0)
    x.set_xlabel("SSA at 550 nm, August-October")
    x.set_title("(c) Fire season, all data; bar: median (ensembles 5-95 %) or mean of sites", loc="left", fontweight="bold")

    # (d) spectral
    x = ax[1, 1]
    a3 = aeronet_means(box_a.loc[box_a.time.dt.month.isin(ASO)], ["year", "site"]).groupby("year")[[f"ssa{k}" for k in (440, 675, 870)]].mean()
    for y, ls in ((2010, "-"), (2024, "--"), (2025, ":")):
        x.plot((440, 675, 870), a3.loc[y], marker="*", ms=13, color=COL["AERONET"], ls=ls, label=f"AERONET {y}, mean of sites")
    q = box_p.loc[box_p.month.isin(ASO)]
    x.plot((440, 550, 870), [ssa(q.abs440aer, q.od440aer), ssa(q.aaod, q.aod), ssa(q.abs870aer, q.od870aer)], marker="o", ms=8, color=COL["POLDER"], label="POLDER 2010")
    for y, ls in ((2024, "--"), (2025, ":")):
        q = s.loc[in_box(s.lat, s.lon) & s.date.dt.month.isin(ASO) & (s.date.dt.year == y) & (s.aot_440nm > .4)]
        x.plot((440, 550, 670, 865), [np.average(q[f"ssa_{k}nm"], weights=q[f"aot_{k}nm"]) for k in (440, 550, 670, 865)], marker="s", ms=8, color=COL["SPEXone"], ls=ls, label=f"SPEXone {y}, pixels with AOD(440) > 0.4")
    x.set_ylim(.84, .98)
    x.set_xlabel("Wavelength, nm")
    x.set_ylabel("SSA, August-October")
    x.legend(fontsize=8.5, loc="lower left", handlelength=5)
    x.set_title("(d) Wavelength dependence", loc="left", fontweight="bold")

    # (e) same-day matches
    x, t = ax[2, 0], matches(s, a)
    for k, mk, c in ((440, "o", "#4575b4"), (550, "s", "#1a9850"), (870, "^", "#b2182b")):
        d = t[f"spexone_{k}"] - t[f"aeronet_{k}"]
        x.errorbar(t[f"aeronet_{k}"], t[f"spexone_{k}"], xerr=.03, fmt=mk, color=c, ecolor=c, elinewidth=.6, alpha=.85, ms=8, label=f"{k} nm: SPEXone − AERONET = {d.mean():+.3f} ± {d.std():.3f}")
    x.plot([.78, 1], [.78, 1], "k", lw=1)
    x.set_xlim(.78, 1)
    x.set_ylim(.78, 1)
    x.set_xlabel("AERONET SSA (bars: ±0.03)")
    x.set_ylabel("SPEXone SSA within 50 km")
    x.legend(fontsize=9, loc="lower right")
    x.set_title(f"(e) Same day, AOD(440) > 0.4: only {len(t)} matches at {t.site.nunique()} sites", loc="left", fontweight="bold")

    # (f) effect of sparse cells
    x = ax[2, 1]
    q = box_c.loc[box_c.t.dt.month.isin(ASO)]
    edge, lab = [0, 5, 15, 40, 100, 1e5], ["1-5", "6-15", "16-40", "41-100", "> 100"]
    for y, ls, fc in ((2024, "-", COL["SPEXone"]), (2025, "--", "white")):
        g = q.loc[q.t.dt.year == y].groupby(pd.cut(q.n, edge, labels=lab), observed=True).apply(
            lambda d: pd.Series({"ssa": ssa(d.aaod, d.aod), "ae": np.log(d.aod.mean() / d.aod865.mean()) / np.log(865 / 550), "cells": len(d), "aod": d.aod.mean()}), include_groups=False)
        x.plot(g.index.astype(str), g.ssa, color=COL["SPEXone"], marker="s", ms=9, ls=ls, mfc=fc, label=f"{y}")
        for i, (_, r) in enumerate(g.iterrows()):
            x.annotate(f"AE {r.ae:.2f}", (i, r.ssa), xytext=(0, 10 if y == 2024 else -18), textcoords="offset points", ha="center", fontsize=8.5)
        g.assign(year=y).to_csv(O / f"amazon_ssa_pixels_per_cell_{y}.csv")
    x.set_ylim(.9, 1.0)
    x.set_xlabel("SPEXone pixels in the 1° cell and overpass")
    x.set_ylabel("SSA at 550 nm, August-October")
    x.legend(title="SPEXone", fontsize=9, loc="lower left")
    x.set_title("(f) Cells with few pixels give a higher SSA and a lower AE (550-865 nm)", loc="left", fontweight="bold")
    for x in ax.flat:
        x.spines[["top", "right"]].set_visible(False)
    fig.suptitle("BB-E1  SSA over the Amazon (73-43°W, 17-3°S): SPEXone and POLDER against AERONET and all models", fontsize=15, fontweight="bold", y=.995)
    fig.tight_layout(rect=(0, 0, .985, .99), h_pad=2.5, w_pad=3)
    fig.savefig(O / "18_BB-E1_SSA_amazon_satellites_aeronet_models.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(summary).round(4).to_csv(O / "amazon_ssa_summary.csv", index=False)
    t.round(4).to_csv(O / "amazon_ssa_matches.csv", index=False)
    sites.round(4).to_csv(O / "amazon_ssa_aeronet_sites.csv", index=False)
    return summary, t, sites


# --- figure 2 ---------------------------------------------------------------
def figure2(cell, p, a):
    import cartopy.crs as ccrs
    sites = aeronet_means(a.loc[a.time.dt.month.isin(ASO)], ["year", "site"])
    pc = ccrs.PlateCarree()
    fig, ax = plt.subplots(2, 3, figsize=(17, 6.9), subplot_kw=dict(projection=pc), layout="constrained")
    cell = cell.loc[cell.n >= DENSE]
    src = [("POLDER 2010", p.loc[p.month.isin(ASO)].assign(X=lambda d: np.floor(d.X) + .5, Y=lambda d: np.floor(d.Y) + .5), 2010)] + [
        (f"SPEXone {y}", cell.loc[cell.t.dt.month.isin(ASO) & (cell.t.dt.year == y)], y) for y in (2024, 2025)]
    near = []
    for j, (name, q, y) in enumerate(src):
        g = q.groupby(["Y", "X"])[["aod", "aaod"]].mean()
        g["ssa"] = 1 - g.aaod / g.aod
        st = sites.loc[sites.year == y]
        for i, (v, cm, lim, lab) in enumerate((("ssa", "viridis", (.86, .98), "SSA at 550 nm"), ("aod", "YlOrBr", (0, 1.2), "AOD at 550 nm"))):
            x, u = ax[i, j], g[v].unstack()
            u = u.reindex(index=np.arange(-18.5, -1, 1), columns=np.arange(-74.5, -41, 1))
            im = x.pcolormesh(u.columns, u.index, u.to_numpy(float), cmap=cm, vmin=lim[0], vmax=lim[1], transform=pc, shading="nearest")
            x.plot([-73, -43, -43, -73, -73], [-17, -17, -3, -3, -17], "k", lw=1.2, transform=pc)
            if v == "ssa":
                x.scatter(st.lon, st.lat, c=st.ssa550, cmap=cm, vmin=lim[0], vmax=lim[1], s=190, edgecolor=COL["AERONET"], lw=2, zorder=5, transform=pc)
                for k, r in enumerate(st.sort_values("lon").itertuples()):
                    close = r.site in ("Amazon_ATTO_Tower",)
                    x.text(r.lon + (-.9 if close else .9), r.lat + .1, f"{r.ssa550:.2f}", fontsize=10, fontweight="bold", va="center", ha="right" if close else "left", transform=pc, zorder=6, bbox=dict(fc="white", alpha=.75, lw=0, pad=1))
            x.set_extent([-75, -41.5, -18.6, -1.4], pc)
            x.set_title(f"{name}: {lab}", loc="left", fontsize=11, fontweight="bold")
            if j == 2:
                fig.colorbar(im, ax=ax[i, :], shrink=.8, pad=.015, label=lab, extend="both")
        for r in st.itertuples():
            w = q.loc[np.hypot(q.X - r.lon, q.Y - r.lat) < 1.5]
            near.append(dict(satellite=name, site=r.site, level=r.level, scans=r.n, aeronet_ssa=r.ssa550, satellite_ssa=ssa(w.aaod, w.aod) if len(w) else np.nan, cells=len(w), satellite_aod=w.aod.mean()))
    fig.suptitle(f"BB-E2  Aug-Oct SSA and AOD: satellites (shading) and AERONET (circles). SPEXone cells with ≥ {DENSE} pixels; box: region used in BB-E1", fontsize=13, fontweight="bold")
    fig.savefig(O / "19_BB-E2_SSA_amazon_maps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    t = pd.DataFrame(near)
    t.round(4).to_csv(O / "amazon_ssa_sites_vs_satellite.csv", index=False)
    return t


if __name__ == "__main__":
    s, cell, p, a = load()
    m = fcc.load_monthly(["amazon"])
    m = m.assign(ym=pd.to_datetime(m.time).dt.to_period("M"), SSA=1 - m.abs550aer / m.od550aer)
    m = m.loc[m.SSA.between(.5, 1)]
    print(m.groupby("ppe_id").agg(models=("model", "nunique"), first=("ym", "min"), last=("ym", "max")))
    summary, t, sites = figure1(s, cell, p, a, m)
    print(pd.DataFrame(summary).round(3).to_string(), "\n", t.round(3).to_string(), "\n", sites.round(3).to_string())
    print(figure2(cell, p, a).round(3).to_string())
