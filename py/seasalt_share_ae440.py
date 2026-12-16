"""SC13: sea-salt share of AOD (AOD_SS / AOD at 550 nm) against AE 440-550 nm, next to AE 550-865/870 nm.

SPEXone does not measure 865 nm, so 440-550 nm is the pair inside its range. The same pair exists for ATom, AeroCom,
ECHAM and POLDER; ICON has 440-670 nm only and is drawn with that pair.
AE 440-550 is the seasonal mean of the monthly box values; AE 550-865/870 and the share are the chain's own values.
Out: figure/seasalt_constraint/SC13_share_vs_AE440_550.png, share_ae440_{fits,points}.csv
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ae_pair as ap

import figure_book as fb
import seasalt_sensitivity as ss

OUT, SIX, WINDY = ss.OUT, ss.SIX, ss.WINDY
NAME = {"SAO_SOND": "South Atlantic", "SPO_DJF": "S Pacific, far south", "SIO_DJF": "South Indian", "SSPO_AMJ": "S Pacific, mid-lat", "STPO_W_AMJ": "Central trop. Pacific", "STPO_AMJ": "East trop. Pacific"}
ENS = {"pd2010": "ECHAM 2010", "pd2024": "ECHAM 2024-25", "icon2025": "ICON 2024-25 (AE 440-670)"}


def points() -> pd.DataFrame:
    """f_SS and AE 550-865/870 exactly as the chain uses them (water split, quality checks) plus AE 440-550."""
    ap.use("550-865")                # "hi" is the earlier pair; "lo" is computed below
    m = ss.monthly()
    S = ss.season_frame(m)
    S = S.loc[S.region.isin(SIX), ["region", "ppe_id", "model", "f_SS", "AE"]].rename(columns={"f_SS": "f", "AE": "hi"})
    m = m.loc[m.region.isin(SIX).to_numpy() & np.array([ss.in_season(r, k) for r, k in zip(m.region, m.month)])].replace([np.inf, -np.inf], np.nan)
    m["lo"] = m.AE_440_550.where(m.ppe_id != "icon2025", m.ANG_440nm_670nm_f)
    lo = m.groupby(["region", "ppe_id", "model"]).lo.mean().reset_index()
    out = S.merge(lo, on=["region", "ppe_id", "model"], how="left").replace([np.inf, -np.inf], np.nan)
    out.loc[~out.lo.between(-.5, 2.5), "lo"] = np.nan
    return out.dropna(subset=["f"])


def stats(x, y) -> dict:
    k = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x[k], float), np.asarray(y[k], float)
    b, a = np.polyfit(x, y, 1)
    h = 1 / len(x) + (x - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum()
    return dict(slope=b, intercept=a, r=np.corrcoef(x, y)[0, 1], loo=np.sqrt(np.mean(((y - a - b * x) / (1 - h)) ** 2)), n=len(x))


if __name__ == "__main__":
    M = points()
    A = pd.read_parquet(ss.ROOT / "Data/ATom/atom_profile_columns.parquet")
    A = A.loc[A.full & A.ocean & A.lat.between(-62, -8)]
    A = A.assign(f=A.AOD_SS / A.AOD, lo=np.log(A.AOD440 / A.AOD) / np.log(550 / 440), hi=np.log(A.AOD / A.AOD870) / np.log(870 / 550))
    o = pd.read_parquet(ss.ROOT / "Data/PPE_regional/obs_regional.parquet")
    o = o.loc[o.region.isin(SIX) & o.ppe_id.isin(["AeroCom", "pd2024"]) & o.variable.isin(["AE_440_550", "AE_550_865", "AE_550_870"])]
    rows = []
    fig, ax = plt.subplots(2, 2, figsize=(15.5, 12.5), sharey=True)
    cm = plt.get_cmap("tab10")
    for j, (c, t) in enumerate((("lo", "AE 440-550 nm"), ("hi", "AE 550-865/870 nm"))):
        a, x = M.loc[(M.ppe_id == "AeroCom") & M.lo.notna() & M.hi.notna()], ax[0, j]   # the same models in both columns
        x.scatter(A[c], A.f, s=16, color="0.6", label=f"ATom profiles ({A[c].notna().sum()})")
        for i, r in enumerate(SIX):
            g = a.loc[a.region == r]
            x.scatter(g[c], g.f, s=42, color=cm(i), label=NAME[r])
        for lab, q, col in (("ATom", A, "0.25"), ("AeroCom", a, "k")):
            s = stats(q[c], q.f)
            rows.append(dict(pair=t, source=lab, **s))
            u = np.array([-.2, 1.8])
            x.plot(u, s["intercept"] + s["slope"] * u, color=col, lw=2, ls="-" if lab == "ATom" else "--", label=f"{lab}: f = {s['intercept']:.2f} − {-s['slope']:.2f} AE, r = {s['r']:.2f}")
        x.legend(fontsize=8.5, loc="upper right")
        x.set_title(f"({'ab'[j]}) {t}: AeroCom models and ATom", loc="left", fontweight="bold")
        x = ax[1, j]
        for p, lab in ENS.items():
            g = M.loc[M.ppe_id == p]
            for k, (wd, mk) in enumerate(((True, "o"), (False, "^"))):
                q = g.loc[g.region.isin(WINDY) == wd]
                x.scatter(q[c], q.f, s=7, marker=mk, color=fb._style(p)["color"], alpha=.3, lw=0)
            for r in SIX:
                q = g.loc[g.region == r]
                if q[c].notna().sum() > 10:
                    rows.append(dict(pair=t, source=p, region=r, **stats(q[c], q.f)))
            x.scatter([], [], s=40, color=fb._style(p)["color"], label=lab.replace(" (AE 440-670)", "") if j else lab)
        s = [q for q in rows if q["pair"] == t and q["source"] == "AeroCom"][0]
        x.plot(u, s["intercept"] + s["slope"] * u, "k--", lw=2, label="AeroCom fit from the panel above")
        x.scatter([], [], marker="o", color="0.4", label="three windiest boxes")
        x.scatter([], [], marker="^", color="0.4", label="other three boxes")
        x.legend(fontsize=8.5, loc="upper right")
        x.set_title(f"({'cd'[j]}) {t}: ensemble members", loc="left", fontweight="bold")
        for k in (0, 1):
            for pid, sat, y0 in (("AeroCom", "POLDER", .02), ("pd2024", "SPEXone", .07)):
                v = o.loc[(o.ppe_id == pid) & o.variable.isin(["AE_440_550"] if c == "lo" else ["AE_550_865", "AE_550_870"])].groupby("region").raw_mean.first().reindex(SIX)
                ax[k, j].scatter(v, [y0] * 6, marker="|", s=260, lw=2.5, color=[cm(i) for i in range(6)] if k == 0 else fb.OBS_COLOR[sat], clip_on=False)
                ax[k, j].text(1.78, y0, sat, ha="right", va="center", fontsize=9, color=fb.OBS_COLOR[sat], fontweight="bold")
            ax[k, j].set(xlim=(-.3, 1.8), ylim=(0, 1.05), xlabel=t)
            ax[k, j].spines[["top", "right"]].set_visible(False)
    for x in ax[:, 0]:
        x.set_ylabel("AOD$_{SS}$ / AOD at 550 nm")
    fig.suptitle("SC13  Sea-salt share of AOD against AE. Ticks at the bottom: satellite AE per box, uncorrected", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .98))
    fig.savefig(OUT / "SC13_share_vs_AE440_550.png", dpi=140)
    R = pd.DataFrame(rows)
    R.round(4).to_csv(OUT / "share_ae440_fits.csv", index=False)
    M.to_csv(OUT / "share_ae440_points.csv", index=False)
    print(R.round(2).to_string()); print(M.groupby(["ppe_id", "region"])[["f", "lo", "hi"]].agg(["median", "count"]).round(2).to_string())
    # LOO of the share relation per box, as the chain uses it (AeroCom, one box at a time)
    for c in ("lo", "hi"):
        a = M.loc[(M.ppe_id == "AeroCom") & M.lo.notna() & M.hi.notna()]
        print(c, {r: {k: round(float(v), 3) for k, v in stats(g[c], g.f).items()} for r, g in a.groupby("region")})
