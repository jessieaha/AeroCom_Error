"""OSSE in detail: error per box, per truth model, per case, and the cross terms of the errors.  [2026-12-16]

ln B_est - ln B_true = e_share + e_AOD - e_MEC and ln E error = ln B error - e_tau, so there is no product (cross) term.
The mean square of the sum does contain covariances (2 cov). They follow from the OSSE cases:
  AOD: case "MEC in the box and share known";  share: "MEC measured in the box" minus AOD;
  MEC: "share of sea salt known" minus AOD;    cross(B): total minus the three;  lifetime: e_tau = eB - eE, cross(E) = total - B - tau.
In:  osse_runs.parquet, ss_attribution_atom.csv, share_ae440_{points,fits}.csv.  Out: osse_cross_terms.csv, error_correlations.csv
Run: PYTHONPATH=py .venv-1/bin/python py/seasalt_osse_detail.py   (seconds, one core)
"""
import numpy as np
import pandas as pd

from seasalt_page_extra import KEY, O, ROOT, SETS, WINDY, short

FAM = ["AeroCom", "pd2024", "icon2025"]
USED = "chain as used"


def ms(x):
    return float(np.mean(np.square(x)))


def cross(V: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # for s in FAM:  # [2026-12-18, old: fails when only AeroCom models are the truth]
    for s in [f for f in FAM if f in set(V.set)]:
        for lab, w in (("windy", True), ("other", False)):
            g = V.loc[(V.set == s) & (V.region.isin(WINDY) == w)]
            B = g.groupby("case").eB.apply(ms)
            u = g.loc[g.case == USED]
            aod = B["MEC in the box and share known"]
            d = dict(set=s, boxes=lab, AOD=aod, share=B["MEC measured in the box"] - aod, MEC=B["share of sea salt known"] - aod, totalB=B[USED])
            d["crossB"] = d["totalB"] - d["AOD"] - d["share"] - d["MEC"]
            d["tau"], d["totalE"] = ms(u.eB - u.eE), ms(u.eE)
            d["crossE"] = d["totalE"] - d["totalB"] - d["tau"]
            rows.append(d)
    return pd.DataFrame(rows)


def linear() -> list:
    """Typical error factors of E, tau, MEC (geometric mean) and the linear split with its cross term."""
    a = pd.read_csv(O / "ss_attribution_atom.csv")
    a = a.loc[a.obs_aod == KEY].replace([np.inf, -np.inf], np.nan).dropna(subset=["dE", "dtau", "dMEC"])
    v, out = ["dE", "dtau", "dMEC"], []
    for s in SETS:
        g = a.loc[a.ppe_id == s]
        f = np.exp(g.loc[g.region.isin(WINDY)].groupby("region")[v].mean().mean().to_numpy())
        c = np.mean([h[v].corr().to_numpy()[[0, 0, 1], [1, 2, 2]] for _, h in g.groupby("region")], axis=0)
        out.append([SETS[s], *f, f.prod(), *(f - 1), f.prod() - 1 - (f - 1).sum(), *c])
    return out


def build() -> dict:
    V = pd.read_parquet(O / "osse_runs.parquet")
    u = V.loc[V.case == USED]
    box = {v: [[r, *[np.exp(u.loc[(u.region == r) & (u.set == s), "e" + v].quantile([.5, .16, .84])).tolist() for s in FAM]] for r in u.region.unique()] for v in "BE"}
    a = u.loc[u.set == "AeroCom"].assign(w=lambda d: d.region.isin(WINDY))
    m = a.groupby(["model", "w"]).eB.apply(lambda x: np.exp(np.sqrt(ms(x)))).unstack()
    m = m.sort_values(True)
    win = V.loc[V.region.isin(WINDY)].groupby(["case", "set"])[["eB", "eE"]].agg(lambda x: np.exp(np.sqrt(ms(x))))
    gain = [[c, [float(win.eB[c, s]) for s in FAM], [float(win.eE[c, s]) for s in FAM]] for c in V.case.unique()]
    X, L = cross(V), linear()
    p, A = pd.read_csv(O / "share_ae440_points.csv"), pd.read_parquet(ROOT / "Data/ATom/atom_profile_columns.parquet")
    p = p.loc[(p.ppe_id == "AeroCom") & p.lo.notna() & p.hi.notna()]
    A = A.loc[A.full & A.ocean & A.lat.between(-62, -8)]
    fit = pd.read_csv(O / "share_ae440_fits.csv")
    fit = fit.loc[(fit.pair == "AE 440-550 nm") & fit.source.isin(["ATom", "AeroCom"])].set_index("source")
    return dict(box=box, model=[[short(i), float(r[True]), float(r[False])] for i, r in m.iterrows()], gain=gain,
                cross=X.round(4).values.tolist(), cols=list(X), linear=[[l[0], *map(float, l[1:])] for l in L],
                n={s: int(u.loc[u.set == s].model.nunique()) for s in FAM},
                ae440=dict(atom=[np.log(A.AOD440 / A.AOD).div(np.log(550 / 440)).round(3).tolist(), (A.AOD_SS / A.AOD).round(3).tolist()],
                           mod=[p.lo.round(3).tolist(), p.f.round(3).tolist()], name=[short(x) for x in p.model], reg=p.region.tolist(),
                           fit={k: fit.loc[k, ["slope", "intercept", "r", "n", "loo"]].tolist() for k in fit.index}))


if __name__ == "__main__":
    d = build()
    X = pd.DataFrame(d["cross"], columns=d["cols"])
    X.to_csv(O / "osse_cross_terms.csv", index=False)
    L = pd.DataFrame(d["linear"], columns="set E tau MEC AODss linE lintau linMEC cross r_E_tau r_E_MEC r_tau_MEC".split())
    L.to_csv(O / "error_correlations.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(X.round(3).to_string()); print(L.round(2).to_string()); print(d["n"]); print(pd.DataFrame(d["model"]).round(2).to_string())
    print(*d["gain"], sep="\n"); print(d["ae440"]["fit"], min(d["ae440"]["mod"][0]), max(d["ae440"]["mod"][0]), min(d["ae440"]["atom"][0]), max(d["ae440"]["atom"][0]))
    for v in "BE": print(v, *[[r[0], *np.round(r[1:], 2).tolist()] for r in d["box"][v]], sep="\n")
