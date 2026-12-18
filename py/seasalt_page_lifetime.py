"""Page data for the lifetime section.  [2026-12-16]

Same quantities as section 5 of notebooks/AOD_SS_ERROR.py: removal by dry and wet deposition, 1/tau against rain, AE and MEC,
leave-one-out skill, and true against estimated lifetime in the OSSE. Ensembles are passed as density contours.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

import figure_book as fb  # noqa: E402
import joint_constraint as jc  # noqa: E402
import ppe_plots as pp  # noqa: E402
import seasalt_constraint_run as sc  # noqa: E402
import seasalt_sensitivity as ss  # noqa: E402
from seasalt_page_extra import KEY, O, SETS, WINDY, short  # noqa: E402

PPE = [s for s in SETS if s != "AeroCom"]


def contour(x, y) -> list:
    """Rings (x, y) of three density levels, like the clouds of figure_book.density_figure."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[ok], np.asarray(y)[ok]
    if len(x) < 20:
        return []
    k, px, py = gaussian_kde(np.vstack([x, y])), np.ptp(x) * .4, np.ptp(y) * .4
    X, Y = np.meshgrid(np.linspace(x.min() - px, x.max() + px, 60), np.linspace(y.min() - py, y.max() + py, 60))
    Z = k(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    fig, ax = plt.subplots()
    c = ax.contour(X, Y, Z, levels=Z.max() * np.array([.12, .41, .7]))
    rings = [[r.round(3).tolist() for r in lev if len(r) > 3] for lev in c.allsegs]
    plt.close(fig)
    return rings


def build(boxes: dict) -> dict:
    sc.ADD = list(dict.fromkeys(sc.ADD + ["dryss", "wetss", "depss"]))
    D = ss.season_frame(ss.monthly()).replace([np.inf, -np.inf], np.nan)
    D = D.loc[D.region.isin(boxes)].copy()
    fb.add_fractions(D)
    a = D.loc[D.ppe_id == "AeroCom"].copy()
    k = {c: a[c].abs() / a.loadss * 86400 for c in ("dryss", "wetss", "dep_ss", "emiss")}
    bad = k["dep_ss"] > 50                                   # EMEP deposition is in other units
    a["kd"], a["kw"], a["kt"], a["ke"] = (k[c].mask(bad) for c in ("dryss", "wetss", "dep_ss", "emiss"))
    a["windy"] = a.region.isin(WINDY)
    g = a.dropna(subset=["kd", "kw"]).groupby(["windy", "model"])[["kd", "kw", "ke"]].mean()
    rem = [[[short(m), *map(float, r)] for m, r in zip(g.loc[w].index, g.loc[w].to_numpy())] for w in (True, False)]
    rem = [sorted(r, key=lambda v: v[3]) for r in rem]
    # ECHAM6 runs that report sea-salt AOD without water are left out of the MEC comparison in every box
    dry = D.ppe_id.eq("AeroCom") & D.qc_flag.str.contains("AOD_SS").groupby(D.model).transform("any")
    D["lm"], D["lt"] = np.log10(D.MEC_SS.mask(dry)), np.log10(D.tau.where(D.tau > 0))
    F = pd.read_csv(O / "ss_final_chain.csv")
    F = F.loc[F.obs_aod == KEY].set_index(["region", "set"])
    L, rows, pan = sc.loo(D), [], []
    need = D.loc[D.ppe_id == "AeroCom"].dropna(subset=["E", "od550aer", "AOD_SS", "MEC_SS", "tau", "precip_x", "AE"])
    em, e0 = [], []
    for r, nm in boxes.items():
        q, l, c = a.loc[a.region == r], L.loc[L.region == r], {}
        x = D.loc[(D.region == r) & (D.ppe_id == "AeroCom")]
        for n, col, y in (("Pr", "precip_x", "inv_tau"), ("AE", "AE", "inv_tau"), ("MEC", "lm", "lt")):
            c[n] = fb.stats(*x[[col, y]].dropna().to_numpy().T)
        p = pp.plane_fit(x.precip_x, x.AE, x.inv_tau)
        h = need.loc[need.region == r]
        res = {m: jc.loo_resid(h.assign(E=h.MEC_SS), pr, "tau", tf) for m, pr, tf in (("med", (), jc.TF_LN), ("mec", ("lnE",), jc.TF_LN))}
        em.extend(res["mec"]); e0.extend(res["med"])
        s = q.kd / (q.kd + q.kw)
        rows.append([nm, q.tau.quantile([.5, .16, .84]).tolist(), float((q.kt / q.ke).median()), float(s.median()), c["Pr"]["r"], c["AE"]["r"], float(p["r2"]),
                     c["MEC"]["r"], *[float(np.exp(v)) for v in (ss.rms(l.tau), ss.rms(l.prior_tau), ss.rms(res["mec"]))],
                     float(F.tau[(r, "AeroCom")]), float(F.tau[(r, "pd2024")])])
        d = dict(name=nm, den={}, aer={})
        for n, col in (("Pr", "precip_x"), ("AE", "AE"), ("MEC", "lm")):
            d["den"][n] = {i: contour(*D.loc[(D.region == r) & (D.ppe_id == i), [col, "lt"]].to_numpy(float).T) for i in PPE}
            z = x[[col, "lt", "model"]].dropna()
            d["aer"][n] = [z[col].round(3).tolist(), z["lt"].round(3).tolist(), [short(m) for m in z.model]]
        d["tau"] = [rows[-1][-2], rows[-1][-1]]
        pan.append(d)
    V = pd.read_parquet(O / "osse_runs.parquet")
    V = V.loc[V.case == "chain as used"].groupby(["region", "set", "model"])[["eB", "eE"]].median().reset_index().rename(columns={"set": "ppe_id"})
    V = V.merge(D[["region", "ppe_id", "model", "tau", "loadss", "E"]], on=["region", "ppe_id", "model"])
    V["windy"] = V.region.isin(WINDY)
    tru = {"B": np.log10(V.loadss * 1e6), "tau": np.log10(V.tau), "E": np.log10(V.E * 86400e6)}
    est = {"B": tru["B"] + V.eB / np.log(10), "tau": tru["tau"] + (V.eB - V.eE) / np.log(10), "E": tru["E"] + V.eE / np.log(10)}
    os_ = {}
    for q in tru:
        w = V.windy
        i = w & (V.ppe_id == "AeroCom")
        corr = [float(tru[q][V.index[(V.region == r) & (V.ppe_id == "AeroCom")]].corr(est[q])) for r in boxes if r in WINDY]
        os_[q] = dict(den={s: contour(tru[q][w & (V.ppe_id == s)], est[q][w & (V.ppe_id == s)]) for s in ("pd2024", "icon2025")},
                      aer=[tru[q][i].round(3).tolist(), est[q][i].round(3).tolist(), [f"{short(m)}, {boxes[r]}" for m, r in zip(V.model[i], V.region[i])]], r=corr)
    P = pd.read_csv(O / "lifetime_predictor_osse.csv").pivot(index="choice", columns=["boxes", "set"], values="emission")     # seasalt_lifetime_predictor.py
    pred = [[lab, [float(P.loc[c, (b, t)]) for b in ("windy", "other") for t in ("AeroCom", "pd2024", "icon2025")]] for c, lab in (
        ("rain + AE (chain)", "Rain and AE (the chain)"), ("model median", "Median of the models"), ("MEC", "Extinction per gram"),
        ("MEC at ATom profiles", "Extinction per gram, at ATom"))]
    out = dict(pred=pred, rem=rem, rows=rows, pan=pan, osse=os_, all=[float(np.exp(ss.rms(v))) for v in (L.tau, L.prior_tau, em)])
    print("LIFETIME", out["all"], *[[r[0], *[np.round(v, 2).tolist() for v in r[1:]]] for r in rows], {q: np.round(v["r"], 2) for q, v in os_.items()}, sep="\n")
    return out
