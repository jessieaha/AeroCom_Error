"""One mixed case: sea salt and smoke in the same column, SMOKE_SEA (15-25S, 15W-13E), Aug-Oct.  [2026-12-17]

Shares of sea salt, smoke (BC + OA), sulfate and the rest from AE and 1-SSA together (linear over AeroCom, as smoke_salt_split.py).
draw()    Joint range: noise on AE and 1-SSA, and the residuals of one left-out model for all four shares at once, so their link is kept. Shares are cut at 0.01
          and divided by their sum: positive and adding up to 1 in every draw.
burden()  share x AOD / MEC. Sea salt: ATom MEC 2.13 (transfer error 0.34 in ln). Smoke, sulfate: geometric mean and spread of the AeroCom models.
          Sea-salt emission: burden / lifetime of the AeroCom models. Smoke is transported here: burden and import = burden / lifetime in the box, no emission.
split()   AOD error of every model = sea salt (emission, lifetime, MEC) + smoke (burden, MEC) + sulfate + rest; logarithmic-mean split, exact.
hidden()  AeroCom model as truth: how often the joint 68 and 90 % ranges hold its shares.
Out: figure/seasalt_constraint/mixed_{shares,burden,split,split_mean,hidden}.csv      Run: PYTHONPATH=py:. python py/smoke_salt_mixed.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import seasalt_sensitivity as ss
import smoke_salt_split as sp
import seasalt_drywet as dw

OUT, BOX, XS, F = ss.OUT, "SMOKE_SEA", ["AE", "oms"], ["f_SS", "f_BB", "f_SO4", "f_rest"]
N, MEC_SS, S_MEC, S_OMS = 20000, 2.131, 0.34, 0.022
gm = lambda v: float(np.exp(np.log(v.where(v > 0)).mean()))                                             # noqa: E731
sd = lambda v: float(np.log(v.where(v > 0)).std())                                                       # noqa: E731


def data():
    S = sp.data()
    S = S.loc[S.region == BOX].copy()
    S["f_rest"] = (1 - S.f_SS - S.f_BB - S.f_SO4)
    S["B_SS"], S["B_BB"], S["B_SO4"] = S.loadss * 1e6, (S.loadbc + S.loadoa) * 1e6, S.loadso4 * 1e6
    for k in ("SS", "BB", "SO4"):
        S["A_" + k] = S["f_" + k] * S.od550aer
        S["M_" + k] = S["A_" + k] / S["B_" + k] * 1e3
    S["A_rest"], S["E_SS"] = S.f_rest * S.od550aer, S.E * 86400e6
    return S.dropna(subset=["AE", "oms", *F])


def draw(a, ae, oms, s_ae, rng, n=N):
    X = lambda u, v: np.column_stack([np.ones(len(u)), u, v])                                            # noqa: E731
    C = np.column_stack([sp.coef(a, XS, y) for y in F])
    E = -np.column_stack([dw.loo_line(a, XS, y) for y in F])
    # predictor errors beyond the range of the models would extrapolate
    u = np.clip(ae + rng.normal(0, s_ae, n), a.AE.min(), a.AE.max())
    v = np.clip(oms + rng.normal(0, S_OMS, n), a.oms.min(), a.oms.max())
    Y = X(u, v) @ C + E[rng.integers(0, len(a), n)]
    Y = np.clip(Y, .01, None)
    return Y / Y.sum(1, keepdims=True)


def main():
    pd.set_option("display.width", 230, "display.max_columns", 40)
    S, O, rng = data(), sp.obs().query("region == @BOX"), np.random.default_rng(12)
    a = S.loc[S.ppe_id == "AeroCom"]
    sh, bu, best = [], [], {}
    for o in O.itertuples():
        Y = draw(a, o.AE, o.oms, o.s_ae, rng)
        A = Y * (o.AOD * np.exp(rng.normal(0, o.s_aod, N)))[:, None]
        assert (Y > 0).all() and np.allclose(Y.sum(1), 1)
        best[o.obs] = dict(AOD=o.AOD, **{f: float(np.median(Y[:, i])) for i, f in enumerate(F)})
        t = sum(best[o.obs][f] for f in F)
        for i, f in enumerate(F):
            best[o.obs][f] /= t
            q = np.quantile(Y[:, i], [.05, .16, .5, .84, .95])
            m = a[f].quantile([.16, .5, .84]).to_numpy()
            sh.append(dict(obs=o.obs, AOD=o.AOD, share=f, p05=q[0], lo=q[1], mid=q[2], hi=q[3], p95=q[4], AOD_mid=np.median(A[:, i]), model_lo=m[0], model_mid=m[1], model_hi=m[2], r_SS=np.corrcoef(Y[:, 0], Y[:, i])[0, 1]))
        M = {"SS": MEC_SS * np.exp(rng.normal(0, S_MEC, N)), "BB": gm(a.M_BB) * np.exp(rng.normal(0, sd(a.M_BB), N)), "SO4": gm(a.M_SO4) * np.exp(rng.normal(0, sd(a.M_SO4), N))}
        for i, k in enumerate(("SS", "BB", "SO4")):
            B = A[:, i] / M[k] * 1e3
            rows = [(f"burden {k}", B, a["B_" + k])]
            if k == "SS":
                rows.append(("emission SS", B / (gm(a.tau) * np.exp(rng.normal(0, sd(a.tau), N))), a.E_SS))
            for lab, v, m in rows:
                bu.append(dict(obs=o.obs, quantity=lab, lo=np.quantile(v, .16), mid=np.median(v), hi=np.quantile(v, .84), model_lo=m.quantile(.16), model_mid=m.median(), model_hi=m.quantile(.84)))
    sh, bu = pd.DataFrame(sh), pd.DataFrame(bu)
    lm = lambda m, o: np.where(np.isclose(m, o), o, (m - o) / np.log(m / o))                             # noqa: E731
    T = []
    for p, sat in (("AeroCom", "POLDER"), ("pd2010", "POLDER"), ("pd2024", "SPEXone"), ("icon2025", "SPEXone")):
        g, b = S.loc[S.ppe_id == p].dropna(subset=["E_SS", "tau"]).copy(), best[sat]
        o = {k: b["f_" + k] * b["AOD"] for k in ("SS", "BB", "SO4", "rest")}
        MM = {"SS": MEC_SS, "BB": gm(a.M_BB)}
        tau = gm(a.tau)
        L = lm(g.A_SS, o["SS"])
        g["a_sea-salt emission"] = L * np.log(g.E_SS * tau * MEC_SS / 1e3 / o["SS"])
        g["a_sea-salt lifetime"], g["a_sea-salt MEC"] = L * np.log(g.tau / tau), L * np.log(g.A_SS * 1e3 / g.E_SS / g.tau / MEC_SS)
        L = lm(g.A_BB, o["BB"])
        g["a_smoke MEC"] = L * np.log(g.M_BB / MM["BB"])
        g["a_smoke burden"] = g.A_BB - o["BB"] - g["a_smoke MEC"]
        g["a_sulfate"], g["a_other aerosol"] = g.A_SO4 - o["SO4"], g.A_rest - o["rest"]
        g["dAOD"], g["obs"], g["AOD_obs"] = g.od550aer - b["AOD"], sat, b["AOD"]
        g["closure"] = g[[c for c in g if c.startswith("a_")]].sum(axis=1) - g.dAOD
        T.append(g)
    T = pd.concat(T)
    parts = [c for c in T if c.startswith("a_")]
    G = T.groupby(["ppe_id", "obs"], sort=False)[[*parts, "dAOD", "AOD_obs"]].mean().reset_index()
    H = []
    so = O.set_index("obs").s_ae["POLDER"]
    for t in a.itertuples():
        Y = draw(a.loc[a.model != t.model], t.AE + rng.normal(0, so), t.oms, so, rng, 5000)
        for i, f in enumerate(F[:3]):
            u = (Y[:, i] < getattr(t, f)).mean()
            H.append(dict(share=f, model=t.model, rank=u, in68=.16 <= u <= .84, in90=.05 <= u <= .95, width=np.quantile(Y[:, i], .84) - np.quantile(Y[:, i], .16), prior=a.loc[a.model != t.model, f].quantile(.84) - a.loc[a.model != t.model, f].quantile(.16)))
    H = pd.DataFrame(H).groupby("share", sort=False).agg(models=("model", "nunique"), in68=("in68", "mean"), in90=("in90", "mean"), width68=("width", "mean"), model_spread68=("prior", "mean")).reset_index()
    T[["ppe_id", "model", "obs", "od550aer", *F, "dAOD", "closure", *parts]].to_csv(OUT / "mixed_split.csv", index=False)
    for n, d in (("shares", sh), ("burden", bu), ("split_mean", G), ("hidden", H)):
        d.to_csv(OUT / f"mixed_{n}.csv", index=False)
        print(f"\n{n}\n", d.round(3).to_string(index=False))
    print("closure", T.closure.abs().max(), "models", a.model.nunique(), "1-SSA inside the models", O[["obs", "AE", "oms"]].round(3).to_dict("records"), a.AE.min(), a.AE.max(), a.oms.min(), a.oms.max())


if __name__ == "__main__":
    main()
