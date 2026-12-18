"""Dry deposition velocity of sea salt: what the models use, and what the sizes measured on ATom imply.  [2026-12-18]

models()   v_d of every AeroCom model = dry flux / surface concentration (seasalt_lifetime_screen), with H and the wet rate.
vd()       v_d(D) over water at the ambient size, three published schemes:
             slinn    Slinn and Slinn (1980), two layers, impaction 10^(-3/St)
             zhang    Zhang et al. (2001), water surface: gamma 0.5, alpha 100, beta 2
             emerson  Emerson et al. (2020), refit of Zhang: 0.2 Sc^(-2/3), 0.4 (St/(St+alpha))^1.7
           The formulas were written from memory of the papers and must be checked against them before publication.
atom()     Size-resolved sea salt of ATom (60 s, 62-8 S, ocean): concentration near the surface C0(D) and column B(D) per flight day, then
             v_d = sum v_d(D) C0(D) / sum C0(D),   H = B / C0,   k_dry = sum v_d(D) C0(D) / B.
           This holds for the sizes that ATom measured, the same sizes as the MEC of ATom that gives the burden.
osse()     One AeroCom model is the truth, the others are the knowledge. How good is the lifetime when v_d is known with an error? Members of a
           perturbed ensemble are not used as truth: they are variants of one model.
Out: figure/seasalt_constraint/vd_{models,osse,atom,size,box,predictors,lifetime,cuts,gap,coverage}.csv
Run: PYTHONPATH=py:. python py/seasalt_vd.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

import seasalt_lifetime_screen as ls

OUT, SIX, WINDY, ROOT = ls.OUT, ls.SIX, ls.WINDY, ls.ROOT
DAY = 86400.0
SCHEMES = ("slinn", "zhang", "emerson")
G, NU, MU, KB, LAMB, T0 = 9.81, 1.5e-5, 1.8e-5, 1.38e-23, 6.8e-8, 288.0
RHO_DRY, RHO_W = 2165.0, 1000.0


def growth(rh):
    """Ambient over dry diameter of sea salt, Lewis and Schwartz (2006); 1.96 at 80 %."""
    h = np.clip(rh, .4, .98)
    return 1.08 * (1 + 1 / (1 - h)) ** (1 / 3)


def drag(u):
    """Neutral drag coefficient at 10 m, Smith (1980)."""
    return (0.61 + 0.063 * np.maximum(u, 3)) * 1e-3


def settle(dw, gf):
    """Settling velocity of the wet particle, with slip and the drag correction for larger particles; dw in m."""
    rho = RHO_W + (RHO_DRY - RHO_W) / gf ** 3
    cc = 1 + 2 * LAMB / dw * (1.257 + .4 * np.exp(-.55 * dw / LAMB))
    v = rho * dw ** 2 * G * cc / (18 * MU)
    for _ in range(20):
        v = rho * dw ** 2 * G * cc / (18 * MU) / (1 + .15 * (v * dw / NU) ** .687)
    return v, cc


def vd(d_um, u10, rh=.8, scheme="emerson", zref=30.0):
    """Deposition velocity [m s-1] of a particle with dry diameter d_um at the 10 m wind u10."""
    gf = growth(rh)
    dw = np.asarray(d_um, float) * 1e-6 * gf
    vs, cc = settle(dw, gf)
    us = np.sqrt(drag(u10)) * u10
    z0 = 10 * np.exp(-.4 / np.sqrt(drag(u10)))
    sc = NU / (KB * T0 * cc / (3 * np.pi * MU * dw))
    st = vs * us ** 2 / (G * NU)
    if scheme == "slinn":
        kc, kd = drag(u10) * u10 / .6, drag(u10) * u10 / .4 * (sc ** -.5 + 10 ** (-3 / st))
        # surface air is near saturation: the particle grows to its 98 % size in the lowest layer
        vw = settle(dw / gf * growth(.98), growth(.98))[0]
        a, b = kc + vs, kd + vw
        return 1 / (1 / a + 1 / b - vs / (a * b))
    if scheme == "zhang":
        e, r1 = sc ** -.5 + (st / (100 + st)) ** 2, 1.0
    else:
        e, r1 = .2 * sc ** (-2 / 3) + .4 * (st / (100 + st)) ** 1.7, 1.0
    return vs + 1 / (np.log(zref / z0) / (.4 * us) + 1 / (3 * us * e * r1))


def models(S=None) -> pd.DataFrame:
    S = ls.table() if S is None else S
    a = S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX)].copy()
    a["H"], a["vd_cms"] = np.exp(a.ln_H_SS), a.vd / 864
    return a


def atom_sizes() -> tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    """Flight days with their surface distribution C0 [day, size] and column B [day, size], ug m-3 and ug m-2."""
    d = xr.open_dataset(ROOT / "Data/ATom/ATom_60s_aerosol_data.nc", decode_times=False)
    D = d.Diameter.values.astype(float)
    edge = np.gradient(np.log10(D))
    edge[52] = np.log10(1.122 / .975)                                                                    # the two instruments meet at 1 um
    lat, alt = d.latitude.values, d.gps_altitude.values
    fac = d.ambient_pressure.values / 1013.25 * 273.15 / d.ambient_temperature.values
    m = np.nan_to_num(d.SS_dndlogd.values) * np.pi / 6 * D ** 3 * RHO_DRY / 1000 * edge * fac[:, None]
    ok = np.isfinite(d.SS_dndlogd.values).any(1) & (lat > -62) & (lat < -8) & np.isfinite(fac)
    day = np.floor(d.DateTime_UTC.values / DAY).astype(int)
    wind = np.hypot(d.U.values, d.V.values) * np.log(10 / 1e-4) / np.log(np.maximum(alt, 20) / 1e-4)      # to 10 m, neutral
    rows, C, B = [], [], []
    for u in np.unique(day[ok]):
        k = ok & (day == u)
        low = k & (alt < 500)
        if low.sum() < 4:
            continue
        lay = [k & (alt >= z) & (alt < z + 1000) for z in range(0, 8000, 1000)]
        if sum(q.any() for q in lay[:4]) < 4:
            continue
        C.append(m[low].mean(0)), B.append(sum(1000 * m[q].mean(0) for q in lay if q.any()))
        rows.append(dict(day=u, n=int(low.sum()), lat=lat[low].mean(), alt=np.median(alt[low]), u10=np.nanmean(wind[low]), rh=np.nanmean(d.RHw_DLH.values[low]) / 100))
    return D, pd.DataFrame(rows), np.array(C), np.array(B)


def effective(D, C, B, u, rh, scheme, boost=1.0, cut=5.0):
    """v_d [cm s-1], H [m] and k_dry [per day] of a set of days; boost: factor on the mass above the dry diameter cut (inlet loss)."""
    w = np.where(D > cut, boost, 1.0)
    v = np.array([vd(D, a, b, scheme) for a, b in zip(u, rh)])
    f, c, b = (v * C * w).sum(), (C * w).sum(), (B * w).sum()
    return 100 * f / c, b / c, f / b * DAY


def atom(n=2000) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    D, T, C, B = atom_sizes()
    u, rh = T.u10.fillna(T.u10.mean()).to_numpy(), T.rh.fillna(T.rh.mean()).to_numpy()
    rng = np.random.default_rng(5)
    pick = rng.integers(0, len(T), (n, len(T)))
    rows = []
    for s in SCHEMES:
        V = np.array([vd(D, a, b, s) for a, b in zip(u, rh)])
        for boost in (1, 2, 4):
            w = np.where(D > 5, boost, 1.0)
            f, c, b = (V * C * w).sum(1), (C * w).sum(1), (B * w).sum(1)
            q = lambda i, f=f, c=c, b=b: np.array([100 * f[i].sum(-1) / c[i].sum(-1), b[i].sum(-1) / c[i].sum(-1), f[i].sum(-1) / b[i].sum(-1) * DAY])  # noqa: E731
            mid, bt = q(np.arange(len(T))), q(pick)
            for name, v, x in zip(("vd", "H", "k_dry"), mid, bt):
                rows.append(dict(scheme=s, tail=boost, quantity=name, value=v, lo=np.quantile(x, .16), hi=np.quantile(x, .84), p05=np.quantile(x, .05), p95=np.quantile(x, .95), days=len(T)))
    size = pd.DataFrame(dict(D=D, C0=C.mean(0), B=B.mean(0), **{s: 100 * vd(D, u.mean(), rh.mean(), s) for s in SCHEMES}))
    # effective v_d at the mean wind of each box (ERA5, season), all days together
    w = pd.read_csv(OUT / "model_wind_echam.csv").set_index("region").ERA5
    box = pd.DataFrame([dict(region=r, scheme=s, u10=w[r], **dict(zip(("vd", "H", "k_dry"), effective(D, C, B, np.full(len(T), w[r]), rh, s)))) for r in SIX for s in SCHEMES])
    return pd.DataFrame(rows), size, box


def osse(a, errs=(0, .1, .2, .3, .5, .7, 1.0), n=400) -> pd.DataFrame:
    """Hidden AeroCom model: lifetime from 1/tau = v_d / H + k_wet; err = ln error of the measured v_d. One error per model, the same in all boxes."""
    a = a.dropna(subset=["vd", "ln_H_SS", "k_wet", "k_dry", "AE", "x_pr"])
    a = a.loc[(a.k_wet > 0) & (a.vd > 0)]
    rng, rows = np.random.default_rng(8), []
    z = {m: rng.normal(size=n) for m in a.model.unique()}
    for r, g in a.groupby("region"):
        for t in g.itertuples():
            o = g.loc[g.model != t.model]
            true = np.log(1 / (t.k_dry + t.k_wet))
            mH, mk, mv = o.ln_H_SS.mean(), np.log(o.k_wet).mean(), np.log(o.vd).mean()
            for e in errs:
                v = np.log(t.vd) + e * z[t.model]
                for lab, H, k in (("v_d", mH, mk), ("v_d and H", t.ln_H_SS, mk), ("v_d, H and wet rate", t.ln_H_SS, np.log(t.k_wet))):
                    rows.append(dict(region=r, model=t.model, known=lab, err=e, ms=np.mean((-np.log(np.exp(v - H) + np.exp(k)) - true) ** 2)))
            rows.append(dict(region=r, model=t.model, known="nothing", err=0, ms=(-np.log(np.exp(mv - mH) + np.exp(mk)) - true) ** 2))
            rows.append(dict(region=r, model=t.model, known="mean lifetime", err=0, ms=(np.log(1 / (o.k_dry + o.k_wet)).mean() - true) ** 2))
            X = np.column_stack([np.ones(len(o)), o.x_pr, o.AE])
            c = np.linalg.lstsq(X, np.log(1 / (o.k_dry + o.k_wet)), rcond=None)[0]
            rows.append(dict(region=r, model=t.model, known="rain and AE", err=0, ms=(c @ [1, t.x_pr, t.AE] - true) ** 2))
    return pd.DataFrame(rows)


def predictors(a) -> pd.DataFrame:
    """Can anything measurable tell v_d? One value per model (mean of the boxes); a model, or its whole family, is left out."""
    v = a.dropna(subset=["vd_cms"]).assign(lv=lambda d: np.log(d.vd_cms), lkw=lambda d: np.log(d.k_wet))
    m = v.groupby(["model", "family"]).mean(numeric_only=True).reset_index()
    rows = []
    for x, lab, kind in (("AE", "AE 440-550 nm", "satellite"), ("lnMEC", "extinction per gram (MEC)", "aircraft"), ("x_c_ss", "surface concentration", "built-in"),
                         ("ln_H_SS", "layer depth H", "aircraft"), ("x_pr", "rain", "satellite"), ("RH", "humidity", "reanalysis"), ("lkw", "wet removal rate", "not measured")):
        for sub, g in (("all models", m), ("without IFS", m.loc[~m.model.str.contains("IFS")]), ("without IFS and TM5", m.loc[~m.model.str.contains("IFS|TM5|EC-Earth")])):
            g = g.dropna(subset=[x, "lv"])
            if len(g) < 6:
                continue
            e, f = ls.cv(g, [x], "lv"), ls.cv(g, [x], "lv", "family")
            e0, f0 = ls.cv(g, [], "lv"), ls.cv(g, [], "lv", "family")
            q = [np.exp(np.sqrt(np.mean(i ** 2))) for i in (e, e0, f, f0)]
            rows.append(dict(predictor=lab, kind=kind, models=sub, n=len(g), r=np.corrcoef(g[x], g.lv)[0, 1], p=stats.pearsonr(g[x], g.lv)[1], loo=q[0], mean=q[1], family=q[2], family_mean=q[3]))
    return pd.DataFrame(rows)


def lifetime(a, n=20000) -> pd.DataFrame:
    """1/tau = v_d / H + k_wet with v_d and H from the ATom sizes and k_wet from the models; emission = burden / tau, against the rain + AE value in use.
    Spread: scheme (three, equal weight), mass above 5 um times 1 to 4 (inlet loss), flight days, and the spread of k_wet between models."""
    D, T, C, B = atom_sizes()
    rh, w = T.rh.fillna(T.rh.mean()).to_numpy(), pd.read_csv(OUT / "model_wind_echam.csv").set_index("region").ERA5
    J, rng, rows = pd.read_csv(OUT / "joint4_applied.csv"), np.random.default_rng(11), []
    for r in SIX:
        V = np.array([[vd(D, w[r], h, s) for h in rh] for s in SCHEMES])                                 # scheme, day, size
        i, s = rng.integers(0, len(T), (n, len(T))), rng.integers(0, 3, n)
        t = np.exp(rng.uniform(0, np.log(4), n))
        big = D > 5
        f = np.stack([(V * C)[..., ~big].sum(-1), (V * C)[..., big].sum(-1)])                            # part, scheme, day
        b = np.stack([B[:, ~big].sum(-1), B[:, big].sum(-1)])
        F = f[0][s[:, None], i].sum(1) + t * f[1][s[:, None], i].sum(1)
        kd = F / (b[0][i].sum(1) + t * b[1][i].sum(1)) * DAY
        x = np.log(a.loc[(a.region == r) & (a.k_wet > 0), "k_wet"].dropna())
        kw = np.exp(x.mean() + x.std(ddof=1) * rng.normal(size=n))
        tau = 1 / (kd + kw)
        for o, j in J.loc[J.region == r].set_index("obs").iterrows():
            q = lambda z: np.quantile(z, [.5, .16, .84])  # noqa: E731
            rows.append(dict(region=r, obs=o, B=j.B_SS, tau_chain=j.tau_SS, E_chain=j.E_SS, E_model=j.E_SS_model, **{f"{m}{u}": v for m, z in
                        (("k_dry", kd), ("k_wet", kw), ("tau", tau), ("E", j.B_SS / tau)) for u, v in zip(("", "_lo", "_hi"), q(z))}, wet_share=np.median(kw * tau)))
    return pd.DataFrame(rows)


def cuts() -> pd.DataFrame:
    """v_d, H and k_dry of the ATom sizes when only particles below a dry diameter count."""
    D, T, C, B = atom_sizes()
    u, rh = T.u10.fillna(T.u10.mean()).to_numpy(), T.rh.fillna(T.rh.mean()).to_numpy()
    return pd.DataFrame([dict(cut=c, scheme=s, mass=C[:, D < c].sum() / C.sum(), **dict(zip(("vd", "H", "k_dry"), effective(D[D < c], C[:, D < c], B[:, D < c], u, rh, s))))
                         for c in (1.1, 3, 5, 10, 50) for s in SCHEMES])


def gap(L) -> pd.DataFrame:
    """Model over constrained emission, median per set and box: with the lifetime of the chain and with the lifetime from the ATom sizes."""
    d = pd.read_csv(OUT / "joint4_split.csv")
    g = d.groupby(["region", "ppe_id", "obs"])[["dE", "dB", "dtau"]].median().reset_index().merge(L[["region", "obs", "tau", "tau_chain"]], on=["region", "obs"])
    shift = np.log(g.tau / g.tau_chain)
    return g.assign(E_chain=np.exp(g.dE), E_size=np.exp(g.dE + shift), B_ratio=np.exp(g.dB), tau_ratio_chain=np.exp(g.dtau), tau_ratio_size=np.exp(g.dtau - shift))


def coverage(a, err=.3, n=2000) -> pd.DataFrame:
    """Does the range hold the hidden AeroCom lifetime? v_d (and H) measured with ln error err, the wet rate from the other models with their spread."""
    a = a.dropna(subset=["vd", "ln_H_SS", "k_wet", "k_dry", "AE", "x_pr"])
    a = a.loc[(a.k_wet > 0) & (a.vd > 0)]
    rng, rows = np.random.default_rng(9), []
    for r, g in a.groupby("region"):
        for t in g.itertuples():
            o = g.loc[g.model != t.model]
            k, h = np.log(o.k_wet), o.ln_H_SS
            f = np.sqrt(1 + 1 / len(o))
            q = stats.t(len(o) - 1)
            kw = np.exp(k.mean() + f * k.std() * q.rvs(n, random_state=rng))
            true = 1 / (t.k_dry + t.k_wet)
            v0 = np.log(t.vd) + err * rng.normal(size=100)                                                # 100 simulated measurements
            for lab, H in (("v_d known", h.mean() + f * h.std() * q.rvs(n, random_state=rng)), ("v_d and H known", np.full(n, t.ln_H_SS))):
                tau = 1 / (np.exp(v0[:, None] + err * rng.normal(size=n) - H) + kw)
                lo, l5, hi, h5 = np.quantile(tau, [.16, .05, .84, .95], axis=1)
                rows.append(dict(region=r, model=t.model, known=lab, in68=np.mean((lo < true) & (true < hi)), in90=np.mean((l5 < true) & (true < h5)), width68=np.median(hi / lo)))
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220, "display.max_columns", 40)
    a = models()
    keep = ["region", "model", "family", "vd_cms", "H", "k_dry", "k_wet", "tau", "AE", "lnMEC", "x_pr", "x_fine", "x_c_ss", "RH", "E_SS", "B_SS", "lts"]
    a[keep].to_csv(OUT / "vd_models.csv", index=False)
    print(a.dropna(subset=["vd_cms"]).groupby("model")[["vd_cms", "H", "k_dry", "k_wet", "tau"]].median().sort_values("vd_cms").round(2).to_string())
    o = osse(a)
    o.to_csv(OUT / "vd_osse.csv", index=False)
    print(o.model.nunique(), "models\n", np.exp(np.sqrt(o.groupby(["known", "err"]).ms.mean())).round(2).to_string())
    A, size, box = atom()
    for d, n in ((A, "atom"), (size, "size"), (box, "box")):
        d.to_csv(OUT / f"vd_{n}.csv", index=False)
    P, L = predictors(a), lifetime(a)
    P.to_csv(OUT / "vd_predictors.csv", index=False), L.to_csv(OUT / "vd_lifetime.csv", index=False)
    W = coverage(a)
    W.to_csv(OUT / "vd_coverage.csv", index=False)
    print(W.groupby("known")[["in68", "in90", "width68"]].mean().round(2).to_string())
    K, Q = cuts(), gap(L)
    K.to_csv(OUT / "vd_cuts.csv", index=False), Q.to_csv(OUT / "vd_gap.csv", index=False)
    print(K.round(2).to_string(), "\n", Q.round(2).to_string())
    print(P.round(2).to_string(), "\n", L.round(2).to_string())
    print(A.round(2).to_string(), "\n", box.round(2).to_string(), "\n", size.loc[size.D.between(.5, 25)].round(3).to_string())


if __name__ == "__main__":
    main()
