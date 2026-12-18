"""Independent check of the sea-salt emission: published source functions with CCMP wind and ERA5 SST.  [2026-12-17]

The chain gives E = B / tau from satellites, ATom and the AeroCom lifetimes. Here the emission is calculated the other way round, from observed
wind and sea surface temperature, with nothing taken from the satellites' AOD or from the models.

Functions (dry mass flux; formulas from the original papers or Grythe et al. 2014, ACP 14, 1277, Appendix A)
  M86   Monahan et al. 1986                         U^3.41
  G03   Gong 2003 (theta = 30)                      U^3.41
  G03T  Gong 2003 x SST, Jaegle et al. 2011 Eq. 4   U^3.41
  S11   Sofiev et al. 2011, 25 C reference          U^3.41
  S11T  Sofiev et al. 2011 with SST                 U^3.41
  S93   Smith et al. 1993                           10^(0.0676 U), 10^(0.959 sqrt U)
  A98   Andreas 1998 (S93, first mode x 3.5)
  SH98  Smith and Harrison 1998                     U^3.5, U^3
  G14   Grythe et al. 2014, with SST                U^3.5, U^3          (IFS from cycle 45R1)
  L11   Long et al. 2011, no organics               U^3.74
  L11T  Long et al. 2011 x SST of Sofiev et al.     U^3.74              (as ECHAM6.3-HAM2.3, Tegen et al. 2019)
  Sa15  Salter et al. 2015, with SST                U^3.41
Sizes: r80 = dry diameter (Grythe Eq. 2). Dry density 2165 kg m-3. Each function is integrated over its validity range up to the cut-off D_max
(10 um dry diameter; 5 and 20 um as sensitivity).
Wind: CCMP v3.1 1 degree moments of the 6-hourly wind. <g(U)> for any g from a Weibull distribution with the first and third moment of the cell and month;
its <U^3.41> is checked against the stored one.
Check of the code: global annual totals against Table 2 of Grythe et al. 2014.
Out: figure/seasalt_constraint/sf_{global,boxes,inside,months}.csv
Run: PYTHONPATH=py:. python py/seasalt_source_functions.py      (about 1 min, 1 CPU)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import gamma

import regions as reg
import seasalt_sensitivity as ss

OUT, SIX, WINDY, ROOT = ss.OUT, ss.SIX, ss.WINDY, ss.ROOT
RHO = 2165.0
CUTS = (5.0, 10.0, 20.0)
WIN = {"POLDER": [(2010, m) for m in range(1, 13)], "SPEXone": [(2024, m) for m in range(8, 13)] + [(2025, m) for m in range(1, 8)]}
REFERENCE = {"M86": 4.51, "G03": 5.95, "G03T": 4.59, "S11": 5.87, "S11T": 2.59, "S93": 2.90, "A98": 10.14, "SH98": 6.67, "G14": 8.91, "Sa15": 5.9, "L11": 1.5}   # Pg/yr; Sa15: Salter et al. 2015, L11: Long et al. 2011
WM = 3.84e-6                                     # whitecap fraction / U^3.41


def t_jaegle(t):
    t = np.clip(t, 0, 30)
    return .3 + .1 * t - .0076 * t**2 + .00021 * t**3


def t_sofiev(t, d):
    """Sofiev et al. 2011: a D^b at 25, 15, 5, -2 C; the factor is linear in T between them (constant above 25 C)."""
    T, a, b = np.array([-2., 5, 15, 25]), np.array([.092, .15, .48, 1]), np.array([-.96, -.88, -.36, 0])
    f = a * d[:, None] ** b                      # size x T nodes
    return np.array([np.interp(t, T, q) for q in f])


def mass(d):
    return RHO * np.pi / 6 * (d * 1e-6) ** 3     # kg per particle


def long_number(d):
    """dF/dlogD per unit of entrained air (m-3); D at 80 % RH = 2 x dry. Mode 1 below 1 um (no organics, Eq. 9), mode 2 above (Eq. 7)."""
    x = np.log10(2 * d)
    p1 = 1.46 * x**3 + 1.33 * x**2 - 1.82 * x + 8.83
    p2 = -1.53 * x**3 - .081 * x**2 - .426 * x + 8.84
    return 10 ** np.where(2 * d < 1, p1, p2)


def functions():
    """name -> (valid dry diameters [um], [(wind term, f(D, T) = number flux per um dry diameter at wind term 1)])"""
    u = lambda p: (lambda w: w**p)                                                                      # noqa: E731
    one = lambda f: (lambda d, t: f(d)[:, None] * np.ones_like(t)[None])                                # noqa: E731
    ln2 = lambda d, c: np.log(d / c) ** 2                                                               # noqa: E731
    # m86 = lambda d: WM * 3.6e5 * d**-3. * (1 + .057 * d**1.05) * 10 ** (1.19 * np.exp(-((.38 - np.log10(d)) / .65) ** 2))
    m86 = lambda d: 1.373 * d**-3. * (1 + .057 * d**1.05) * 10 ** (1.19 * np.exp(-((.38 - np.log10(d)) / .65) ** 2))                       # noqa: E731
    # Gong 2003 as in Jaegle et al. 2011 Eq. 1; Grythe's A5 has misprints (exponents 1.05 and 1.19, sign of theta)
    g03 = lambda d: 1.373 * d ** (-4.7 * (1 + 30 * d) ** (-.017 * d**-1.44)) * (1 + .057 * d**3.45) * 10 ** (1.607 * np.exp(-((.433 - np.log10(d)) / .433) ** 2))   # noqa: E731
    s11 = lambda d: WM * 1e6 * np.exp(-.09 / (d + .003)) / (2 + np.exp(-5 / d)) * (1 + .05 * d**1.05) / d**3 * 10 ** (1.05 * np.exp(-((.27 - np.log10(d)) / 1.1) ** 2))   # noqa: E731
    s93a, s93b = (lambda w: 10 ** (.0676 * w + 2.43)), (lambda w: 10 ** (.959 * np.sqrt(w) - 1.476))
    m1, m2 = (lambda d: np.exp(-3.1 * ln2(d, 2.1))), (lambda d: np.exp(-3.3 * ln2(d, 9.2)))
    # [2026-12-17] third mode: 6.8e-3, not the 6.8 printed in Grythe et al. 2014 (A11) and Remy et al. 2019 (Eq. 6): with 6.8 the global total is 5 times the published one
    g_a, g_b, g_c = (lambda d: 235 * np.exp(-.55 * ln2(d, .1))), (lambda d: .2 * np.exp(-1.5 * ln2(d, 3))), (lambda d: 6.8e-3 * np.exp(-ln2(d, 30)))
    tj = lambda f: (lambda d, t: f(d)[:, None] * t_jaegle(t)[None])                                     # noqa: E731
    ts = lambda f: (lambda d, t: f(d)[:, None] * t_sofiev(t, d))                                        # noqa: E731
    l11 = lambda d: 2e-8 * long_number(d) / (d * np.log(10))                                            # noqa: E731

    def sa15(d, t):
        t = np.clip(t, -1, 30)
        n = [(.095, 2.10, -5.2168e5 * t**3 + 3.31725e7 * t**2 - 6.95275e8 * t + 1.0684e10), (.6, 1.72, 7.374e5 * t**2 - 2.4803e7 * t + 7.7373e8),
             (1.5, 1.60, 1.4210e4 * t**2 + 1.4662e7 * t + 1.7075e8)]
        return 2e-8 * sum((np.exp(-.5 * (np.log(d / c) / np.log(s)) ** 2) / (np.sqrt(2 * np.pi) * np.log(s) * d))[:, None] * k[None] for c, s, k in n)

    return {"M86": ((.8, 8), [(u(3.41), one(m86))]), "G03": ((.07, 20), [(u(3.41), one(g03))]), "G03T": ((.07, 20), [(u(3.41), tj(g03))]),
            "S11": ((.01, 10), [(u(3.41), one(s11))]), "S11T": ((.01, 10), [(u(3.41), ts(s11))]),
            "S93": ((.3, 25), [(s93a, one(m1)), (s93b, one(m2))]), "A98": ((1, 20), [(lambda w: 3.5 * s93a(w), one(m1)), (s93b, one(m2))]),
            "SH98": ((1, 300), [(u(3.5), one(g_b)), (u(3), one(g_c))]), "G14": ((.01, 300), [(u(3.5), tj(g_a)), (u(3.5), tj(g_b)), (u(3), tj(g_c))]),
            "L11": ((.022, 12), [(u(3.74), one(l11))]), "L11T": ((.022, 12), [(u(3.74), ts(l11))]), "Sa15": ((.01, 10), [(u(3.41), sa15)])}


def mass_factor(rng, f, t, dmax):
    """kg m-2 s-1 at wind term 1, for the temperatures t."""
    d = np.geomspace(rng[0], min(rng[1], dmax), 400)
    y = f(d, t) * mass(d)[:, None]
    return np.trapezoid(y, d, axis=0)


def weibull(u1, u3):
    """Shape and scale from <U> and <U^3>."""
    k = np.linspace(1.1, 8, 400)
    q = gamma(1 + 3 / k) / gamma(1 + 1 / k) ** 3                    # falls with k
    s = np.interp(u3 / u1**3, q[::-1], k[::-1])
    return s, u1 / gamma(1 + 1 / s)


P_ = (np.arange(60) + .5) / 60


def wind_mean(g, k, c):
    """<g(U)> over the Weibull distribution of each cell: Gauss-Legendre over the probability."""
    x, w = np.polynomial.legendre.leggauss(48)
    x, w = (x + 1) / 2, w / 2
    u = c[None] * (-np.log1p(-x))[(slice(None),) + (None,) * c.ndim] ** (1 / k[None])
    return np.tensordot(w, g(u), axes=1)


def fields(y, m):
    c = xr.open_dataset(ROOT / f"Data/CCMP/moments/CCMP_moments_{y}{m:02d}.nc")
    e = xr.open_dataset(ROOT / f"Data/ERA5/moments/ERA5_moments_{y}{m:02d}.nc")
    sst = e.sst.values - 273.15
    ok = np.isfinite(c.U1.values) & np.isfinite(sst) & (sst > -1.7)
    k, s = weibull(np.where(ok, c.U1.values, 8.), np.where(ok, c.U3.values, 900.))
    return ok, sst, k, s, c.U341.values


def emission(y, m, cuts=CUTS) -> tuple[dict, np.ndarray, dict]:
    """{(function, cut): flux map [kg m-2 s-1]}, ocean mask, checks. The cut 'all' uses the full validity range, as Grythe et al. do up to 10 um."""
    ok, sst, k, s, u341 = fields(y, m)
    tn = np.linspace(-2, 32, 69)
    k, s, t = k[ok], s[ok], sst[ok]
    chk = wind_mean(lambda w: w**3.41, k, s) / u341[ok]
    chk = chk[np.isfinite(chk)]
    out, cache = {}, {}
    for n, (rng, terms) in functions().items():
        for j, (g, f) in enumerate(terms):
            key = (n[:3] if n in ("S93",) else n, j)
            cache[key] = wind_mean(g, k, s)
            for cut in cuts:
                v = cache[key] * np.interp(t, tn, mass_factor(rng, f, tn, cut))
                out[(n, cut)] = out.get((n, cut), 0) + v
    M = {}
    for q, v in out.items():
        a = np.full(ok.shape, np.nan)
        a[ok] = v
        M[q] = a
    return M, ok, dict(p05=np.quantile(chk, .05), median=np.median(chk), p95=np.quantile(chk, .95))


def run():
    lat, lon = np.arange(-89.5, 90), np.arange(.5, 360)
    lo, la = np.meshgrid(lon, lat)
    w = np.cos(np.deg2rad(la))
    area = (np.deg2rad(1) * 6.371e6) ** 2 * w
    mk = {r: reg.points_in_region(lo.ravel(), la.ravel(), r).reshape(lo.shape) for r in SIX}
    G, R, C = [], [], []
    for y, m in WIN["POLDER"] + WIN["SPEXone"]:
        days = pd.Period(f"{y}-{m:02d}").days_in_month
        M, ok, c = emission(y, m)
        C.append(dict(year=y, month=m, **c))
        for (n, cut), a in M.items():
            G.append(dict(year=y, month=m, function=n, cut=cut, Pg=np.nansum(a * area) * days * 86400 / 1e12))
            for r, k in mk.items():
                q = k & ok
                R.append(dict(region=r, year=y, month=m, function=n, cut=cut, E=(a[q] * w[q]).sum() / w[q].sum() * 86400e6))
    return pd.DataFrame(G), pd.DataFrame(R), pd.DataFrame(C)


def main():
    pd.set_option("display.width", 240, "display.max_columns", 40, "display.max_rows", 200)
    G, R, C = run()
    print("Weibull <U^3.41> / stored, over cells: 5 %, median, 95 %", C[["p05", "median", "p95"]].mean().round(3).to_dict())
    g = G.loc[G.year == 2010].groupby(["function", "cut"]).Pg.sum().unstack()
    g["published"] = pd.Series(REFERENCE)
    g["ratio_10um"] = g[10.0] / g.published
    g.columns = [str(c) for c in g.columns]
    g.reset_index().to_csv(OUT / "sf_global.csv", index=False)
    print("\nglobal, Pg per year, 2010\n", g.round(2).to_string())
    R["season"] = [ss.in_season(r, m) for r, m in zip(R.region, R.month)]
    R["obs"] = np.where(R.year == 2010, "POLDER", "SPEXone")
    R.to_csv(OUT / "sf_months.csv", index=False)
    B = R.loc[R.season].groupby(["region", "obs", "function", "cut"]).E.mean().reset_index()
    # the estimate of the chain; its 16-84 % range includes the lifetime error
    K = pd.read_csv(OUT / "ss_final_chain.csv").query("obs_aod == 'AOD and AE corrected' and set in ('AeroCom', 'pd2024')")[["region", "obs", "B", "tau", "E", "E_lo", "E_hi"]]
    B = B.merge(K.rename(columns={"E": "E_chain"}), on=["region", "obs"])
    B["ln_ratio"] = np.log(B.E / B.E_chain)
    B["sd"] = np.log(B.E_hi / B.E_lo) / 2
    B["in68"], B["in90"] = B.E.between(B.E_lo, B.E_hi), (B.ln_ratio.abs() <= 1.645 * B.sd)
    B.to_csv(OUT / "sf_boxes.csv", index=False)
    b = B.loc[B.cut == 10]
    I = B.assign(windy=B.region.isin(WINDY)).groupby(["cut", "function"]).agg(n=("E", "size"), in68=("in68", "sum"), in90=("in90", "sum"), bias=("ln_ratio", lambda v: np.exp(v.mean())),
                                                                                  scatter=("ln_ratio", lambda v: np.exp(v.std())), rms=("ln_ratio", lambda v: np.exp(ss.rms(v)))).reset_index()
    for lab, q in (("windy", B.region.isin(WINDY)), ("other", ~B.region.isin(WINDY))):
        I = I.merge(np.exp(B.loc[q].groupby(["cut", "function"]).ln_ratio.mean()).rename(f"bias_{lab}").reset_index())
    I.to_csv(OUT / "sf_inside.csv", index=False)
    print("\nemission, mg m-2 d-1, cut 10 um\n", b.pivot_table(index="function", columns=["obs", "region"], values="E").round(1).to_string())
    print(K.set_index(["obs", "region"])[["E", "E_lo", "E_hi"]].round(1).T.to_string())
    print("\ninside\n", I.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
