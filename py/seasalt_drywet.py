"""Sea-salt removal split into dry and wet, each with its own predictors.  [2026-12-17]

1/tau = k_dry + k_wet, rates per day = flux / burden (box and season means).
k_dry   reported dry flux; else total deposition - wet (EC-Earth3); else emission - wet (CAM5-ATRAS, CAM5.3-Oslo, ECHAM6.3-HAM,
        -SALSA: deposition balances emission within a few per cent in all models that report both). INCA is left out: its dry and wet
        files add up to a fifth of its own total deposition. EMEP is in other units.
Candidate predictors
  dry   AE 440-550; RH at 2 m; surface concentration / burden (1 / depth of the salt layer); free-tropospheric share; ln MEC
  wet   rain of the model
tests() gives the correlation over models per box and the leave-one-model-out error of the rate, always against the mean of the other
models on the same models. lifetimes() puts the parts together. osse() replaces the lifetime step of the chain.
Out: figure/seasalt_constraint/drywet_{table,tests,lifetime,osse,ensembles,applied}.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import atom_marine as am
import figure_book as fb
import seasalt_constraint_run as sc
import seasalt_lifetime_predictor as lp
import seasalt_sensitivity as ss

OUT, SIX, WINDY, ROOT = ss.OUT, ss.SIX, ss.WINDY, ss.ROOT


def season_mean(t, cols):
    t = t.assign(month=pd.to_datetime(t.time).dt.month)
    k = [m in ss.reg.REGIONS[r]["season_months"] if r in SIX else False for r, m in zip(t.region, t.month)]
    return t.loc[k].groupby(["region", "model"])[cols].mean().reset_index()


def table() -> pd.DataFrame:
    """Season table of seasalt_lifetime_predictor.data() plus rates and predictors."""
    sc.ADD = list(dict.fromkeys(sc.ADD + ["dryso4", "wetso4", "depso4", "relhum_sfc"]))
    S = lp.data()
    rate = lambda c: S[c].abs() / S.loadss * 86400                                   # noqa: E731
    aer, inca = S.ppe_id.eq("AeroCom"), S.model.str.startswith("INCA")
    dep = rate("depss").where(lambda v: v < 50)
    bal = S.E / S.loadss * 86400
    kw = S.kw.mask(inca)
    S["k_wet"] = kw
    S["k_dry"], S["dry_source"] = S.kd.mask(inca), np.where(S.kd.notna() & ~inca, "reported", "")
    for lab, tot in (("total - wet", dep), ("emission - wet", bal)):
        use = S.k_dry.isna() & aer & ~inca & (tot - kw > 0)
        S.loc[use, "k_dry"], S.loc[use, "dry_source"] = (tot - kw)[use], lab
    x = season_mean(ss.fcc.ifs_dry.to_dry(pd.read_parquet(ROOT / "Data/tables/aerocom_extra_regional_monthly.parquet")), ["sconcss", "ssfrac_ft"])
    S = S.merge(x.assign(ppe_id="AeroCom"), on=["ppe_id", "region", "model"], how="left")
    rh = pd.read_csv(OUT / "met_boxes.csv")
    rh = rh.loc[rh["var"] == "rh2m"]
    S["RH"] = S.relhum_sfc.astype(float)
    for src, q in rh.loc[~rh.source.str.contains("ERA5|2024")].groupby("source"):
        v = q.set_index("region").value
        v = v[~v.index.duplicated()]
        k = aer.to_numpy() & S.model.str.startswith(src).to_numpy()
        S.loc[k, "RH"] = S.region[k].map(v)
    S["lnkd"], S["lnkw"] = np.log(S.k_dry), np.log(S.k_wet)
    S["ln_surf"] = np.log(S.sconcss.where(S.sconcss > 0) / S.loadss)                                      # 1 / depth of the salt layer, m-1
    S["ln_ft"] = np.log(S.ssfrac_ft)
    S["Fdry"], S["Fwet"] = S.k_dry * S.loadss * 1e6, S.k_wet * S.loadss * 1e6        # mg m-2 d-1
    S["lnFd"], S["lnFw"], S["lnB"] = np.log(S.Fdry), np.log(S.Fwet), np.log(S.loadss * 1e6)
    S["ln_pr"] = np.log(S.precip_x)
    return S


def loo_line(d, xs, y) -> np.ndarray:
    """Leave-one-out residuals of y ~ 1 + xs."""
    X, v, out = np.column_stack([np.ones(len(d))] + [d[c] for c in xs]), d[y].to_numpy(), np.full(len(d), np.nan)
    for i in range(len(d)):
        k = np.arange(len(d)) != i
        out[i] = X[i] @ np.linalg.lstsq(X[k], v[k], rcond=None)[0] - v[i]
    return out


TESTS = [("dry rate", "lnkd", "AE", ["AE"]), ("dry rate", "lnkd", "RH", ["RH"]), ("dry rate", "lnkd", "surface conc. / burden", ["ln_surf"]),
         ("dry rate", "lnkd", "free-trop. share", ["ln_ft"]), ("dry rate", "lnkd", "ln MEC", ["lnMEC"]), ("dry rate", "lnkd", "AE + RH", ["AE", "RH"]),
         ("dry rate", "lnkd", "AE + surface conc. / burden", ["AE", "ln_surf"]),
         ("dry flux", "lnFd", "AE", ["AE"]), ("dry flux", "lnFd", "burden", ["lnB"]), ("dry flux", "lnFd", "AE + burden", ["AE", "lnB"]),
         ("wet rate", "lnkw", "rain", ["ln_pr"]), ("wet flux", "lnFw", "rain", ["ln_pr"]), ("wet flux", "lnFw", "burden", ["lnB"]), ("wet flux", "lnFw", "rain + burden", ["ln_pr", "lnB"])]


def tests(S, drop="") -> pd.DataFrame:
    a = S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX)]
    if drop:
        a = a.loc[~a.model.str.contains(drop)]
    rows = []
    for target, y, lab, xs in TESTS:
        e, e0, rr, pp, n = [], [], [], [], []
        for r, g in a.groupby("region"):
            g = g.dropna(subset=[y, *xs])
            if len(g) < len(xs) + 4:
                continue
            e.append(loo_line(g, xs, y)), e0.append(loo_line(g, [], y)), n.append(len(g))
            s = fb.stats(g[xs[0]], g[y])
            rr.append(s["r"]), pp.append(s["p"])
        if n:
            rows.append(dict(target=target, predictor=lab, models=max(n), r_min=min(rr), r_med=np.median(rr), r_max=max(rr), boxes_p05=sum(p < .05 for p in pp),
                             err=np.exp(ss.rms(np.concatenate(e))), err_mean=np.exp(ss.rms(np.concatenate(e0)))))
    return pd.DataFrame(rows)


def predict(tr, choice, pr, ae, mec, mecs=None) -> np.ndarray:
    """Lifetime [d]. 'dry(AE) + wet(rain)': ln k_dry ~ AE, ln k_wet ~ ln rain; 'wet mean': geometric mean of k_wet."""
    if not choice.startswith("dry("):
        return lp.predict(tr, choice, pr, ae, mec, mecs)
    d = tr.dropna(subset=["lnkd", "AE"])
    kd = np.exp(np.polyval(np.polyfit(d.AE, d.lnkd, 1), ae))
    w = tr.dropna(subset=["lnkw", "ln_pr"])
    if "rain" in choice:
        kw = np.exp(np.polyval(np.polyfit(w.ln_pr, w.lnkw, 1), np.log(pr)))
    else:
        kw = np.exp(tr.lnkw.mean())
    return 1 / (kd + kw)


CHOICES = ["rain + AE (chain)", "model median", "dry(AE) + wet(rain)", "dry(AE) + wet mean"]


def lifetimes(S) -> pd.DataFrame:
    """Leave-one-out lifetime of every choice, on the models that have all inputs."""
    a = S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX)]
    rows = []
    for r, g in a.groupby("region"):
        for t in g.dropna(subset=["tau", "AE", "precip_x"]).itertuples():
            o = g.loc[g.model != t.model]
            for c in CHOICES:
                v = float(predict(o, c, np.array([t.precip_x]), np.array([t.AE]), np.array([t.MEC_SS]))[0])
                rows.append(dict(region=r, model=t.model, choice=c, e=np.log(v / t.tau)))
    return pd.DataFrame(rows)


def ensembles(S) -> pd.DataFrame:
    """Dry rate against AE inside ICON (the only ensemble with a dry flux); lifetime against AE in all three."""
    rows = []
    for p in ("pd2024", "icon2025", "pd2010"):
        for r, g in S.loc[(S.ppe_id == p) & S.region.isin(SIX)].groupby("region"):
            for y in ("lnkd", "lntau"):
                for x in ("AE", "RH", "lnMEC"):
                    q = g[[x, y]].dropna()
                    if len(q) > 20:
                        rows.append(dict(set=p, region=r, y=y, x=x, n=len(q), r=q[x].corr(q[y])))
    return pd.DataFrame(rows)


def applied(S, O) -> pd.DataFrame:
    rows = []
    for r in SIX:
        a = S.loc[(S.region == r) & (S.ppe_id == "AeroCom")]
        for o in O.loc[O.region == r].itertuples():
            rows.append(dict(region=r, obs=o.obs, **{c: float(predict(a, c, np.array([o.precip]), np.array([o.AEc]), np.array([2.13]))[0]) for c in CHOICES}))
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 230, "display.max_columns", 40, "display.max_rows", 200)
    S = table()
    a = S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX) & S.k_dry.notna()]
    a[["region", "model", "dry_source", "k_dry", "k_wet", "tau", "AE", "RH", "precip_x", "sconcss", "ssfrac_ft", "MEC_SS", "loadss"]].to_csv(OUT / "drywet_table.csv", index=False)
    print(a.groupby("dry_source").model.unique().to_dict())
    b = S.loc[(S.ppe_id == "AeroCom") & S.region.isin(SIX)]
    print("surface conc / burden -> layer depth [m]", np.exp(-b.ln_surf).groupby(b.model).mean().round(0).dropna().to_dict())
    P = pd.read_parquet(ROOT / "Data/ATom/atom_profile_columns.parquet")
    g = am.group(P, "SH ocean 62-8S")
    print("ATom: depth of the salt layer = burden / surface concentration", round(float(g.B_SS.sum() / g.sconc.sum()) * 1e6), "m if sconc is in ug m-3; mean sconc", round(float(g.sconc.mean()), 2), ", free-trop. share", round(float(g.B_SSft.sum() / g.B_SS.sum()), 3))
    T1 = pd.concat([tests(S).assign(sample="all"), tests(S, lp.NEW_IFS).assign(sample="without IFS CY45/46")])
    L = lifetimes(S)
    O1, T = ss.obs_monthly()
    O = O1.loc[[ss.in_season(r, m) for r, m in zip(O1.region, O1.month)]].groupby(["region", "obs"])[["AODc", "AEc", "precip"]].mean().reset_index()
    Q = L.assign(windy=np.where(L.region.isin(WINDY), "windy", "other")).groupby(["windy", "choice"], sort=False).agg(models=("model", "nunique"), err=("e", lambda v: np.exp(ss.rms(v)))).reset_index()
    E = ensembles(S)
    for n, d in (("tests", T1), ("lifetime", Q), ("osse", lp.summary(lp.osse(S, T, CHOICES, predict))), ("ensembles", E), ("applied", applied(S, O))):
        d.to_csv(OUT / f"drywet_{n}.csv", index=False)
        print(f"\n{n}\n", (d if n != "ensembles" else d.pivot_table(index=["set", "y", "x"], columns="region", values="r")).round(2).to_string())


if __name__ == "__main__":
    main()
