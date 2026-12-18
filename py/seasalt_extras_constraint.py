"""Sea-salt constraint without wind: in-situ MEC, fine-mode AOD, water, vertical share.

Uses the season table of seasalt_constraint_run.py plus
  Data/tables/aerocom_extra_regional_monthly.parquet   (py/ap3_extra_vars.py)
  Data/ATom/atom_profile_columns.parquet               (py/atom_marine.py)
  Data/POLDER_REMOTAP/Ocean/*2010*.nc                  (od550aer, od550lt1aer)

1. Leave-one-model-out: does a new predictor beat AE (and the other models' median)?
   Every comparison uses the SAME models for all predictors.
2. Sea-salt share from AE with the ATom relation, against the AeroCom relation.
3. Burden B_SS = f_SS(AE) * AOD_obs / MEC_SS(ATom) against each model, and the split
   ln(AOD_SS,m / AOD_SS^) = dB + dMEC.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ae_pair as ap
import xarray as xr

import atom_marine as am
import fire_constraint_check as fcc
import PPE_set as cfg
import regions as reg
import seasalt_constraint_run as sc

ROOT, OUT = am.ROOT, am.OUT
REGIONS = sc.REGIONS


def extras():
    # e = pd.read_parquet(ROOT / "Data/tables/aerocom_extra_regional_monthly.parquet")  # [2026-12-17, old] IFS sea salt at 80 % RH
    e = fcc.ifs_dry.to_dry(pd.read_parquet(ROOT / "Data/tables/aerocom_extra_regional_monthly.parquet"))
    e["month"] = pd.to_datetime(e.time).dt.month
    e = pd.concat([e.loc[(e.region == r) & e.month.isin(reg.REGIONS[r]["season_months"])] for r in REGIONS])
    return e.groupby(["model", "region"]).mean(numeric_only=True).drop(columns="month").reset_index()


def remotap():
    """Fine-mode fraction (Dp or Rp definition of the product: od550lt1aer) per box, 2010."""
    rows = []
    for m in range(1, 13):
        with xr.open_dataset(ROOT / f"Data/POLDER_REMOTAP/Ocean/PARASOL_POLDER_SRON_Ocean_2010{m:02d}.nc", decode_times=False) as d:
            lat, lon = d.latitude.values, d.longitude.values % 360
            a, f = d.od550aer.values, d.od550lt1aer.values
        ok = np.isfinite(a) & np.isfinite(f) & (a > 0) & (f >= 0) & (a < 10)
        for r in REGIONS:
            if m in reg.REGIONS[r]["season_months"]:
                k = ok & reg.points_in_region(lon, lat, r)
                if k.sum():
                    rows.append(dict(region=r, month=m, n=int(k.sum()), AOD=a[k].mean(), FMF=f[k].sum() / a[k].sum(),
                                     over1=float((f[k] > a[k]).mean())))
    t = pd.DataFrame(rows)
    return t.groupby("region").agg(n=("n", "sum"), AOD=("AOD", "mean"), FMF=("FMF", "mean"), over1=("over1", "max")).reindex(REGIONS)


def loo_err(X, y):
    """Leave-one-out prediction errors; X None = median of the others."""
    n, e = len(y), []
    for i in range(n):
        k = np.arange(n) != i
        if X is None:
            e.append(np.median(y[k]) - y[i])
        else:
            A = np.column_stack([np.ones(k.sum()), X[k]])
            c = np.linalg.lstsq(A, y[k], rcond=None)[0]
            e.append(c[0] + X[i] @ c[1:] - y[i])
    return np.array(e)


def loo_table(a):
    tests = [("f_SS", False, ["AE", "FMF"]), ("f_SS", False, ["AE", "f_H2O"]),
             ("MEC_SS", True, ["AE", "FMF"]), ("MEC_SS", True, ["AE", "f_H2O"]), ("MEC_SS", True, ["AE", "FMF_SS"]),
             ("tau", True, ["precip_x", "ssfrac_ft"]), ("tau", True, ["precip_x", "lnH"])]
    rows = []
    for y, log, P in tests:
        for r, g in a.groupby("region"):
            d = g[[y] + P].replace([np.inf, -np.inf], np.nan).dropna()
            if len(d) < 6:
                continue
            yy = np.log(d[y].values) if log else d[y].values
            combos = {"prior": None, P[0]: d[[P[0]]].values, P[1]: d[[P[1]]].values}
            if len(d) >= 9:
                combos["both"] = d[P].values
            row = dict(target=("ln " if log else "") + y, p1=P[0], p2=P[1], region=r, n=len(d))
            for k, X in combos.items():
                row[{P[0]: "rmse_p1", P[1]: "rmse_p2"}.get(k, "rmse_" + k)] = np.sqrt(np.mean(loo_err(X, yy) ** 2))
            for c, t in zip(P, ("r_p1", "r_p2")):
                row[t] = np.corrcoef(d[c], yy)[0, 1]
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    S = sc.season_frame(fcc.load_monthly(REGIONS))
    O = sc.obs_season(pd.read_parquet(cfg.REGIONAL_DIR / "obs_monthly.parquet"))
    a = S.loc[S.ppe_id == "AeroCom"].merge(extras(), on=["model", "region"], how="left")
    a["FMF"] = (a.od550lt1aer / a.od550aer).where(lambda v: v.between(0, 1))
    a["FMF_SS"] = (a.od550lt1ss / a.od550ss).where(lambda v: v.between(0, 1))
    a["f_H2O"] = (a.od550aerh2o / a.od550aer).where(lambda v: v.between(0, 1))
    a["lnH"] = np.log(a.loadss / a.sconcss)
    a.to_csv(OUT / "ss_extras_aerocom.csv", index=False)

    L = loo_table(a)
    L.to_csv(OUT / "ss_extras_loo.csv", index=False)
    pd.set_option("display.width", 230, "display.max_columns", 40)
    print("LOO RMSE, mean over boxes (same models within a row)")
    print(L.groupby(["target", "p1", "p2"], sort=False)[["n", "rmse_prior", "rmse_p1", "rmse_p2", "rmse_both", "r_p1", "r_p2"]].mean().round(3).to_string())

    R = remotap()
    print("\nPOLDER-REMOTAP ocean 2010\n", R.round(3).to_string())
    print("\nAeroCom medians\n", a.groupby("region")[["AE", "FMF", "FMF_SS", "f_H2O", "ssfrac_ft", "f_SS", "MEC_SS", "tau"]].median().round(3).to_string())

    # ATom relation and MEC
    P = pd.read_parquet(ROOT / "Data/ATom/atom_profile_columns.parquet")
    sh = am.group(P, "SH ocean 62-8S")
    # ae = -np.log(sh.AOD / sh.AOD870) / np.log(550 / 870)  # [2026-12-16, old]
    ae = ap.atom(sh)
    t = sc.fit(ae, sh.AOD_SS / sh.AOD)
    resid = (sh.AOD_SS / sh.AOD) - (t["intercept"] + t["slope"] * ae)
    mec, mlo, mhi = am.boot(sh, "AOD_SS", "B_SS")
    H = sh.B_SS.sum() / (sh.sconc.sum() * 1e-6)
    print(f"\nATom f_SS = {t['intercept']:.3f} {t['slope']:+.3f} AE, r={t['r']:.2f}, n={t['n']}, residual sd {resid.std():.3f}")
    print(f"ATom MEC_SS = {mec:.2f} [{mlo:.2f}, {mhi:.2f}] m2/g;  B_SS / c(0-1 km) = {H:.0f} m; AeroCom loadss/sconcss median {np.exp(a.lnH.median()):.0f} m")

    rows = []
    for r in REGIONS:
        g = a.loc[a.region == r]
        mf = sc.fit(g.AE, g.f_SS)
        for pid, ob in O.loc[O.region == r].groupby("ppe_id"):
            ob = ob.iloc[0]
            fa = np.clip(t["intercept"] + t["slope"] * ob.AE, 0.02, 1)
            fm = np.clip(mf["intercept"] + mf["slope"] * ob.AE, 0.02, 1)
            m = S.loc[(S.region == r) & (S.ppe_id == pid)]
            B, bm = fa * ob.AOD / mec * 1e3, m.loadss * 1e6
            k = np.log(m.AOD_SS / (fa * ob.AOD))
            rows.append(dict(region=r, set=pid, obs=ob.obs, AOD=ob.AOD, AE=ob.AE, f_ATom=fa, f_AeroCom=fm,
                             B_hat=B, B_lo=fa * ob.AOD / mhi * 1e3, B_hi=fa * ob.AOD / mlo * 1e3, B_model=bm.median(),
                             B_p16=bm.quantile(.16), B_p84=bm.quantile(.84), dlnAOD_SS=k.median(),
                             dlnB=np.log(bm / B).median(), dlnMEC=np.log(m.MEC_SS / mec).median(),
                             MEC_model=m.MEC_SS.median(), MEC_dry_model=(m.od550ss / m.loadss / 1e3).median()))
    C = pd.DataFrame(rows)
    C.to_csv(OUT / "ss_atom_burden.csv", index=False)
    print("\nBurden (mg m-2) with the ATom MEC and share relation; dln = ln(model / constrained), medians")
    print(C.round(2).to_string(index=False))

    # figure SC10
    fig, ax = plt.subplots(1, 3, figsize=(21, 5.4), constrained_layout=True)
    col = dict(zip(REGIONS, plt.cm.tab10.colors))
    for r in REGIONS:
        g = a.loc[a.region == r]
        ax[0].scatter(g.AE, g.f_SS, s=22, color=col[r], label=r)
        ax[1].scatter(g.FMF, g.f_SS, s=22, color=col[r])
        if r in R.index and np.isfinite(R.loc[r, "FMF"]):
            ax[1].axvline(R.loc[r, "FMF"], color=col[r], ls=":", lw=1.2)
    ax[0].scatter(ae, sh.AOD_SS / sh.AOD, s=9, color="0.6", zorder=0, label="ATom profiles")
    xx = np.linspace(-0.2, 1.8, 10)
    ax[0].plot(xx, t["intercept"] + t["slope"] * xx, color="0.3", lw=1.5, label="ATom fit")
    ax[0].set(xlabel=f"AE ({ap.PAIR} nm)", ylabel="AOD$_{SS}$ / AOD", title="(a) share against AE", ylim=(0, 1.05))
    ax[0].legend(fontsize=7, frameon=False)
    ax[1].set(xlabel="fine-mode fraction of AOD$_{550}$", ylabel="AOD$_{SS}$ / AOD", ylim=(0, 1.05),
              title="(b) share against fine-mode fraction (dotted: POLDER-REMOTAP 2010)")
    sets = list(C["set"].unique())
    for i, s in enumerate(sets):
        g = C.loc[C["set"] == s].set_index("region").reindex(REGIONS)
        x = np.arange(len(REGIONS)) + (i - len(sets) / 2 + .5) * 0.2
        ax[2].errorbar(x, g.B_model, yerr=[g.B_model - g.B_p16, g.B_p84 - g.B_model], fmt="o", ms=5, label=f"{s} (16–84 %)")
        ax[2].errorbar(x, g.B_hat, yerr=[g.B_hat - g.B_lo, g.B_hi - g.B_hat], fmt="_", ms=14, color="k",
                       label="constrained (obs AOD, AE; ATom MEC)" if i == 0 else None)
    ax[2].set_xticks(range(len(REGIONS)), REGIONS, fontsize=8)
    ax[2].set(ylabel="sea-salt burden [mg m⁻²]", title="(c) burden: models against AOD × share / MEC$_{ATom}$", yscale="log")
    ax[2].legend(fontsize=7, frameon=False)
    fig.suptitle("SC10  Sea-salt constraint without wind")
    fig.savefig(OUT / "SC10_constraint_without_wind.png", dpi=150)


if __name__ == "__main__":
    main()
