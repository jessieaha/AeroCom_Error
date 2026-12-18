"""Final step of docs/SEASALT_CONSTRAINT_PLAN.md (section 8, 2026-12-15).

1. ATom-aligned boxes (flight corridors, campaign months): in-situ MEC_SS, share and AE
   against the same box means of AeroCom and the ECHAM PPEs.
2. Sea-salt chain with the ATom MEC: AOD_SS, burden, emission and their errors per model,
   with satellite AOD as given and after the sun-photometer correction (obs_aod_check.py).
3. Wind: spread of the ECHAM ocean wind stress, emission against CCMP <U^3.41> from month to
   month, and the emission per unit <U^3.41> (source-function efficiency).
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ae_pair as ap

import atom_marine as am
import fire_constraint_check as fcc
import obs_harmonized as oh
import obs_aod_check as oac
import PPE_set as cfg
import regions as reg
import seasalt_constraint_run as sc

ROOT, OUT = am.ROOT, am.OUT
BOXES = ["ATOM_PAC_S", "ATOM_PAC_N", "ATOM_ATL_S", "ATOM_ATL_N"]
POLY = ROOT / "Data/cache/dashboard/polygons"
RNG = np.random.default_rng(1)


# [2026-12-15] ln error of using the corridor MEC in another box, from the perfect-model test
# (robust sd over AeroCom models and six boxes, seasalt_sensitivity.py V1)
# S_TRANSFER = 0.14  # [2026-12-16, old] one value; the OSSE (seasalt_exact_osse.py) showed that the 16-84 % range then
#                      held the true burden in only 41 % of the cases in the windy boxes (69 % in the others)
# [2026-12-16] calibrated on AeroCom truths so that 16-84 % holds 68 % and 5-95 % holds 90 %
S_TRANSFER = {r: 0.34 if r in ("SAO_SOND", "SPO_DJF", "SIO_DJF") else 0.14 for r in sc.REGIONS}
CORR = ("as given", "AOD corrected", "AOD and AE corrected")


def ae(a, b, l2):
    return -np.log(a / b) / np.log(550 / l2)


def atom_boxes():
    P = pd.read_parquet(ROOT / "Data/ATom/atom_profile_columns.parquet")
    P = P.loc[P.full & P.ocean]
    rows, mods = [], []
    for b in BOXES:
        spec = json.loads((POLY / f"{b}.json").read_text())
        g = P.loc[reg.ring_contains(P.lon.values, P.lat.values, spec["ring"])]
        r = dict(box=b, n=len(g), days=g.date.nunique(), AOD=g.AOD.mean(), AE=ap.atom(g[["AOD440", "AOD", "AOD870"]].sum()), RH=g.RH_ss.median())
        for k in ("MEC_SS", "MEC_SS_dry", "f_SS", "f_H2O", "growth_SS", "ssfrac_ft"):
            r[k], r[k + "_lo"], r[k + "_hi"] = am.boot(g, *am.RATIOS[k])
        rows.append(r)
        # m = pd.read_parquet(POLY / f"{b}_monthly.parquet")  # [2026-12-17, old] IFS sea salt at 80 % RH
        m = fcc.ifs_dry.to_dry(pd.read_parquet(POLY / f"{b}_monthly.parquet"))
        m = m.loc[pd.to_datetime(m.time).dt.month.isin(spec["season_months"])]
        cols = [c for c in ("od550aer", "od550ss", "loadss", "od440aer", "od865aer", "od870aer", "emiss", "ANG_440nm_670nm_f", "ANG_550nm_865nm_f") if c in m]
        s = m.groupby(["ppe_id", "model"])[cols].mean().reset_index()
        # a865, a870 = ae(s.od550aer, s.od865aer, 865), ae(s.od550aer, s.od870aer, 870)  # [2026-12-16, old]
        # s["AE"] = a865.where(np.isfinite(a865), a870)
        s["AE"] = ap.model(s)
        s.loc[~s.AE.between(-0.5, 2.5), "AE"] = np.nan
        s["MEC"] = s.od550ss / s.loadss / 1e3
        s["f_SS"] = s.od550ss / s.od550aer
        s.loc[(s.ppe_id == "AeroCom") & (s.f_SS < 0.1), ["MEC", "f_SS"]] = np.nan
        mods.append(s.assign(box=b))
    A, M = pd.DataFrame(rows), pd.concat(mods, ignore_index=True)
    q = M.groupby(["box", "ppe_id"])[["MEC", "AE", "od550aer"]].quantile([.16, .5, .84]).unstack()
    A.to_csv(OUT / "atom_boxes.csv", index=False)
    M.to_csv(OUT / "atom_boxes_models.csv", index=False)
    print("ATom per flight-corridor box\n", A.round(3).T.to_string())
    print("\nmodels in the same boxes and months (MEC ambient for AeroCom, dry for the PPEs)\n", q.round(2).to_string())
    rel = {b: sc.fit(M.loc[(M.box == b) & (M.ppe_id == "AeroCom"), "AE"], M.loc[(M.box == b) & (M.ppe_id == "AeroCom"), "f_SS"]) for b in BOXES}
    print("\nAeroCom f_SS ~ AE in the boxes:", {b: (round(v["slope"], 2), round(v["r"], 2), v["n"]) for b, v in rel.items()})
    return A, M, P


def chain(P):
    S = sc.season_frame(fcc.load_monthly(sc.REGIONS))
    # O = sc.obs_season(pd.read_parquet(cfg.REGIONAL_DIR / "obs_monthly.parquet"))  # [2026-12-16, old] raw regional means
    O = oh.harmonize(sc.obs_season(pd.read_parquet(cfg.REGIONAL_DIR / "obs_monthly.parquet")))  # [2026-12-16] harmonized by default
    sh = am.group(P, "SH ocean 62-8S")
    mec, lo, hi = am.boot(sh, "AOD_SS", "B_SS")
    T = pd.read_csv(OUT / "obs_aod_summary.csv").set_index(["sat", "sample"])
    L = sc.loo(S)
    s_tau = L.groupby("region").tau.apply(lambda v: np.sqrt(np.nanmean(v**2)))
    # s_f = 0.07  # [2026-12-16, old]
    s_f = ap.s_f()                                  # LOO RMSE of f_SS ~ AE (ss_extras_loo.csv)
    rows, att = [], []
    # for corr in ("as given", "photometer-corrected"):  # [2026-12-15, old] AOD only
    for corr in CORR:
        Oc = O.copy()
        if corr != "as given":
            Oc["AOD"] = O.AOD / O.obs.map(lambda s: T.loc[(s, "south of 5S, all"), "ratio"])
        if corr == CORR[2]:                     # AE sets the share: same matches, median AE bias removed
            Oc["AE"] = O.AE - O.obs.map(lambda s: T.loc[(s, "south of 5S, all"), "ae_bias"])
        A = sc.attribution(S, Oc, mec_obs=mec)
        A["obs_aod"] = corr
        # attribution() returns dE = model E against E^; burden error follows from B = E tau
        A["dB"] = A.dE + A.dtau
        att.append(A)
        for (r, pid), g in A.groupby(["region", "ppe_id"]):
            x = g.iloc[0]
            n = 20000
            rr = T.loc[(x.obs, "south of 5S, all")]
            s_a = (np.log(rr.ratio_hi) - np.log(rr.ratio_lo)) / 3.92 if corr != "as given" else 0.0
            aod = x.AOD_obs * np.exp(RNG.normal(0, s_a, n))
            s_ae = ap.slope() * (rr.ae_bias_hi - rr.ae_bias_lo) / 3.92 if corr == CORR[2] else 0.0   # x slope of f_SS ~ AE
            # f = np.clip(x.f_hat + RNG.normal(0, s_f, n), 0.02, 1)  # [2026-12-15, old]
            f = np.clip(x.f_hat + RNG.normal(0, np.hypot(s_f, s_ae), n), 0.02, 1)
            # m = np.exp(RNG.normal(np.log(mec), (np.log(hi) - np.log(lo)) / 3.92, n))  # [2026-12-15, old] sampling error only
            m = np.exp(RNG.normal(np.log(mec), np.hypot((np.log(hi) - np.log(lo)) / 3.92, S_TRANSFER[r]), n))
            B = f * aod / m * 1e3
            E = B / (x.tau_hat * np.exp(RNG.normal(0, s_tau[r], n)))
            mod = S.loc[(S.region == r) & (S.ppe_id == pid)]
            d = dict(region=r, set=pid, obs=x.obs, obs_aod=corr, AOD=x.AOD_obs, AE=x.AE_obs, f=x.f_hat, AOD_SS=x.AOD_SS_hat,
                     tau=x.tau_hat, MEC=mec)
            for k, v in (("B", B), ("E", E)):
                d[k], d[k + "_lo"], d[k + "_hi"] = np.nanpercentile(v, [50, 16, 84])
            for k, v in (("Bm", mod.loadss * 1e6), ("Em", mod.E * 86400e6)):
                d[k], d[k + "_lo"], d[k + "_hi"] = v.quantile(.5), v.quantile(.16), v.quantile(.84)
            for k in ("dAOD_SS", "dMEC", "dB", "dtau", "dE"):
                d[k] = g[k].median()
            rows.append(d)
    C, A = pd.DataFrame(rows), pd.concat(att, ignore_index=True)
    C.to_csv(OUT / "ss_final_chain.csv", index=False)
    A.to_csv(OUT / "ss_attribution_atom.csv", index=False)
    print(f"\nChain with ATom MEC {mec:.2f} [{lo:.2f}, {hi:.2f}]; B mg m-2, E mg m-2 d-1, tau d; ln errors are model / constrained (median)")
    print("LOO ln-RMSE of tau per box", s_tau.round(2).to_dict())
    print(C.round(2).to_string(index=False))
    return S, C


def ships(S, P):
    """Burden from ship photometers alone: AOD and AE of the MAN days in the box and season (2004-2026)."""
    sh = am.group(P, "SH ocean 62-8S")
    mec, lo, hi = am.boot(sh, "AOD_SS", "B_SS")
    M = oac.man().dropna(subset=["aod", "ae", "lat", "lon"])
    M = M.loc[M.aod > 0]
    rows = []
    for r in sc.REGIONS:
        g = M.loc[reg.points_in_region(M.lon.values, M.lat.values, r) & M.date.dt.month.isin(reg.REGIONS[r]["season_months"])]
        a = S.loc[(S.region == r) & (S.ppe_id == "AeroCom")]
        h = sc.train(a)["fss"]
        u, B = g.name.unique(), []
        idx = {c: np.flatnonzero(g.name.values == c) for c in u}
        for _ in range(4000):
            k = np.concatenate([idx[c] for c in RNG.choice(u, len(u))])
            f = np.clip(h["intercept"] + h["slope"] * np.median(g.ae.values[k]) + RNG.normal(0, ap.s_f()), 0.02, 1)
            # B.append(f * g.aod.values[k].mean() / np.exp(RNG.normal(np.log(mec), (np.log(hi) - np.log(lo)) / 3.92)) * 1e3)  # [2026-12-15, old]
            B.append(f * g.aod.values[k].mean() / np.exp(RNG.normal(np.log(mec), np.hypot((np.log(hi) - np.log(lo)) / 3.92, S_TRANSFER[r]))) * 1e3)
        rows.append(dict(region=r, days=len(g), cruises=len(u), AOD=g.aod.mean(), AE=g.ae.median(),
                         f=h["intercept"] + h["slope"] * g.ae.median(), B=np.median(B), B_lo=np.percentile(B, 16), B_hi=np.percentile(B, 84)))
    H = pd.DataFrame(rows)
    H.to_csv(OUT / "ss_ship_burden.csv", index=False)
    print("\nShips only (MAN AOD and AE, ATom MEC), same boxes and seasons, all years\n", H.round(3).to_string(index=False))
    return H


def wind(S, C):
    U = pd.read_parquet(cfg.REGIONAL_DIR / "ccmp_regional_monthly.parquet")
    m = fcc.load_monthly(sc.REGIONS)
    m["year"] = pd.to_datetime(m.time).dt.year
    m = m.merge(U[["region", "year", "month", "U1", "U341"]], on=["region", "year", "month"], how="left")
    m["Emg"] = m.emiss * 86400e6
    # unit failures in the AeroCom emission files are removed by the same tau check as the chain
    ok = S.loc[S.E.notna(), ["ppe_id", "model", "region"]].drop_duplicates()
    m = m.merge(ok, on=["ppe_id", "model", "region"])
    p = m.loc[m.ppe_id == "pd2024"].groupby(["region", "model"])[["stress_water", "Emg"]].mean()
    cv = p.groupby("region").std() / p.groupby("region").mean()
    print("\nECHAM pd2024, spread between members / mean\n", cv.round(3).to_string())
    rows = []
    for (pid, mod), g in m.loc[(m.Emg > 0) & (m.U341 > 0)].groupby(["ppe_id", "model"]):
        x, y = np.log(g.U341), np.log(g.Emg)
        if len(g) < 24:
            continue
        # within-box month-to-month: remove each box mean
        xd, yd = x - x.groupby(g.region).transform("mean"), y - y.groupby(g.region).transform("mean")
        rows.append(dict(set=pid, model=mod, n=len(g), r_all=np.corrcoef(x, y)[0, 1], slope_all=np.polyfit(x, y, 1)[0],
                         r_within=np.corrcoef(xd, yd)[0, 1], slope_within=np.polyfit(xd, yd, 1)[0],
                         eff=g.Emg.sum() / g.U341.sum()))
    W = pd.DataFrame(rows)
    W.to_csv(OUT / "ss_wind_models.csv", index=False)
    print("\nln E_SS against ln CCMP <U^3.41>, six boxes x 12 months, per model; eff = E / <U^3.41> (mg m-2 d-1 per (m/s)^3.41)")
    q = W.groupby("set")[["r_all", "slope_all", "r_within", "slope_within", "eff"]].quantile([.16, .5, .84]).unstack()
    print(q.round(4).to_string())
    print("ln-sd of efficiency:", W.groupby("set").eff.apply(lambda v: np.log(v).std()).round(2).to_dict())
    # constrained efficiency from the chain
    UU = pd.read_parquet(cfg.REGIONAL_DIR / "ccmp_regional_seasonal.parquet").set_index(["region", "period"])
    per = {"AeroCom": "2010", "pd2010": "2010", "pd2024": "2024-25", "icon2025": "2024-25_icon"}
    C["U341"] = [UU.loc[(r, per[s]), "U341"] for r, s in zip(C.region, C["set"])]
    C["eff"], C["eff_model"] = C.E / C.U341 * 1e3, C.Em / C.U341 * 1e3
    C.to_csv(OUT / "ss_final_chain.csv", index=False)
    e = C.loc[C["set"].isin(["AeroCom", "pd2024"])].pivot_table(index=["obs_aod", "obs"], columns="region", values="eff")
    print("\nconstrained emission efficiency (ug m-2 d-1 per (m/s)^3.41), one value per box\n", e.round(2).to_string())
    print("model median\n", C.pivot_table(index="set", columns="region", values="eff_model").round(2).to_string())
    return m, W, cv


def figure(A, M, C, W, cv, H):
    fig, ax = plt.subplots(1, 4, figsize=(25, 5.6), constrained_layout=True)
    for i, b in enumerate(BOXES):
        a = A.iloc[i]
        v = M.loc[(M.box == b) & (M.ppe_id == "AeroCom"), "MEC"].dropna()
        ax[0].scatter(np.full(len(v), i) + RNG.uniform(-.12, .12, len(v)), v, s=16, color="0.6")
        ax[0].errorbar(i + .25, a.MEC_SS, yerr=[[a.MEC_SS - a.MEC_SS_lo], [a.MEC_SS_hi - a.MEC_SS]], fmt="D", color="tab:orange")
    ax[0].set_xticks(range(4), [f"{b}\nn={n}" for b, n in zip(BOXES, A.n)], fontsize=8)
    ax[0].set(yscale="log", ylabel="ambient MEC$_{SS}$ [m² g⁻¹]", title="(a) flight-corridor boxes: AeroCom (grey), ATom (95 %)")
    g = C.loc[C["set"].isin(["AeroCom", "pd2024"])]
    x = np.arange(len(sc.REGIONS))
    for j, (o, c) in enumerate(((("POLDER", "as given"), "tab:purple"), (("SPEXone", "as given"), "tab:orange"),
                                (("POLDER", CORR[2]), "tab:purple"), (("SPEXone", CORR[2]), "tab:orange"))):
        h = g.loc[(g.obs == o[0]) & (g.obs_aod == o[1])].set_index("region").reindex(sc.REGIONS)
        ax[1].errorbar(x + (j - 1.5) * .18, h.B, yerr=[h.B - h.B_lo, h.B_hi - h.B], fmt="s" if j > 1 else "o", color=c,
                       mfc=c if j > 1 else "w", label=" ".join(o))
    ax[1].errorbar(x + .55, H.B, yerr=[H.B - H.B_lo, H.B_hi - H.B], fmt="D", color="k", label="ships only")
    h = C.loc[(C["set"] == "AeroCom") & (C.obs_aod == "as given")].set_index("region").reindex(sc.REGIONS)
    ax[1].vlines(x + .42, h.Bm_lo, h.Bm_hi, color="0.5", lw=5, alpha=.5, label="AeroCom 16–84 %")
    ax[1].set_xticks(x, sc.REGIONS, fontsize=8, rotation=15)
    ax[1].set(ylabel="sea-salt burden [mg m⁻²]", title="(b) constrained burden", ylim=(0, None))
    ax[1].legend(fontsize=7, frameon=False)
    k = C.loc[C.obs_aod == CORR[2]]
    off = 0
    for pid in ("AeroCom", "pd2010", "pd2024", "icon2025"):
        h = k.loc[k["set"] == pid]
        for q, col in zip(("dMEC", "dtau", "dE"), ("tab:blue", "tab:green", "tab:red")):
            ax[2].bar(off, h[q].median(), color=col, label=q[1:] if pid == "AeroCom" else None)
            ax[2].plot([off] * len(h), h[q], "k.", ms=4)
            off += 1
        off += 1
    ax[2].set_xticks([1, 5, 9, 13], ["AeroCom", "pd2010", "pd2024", "icon2025"])
    ax[2].axhline(0, color="k", lw=.6)
    ax[2].set(ylabel="ln(model / constrained), median member", title="(c) where the sea-salt AOD error sits (dots: boxes)")
    ax[2].legend(fontsize=8, frameon=False)
    ax[3].bar(np.arange(len(cv)) - .2, cv.stress_water * 100, .4, label="ocean wind stress")
    ax[3].bar(np.arange(len(cv)) + .2, cv.Emg * 100, .4, label="sea-salt emission")
    ax[3].set_xticks(range(len(cv)), cv.index, fontsize=8, rotation=15)
    ax[3].set(yscale="log", ylabel="spread between members [%]", title="(d) ECHAM pd2024: wind does not separate members")
    ax[3].legend(fontsize=8, frameon=False)
    fig.suptitle("SC11  Sea-salt constraint: aligned boxes, constrained burden, error split and wind")
    fig.savefig(OUT / "SC11_final.png", dpi=150)


def main():
    pd.set_option("display.width", 260, "display.max_columns", 60)
    A, M, P = atom_boxes()
    S, C = chain(P)
    H = ships(S, P)
    m, W, cv = wind(S, C)
    figure(A, M, C, W, cv, H)


if __name__ == "__main__":
    main()
