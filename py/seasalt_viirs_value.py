"""Does VIIRS add anything to the sea-salt burden beside POLDER?  [2026-12-17]

VIIRS gives AOD over the six boxes in 2024-25 (mean of three instruments, one algorithm, counted as one estimate); it does not exist for 2010. The share of sea
salt uses its AE at 550-865 nm, or the AE of SPEXone for an AOD-only use. Estimates are combined as in seasalt_burden_only.combined().
value()     width of the 90 % range and the burden itself for every combination; shift of the mean when VIIRS is added.
hidden()    AeroCom model as truth. Error of the share relation: the true leave-one-out error of that model. Each estimate gets its own AOD and AE error and the
            scatter seen between the estimates; MEC error: ATom sampling and transfer. Coverage and error with and without VIIRS.
Out: figure/seasalt_constraint/viirs_value_{ranges,hidden,aod}.csv      Run: PYTHONPATH=py:. python py/seasalt_viirs_value.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ae_pair as ap
import seasalt_burden_only as bo
import seasalt_constraint_run as sc
import seasalt_drywet as dw
import seasalt_sensitivity as ss

OUT, SIX = ss.OUT, ss.SIX
COMBOS = {"POLDER": ["POLDER"], "POLDER + VIIRS": ["POLDER", "VIIRS"], "SPEXone": ["SPEXone"], "SPEXone + VIIRS": ["SPEXone", "VIIRS"], "VIIRS": ["VIIRS"],
          "POLDER + SPEXone + ships": ["POLDER", "SPEXone", "ships"], "all four": ["POLDER", "SPEXone", "ships", "VIIRS"]}


def value(S, O, T, P) -> pd.DataFrame:
    rows = []
    for lab, use in COMBOS.items():
        C, bud = bo.combined(S, O, T, P, use)
        b = bud.pivot(index="region", columns="term", values="sd")
        for c in C.itertuples():
            rows.append(dict(estimate=lab, region=c.region, B=c.B, sd=c.sd, width90=c.hi90 / c.lo90, between=c.between, sd_obs=b.loc[c.region, "observations (AOD, AE, years)"],
                             sd_share=b.loc[c.region, "share relation"], sd_MEC=np.hypot(b.loc[c.region, "MEC, ATom sampling"], b.loc[c.region, "MEC, other region"])))
    return pd.DataFrame(rows)


def hidden(S, R, n=4000) -> pd.DataFrame:
    rng, rows = np.random.default_rng(8), []
    a = S.loc[S.ppe_id == "AeroCom"]
    btw = R.loc[R.estimate == "all four"].set_index("region").between
    V = R.set_index(["estimate", "region"])
    for r in SIX:
        g = a.loc[a.region == r].dropna(subset=["AE", "f_SS"])
        pred = g.f_SS + dw.loo_line(g, ["AE"], "f_SS")
        ef = np.log(pred.clip(.02, 1) / g.f_SS).to_numpy()
        single = {k: V.loc[(k, r), "sd_obs"] for k in ("POLDER", "SPEXone", "VIIRS")}
        z = {k: rng.normal(0, np.hypot(s, btw[r]), (len(ef), n)) for k, s in single.items()}
        m = rng.normal(0, V.loc[("VIIRS", r), "sd_MEC"], (len(ef), n))
        for lab in ("POLDER", "SPEXone", "VIIRS", "POLDER + VIIRS", "SPEXone + VIIRS"):
            ks = lab.split(" + ")
            w = np.array([1 / (single[k]**2 + btw[r]**2) for k in ks])
            e = sum(wi * z[k] for wi, k in zip(w, ks)) / w.sum() + ef[:, None] - m
            sd = np.sqrt(1 / w.sum() + V.loc[("VIIRS", r), "sd_share"]**2 + V.loc[("VIIRS", r), "sd_MEC"]**2)
            rows.append(dict(estimate=lab, region=r, models=len(ef), err=np.sqrt((e**2).mean()), sd=sd, in68=(np.abs(e) < sd).mean(), in90=(np.abs(e) < 1.645 * sd).mean()))
    return pd.DataFrame(rows)


def aod(O) -> pd.DataFrame:
    """Corrected AOD per box, and the burden from the AOD of VIIRS with the AE of SPEXone."""
    v = pd.read_csv(OUT / "burden_viirs.csv").groupby("region")[["AOD_raw", "AOD", "AE", "f"]].mean().add_prefix("VIIRS_")
    o = O.pivot(index="region", columns="obs", values=["AODc", "AEc"])
    o.columns = [f"{b}_{a}" for a, b in o.columns]
    return o.join(v).loc[SIX].reset_index()


def main():
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    S = ss.clean(ss.season_frame(ss.monthly()))
    O1, T = ss.obs_monthly()
    O = O1.loc[[ss.in_season(r, m) for r, m in zip(O1.region, O1.month)]].groupby(["region", "obs"])[["AODc", "AEc"]].mean().reset_index()
    P = pd.read_parquet(ss.ROOT / "Data/ATom/atom_profile_columns.parquet")
    R = value(S, O, T, P)
    H, A = hidden(S, R), aod(O)
    A["f_SPEXoneAE"] = [float(ss.share(sc.train(S.loc[(S.region == r) & (S.ppe_id == "AeroCom")]), x)) for r, x in zip(A.region, A.SPEXone_AEc)]
    A["B_VIIRS_AODonly"] = A.f_SPEXoneAE * A.VIIRS_AOD / R.set_index(["estimate", "region"]).loc["VIIRS"].index.map(lambda _: 2.131).to_numpy() * 1e3
    for n, d in (("ranges", R), ("hidden", H), ("aod", A)):
        d.to_csv(OUT / f"viirs_value_{n}.csv", index=False)
    print(R.pivot(index="estimate", columns="region", values="width90").reindex(COMBOS).round(2).to_string(), "\n", R.pivot(index="estimate", columns="region", values="B").reindex(COMBOS).round(1).to_string())
    print(R.pivot(index="estimate", columns="region", values="sd_obs").reindex(COMBOS).round(3).to_string())
    print(H.groupby("estimate", sort=False).agg(err=("err", lambda v: np.exp(ss.rms(v))), sd=("sd", "mean"), in68=("in68", "mean"), in90=("in90", "mean")).round(3).to_string())
    print(A.round(3).to_string())


if __name__ == "__main__":
    main()
