"""Page data of the 2026-12-17 additions: burden alone, VIIRS per satellite, dry IFS mass, dry / wet removal, SO4, smoke and salt.

Reads the CSVs of seasalt_burden_only, viirs_l2_check, seasalt_drywet, seasalt_so4 and smoke_salt_split; no calculation beyond medians.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ae_pair as ap
import ifs_dry
from seasalt_page_extra import SETS, WINDY, short

O = ap.OUT
HAM = ["pd2010", "pd2024", "icon2025"]


def burden(boxes) -> dict:
    c, m, b, q, o = (pd.read_csv(O / f"burden_{n}.csv") for n in ("combined", "models", "budget", "members", "osse"))
    R = pd.read_csv(O / "burden_ranges.csv").set_index(["region", "ppe_id"])
    c = c.set_index("region")
    est = [k for k in ("POLDER", "SPEXone", "VIIRS", "ships") if f"B_{k}" in c]
    box = [dict(name=n, windy=r in WINDY, est=[[k, c.loc[r, f"B_{k}"]] for k in est], B=c.loc[r, ["B", "lo68", "hi68", "lo90", "hi90"]].tolist(), cut=c.cut_ln[r],
                mod=[[SETS[s], *R.loc[(r, s), ["0.5", "0.16", "0.84"]], R.loc[(r, s), "below"]] for s in SETS]) for r, n in boxes.items()]
    d = m.dropna(subset=["dAOD", "df", "dMEC"])
    d = d.assign(w=d.region.isin(WINDY)).groupby(["w", "ppe_id", "region"])[["dAOD", "df", "dMEC"]].mean().groupby(["w", "ppe_id"]).mean()
    split = [[[SETS[s], d.loc[(w, s)].tolist()] for s in SETS] for w in (True, False)]
    bud = b.assign(w=b.region.isin(WINDY)).groupby(["w", "term"], sort=False).share.mean()
    return dict(box=box, split=split, budget=[[t, bud[(True, t)], bud[(False, t)]] for t in b.term.unique()], members=[[SETS[r.set], r.range, int(r.n), r.windy, r.six] for r in q.itertuples()],
                osse=[[r.boxes, SETS[r.set], int(r.truths), r.chain, r.median_model, r.in68, r.in90] for r in o.itertuples()])


def viirs(boxes) -> dict:
    s, p = pd.read_csv(O / "viirs_l2_stats.csv"), pd.read_csv(O / "viirs_l2_pairs.csv")
    k = ["n", "groups", "ref", "bias", "ratio", "ratio_lo", "ratio_hi", "ratio_median", "r", "ae_bias", "ae_bias_lo", "ae_bias_hi"]
    b = pd.read_csv(O / "burden_viirs.csv")
    return dict(rows=[[r.sat, r["sample"], *[None if pd.isna(r[x]) else float(r[x]) for x in k]] for _, r in s.iterrows()], pairs=p.to_numpy(object).tolist(),
                box=[[n, *[[float(b.loc[(b.region == r) & (b.sat == f), c].iloc[0]) for c in ("AOD_raw", "AOD", "f")] for f in b.sat.unique()]] for r, n in boxes.items()], sats=b.sat.unique().tolist())


def ifs(boxes) -> dict:
    m = pd.read_csv(O / "region_members.csv").query("set == 'AeroCom'")
    m = m.loc[m.region.isin(WINDY)]
    k = m.model.str.contains(ifs_dry.MODELS)
    med = m.loc[~k].groupby("region")[["MEC", "B", "E"]].median()
    f = ifs_dry.FACTOR
    rows = []
    for mod, g in m.loc[k].groupby("model"):
        g = g.set_index("region")
        v = lambda c: float(np.exp(np.log(g[c] / med[c]).mean()))                                   # noqa: E731
        mec = float(np.exp(np.log(g.MEC).mean()))
        rows.append([short(mod), mec / f, mec, v("B") * f, v("B"), v("E") * f, v("E"), float(g.tau.median())])
    g3 = [["CAMEO Table 3 as radius growth (used)", float(ifs_dry.ifs_mass_growth())], ["Factor given by Rémy et al.", ifs_dry.FACTOR_REMY], ["NaCl, constant κ = 1.28", float(ifs_dry.mass_growth(.8))], ["Sea salt, κ = 1.1", float(ifs_dry.mass_growth(.8, ifs_dry.KAPPA_SS, ifs_dry.RHO_SS))], ["CAMEO Table 3 read as a mass ratio (not used)", 1 / ifs_dry.TABLE3["sea salt"][0]]]
    return dict(rows=rows, med=float(np.exp(np.log(med.MEC).mean())), growth=g3)


def drywet() -> dict:
    t, o = pd.read_csv(O / "drywet_tests.csv"), pd.read_csv(O / "drywet_osse.csv")
    t = t.loc[~t.predictor.str.contains(r"\+ surface|AE \+ burden|rain \+ burden")]
    piv = t.set_index(["target", "predictor", "sample"])
    rows = [[a, b, *[[int(x.models), x.r_med, int(x.boxes_p05), x.err, x.err_mean] for x in (piv.loc[(a, b, s)] for s in ("all", "without IFS CY45/46"))]] for a, b in t[["target", "predictor"]].drop_duplicates().to_numpy()]
    e = o.pivot_table(index="choice", columns=["boxes", "set"], values="emission", sort=False)
    nm = {"rain + AE (chain)": "Rain and AE together (the chain)", "model median": "Median of the models", "dry(AE) + wet(rain)": "Dry from AE, wet from rain", "dry(AE) + wet mean": "Dry from AE, wet constant"}
    return dict(tests=rows, osse=[[nm[c], [e.loc[c, (b, s)] for b in ("windy", "other") for s in ("AeroCom", "pd2024", "icon2025")]] for c in e.index])


def so4(boxes) -> dict:
    s, l, q = (pd.read_csv(O / f"so4_{n}.csv") for n in ("shares", "leak", "scale"))
    s, l = s.set_index(["region", "ppe_id"]), l.set_index("region")
    q = q.loc[q.so4_ae == 1.7].set_index(["region", "set", "factor"]).dAODss
    return dict(rows=[[n, [[s.loc[(r, p), "f_SO4"], s.loc[(r, p), "b_SO4"]] for p in SETS], s.loc[(r, "AeroCom"), ["d_SO4", "dry_SS", "dry_SO4", "dry_both"]].tolist(), [l.r_resid_SO4[r], l.p[r]],
                       [q[(r, p, 2.0)] for p in ("AeroCom", "pd2024", "icon2025")]] for r, n in boxes.items()])


def smoke() -> dict:
    nm = {"SMOKE_SEA": "South-east Atlantic, 15–25°S, Aug–Oct", "SMOKE_SWA": "South-west Atlantic, 25–40°S, Aug–Sep"}
    P, L, A, Y = (pd.read_csv(O / f"smoke_{n}.csv") for n in ("points", "loo", "applied", "physical"))
    C = ["AE", "oms", "f_SS", "f_BB", "f_SO4"]
    out = []
    for r, n in nm.items():
        a = P.loc[(P.region == r) & (P.ppe_id == "AeroCom")].dropna(subset=["AE", "oms", "f_SS", "f_BB"])
        o = A.loc[A.region == r]
        out.append(dict(name=n, n=len(a), pts=[a[c].round(3).tolist() for c in C], model=a.model.map(short).tolist(),
                        med=[[SETS[p], *P.loc[(P.region == r) & (P.ppe_id == p), ["f_SS", "f_BB", "f_SO4"]].median().tolist()] for p in SETS],
                        loo=[[x.predictor, x.rms_s, x.rms_b] for x in L.loc[L.region == r].pivot(index="predictor", columns="target", values="rms").rename(columns=dict(f_SS="rms_s", f_BB="rms_b")).reindex(L.predictor.unique()).reset_index().itertuples()],
                        obs=[[x.obs, x.AOD, x.AE, x.oms] for x in o.drop_duplicates("obs").itertuples()],
                        app=[[x.obs, x.f_SS, x.f_SS_lo, x.f_SS_hi, x.f_BB, x.f_BB_lo, x.f_BB_hi] for x in o.loc[o.predictor == "AE + 1-SSA"].itertuples()],
                        phys=[[SETS[p], *Y.loc[(Y.region == r) & (Y.ppe_id == p) if "ppe_id" in Y else (Y.region == r) & (Y["set"] == p), ["oms_bb", "lo", "hi", "median BB", "known BB", "median SS", "known SS"]].iloc[0].tolist()] for p in SETS]))
    return out


def comp(boxes) -> dict:
    """Composition of AOD, error split in AOD units, sulfate tests, wet removal (seasalt_composition.py)."""
    m, g, j, b, w = (pd.read_csv(O / f"comp_{n}.csv") for n in ("median", "aod_split", "joint", "joint_burden", "wet"))
    P, K = ["SS", "SO4", "OA", "BC", "DU", "other"], ["MEC", "lifetime", "emission", "other aerosol"]
    mi = m.set_index(["region", "ppe_id"])
    box = []
    for r, n in boxes.items():
        q = g.loc[g.region == r].drop_duplicates("obs").set_index("obs")
        box.append(dict(name=n, obs=[[o, q.AOD_obs[o], q.AOD_SS_hat[o]] for o in ("POLDER", "SPEXone")], mod=[[SETS[p], (mi.loc[(r, p), P] * mi.loc[(r, p), "AOD"]).tolist()] for p in SETS]))
    fall = []
    for w_ in (True, False):
        q = g.loc[g.region.isin(WINDY) == w_].groupby("ppe_id")[["AOD_obs", "AOD_SS_hat", *K, "AOD_mod", "cancel"]].mean()
        fall.append([[SETS[p], float(q.AOD_obs[p]), q.loc[p, K].tolist(), float(q.AOD_mod[p]), float(q.cancel[p])] for p in SETS])
    jt = [[n, *[[x.rms_mean, x.rms_AE, x.rel_AE] for x in (j.loc[(j.region == r) & (j.target == t)].iloc[0] for t in ("sea salt", "sulfate", "sea salt + sulfate"))]] for r, n in boxes.items()]
    b["w"] = b.region.isin(WINDY)
    kb = b.groupby(["case", "so4_error", "w"], dropna=False, sort=False)[["rms", "sd_lnB"]].mean().reset_index()
    known = [[c, None if pd.isna(e) else float(e), *[[float(x.rms), float(np.exp(x.sd_lnB))] for x in (h.loc[h.w].iloc[0], h.loc[~h.w].iloc[0])]] for (c, e), h in kb.groupby(["case", "so4_error"], dropna=False, sort=False)]
    v = w.loc[w["view"] == "rate at 3 mm/day"]
    q = w.loc[w["view"] == "inside a model, months only"].set_index("group")
    wet = [[short(x.group), x.rate, x.slope, x.intercept, x.rain_lo, x.rain_hi, float(q.r[x.group])] for x in v.itertuples()]
    return dict(box=box, fall=fall, joint=jt, known=known, wet=wet)


def build(boxes: dict) -> dict:
    # d = dict(burden=burden(boxes), viirs=viirs(boxes), ifs=ifs(boxes), dw=drywet(), so4=so4(boxes), smoke=smoke())  # [2026-12-17, old]
    d = dict(burden=burden(boxes), viirs=viirs(boxes), ifs=ifs(boxes), dw=drywet(), so4=so4(boxes), smoke=smoke(), comp=comp(boxes))
    return d
