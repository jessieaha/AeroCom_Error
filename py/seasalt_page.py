"""Result page for docs/SEASALT_CONSTRAINT_PLAN.md section 8, from the CSVs of seasalt_final.py.

Reads figure/seasalt_constraint/*.csv and docs/seasalt_page_template.html; writes
figure/seasalt_constraint/page/index.html and ss_member_check.csv (members inside the observed burden range).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import ae_pair as ap

import seasalt_page_extra as extra

ROOT = Path(__file__).resolve().parents[1]
O = ap.OUT
KEY = "AOD and AE corrected"
BOX = {"SAO_SOND": ("South Atlantic", "25–60°S, Sep–Dec"), "SPO_DJF": ("South Pacific, far south", "42–62°S, Dec–Feb"),
       "SIO_DJF": ("South Indian Ocean", "42–60°S, Dec–Feb"), "SSPO_AMJ": ("South Pacific, mid-latitude", "25–42°S, Apr–Jun"),
       "STPO_W_AMJ": ("Central tropical Pacific", "8–30°S, Apr–Jun"), "STPO_AMJ": ("Eastern tropical Pacific", "1–23°S, Apr–Jun")}
WINDY = ["SAO_SOND", "SPO_DJF", "SIO_DJF"]
SETS = {"AeroCom": "AeroCom", "pd2010": "ECHAM 2010", "pd2024": "ECHAM 2024–25", "icon2025": "ICON 2024–25"}


def paper_figures():
    """Data of the introduction and method figures (redrawn from SC1, SC2, SC8, SC9)."""
    import cartopy.io.shapereader as shp
    from shapely.affinity import translate
    from shapely.geometry import box
    from shapely.ops import unary_union

    import regions as reg
    r3 = lambda v: [round(float(x), 4) for x in v]
    # SC1: AOD against emission, South Pacific DJF, as simulated
    a = pd.read_csv(O / "ss_attribution_atom.csv")
    a = a.loc[(a.obs_aod == "as given") & (a.region == "SPO_DJF")]
    a = a.assign(E=np.exp(a.dE) * a.E_hat * 86400e6, AOD=a.dAOD + a.AOD_obs).dropna(subset=["E", "AOD"])
    rel = {}
    for s in ("AeroCom", "pd2024"):
        g = a.loc[a.ppe_id == s]
        rel[s] = dict(x=r3(g.E), y=r3(g.AOD), n=len(g), r=float(np.corrcoef(np.log(g.E), np.log(g.AOD))[0, 1]),
                      name=g.model.tolist() if s == "AeroCom" else None)
    # SC2: leave-one-model-out, median |ln error| over models and boxes, as a factor
    L = pd.read_csv(O / "ss_loo_aerocom.csv")
    loo = [[n, *[float(np.exp(L[c].abs().median())) for c in (p, k)]] for n, p, k in
           (("Sea-salt AOD", "prior_AOD_SS", "AOD_SS"), ("Lifetime", "prior_tau", "tau"),
            ("Extinction per gram", "prior_MEC", "MEC"), ("Emission", "prior_E", "E"))]
    # map: longitudes 20-380 so that no box is cut
    P = pd.read_parquet(ROOT / "Data/ATom/atom_profile_columns.parquet")
    P = P.loc[P.full & P.ocean & P.lat.between(-62, -8)]
    m = pd.read_csv(O / "obs_aod_matches.csv")
    m = m.loc[m.lat < -5]
    land = unary_union([g.buffer(0) for g in shp.Reader(shp.natural_earth("110m", "physical", "land")).geometries()])
    land = unary_union([land, translate(land, 360)]).intersection(box(20, -72, 380, 12)).simplify(0.4)
    w = lambda v: np.where(np.asarray(v) % 360 < 20, np.asarray(v) % 360 + 360, np.asarray(v) % 360)
    bx = []
    for k, (nm, _) in BOX.items():
        (x0, x1), (y0, y1) = reg.REGIONS[k]["lon_range"], reg.REGIONS[k]["lat_range"]
        bx.append([nm, round(x0, 1), round(x1 + 360 if x1 < x0 else x1, 1), round(y0, 1), round(y1, 1)])
    cor = [json.loads((ROOT / f"Data/cache/dashboard/polygons/{b}.json").read_text())["ring"]
           for b in ("ATOM_PAC_S", "ATOM_PAC_N", "ATOM_ATL_S", "ATOM_ATL_N")]
    mp = dict(land=[[r3(c) for c in g.exterior.coords] for g in getattr(land, "geoms", [land]) if g.area > 3], box=bx, cor=cor,
              atom=[r3(c) for c in zip(w(P.lon), P.lat)], phot=[r3(c) for c in pd.DataFrame(dict(x=w(m.lon), y=m.lat)).round(1).drop_duplicates().values])
    # SC9: share against AE, and share above 2 km
    M = pd.read_csv(O / "models_at_atom.csv")
    M = M.loc[M.set == "AeroCom"]
    q = M.dropna(subset=["AE", "f_SS"])
    ae = ap.ang(P.AOD, P.AOD870, 550, 870)   # this figure keeps the longer pair: the models have no 440 nm at the ATom positions
    f = P.AOD_SS / P.AOD
    k = np.isfinite(ae) & np.isfinite(f)
    share = dict(atom=[r3(ae[k]), r3(f[k])], mod=[r3(q.AE), r3(q.f_SS)], name=q.model.tolist(),
                 fit=[r3(np.polyfit(ae[k], f[k], 1)), r3(np.polyfit(q.AE, q.f_SS, 1))],
                 r=[float(np.corrcoef(ae[k], f[k])[0, 1]), float(np.corrcoef(q.AE, q.f_SS)[0, 1])])
    v = M.dropna(subset=["ssfrac_ft"]).sort_values("ssfrac_ft")
    s = pd.read_csv(O / "atom_summary.csv").set_index("group").loc["SH ocean 62-8S"]
    ft = dict(mod=[[n.split("_")[0].replace("-met2010", ""), float(x) * 100] for n, x in zip(v.model, v.ssfrac_ft)],
              obs=[float(s[c]) * 100 for c in ("ssfrac_ft", "ssfrac_ft_lo", "ssfrac_ft_hi")])
    print("intro figures:", {x: (y["n"], round(y["r"], 2)) for x, y in rel.items()}, "LOO", loo, "share", share["fit"], share["r"], len(q), int(k.sum()),
          "ft", ft, "map", len(P), len(mp["phot"]))
    return dict(rel=rel, loo=loo, map=mp, share=share, ft=ft)


def check_figures():
    """Sensitivity, verification, appendix and wind numbers (seasalt_sensitivity.py, seasalt_appendix.py, era5_wind_check.py)."""
    rd = lambda n: pd.read_csv(O / n)
    nm = {k: v[0] for k, v in BOX.items()}
    cor = {"ATOM_PAC_S": "Pacific 40–60°S", "ATOM_PAC_N": "Pacific 5–40°S", "ATOM_ATL_S": "South-west Atlantic", "ATOM_ATL_N": "Tropical South Atlantic"}
    q = lambda v: [float(x) for x in np.percentile(pd.Series(v).dropna(), [50, 16, 84])]
    d = {}
    v0 = rd("ver_v0_same_aod.csv").query("tol == 0.2").set_index("region")
    d["same"] = [[nm[r], v0.p5[r], v0.p95[r], int(v0.n[r])] for r in BOX]
    v5 = rd("ver_v5_two_sources.csv").set_index(["region", "run"])
    c = rd("ss_final_chain.csv")
    c = c.loc[(c.obs_aod == KEY) & (c.set == "AeroCom")].set_index("region")
    d["two"] = [[nm[r], *[[float(v5.loc[(r, k), x]) for x in ("AOD", "B", "E")] for k in ("ECHAM6.3-HAM2.3", "PPE 2010 median")], [c.AOD[r], c.B[r], c.E[r]]] for r in WINDY]
    a = rd("sens_a_budget.csv").groupby("term", sort=False)[["sd", "shareB", "shareE"]].mean()
    d["budget"] = [[k, *[None if np.isnan(x) else float(x) for x in v]] for k, v in zip(a.index, a.values)]
    b = rd("sens_b_choices.csv").groupby("choice", sort=False).rel
    b = pd.DataFrame(dict(lo=b.min(), hi=b.max(), mid=b.apply(lambda v: np.exp(np.log(v).mean()))))
    one = b.loc[[k for k in b.index if k.startswith("MEC from ATOM")]]
    lom = b.loc[[k for k in b.index if k.startswith("leave one")]]
    g = lambda k: [float(b.mid[k]), float(b.lo[k]), float(b.hi[k])]
    d["choice"] = [["SPEXone, not corrected", *g("SPEXone as given")], ["Share from ensembles, not AeroCom", *g("share relation from the PPEs")], ["SPEXone, corrected", *g("SPEXone corrected")],
                   ["MEC from one flight corridor", float(one.mid.mean()), float(one.lo.min()), float(one.hi.max())], ["Leaving out one AeroCom model", 1.0, float(lom.lo.min()), float(lom.hi.max())],
                   ["Share without ECHAM-type models", *g("share relation without ECHAM models")], ["Share relation from ATom", *g("share relation from ATom")], ["POLDER, not corrected", *g("POLDER as given")], ["POLDER, not harmonized", *g("POLDER corrected, not harmonized")],
                   ["Ships only, no satellite", *g("ships only, no satellite")], ["MEC from models, not ATom", *g("MEC from the AeroCom median")]]
    p = rd("sens_c_parameters.csv").pivot_table(index="par", columns="target", values="frac")
    d["par"] = [[n, *[float(p.loc[k, t]) for t in ("lnB", "lnE", "lnAOD", "lnMEC", "lntau")]] for k, n in
                (("scale_seasalt_expo", "Wind exponent of the source"), ("scale_emi_ss_coarse", "Coarse sea-salt emission"), ("scale_emi_ss_acc", "Fine sea-salt emission"),
                 ("scale_emi_dms", "DMS emission"), ("scale_wetdep_ic", "In-cloud scavenging"), ("scale_wetdep_bc", "Below-cloud scavenging"))]
    v1 = rd("ver_v1_perfect_model.csv")
    d["perfect"] = [[n, *[float(np.exp(v1.loc[v1.set == s, k].abs().median())) for s in ("AeroCom", "pd2024")]] for n, k in
                    (("No constraint", "e_prior"), ("Total AOD only", "e_aod"), ("AOD and AE, modelled MEC", "e_clim"), ("AOD, AE and corridor MEC", "e_B"))]
    v4 = rd("ver_v4_matching_members.csv").query("set == 'pd2024'").set_index(["region", "match"])
    d["held"] = [[n, "used for the selection" if r in WINDY else "not used", float(v4.B_ratio[(r, False)]), float(v4.B_ratio[(r, True)]), float(v4.AOD_ratio[(r, True)])]
                 for r, n in [*[(r, nm[r]) for r in WINDY], *[(r, nm[r]) for r in BOX if r not in WINDY], *cor.items()]]
    v3 = rd("ver_v3_other_months.csv")
    d["months"] = {}
    for k, w in (("p", v3.loc[(v3.obs == "POLDER") & ~v3.used]), ("s", v3.loc[v3.obs == "SPEXone"])):
        L = lambda x: np.log(w[x])
        d["months"][k] = dict(x=w.AOD_SS.round(4).tolist(), y=w.pred_tau.round(4).tolist(), name=[f"{nm[r]}, month {m}" for r, m in zip(w.region, w.month)], n=len(w),
                              **{x: [float(np.exp(np.sqrt(np.mean((L(x) - L("AOD_SS")) ** 2)))), float(np.corrcoef(L(x), L("AOD_SS"))[0, 1])] for x in ("pred_tau", "aer", "ppe", "persist")})
    v2 = rd("ver_v2_corridor.csv").set_index("box")
    d["mass"] = [[cor[r], [float(v2.loc[r, k]) for k in ("atom_B", "atom_B_SS_lo", "atom_B_SS_hi", "POLDER_B", "SPEXone_B", "ship_B", "AeroCom_B", "pd2010_B", "pd2024_B")]] for r in cor]
    ab, fm = rd("app_absorption.csv").set_index("region"), rd("app_finemode.csv").set_index("region")
    d["abs"] = [[nm[r], [float(ab.loc[r, k]) * 100 for k in ("POLDER_1mSSA", "SPEXone_1mSSA", "AeroCom", "AeroCom_lo", "AeroCom_hi", "pd2024", "pd2024_lo", "pd2024_hi")]] for r in BOX]
    d["fine"] = [[nm[r], [float(fm.loc[r, k]) for k in ("obs_FMF", "FMF", "FMF_lo", "FMF_hi", "f_from_FMF")], float(c.f[r])] for r in BOX]
    w = rd("era5_wind_summary.csv")
    w = w.loc[w.region.isin(BOX)].set_index(["region", "period"])
    P = ("2010", "2024-25")
    d["wind"] = [[nm[r], [float(w.sst[(r, y)]) for y in P], [float(w.c_U1[(r, y)]) for y in P], [float(w.dU_pct[(r, y)]) for y in P], [float(w.E_era5_vs_ccmp_pct[(r, y)]) for y in P],
                  float(100 * ((1 + w.era5_vs_rss_pct[(r, "2010")] / 100) ** 3.41 - 1)), [float(w.E_2deg_vs_025_pct[(r, y)]) for y in P]] for r in BOX]
    C = rd("ss_final_chain.csv")
    C = C.loc[C.obs_aod == KEY]
    C["sst"] = [w.sst[(r, "2010" if s in ("AeroCom", "pd2010") else "2024-25")] for r, s in zip(C.region, C.set)]
    d["sst"] = [[lab, s, *[C.loc[C.set == st].sort_values("sst")[x].round(3).tolist() for x in ("sst", col)], [nm[r] for r in C.loc[C.set == st].sort_values("sst").region]]
                for lab, s, st, col in (("Constrained, POLDER", "o", "AeroCom", "eff"), ("Constrained, SPEXone", "o", "pd2024", "eff"), ("AeroCom median", "a", "AeroCom", "eff_model"),
                                        ("ECHAM 2010 median", "h", "pd2010", "eff_model"), ("ECHAM 2024–25 median", "h", "pd2024", "eff_model"), ("ICON 2024–25 median", "h", "icon2025", "eff_model"))]
    print("CHECKS", json.dumps(d, default=float, ensure_ascii=False))
    return d


def main():
    C = pd.read_csv(O / "ss_final_chain.csv")
    H = pd.read_csv(O / "ss_ship_burden.csv").set_index("region")
    A = pd.read_csv(O / "ss_attribution_atom.csv")
    f = C.loc[C.obs_aod == KEY].set_index(["region", "set"])
    boxes = []
    for r, (nm, sub) in BOX.items():
        o = [["POLDER", *f.loc[(r, "AeroCom"), ["B", "B_lo", "B_hi"]]], ["SPEXone", *f.loc[(r, "pd2024"), ["B", "B_lo", "B_hi"]]],
             ["Ships", *H.loc[r, ["B", "B_lo", "B_hi"]]]]
        raw = C.loc[(C.region == r) & (C.obs_aod == "as given")].set_index("set").B
        boxes.append(dict(id=r, name=nm, sub=sub, windy=r in WINDY, obs=o, band=[min(x[2] for x in o), max(x[3] for x in o)],
                          mod=[[n, *f.loc[(r, s), ["Bm", "Bm_lo", "Bm_hi"]]] for s, n in SETS.items()],
                          ratio=[raw["pd2024"] / raw["AeroCom"], o[1][1] / o[0][1]],
                          eff=[f.loc[(r, "AeroCom"), "eff"], f.loc[(r, "pd2024"), "eff"]],
                          effm=[f.loc[(r, s), "eff_model"] for s in SETS], u=f.loc[(r, "AeroCom"), "U341"]))
    # members inside the observed range of burden
    a = A.loc[(A.obs_aod == KEY)].merge(f.reset_index().rename(columns={"set": "ppe_id"})[["region", "ppe_id", "AOD_SS", "MEC"]], on=["region", "ppe_id"])
    a["B"] = np.exp(a.dB) * a.AOD_SS / a.MEC * 1e3
    a = a.loc[a.B.notna()]
    band = {b["id"]: b["band"] for b in boxes}
    a["inside"] = [band[r][0] <= v <= band[r][1] for r, v in zip(a.region, a.B)]
    a[["region", "ppe_id", "model", "B", "inside"]].to_csv(O / "ss_member_check.csv", index=False)
    if "members" in sys.argv:                # the sensitivity script needs this table, not the page
        return
    w = a.loc[a.region.isin(WINDY)].groupby(["ppe_id", "model"]).inside.agg(["sum", "count"])
    w = w.loc[w["count"] == 3]
    n3 = {s: [int((w.loc[s, "sum"] == 3).sum()), len(w.loc[s])] for s in SETS}
    # geometric mean over boxes of the median member
    g = f.reset_index()
    g["windy"] = g.region.isin(WINDY)
    split = [[n, *[[float(np.exp(g.loc[(g.set == s) & (g.windy == k), c].mean())) for c in ("dMEC", "dB", "dtau", "dE", "dAOD_SS")] for k in (True, False)]]
             for s, n in SETS.items()]
    ab, am = pd.read_csv(O / "atom_boxes.csv"), pd.read_csv(O / "atom_boxes_models.csv")
    nm = {"ATOM_PAC_S": "Pacific 40–60°S", "ATOM_PAC_N": "Pacific 5–40°S", "ATOM_ATL_S": "South-west Atlantic", "ATOM_ATL_N": "Tropical South Atlantic"}
    mec = [dict(name=nm[x.box], n=x.n, v=[x.MEC_SS, x.MEC_SS_lo, x.MEC_SS_hi],
                m=am.loc[(am.box == x.box) & (am.ppe_id == "AeroCom"), "MEC"].dropna().round(3).tolist()) for x in ab.itertuples()]
    # D = dict(boxes=boxes, split=split, mec=mec)  # [2026-12-15, old]
    # D = dict(boxes=boxes, split=split, mec=mec, **paper_figures())  # [2026-12-15, old]
    # D = dict(boxes=boxes, split=split, mec=mec, **paper_figures(), chk=check_figures())  # [2026-12-16, old]
    D = dict(boxes=boxes, split=split, mec=mec, **paper_figures(), chk=check_figures(), ext=extra.build({k: v[0] for k, v in BOX.items()}))
    print(json.dumps(dict(n3=n3, split=split, ratio=[(b["id"], b["ratio"]) for b in boxes],
                          gm=[float(np.exp(np.mean([np.log(b["ratio"][i]) for b in boxes]))) for i in (0, 1)]), default=float, indent=0))
    # t = (ROOT / "docs/seasalt_page_template.html").read_text()  # [2026-12-16, old]
    t = extra.number((ROOT / "docs/seasalt_page_template.html").read_text())
    js = json.dumps(D, default=lambda v: float(v), ensure_ascii=False)
    (O / "page").mkdir(exist_ok=True)
    (O / "page/index.html").write_text(t.replace("/*DATA*/null", js))
    # second page, the lifetime story: own text, same data, style and script
    css, scr = t[t.index("<style>") + 7:t.index("</style>")], t[t.index("<script>"):t.index("</script>") + 9]
    q = extra.number((ROOT / "docs/lifetime_page_template.html").read_text())
    q = q.replace("/*CSS from seasalt_page_template.html*/", css).replace("<!--SCRIPT from seasalt_page_template.html-->", scr)
    (O / "page/lifetime.html").write_text(q.replace("/*DATA*/null", js))


if __name__ == "__main__":
    main()
