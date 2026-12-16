"""Page data for the box-by-box appendix and the wind comparisons.  [2026-12-16]

In: region_members.csv, region_cycle.csv (seasalt_regions.py), ss_final_chain.csv, ss_ship_burden.csv, ss_attribution_atom.csv,
ver_v3_other_months.csv, era5_wind_monthly.csv, ss_wind_models.csv, met_atom_era5.csv; *_old from the 550-865 nm run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from seasalt_page_extra import KEY, O, ROOT, SETS, short

OLD = ROOT / "figure/seasalt_constraint_ae550-865"
num = lambda v, n=3: [None if not np.isfinite(x) else float(f"{x:.{n}g}") for x in np.asarray(v, float)]  # noqa: E731


def regions(boxes: dict) -> list:
    M, C, W = pd.read_csv(O / "region_members.csv"), pd.read_csv(O / "region_cycle.csv"), pd.read_csv(O / "ver_v3_other_months.csv")
    F = pd.read_csv(O / "ss_final_chain.csv")
    F = F.loc[F.obs_aod == KEY].set_index(["region", "set"])
    H = pd.read_csv(O / "ss_ship_burden.csv").set_index("region")
    A = pd.read_csv(O / "ss_attribution_atom.csv")
    A = A.loc[A.obs_aod == KEY].replace([np.inf, -np.inf], np.nan).dropna(subset=["dE", "dtau", "dMEC"])
    out = []
    for r, nm in boxes.items():
        m, d = M.loc[M.region == r], dict(id=r, name=nm, sets={})
        for s in SETS:
            g = m.loc[m["set"] == s]
            d["sets"][s] = {k: num(g[k]) for k in ("E", "AOD", "AE", "f", "tau", "Pr")}
            if s == "AeroCom":
                d["sets"][s]["name"] = [short(x) for x in g.model]
        a = m.loc[m["set"] == "AeroCom"].dropna(subset=["AE", "f"])
        d["fit"] = [*map(float, np.polyfit(a.AE, a.f, 1)), float(a.AE.corr(a.f)), len(a)]
        ob = [[lab, *num(F.loc[(r, s), ["AOD", "AE", "f", "tau"]]), num(F.loc[(r, s), ["B", "B_lo", "B_hi"]]), num(F.loc[(r, s), ["E", "E_lo", "E_hi"]])] for lab, s in (("POLDER 2010", "AeroCom"), ("SPEXone 2024–25", "pd2024"))]
        h = H.loc[r]
        ob.append(["Ships 2004–26", *num(h[["AOD", "AE", "f"]]), None, num(h[["B", "B_lo", "B_hi"]]), None])
        mod = [[lab, *num(m.loc[m["set"] == s, ["AOD", "AE", "f", "tau"]].median()), *[num(m.loc[m["set"] == s, c].quantile([.5, .16, .84])) for c in ("B", "E")]] for s, lab in SETS.items()]
        d["table"] = ob + mod
        d["split"] = [[lab, A.loc[(A.region == r) & (A.ppe_id == s), ["dE", "dtau", "dMEC"]].mean().tolist()] for s, lab in SETS.items()]
        c = C.loc[C.region == r]
        d["cyc"] = {s: {k: num(c.loc[c.ppe_id == s].sort_values("month")[k]) for k in ("od550aer_50", "AOD_SS_50", "od550aer_16", "od550aer_84", "AOD_SS_16", "AOD_SS_84")} for s in SETS}
        w = W.loc[W.region == r]
        d["obs"] = {s: [g.month.tolist(), num(g.AOD), num(g.AOD_SS)] for s, g in w.sort_values("month").groupby("obs")}
        d["pred"] = {s: num(g.pred_tau) for s, g in w.sort_values("month").groupby("obs")}
        d["sat_ae"] = [float(F.loc[(r, s), "AE"]) for s in ("AeroCom", "pd2024")]
        out.append(d)
    return out


def wind(boxes: dict) -> dict:
    w = pd.read_csv(O / "era5_wind_monthly.csv")
    w = w.loc[w.region.isin(boxes)]
    cyc = []
    for r, nm in boxes.items():
        g = w.loc[w.region == r]
        a, b = g.loc[g.year == 2010].sort_values("month"), g.loc[g.year > 2010].groupby("month").mean(numeric_only=True).reset_index()
        cyc.append([nm, *[[x.month.tolist(), num(x[c])] for x, c in ((a, "U1"), (a, "c_U1"), (a, "r_U1"), (b, "U1"), (b, "c_U1"))]])
    W = pd.read_csv(O / "ss_wind_models.csv")
    W = W.loc[W["set"].isin(SETS)]
    mod = [[SETS[r["set"]], short(r.model) if r["set"] == "AeroCom" else str(r.model), *num([r.r_all, r.r_within, r.slope_within])] for _, r in W.iterrows()]
    med = {SETS[s]: [len(g), *num(g[["r_all", "r_within", "slope_within"]].median())] for s, g in W.groupby("set")}
    C = pd.read_csv(O / "ss_final_chain.csv")
    C = C.loc[C.obs_aod == KEY]
    em = []
    for lab, s, st, col in (("Constrained, POLDER", "o", "AeroCom", "E"), ("Constrained, SPEXone", "o", "pd2024", "E"), *[(f"{n} median", "a" if k == "AeroCom" else "h", k, "Em") for k, n in SETS.items()]):
        g = C.loc[C["set"] == st].sort_values("U341")
        em.append([lab, s, num(g.U341), num(g[col]), [boxes[r] for r in g.region], float(np.corrcoef(np.log(g.U341), np.log(g[col]))[0, 1])])
    z = pd.read_csv(O / "met_atom_era5.csv").query("var == 'wind' and group in ('62S-40S', '40S-8S')")
    at = [[g, *[[float(v) for v in q[c]] for c in ("atom", "era5", "rmse", "r")]] for g, q in z.groupby("group", sort=False)]
    return dict(cyc=cyc, mod=mod, med=med, em=em, atom=at)


def pairs(boxes: dict) -> dict:
    """The chain with AE 440-550 nm against the earlier pair 550-865/870 nm."""
    N, P = (pd.read_csv(p / "ss_final_chain.csv").query("obs_aod == @KEY", local_dict=dict(KEY=KEY)).set_index(["region", "set"]) for p in (O, OLD))
    hn, hp = (pd.read_csv(p / "ss_ship_burden.csv").set_index("region") for p in (O, OLD))
    tn, tp = (pd.read_csv(p / "obs_aod_summary.csv").set_index(["sat", "sample"]) for p in (O, OLD))
    rows = [[nm, *[[float(t.loc[(r, s), c]) for t in (P, N)] for s in ("AeroCom", "pd2024") for c in ("AE", "f", "B")], [float(h.B[r]) for h in (hp, hn)]] for r, nm in boxes.items()]
    bias = {s: [[float(t.loc[(s, "south of 5S, all"), c]) for c in ("ae_ref", "ae_sat", "ae_bias", "ae_bias_lo", "ae_bias_hi")] for t in (tp, tn)] for s in ("POLDER", "SPEXone")}
    return dict(rows=rows, bias=bias)


def satellite() -> dict:
    """AE against photometers, AOD offset by AOD class, and the effect of few SPEXone pixels per cell."""
    m = pd.read_parquet(O / "val_matches.parquet")
    m = m.loc[(m.surface != "land") & (m.aod > .1)].replace([np.inf, -np.inf], np.nan).dropna(subset=["ae", "ae_sat"])
    ae = {s: dict(x=g.ae.round(2).tolist(), y=g.ae_sat.round(2).tolist(), n=len(g), r=float(g.ae.corr(g.ae_sat)), bias=float((g.ae_sat - g.ae).median())) for s, g in m.groupby("sat")}
    b = pd.read_csv(O / "spexone_check_bias_by_aod.csv")
    q = pd.read_csv(O / "spexone_check_pixels_per_cell.csv")
    return dict(ae=ae, bias=[[s, g.aod.tolist(), num(g["mean"]), num(1.96 * g["sem"]), g["size"].tolist()] for s, g in b.groupby("sample", sort=False)],
                cells=[[r, g["bin"].tolist(), num(g.aod), g.cells.tolist()] for r, g in q.groupby("region", sort=False)])


if __name__ == "__main__":
    import json
    from seasalt_page import BOX
    b = {k: v[0] for k, v in BOX.items()}
    print(json.dumps(pairs(b), ensure_ascii=False)); w = wind(b); print(w["med"], w["em"], w["atom"], sep="\n")
    q = regions(b); print(len(json.dumps(q)) / 1e3, "kB"); print(q[0]["table"], q[0]["split"], q[0]["fit"])
