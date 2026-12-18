"""Page data for the 2026-12-16 additions, and automatic figure / table numbers.

Reads the CSVs of obs_validation, seasalt_exact_osse, era5_met_check, atom_figures and the attribution table.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import ae_pair as ap
import ifs_dry

ROOT = Path(__file__).resolve().parents[1]
O = ap.OUT
KEY = "AOD and AE corrected"
WINDY = ["SAO_SOND", "SPO_DJF", "SIO_DJF"]
COR = {"ATOM_PAC_S": "Pacific 40–60°S", "ATOM_PAC_N": "Pacific 5–40°S", "ATOM_ATL_S": "South-west Atlantic", "ATOM_ATL_N": "Tropical South Atlantic"}
SETS = {"AeroCom": "AeroCom", "pd2010": "ECHAM 2010", "pd2024": "ECHAM 2024–25", "icon2025": "ICON 2024–25"}


def short(model: str) -> str:
    s = re.sub(r"(-met2010)?_.*", "", model).replace("ECMWF-IFS-", "IFS ").replace("-CAMS", "").replace("-CTRL", "").replace("-AerChem", "")
    return s.replace("-ModelE2p1p1", "").replace("ETHZ-ECHAM6-HAM2", "ECHAM6-HAM2 (ETHZ)") + (" (2019)" if model.startswith("TM5-met") else "")


def validation(boxes: dict) -> dict:
    m = pd.read_parquet(O / "val_matches.parquet")
    m = m.loc[(m.surface != "land") & m.aod.between(.01, 2) & m.aod_sat.between(.01, 2)]
    pts = {s: [g.aod.round(3).tolist(), g.aod_sat.round(3).tolist()] for s, g in m.groupby("sat")}
    s = pd.read_csv(O / "val_summary.csv").set_index(["sat", "sample"])
    pick = [("POLDER", "ocean retrieval, coastal or island site", "Coast and islands"), ("POLDER", "ocean retrieval, ship", "Ships"), ("POLDER", "land", "Land"),
            ("SPEXone", "ocean retrieval, coastal or island site", "Coast and islands"), ("SPEXone", "ocean retrieval, ship", "Ships"), ("SPEXone", "ocean retrieval, AOD < 0.1", "Ocean, AOD below 0.1"), ("SPEXone", "land", "Land"),
            ("VIIRS SNPP", "ocean retrieval, coastal or island site, monthly", "Coast and islands, monthly"), ("VIIRS NOAA20", "ocean retrieval, coastal or island site, monthly", "Coast and islands, monthly")]
    rows = [[a.replace("NOAA20", "NOAA-20"), lab, *[float(s.loc[(a, b), c]) for c in ("n", "sites", "ref_aod", "bias", "ratio", "ratio_lo", "ratio_hi", "r", "ae_bias")]] for a, b, lab in pick]
    # VIIRS in the boxes: monthly site ratio and AE offset south of 5 S, the same zone as the other corrections
    v = pd.read_csv(O / "val_viirs_sites.csv")
    v = v.loc[v["sample"].str.startswith("ocean") & (v.lat < -5)]
    ratio, dae = v.aod_sat.sum() / v.aod.sum(), float((v.ae_sat - v.ae).median())
    b = pd.read_csv(O / "val_viirs_boxes.csv").query("season").groupby("region")[["AOD", "AE"]].mean()
    rel = pd.read_csv(O / "app_finemode.csv").set_index("region")
    c = pd.read_csv(O / "ss_final_chain.csv")
    raw = c.loc[c.obs_aod == "as given"].set_index(["region", "set"])
    fin = c.loc[c.obs_aod == KEY].set_index(["region", "set"])
    ship = pd.read_csv(O / "ss_ship_burden.csv").set_index("region")
    box = []
    for r, nm in boxes.items():
        f = rel.icpt_AE[r] + rel.slope_AE[r] * (b.AE[r] - dae)
        box.append(dict(name=nm, raw=[raw.AOD[(r, "AeroCom")], raw.AOD[(r, "pd2024")], b.AOD[r]], cor=[fin.AOD[(r, "AeroCom")], fin.AOD[(r, "pd2024")], b.AOD[r] / ratio], ship=ship.AOD[r],
                        B=[fin.B[(r, "AeroCom")], fin.B[(r, "pd2024")], f * b.AOD[r] / ratio / fin.MEC[(r, "AeroCom")] * 1e3, ship.B[r]]))
    print("VIIRS correction", round(ratio, 2), round(dae, 2), "| burden POLDER, SPEXone, VIIRS, ships", [(x["name"], np.round(x["B"], 1).tolist()) for x in box])
    return dict(pts=pts, rows=rows, box=box, vratio=ratio, vdae=dae)


def exact() -> list:
    x = pd.read_csv(O / "exact_boxes.csv").set_index(["box", "obs"])
    m = pd.read_csv(O / "exact_models.csv").groupby("box").B.quantile([.16, .5, .84]).unstack()
    out = []
    for b, nm in COR.items():
        p, s = x.loc[(b, "POLDER")], x.loc[(b, "SPEXone")]
        t = ifs_dry.to_dry(pd.read_parquet(ROOT / f"Data/cache/dashboard/polygons/{b}_seasonal.parquet")).groupby("ppe_id").loadss.median() * 1e6
        out.append([nm, int(p.profiles), int(p.flight_days), [p.B_atom, p.B_atom_lo, p.B_atom_hi], [p.B, p.B_lo, p.B_hi], [s.B, s.B_lo, s.B_hi], [t[k] for k in SETS], m.loc[b, [.5, .16, .84]].tolist(),
                    [p.AOD_atom, p.AOD, s.AOD], [p.sdB, s.sdB]])
    return out


def osse() -> dict:
    q = pd.read_csv(O / "osse_summary.csv")
    old = pd.read_csv(O / "osse_summary_before.csv")
    names = {"no ATom: AeroCom median MEC": "Without ATom", "chain as used": "Chain as used", "satellite AOD without error": "Perfect satellite AOD", "share of sea salt known": "Sea-salt share known", "MEC measured in the box": "MEC measured in the box",
             "lifetime known": "Lifetime known"}
    w = q.loc[(q.boxes == "windy boxes") & (q.set == "AeroCom")].set_index("case")
    gain = [[n, float(np.exp(w.rmsB[c])), float(np.exp(w.rmsE[c]))] for c, n in names.items()]
    cov = []
    for lab, t in (("before", old), ("after", q)):
        for s in ("AeroCom", "pd2024"):
            for b in ("windy boxes", "other boxes"):
                u = t.loc[(t.boxes == b) & (t.set == s) & (t.case == "chain as used")].iloc[0]
                cov.append([lab, s, b, float(u.cov68B), float(u.cov90B)])
    return dict(gain=gain, cov=cov)


def attribution() -> dict:
    """Mean ln error of emission, lifetime and MEC; members with all three terms, so the parts add up exactly."""
    a = pd.read_csv(O / "ss_attribution_atom.csv")
    a = a.loc[a.obs_aod == KEY].replace([np.inf, -np.inf], np.nan).dropna(subset=["dE", "dtau", "dMEC"])
    a["windy"] = a.region.isin(WINDY)
    # v = ["dE", "dtau", "dMEC"]  # [2026-12-17, old]
    from seasalt_so4_joint import wind_term  # emission error = wind (ERA5 on 2 degrees / CCMP) + source function
    a["period"] = np.where(a.obs == "POLDER", "2010", "2024-25")
    a = a.merge(wind_term().reset_index()[["region", "period", "wind"]], on=["region", "period"])
    a["source"] = a.dE - a.wind
    v = ["wind", "source", "dtau", "dMEC"]
    ens = [[SETS[s], *[a.loc[(a.ppe_id == s) & (a.windy == w)].groupby("region")[v].mean().mean().tolist() for w in (True, False)]] for s in SETS]
    g = a.loc[(a.ppe_id == "AeroCom") & a.windy].groupby("model")[v].mean()
    g = g.loc[g.sum(axis=1).sort_values().index]
    return dict(ens=ens, mod=[[short(m), g.loc[m].tolist()] for m in g.index])


def atom() -> dict:
    t = pd.read_csv(O / "atomfig_tracks.csv")
    t = t.loc[t.full]
    tr = [[round(float(x), 1) for x in r] for r in np.column_stack([np.where(t.lon % 360 < 20, t.lon % 360 + 360, t.lon % 360), t.lat, t.campaign])]
    v = pd.read_csv(O / "atomfig_vertical.csv")
    v = v.loc[(v.source != "NorESM2 v3") & (v.alt <= 8000)]
    vert = [[s, (g.alt / 1000).tolist(), g["mean"].round(4).tolist()] for s, g in v.groupby("source", sort=False)]
    m, z = pd.read_csv(O / "atomfig_mec_rh.csv"), pd.read_csv(O / "atomfig_size.csv")
    m, z = m.loc[m.MEC.between(.4, 12)], z.loc[z.D > .08]
    fit = np.polyfit(m.RH_ss, np.log(m.MEC), 1)
    return dict(tracks=tr, n=t.groupby("campaign").size().tolist(), vert=vert, mecrh=[m.RH_ss.round(1).tolist(), m.MEC.round(2).tolist()], fit=fit.tolist(), size=[z.D.round(3).tolist(), z.dry.round(3).tolist(), z.ambient.round(3).tolist()])


def inventory() -> dict:
    t = pd.read_csv(O / "atomfig_inventory.csv")
    c = [x for x in t.columns if x != "model" and not x.startswith("Sea-salt AOD")]
    used = set(pd.read_csv(O / "ss_member_check.csv").query("ppe_id == 'AeroCom'").model)
    return dict(cols=c, rows=[[short(r.model) + (" v3" if r.model.endswith("-v3") else ""), int(r.model in used), [int(v) for v in r[c]]] for _, r in t.iterrows()])


def met(boxes: dict) -> list:
    # MIROC-SPRINTARS has two humidities: the first is near the surface like the ERA5 2 m value, the second the lowest model level
    m = pd.read_csv(O / "met_boxes.csv").drop_duplicates(["var", "period", "source", "region"], keep="first").set_index(["var", "period", "source", "region"]).value
    rh = m.xs("rh2m", level="var")
    models = [s for s in rh.xs("2010", level="period").index.get_level_values("source").unique() if s != "ERA5" and not s.startswith("GISS")]
    out = []
    for r, nm in boxes.items():
        v = [rh[("2010", s, r)] for s in models]
        u = [m[("Ud341", "2010", s, r)] for s in ("ERA5", "MIROC-SPRINTARS")]
        out.append([nm, 100 * rh[("2010", "ERA5", r)], 100 * min(v), 100 * max(v), 100 * rh[("2024-25", "ERA5", r)], 100 * rh[("2024-25", "ECHAM 2024-25 median", r)], 100 * (u[1] / u[0] - 1),
                    *[m[("blh", "2010", s, r)] for s in ("ERA5", "CAM5-ATRAS", "MIROC-SPRINTARS", "INCA")]])
    print("met", [[x if isinstance(x, str) else round(x, 1) for x in q] for q in out])
    return out


def osse_detail(boxes: dict) -> dict:
    import seasalt_osse_detail as od  # it imports this module, so not at the top
    d = od.build()
    nm = {"no ATom: AeroCom median MEC": "Without ATom", "chain as used": "Chain as used", "satellite AOD without error": "Perfect satellite AOD", "share of sea salt known": "Sea-salt share known", "MEC measured in the box": "Extinction measured in the box",
          "lifetime known": "Lifetime known", "MEC in the box and share known": "Extinction and share known", "MEC, share and lifetime known": "All three known"}
    g = {c: [nm[c], b, e] for c, b, e in d["gain"]}
    d["gain"] = [g[c] for c in nm]
    d["box"] = {v: [[boxes[r], *{q[0]: q[1:] for q in d["box"][v]}[r]] for r in boxes] for v in "BE"}
    d["ae440"]["reg"] = [boxes[r] for r in d["ae440"]["reg"]]
    return d


def build(boxes: dict) -> dict:
    d = dict(val=validation(boxes), exact=exact(), osse=osse(), attr=attribution(), atom=atom(), inv=inventory(), met=met(boxes), osd=osse_detail(boxes))
    import seasalt_page_regions as pr  # it imports this module
    d |= dict(reg=pr.regions(boxes), wind=pr.wind(boxes), pair=pr.pairs(boxes), sat=pr.satellite())
    import seasalt_page_lifetime as pl  # [2026-12-16] lifetime section
    d["life"] = pl.build(boxes)
    import seasalt_page_burden as pb  # [2026-12-17] burden alone, VIIRS, IFS, dry / wet, SO4, smoke
    d["nw"] = pb.build(boxes)
    import seasalt_page_joint as pj  # [2026-12-17] sea salt + sulfate, wind in the split, source functions, profile test
    d["jt"] = pj.build(boxes)
    for c in d["sat"]["cells"]:
        c[0] = boxes[c[0]]
    print("EXTRA", json.dumps({k: d[k] for k in ("exact", "osse", "attr")}, default=lambda v: round(float(v), 3), ensure_ascii=False))
    print("val rows", d["val"]["rows"])
    return d


def number(html: str) -> str:
    """'Figure @key' and 'Table @key' become numbers in the order of the captions; appendix keys are written as A:key."""
    for kind in ("Figure", "Table"):
        keys = re.findall(rf"<(?:figcaption|caption)>{kind} @([\w:]+)\.", html)
        assert len(keys) == len(set(keys)), f"double caption in {keys}"
        count, label = {}, {}
        for k in keys:
            group = k.split(":")[0] if ":" in k else ""
            count[group] = count.get(group, 0) + 1
            label[k] = f"{group}{count[group]}"
        used = set(re.findall(rf"{kind} @([\w:]+\w)", html))
        assert used <= set(label), f"no caption for {used - set(label)}"
        html = re.sub(rf"{kind} @([\w:]+\w)", lambda m: f"{kind} {label[m[1]]}", html)
    assert "@fig" not in html
    return html
