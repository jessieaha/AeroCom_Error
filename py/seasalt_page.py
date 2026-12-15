"""Result page for docs/SEASALT_CONSTRAINT_PLAN.md section 8, from the CSVs of seasalt_final.py.

Reads figure/seasalt_constraint/*.csv and docs/seasalt_page_template.html; writes
figure/seasalt_constraint/page/index.html and ss_member_check.csv (members inside the observed burden range).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "figure/seasalt_constraint"
KEY = "AOD and AE corrected"
BOX = {"SAO_SOND": ("South Atlantic", "25–60°S, Sep–Dec"), "SPO_DJF": ("South Pacific, far south", "42–62°S, Dec–Feb"),
       "SIO_DJF": ("South Indian Ocean", "42–60°S, Dec–Feb"), "SSPO_AMJ": ("South Pacific, mid-latitude", "25–42°S, Apr–Jun"),
       "STPO_W_AMJ": ("Central tropical Pacific", "8–30°S, Apr–Jun"), "STPO_AMJ": ("Eastern tropical Pacific", "1–23°S, Apr–Jun")}
WINDY = ["SAO_SOND", "SPO_DJF", "SIO_DJF"]
SETS = {"AeroCom": "AeroCom", "pd2010": "ECHAM 2010", "pd2024": "ECHAM 2024–25", "icon2025": "ICON 2024–25"}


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
    D = dict(boxes=boxes, split=split, mec=mec)
    print(json.dumps(dict(n3=n3, split=split, ratio=[(b["id"], b["ratio"]) for b in boxes],
                          gm=[float(np.exp(np.mean([np.log(b["ratio"][i]) for b in boxes]))) for i in (0, 1)]), default=float, indent=0))
    t = (ROOT / "docs/seasalt_page_template.html").read_text()
    js = json.dumps(D, default=lambda v: float(v), ensure_ascii=False)
    (O / "page").mkdir(exist_ok=True)
    (O / "page/index.html").write_text(t.replace("/*DATA*/null", js))


if __name__ == "__main__":
    main()
