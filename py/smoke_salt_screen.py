"""Where do smoke and sea salt share the column over the ocean?  [2026-12-17]

Screens the ocean for boxes and months with enough sea salt AND enough biomass-burning aerosol to test a split of the AOD with
AE and 1-SSA together. Shares are of the sum of species AODs, median over the AeroCom models that pass the water check of
marine_region_screen.py. Candidate boxes get the observed AOD and 1-SSA of the 1 deg caches.
Out: figure/seasalt_constraint/smoke_screen_{boxes,cells}.csv
Run: PYTHONPATH=py:. python py/smoke_salt_screen.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import cameo_toolbox as ct
import marine_region_screen as ms

# (lon 0-360, lat), all months are screened
BOXES = {
    "SE Atlantic, outflow core": ((350, 12), (-20, -5)),
    "SE Atlantic 15-25S": ((345, 13), (-25, -15)),
    "SE Atlantic 20-35S": ((345, 16), (-35, -20)),
    "S Atlantic 25-40S, west": ((310, 340), (-40, -25)),
    "S Atlantic 25-40S, centre": ((335, 10), (-40, -25)),
    "SW Indian Ocean 22-35S": ((33, 60), (-35, -22)),
    "SW Indian Ocean 30-42S": ((30, 70), (-42, -30)),
    "Mozambique Channel": ((35, 48), (-26, -12)),
    "Timor and Arafura Sea": ((115, 140), (-15, -8)),
    "Tasman Sea": ((150, 175), (-42, -28)),
    "Gulf of Guinea": ((350, 10), (-5, 4)),
    "Trop. Atlantic 5-15S, west": ((325, 350), (-15, -5)),
}


def main():
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    data = {v: ms.load_var(v) for v in ["od550aer", "abs550aer"] + ms.SPECIES}
    lon2, lat2 = np.meshgrid(ms.LON, ms.LAT)
    ocean = ~ct.point_is_land(lon2, lat2)
    lo1, la1 = np.meshgrid(ms.LON1, ms.LAT1)
    ocean1 = ~ct.point_is_land(lo1, la1)
    ok = []
    for m in data["od550aer"]:
        if all(m in data[s] for s in ms.SPECIES):
            r = sum(data[s][m] for s in ms.SPECIES) / data["od550aer"][m]
            if np.nanmedian(r[:, ocean]) >= .8:
                ok.append(m)
    print(len(ok), "models:", ok)
    tot = {m: sum(data[s][m] for s in ms.SPECIES) for m in ok}
    F = {"f_ss": [data["od550ss"][m] / tot[m] for m in ok], "f_bb": [(data["od550bc"][m] + data["od550oa"][m]) / tot[m] for m in ok],
         "f_du": [data["od550dust"][m] / tot[m] for m in ok], "f_so4": [data["od550so4"][m] / tot[m] for m in ok], "AOD_ss": [data["od550ss"][m] for m in ok],
         "AOD": [data["od550aer"][m] for m in ok], "AAOD": [data["abs550aer"][m] for m in ok if m in data["abs550aer"]]}
    M = {k: np.nanmedian(v, axis=0) for k, v in F.items()}
    cell = pd.DataFrame([dict(month=t + 1, lat=ms.LAT[i], lon=ms.LON[j], **{k: M[k][t, i, j] for k in M}) for t in range(12) for i, j in zip(*np.where(ocean & (np.abs(lat2) < 60)))])
    good = cell.loc[cell.f_ss.between(.3, .65) & (cell.f_bb >= .2) & (cell.f_du < .1) & (cell.AOD_ss >= .03)]
    good.round(4).to_csv(ms.OUT / "smoke_screen_cells.csv", index=False)
    g = good.assign(lat10=(np.floor(good.lat / 10) * 10).astype(int), lon20=(np.floor(good.lon / 20) * 20).astype(int))
    print("\ncells with 30-65 % sea salt, >= 20 % BC+OA, < 10 % dust, sea-salt AOD >= 0.03; count per 10 x 20 deg\n",
          g.groupby(["lat10", "lon20", "month"]).size().unstack(fill_value=0).loc[lambda d: d.sum(axis=1) > 15].to_string())
    rows = []
    for n, (lo, la) in BOXES.items():
        w = ms.box_weights(lo, la, ocean)
        for t in range(12):
            per = {k: [ms.wmean(x[t], w) for x in v] for k, v in F.items()}
            rows.append(dict(box=n, month=t + 1, **{k: np.nanmedian(v) for k, v in per.items()}, ss_lo=np.nanpercentile(per["f_ss"], 16), ss_hi=np.nanpercentile(per["f_ss"], 84),
                             **{k: v for k, v in ms.obs_box(lo, la, (t + 1,), ocean1).items() if k.endswith(("AOD", "SSA", "cover"))}))
    R = pd.DataFrame(rows)
    R.to_csv(ms.OUT / "smoke_screen_boxes.csv", index=False)
    print("\n", R.loc[R.f_bb >= .18].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
