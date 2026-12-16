"""Per-box tables for the region sheets of the result page (Appendix "Box by box").  [2026-12-16]

region_members.csv  one row per box, ensemble and member: season means of AOD, AE, share, E, B, lifetime, MEC, rain
region_cycle.csv    month by month: median and 16-84 % of AOD, sea-salt AOD and burden per ensemble
The observed cycle comes from ver_v3_other_months.csv, the wind cycle from era5_wind_monthly.csv.
Run: part of jobs/seasalt_ae_rerun.sbatch
"""
import numpy as np
import pandas as pd

import seasalt_sensitivity as ss

if __name__ == "__main__":
    m = ss.monthly()
    S = ss.season_frame(m)
    S = S.loc[S.region.isin(ss.SIX)].replace([np.inf, -np.inf], np.nan)
    t = pd.DataFrame(dict(region=S.region, set=S.ppe_id, model=S.model, AOD=S.od550aer, AOD_SS=S.AOD_SS, AE=S.AE, f=S.f_SS, E=S.E * 86400e6,
                          B=S.loadss * 1e6, tau=S.tau, MEC=S.MEC_SS, Pr=S.precip_x))
    t.to_csv(ss.OUT / "region_members.csv", index=False)
    rows = []
    for mo in range(1, 13):
        F = ss.season_frame(m, {r: [mo] for r in ss.SIX})
        F = F.loc[F.region.isin(ss.SIX)].replace([np.inf, -np.inf], np.nan)
        F["B"] = F.loadss * 1e6
        q = F.groupby(["region", "ppe_id"])[["od550aer", "AOD_SS", "B"]].quantile([.16, .5, .84]).unstack()
        q.columns = [f"{a}_{int(b * 100)}" for a, b in q.columns]
        rows.append(q.reset_index().assign(month=mo))
    pd.concat(rows).to_csv(ss.OUT / "region_cycle.csv", index=False)
    print(t.groupby(["region", "set"]).median(numeric_only=True).round(3).to_string())
