"""Vertical profiles of the ATom aircraft campaigns: extinction, sea salt (fine, coarse), sulfate and CCN.  [2026-12-18]

Source: ATom Comprehensive Aerosol Properties V2 (Brock et al. 2021; ORNL DAAC 2111).
  profiles file  640 climbs and descents, means over 1 km layers; mass at STP, extinction at ambient humidity, pressure and temperature
  60 s file      one value per minute, with size distributions by particle type and CCN calculated from size and composition
layers()   mean profile over the usable ocean profiles 62-8 S (atom_marine.profiles: the same 95 that give the MEC), bootstrap over flight days
example()  one profile: the 60 s samples and the layer means
ccn()      CCN and the number of particles larger than a dry diameter, by type, in height layers
drivers()  which mass goes with CCN in the lowest kilometre
Out: figure/seasalt_constraint/atomv_{layers,ccn,number,drivers}.csv
Run: PYTHONPATH=py:. python py/atom_vertical.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

import atom_marine as am
import cameo_toolbox as ct

L550 = am.L550
BELTS = {"62-40°S": (-62, -40), "40-8°S": (-40, -8)}
MASS = {"sea salt, coarse": ["Sea_Salt_coarse"], "sea salt, fine": ["Sea_Salt_fine"], "sulfate": ["Sulfate_fine", "Sulfate_coarse"], "organics": ["OA_fine", "OA_coarse"]}
EXT = {"total": "ext_ambRH", "sea salt": "ext_sea_salt_ambRH", "sulfate and organics": "ext_sulfate_organic_ambRH", "biomass burning": "ext_biomass_burning_ambRH", "dust": "ext_dust_ambRH",
       "water": "ext_H2O_ambRH", "sea salt, dry": "ext_SS_dry_ambPT", "sulfate and organics, dry": "ext_sulfate_organic_dry_ambPT"}
DCUT = {"0.1 %": .14, "0.2 %": .09}                      # about the dry diameter that activates (kappa 0.6 and 0.5)


def boot(x, day, n=1000):
    """Mean over profiles per layer with 5-95 % from a bootstrap over flight days."""
    d, rng = np.unique(day), np.random.default_rng(3)
    s = np.array([np.nansum(x[day == u], 0) for u in d])
    c = np.array([np.isfinite(x[day == u]).sum(0) for u in d])
    i = rng.integers(0, len(d), (n, len(d)))
    with np.errstate(all="ignore"):
        b = s[i].sum(1) / c[i].sum(1)
        return s.sum(0) / c.sum(0), np.nanpercentile(b, 5, axis=0), np.nanpercentile(b, 95, axis=0)


def used():
    r = am.profiles(True)
    return r.loc[r.full & r.ocean & r.lat.between(-62, -8)]


def layers() -> pd.DataFrame:
    d, r = xr.open_dataset(am.SRC / "ATom_aerosol_profiles.nc", decode_times=False), used()
    i = r.index.to_numpy()
    g = lambda v: d[v].values[i].astype(float)
    fac = g("ambient_pressure") / 1013.25 * 273.15 / g("ambient_temperature")
    q = {}
    for k, v in MASS.items():
        a = [g(c) for c in v]
        q["mass", k] = (a[0] + (np.nan_to_num(a[1]) if len(a) > 1 else 0)) * fac                         # ug m-3, ambient
    so4, oa = q["mass", "sulfate"], q["mass", "organics"]
    for k, v in EXT.items():
        q["extinction", k] = g(v)[..., L550] * 1e6                                                       # Mm-1
    q["extinction", "sulfate (by volume share)"] = q["extinction", "sulfate and organics"] * (so4 / 1.8) / (so4 / 1.8 + oa / 1.35)
    q["humidity", "RH"] = g("RHw_DLH")
    rows = []
    for belt, (lo, hi) in {"62-8°S": (-62, -8), **BELTS}.items():
        k = r.lat.between(lo, hi).to_numpy()
        for (kind, name), x in q.items():
            m, a, b = boot(x[k], r.date.astype(str).to_numpy()[k])
            rows += [dict(belt=belt, kind=kind, name=name, z=z / 1e3, mean=u, lo=v, hi=w, n=int(c), profiles=int(k.sum())) for z, u, v, w, c in zip(d.mid_altitude.values, m, a, b, np.isfinite(x[k]).sum(0))]
    return pd.DataFrame(rows)


def samples() -> tuple[pd.DataFrame, xr.Dataset]:
    c = xr.open_dataset(am.SRC / "ATom_60s_aerosol_data.nc", decode_times=False)
    g = lambda v: c[v].values.astype(float)
    t = pd.DataFrame(dict(time=g("DateTime_UTC"), lat=g("latitude"), lon=g("longitude") % 360, z=g("gps_altitude") / 1e3, ext=g("ext_ambRHPT")[:, L550] * 1e6, RH=g("RHw_DLH"),
                          fac=g("ambient_pressure") / 1013.25 * 273.15 / g("ambient_temperature"), **{v: g(v) for v in ("SS_fine_calc", "SS_coarse_calc", "sulfate_fine_calc", "sulfate_coarse_calc",
                          "oa_fine_calc", "CCN_005", "CCN_010", "CCN_020", "CCN_050", "num_accum")}))
    t["day"] = np.floor(t.time / 86400).astype(int)
    D = c.Diameter.values.astype(float)
    dl = np.gradient(np.log10(D))
    for lab, cut in DCUT.items():
        for nm, v in (("all", "dndlogd"), ("sea salt", "SS_dndlogd"), ("sulfate and organics", "sulf_org_dndlogd"), ("biomass burning", "BB_dndlogd")):
            x = c[v].values
            t[f"N {nm} {lab}"] = np.where(np.isfinite(x).any(1), np.nansum(np.where(D > cut, x, 0) * dl, 1), np.nan)
    return t, c


def example(t) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """The usable profile in the windy belt with most 60 s samples: its samples and its layer means."""
    d, r = xr.open_dataset(am.SRC / "ATom_aerosol_profiles.nc", decode_times=False), used()
    s, e = d.Start_Date_Time_UTC.values, d.End_Date_Time_UTC.values
    a, b = np.minimum(s, e), np.maximum(s, e)
    q = r.loc[r.lat < -40]
    n = {i: int((t.time.between(a[i], b[i]) & t.ext.notna() & t.SS_coarse_calc.notna() & t.sulfate_fine_calc.notna()).sum()) for i in q.index}
    i = max(n, key=n.get)
    x = t.loc[t.time.between(a[i], b[i])].copy()
    g = lambda v: d[v].values[i].astype(float)
    f = g("ambient_pressure") / 1013.25 * 273.15 / g("ambient_temperature")
    lay = pd.DataFrame(dict(z=d.mid_altitude.values / 1e3, ext=g("ext_ambRH")[:, L550] * 1e6, ss_c=g("Sea_Salt_coarse") * f, ss_f=g("Sea_Salt_fine") * f, so4=g("Sulfate_fine") * f))
    return x, lay, r.loc[i]


def ccn(t) -> pd.DataFrame:
    s = t.loc[t.lat.between(-62, -8)].copy()
    s = s.loc[~ct.point_is_land(s.lon.values, s.lat.values)]
    s["layer"] = np.floor(s.z).clip(upper=11) + .5
    rows, v = [], ["CCN_010", "CCN_020", "CCN_050", "num_accum"] + [c for c in s if c.startswith("N ")]
    for belt, (lo, hi) in {"62-8°S": (-62, -8), **BELTS}.items():
        for z, g in s.loc[s.lat.between(lo, hi)].groupby("layer"):
            for c in v:
                h = g.dropna(subset=[c]).groupby("day")[c].mean()                                        # each flight day counts once
                if len(h) > 3:
                    rows.append(dict(belt=belt, z=z, name=c, mean=h.mean(), med=h.median(), p25=h.quantile(.25), p75=h.quantile(.75), days=len(h)))
    return pd.DataFrame(rows)


def drivers(t) -> pd.DataFrame:
    s = t.loc[t.lat.between(-62, -8) & (t.z < 1)].copy()
    s = s.loc[~ct.point_is_land(s.lon.values, s.lat.values)]
    s["sulfate"], s["sea salt, fine"], s["sea salt, coarse"], s["organics"] = s.sulfate_fine_calc, s.SS_fine_calc, s.SS_coarse_calc, s.oa_fine_calc
    h = s.groupby("day")[["CCN_010", "CCN_020", "CCN_050", "sulfate", "sea salt, fine", "sea salt, coarse", "organics", "lat"]].mean()
    rows = []
    for y in ("CCN_010", "CCN_020", "CCN_050"):
        for x in ("sulfate", "organics", "sea salt, fine", "sea salt, coarse"):
            q = h[[x, y]].dropna()
            q = q.loc[(q > 0).all(axis=1)]
            rows.append(dict(ccn=y, mass=x, r=np.log(q).corr().iloc[0, 1], rank=q.corr("spearman").iloc[0, 1], days=len(q)))
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 300)
    L = layers()
    L.to_csv(am.OUT / "atomv_layers.csv", index=False)
    w = L.loc[L.belt == "62-8°S"].pivot(index="z", columns=["kind", "name"], values="mean")
    print(L.groupby("belt").profiles.first(), "\n", w.round(3).to_string())
    e = w["extinction"]
    print("column AOD", (e.sum() * 1e-3).round(4).to_dict(), "\ncolumn mass mg m-2", w["mass"].sum().round(2).to_dict(), "\nshare below 1 and 2 km", {k: (round(v.iloc[0] / v.sum(), 2), round(v.iloc[:2].sum() / v.sum(), 2)) for k, v in w.items()})
    t, _ = samples()
    C, R = ccn(t), drivers(t)
    C.to_csv(am.OUT / "atomv_ccn.csv", index=False), R.to_csv(am.OUT / "atomv_drivers.csv", index=False)
    print(C.pivot(index=["belt", "z"], columns="name", values="mean").round(1).to_string(), "\n", R.round(2).to_string())
    x, lay, info = example(t)
    print(info.to_string(), "\n", lay.round(3).to_string(), len(x))


if __name__ == "__main__":
    main()
