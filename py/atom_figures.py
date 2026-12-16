"""Data for the ATom figures of the paper page and the model-variable table.  [2026-12-16]

tracks     profiles per campaign, usable or not
vertical   mean sea-salt mass per 1 km layer, ATom and the AeroCom models with mmrss, at the same profiles (ocean 62-8 S,
           model month of 2010). Model mixing ratio is read at the aircraft's pressure and turned into mass with the
           aircraft's own air density, so a different model temperature does not enter.
mec_rh     sea-salt MEC of each profile against RH in the sea-salt layer, and its median in RH bins
size       mean sea-salt volume size distribution below 2 km (60 s data), dry and ambient
inventory  which AeroCom model archived which variable (yes/no), with vertical profiles marked
Out: figure/seasalt_constraint/atomfig_*.csv        Run: sbatch jobs/seasalt_sensitivity.sbatch atom_figures
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import xarray as xr

import ap3_extra_vars as ex
from atom_marine import OUT, ROOT, SRC

R_AIR = 287.05
GROUPS = {"Sea-salt AOD, burden, emission": None, "Surface mass": ["sconcss"], "Vertical profile of sea salt": ["mmrss"], "Vertical profile of extinction": ["ec550aer", "ec550dryaer"],
          "Deposition, dry and wet": ["dryss", "wetss"], "AOD of aerosol water": ["od550aerh2o"], "Fine-mode AOD": ["od550lt1aer"], "Fine-mode sea-salt AOD": ["od550lt1ss"],
          "Relative humidity": ["rh"], "Boundary-layer height": ["bldep"], "10 m or surface wind": ["uas", "vas", "ua10"]}


def southern(col: pd.DataFrame) -> pd.DataFrame:
    return col.loc[col.full & col.ocean & col.lat.between(-62, -8)]


def model_profiles(sh: pd.DataFrame) -> pd.DataFrame:
    with xr.open_dataset(SRC / "ATom_aerosol_profiles.nc", decode_times=False) as d:
        v = lambda n: d[n].values.astype(float)[sh.index]  # noqa: E731
        P, T, alt = v("ambient_pressure") * 100, v("ambient_temperature"), d["mid_altitude"].values.astype(float)
        obs = (v("Sea_Salt_fine") + v("Sea_Salt_coarse")) * (P / 101325 * 273.15 / T)
    use = np.isfinite(obs) & np.isfinite(P * T)
    rows = []

    def add(name, x):
        x = np.where(use, x, np.nan)
        for k, a in enumerate(alt):
            if use[:, k].sum() >= 20:
                rows.append(dict(source=name, alt=a, n=int(use[:, k].sum()), mean=np.nanmean(x[:, k]), median=np.nanmedian(x[:, k])))
    add("ATom", obs)
    for f in sorted((ROOT / "Data/AP3_raw_extra").glob("AEROCOM*/*/renamed/*_mmrss_ModelLevel_2010_monthly.nc")):
        model = f.parents[1].name
        try:
            with xr.open_dataset(f, decode_times=False) as raw:
                raw = ex.to_std(raw, "mmrss")
                q = ex.clean(raw["mmrss"])
                q = q.assign_coords(time=ex.month_axis(raw, f.name))
                lev = [d for d in q.dims if d not in ("time", "lat", "lon")][0]
                q = q.drop_vars(lev, errors="ignore")
                p, _, note = ex.pressure(raw, q)
                p = p.drop_vars(lev, errors="ignore")
                px = lambda x: xr.DataArray(x, dims="p")  # noqa: E731
                lon = px(sh.lon.values if float(raw.lon.max()) > 180 else (sh.lon.values + 180) % 360 - 180)
                at = dict(lat=px(sh.lat.values), lon=lon)
                qs = q.isel(time=px(sh.month.values - 1)).sel(**at, method="nearest").transpose("p", lev).values
                ps = p
                if "time" in p.dims:
                    ps = p.assign_coords(lat=q.lat, lon=q.lon).isel(time=px(sh.month.values - 1)).sel(**at, method="nearest").transpose("p", lev)
                ps = np.broadcast_to(np.asarray(ps.values, float), qs.shape)
        except Exception as exc:                                # one unreadable archive must not stop the others, but is named
            print(f"{model}: skipped ({type(exc).__name__}: {exc})")
            continue
        x = np.full(P.shape, np.nan)
        for i in range(len(sh)):
            o = np.argsort(ps[i])
            x[i] = np.interp(np.log(P[i]), np.log(ps[i][o]), np.nan_to_num(qs[i][o]))
        add(re.sub(r"(-met2010)?_.*", "", model) + (" v3" if model.endswith("-v3") else ""), x * P / (R_AIR * T) * 1e9)
        print(model, note, qs.shape)
    return pd.DataFrame(rows)


def mec_rh(sh: pd.DataFrame) -> None:
    g = sh.loc[sh.B_SS > 0, ["RH_ss", "AOD_SS", "AOD_SS_dry", "B_SS", "lat", "month"]].dropna()
    g = g.assign(MEC=g.AOD_SS / g.B_SS, MEC_dry=g.AOD_SS_dry / g.B_SS)
    g.round(4).to_csv(OUT / "atomfig_mec_rh.csv", index=False)
    b = g.groupby(pd.cut(g.RH_ss, [0, 60, 70, 75, 80, 85, 100]), observed=True)
    print("MEC in RH bins (sums over sums)\n", pd.DataFrame(dict(n=b.size(), wet=b.AOD_SS.sum() / b.B_SS.sum(), dry=b.AOD_SS_dry.sum() / b.B_SS.sum())).round(2).to_string(),
          "\nr(ln MEC, RH)", round(np.corrcoef(np.log(g.MEC), g.RH_ss)[0, 1], 2))


def size() -> None:
    with xr.open_dataset(SRC / "ATom_60s_aerosol_data.nc", decode_times=False) as d:
        la, al, D = d.latitude.values, d.gps_altitude.values, d.Diameter.values.astype(float)
        al = al / (1 if np.nanmax(al) > 100 else 1e-3)
        k = (la > -62) & (la < -8) & (al < 2000)
        # same air for dry and ambient: STP to ambient density
        fac = (d.ambient_pressure.values / 1013.25 * 273.15 / d.ambient_temperature.values)[k][:, None]
        vol = lambda n, f=1.0: np.nanmean(d[n].values[k] * f, 0) * np.pi / 6 * D**3  # noqa: E731
        unit = {n: d[n].attrs.get("long_name", "") for n in ("SS_dndlogd", "SS_dndlogd_ambRH")}
        t = pd.DataFrame(dict(D=D, dry=vol("SS_dndlogd", fac), ambient=vol("SS_dndlogd_ambRH", fac if "STP" in unit["SS_dndlogd_ambRH"] else 1.0)))
    print("size distribution basis", unit, "samples", int(k.sum()))
    t.to_csv(OUT / "atomfig_size.csv", index=False)
    dl = np.gradient(np.log10(t.D))
    for c in ("dry", "ambient"):
        cum = np.cumsum(t[c] * dl) / (t[c] * dl).sum()
        print(c, "volume (um3 cm-3)", round(float((t[c] * dl).sum()), 2), "median volume diameter", round(float(np.interp(.5, cum, t.D)), 2),
              "share above 5 um", round(float(1 - np.interp(5, t.D, cum)), 2), "share below 1 um", round(float(np.interp(1, t.D, cum)), 3))


def inventory() -> None:
    v = pd.read_csv(ROOT / "Data/tables/ap3_candidate_variables.csv").set_index("model")
    rows = [dict(model=m, **{g: 1 if cols is None else int(v.loc[m, [c for c in cols if c in v]].max() > 0) for g, cols in GROUPS.items()}) for m in v.index]
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "atomfig_inventory.csv", index=False)
    print(t.set_index("model").to_string())


def main() -> None:
    col = pd.read_parquet(SRC / "atom_profile_columns.parquet")
    y, m = col.time.dt.year, col.time.dt.month
    col["campaign"] = np.select([y == 2016, (y == 2017) & (m < 7), y == 2017], [1, 2, 3], 4)
    col[["lat", "lon", "campaign", "full", "ocean"]].round(2).to_csv(OUT / "atomfig_tracks.csv", index=False)
    print("profiles / usable per campaign", col.groupby("campaign").full.agg(["size", "sum"]).to_dict("index"))
    sh = southern(col)
    V = model_profiles(sh)
    V.to_csv(OUT / "atomfig_vertical.csv", index=False)
    w = V.pivot_table(index="alt", columns="source", values="mean", sort=False)
    print("mean sea salt, ug m-3\n", w.round(4).to_string())
    mec_rh(sh)
    size()
    inventory()


if __name__ == "__main__":
    main()
