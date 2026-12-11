"""Screen ocean regions for a clean marine (sea salt + sulfate) constraint, AeroCom AP3 2010.

Question (2026-12-07): are SAO_SOND / SPO_DJF / STPO_AMJ the best boxes for constraining the
non-absorbing marine AOD, or do cleaner boxes exist with less dust / fire / pollution inflow?

Inputs: Data/AP3_processed_monthly/<var>/<model>_<var>_processed.nc (monthly 2010).
Every model is put on one 2.5 deg grid (nearest neighbour; the screen compares box means only).

Shares are taken of the **sum of species AODs** (SS + SO4 + BC + OA + DU), not of od550aer,
because some models report species AODs without water. A model enters the share statistics
only if it has all five species AODs and its ocean-median species sum / od550aer >= 0.8
(drops species-without-water models). AOD and AAOD use every model that has them.

Outputs (figure/seasalt_constraint/):
  SC8_region_screen.png  maps of the ensemble-median non-marine share, SS share and SS AOD spread
  region_screen.csv      box statistics for current and candidate boxes

Run: .venv-1/bin/python py/marine_region_screen.py
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

import cameo_toolbox as ct  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "Data" / "AP3_processed_monthly"
OUT = ROOT / "figure" / "seasalt_constraint"
SPECIES = ["od550ss", "od550so4", "od550bc", "od550oa", "od550dust"]
VARS = ["od550aer", "abs550aer", "loadss", "emiss"] + SPECIES
LON = np.arange(0.0, 360.0, 2.5)
LAT = np.arange(-88.75, 90.0, 2.5)
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11),
           "SOND": (9, 10, 11, 12), "AMJ": (4, 5, 6)}

# (lon_range 0-360, lat_range, season); "current" boxes copied from py/regions.py
BOXES = {
    "SAO_SOND (current)": ((320, 10), (-60, -25), "SOND"),
    "SPO_DJF (current)": ((200, 260), (-62, -42), "DJF"),
    "STPO_AMJ (current)": ((212.0, 277.4), (-22.9, -1.05), "AMJ"),
    "SAO-south SOND": ((320, 20), (-60, -42), "SOND"),
    "SAO-south DJF": ((320, 20), (-60, -42), "DJF"),
    "SIO DJF": ((40, 110), (-60, -42), "DJF"),
    "SIO SOND": ((40, 110), (-60, -42), "SOND"),
    "SPO-wide DJF": ((180, 270), (-62, -42), "DJF"),
    "SPO-wide SOND": ((180, 270), (-62, -42), "SOND"),
    "STPO-west AMJ": ((180, 250), (-30, -8), "AMJ"),
    "STPO-west DJF": ((180, 250), (-30, -8), "DJF"),
    "SSPO AMJ": ((180, 265), (-42, -25), "AMJ"),
    "SSPO DJF": ((180, 265), (-42, -25), "DJF"),
    "SSPO SOND": ((180, 265), (-42, -25), "SOND"),
}


def load_var(var: str) -> dict:
    out = {}
    for f in sorted(glob.glob(str(BASE / var / f"*_{var}_processed.nc"))):
        model = os.path.basename(f).replace(f"_{var}_processed.nc", "")
        with xr.open_dataset(f) as ds:
            da = ds[var] if var in ds else ds[list(ds.data_vars)[0]]
            lon = da["lon"].values % 360.0
            da = da.assign_coords(lon=lon).sortby("lon").sortby("lat")
            da = da.interp(lon=LON, lat=LAT, method="nearest",
                           kwargs={"fill_value": None}).load()
            if da.sizes.get("time", 0) != 12:
                continue
            da = da.where(np.isfinite(da) & (da > -1e10))
            out[model] = da.values.astype("float64")  # (12, lat, lon)
    return out


def season_mean(a: np.ndarray, months) -> np.ndarray:
    idx = [m - 1 for m in months]
    return np.nanmean(a[idx], axis=0)


def box_weights(lon_range, lat_range, ocean):
    lo, hi = lon_range
    lon2, lat2 = np.meshgrid(LON, LAT)
    inlon = (lon2 >= lo) & (lon2 <= hi) if lo <= hi else (lon2 >= lo) | (lon2 <= hi)
    inside = inlon & (lat2 >= lat_range[0]) & (lat2 <= lat_range[1]) & ocean
    return np.where(inside, np.cos(np.deg2rad(lat2)), 0.0)


def wmean(field, w):
    ok = np.isfinite(field) & (w > 0)
    return float(np.sum(field[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else np.nan


OBS = {"SPEXone": (ROOT / "Data/cache/dashboard/spexone_1deg.npz", [(2024, m) for m in range(8, 13)] + [(2025, m) for m in range(1, 8)]),
       "POLDER": (ROOT / "Data/cache/dashboard/polder_1deg.npz", [(2010, m) for m in range(1, 13)])}
LAT1 = np.arange(-89.5, 90.0, 1.0)
LON1 = np.arange(0.5, 360.0, 1.0)


def obs_box(lon_r, lat_r, months, ocean1):
    """Box means of the 1 deg obs caches (dashboard/obsmap.py): AOD, AE 550-865, 1-SSA, sampled share."""
    lo, hi = lon_r
    lon2, lat2 = np.meshgrid(LON1, LAT1)
    inlon = (lon2 >= lo) & (lon2 <= hi) if lo <= hi else (lon2 >= lo) | (lon2 <= hi)
    box = inlon & (lat2 >= lat_r[0]) & (lat2 <= lat_r[1]) & ocean1
    w = np.cos(np.deg2rad(lat2))
    out = {}
    for name, (path, ym) in OBS.items():
        z = np.load(path)
        sel = [i for i, (y, m) in enumerate(zip(z["year"], z["month"])) if (int(y), int(m)) in ym and int(m) in months]
        if not sel:
            continue
        cover, vals = [], {k: [] for k in ("aod", "ae865", "ssa")}
        for i in sel:
            ok = box & np.isfinite(z["aod"][i])
            cover.append(ok.sum() / box.sum())
            for k in vals:
                f = z[k][i]
                g = ok & np.isfinite(f)
                vals[k].append(np.sum(f[g] * w[g]) / np.sum(w[g]) if g.any() else np.nan)
        out[f"{name}_cover"] = float(np.mean(cover))
        out[f"{name}_AOD"] = float(np.nanmean(vals["aod"]))
        out[f"{name}_AE865"] = float(np.nanmean(vals["ae865"]))
        out[f"{name}_1-SSA"] = float(1.0 - np.nanmean(vals["ssa"]))
    return out


def main():
    data = {v: load_var(v) for v in VARS}
    lon2, lat2 = np.meshgrid(LON, LAT)
    ocean = ~ct.point_is_land(lon2, lat2)
    lo1, la1 = np.meshgrid(LON1, LAT1)
    ocean1 = ~ct.point_is_land(lo1, la1)

    full = [m for m in data["od550aer"] if all(m in data[s] for s in SPECIES)]
    share_models = []
    for m in full:
        ssum = sum(data[s][m] for s in SPECIES)
        ratio = np.nanmedian((ssum / data["od550aer"][m])[:, ocean])
        if ratio >= 0.8:
            share_models.append(m)
    print(f"{len(data['od550aer'])} models with AOD; {len(share_models)} pass the species-share QC:")
    print("  " + ", ".join(share_models))

    rows = []
    maps = {}
    for sname, months in SEASONS.items():
        fnm, fss, fso4, lnss = [], [], [], []
        for m in share_models:
            sp = {s: season_mean(data[s][m], months) for s in SPECIES}
            tot = sum(sp.values())
            fnm.append((sp["od550bc"] + sp["od550oa"] + sp["od550dust"]) / tot)
            fss.append(sp["od550ss"] / tot)
            fso4.append(sp["od550so4"] / tot)
            lnss.append(np.log(np.where(sp["od550ss"] > 0, sp["od550ss"], np.nan)))
        maps[sname] = dict(fnm=np.nanmedian(fnm, axis=0), fss=np.nanmedian(fss, axis=0),
                           sdss=np.nanstd(lnss, axis=0))

    for name, (lon_r, lat_r, sname) in BOXES.items():
        months = SEASONS[sname]
        w = box_weights(lon_r, lat_r, ocean)
        per = []
        for m in data["od550aer"]:
            r = dict(model=m)
            aod = season_mean(data["od550aer"][m], months)
            r["AOD"] = wmean(aod, w)
            if m in data["abs550aer"]:
                r["AAOD"] = wmean(season_mean(data["abs550aer"][m], months), w)
            if m in share_models:
                sp = {s: wmean(season_mean(data[s][m], months), w) for s in SPECIES}
                tot = sum(sp.values())
                r["f_nonmarine"] = (sp["od550bc"] + sp["od550oa"] + sp["od550dust"]) / tot
                r["f_dust"] = sp["od550dust"] / tot
                r["f_ss"] = sp["od550ss"] / tot
                r["f_so4"] = sp["od550so4"] / tot
                r["AOD_ss"] = sp["od550ss"]
            if m in data["od550ss"] and m in data["loadss"]:
                load = wmean(season_mean(data["loadss"][m], months), w)
                odss = wmean(season_mean(data["od550ss"][m], months), w)
                r["MEC_ss"] = odss / (load * 1e3) if load > 0 else np.nan  # kg m-2 -> g m-2
                if m in data["emiss"]:
                    emi = wmean(season_mean(data["emiss"][m], months), w)
                    r["tau_ss_d"] = load / emi / 86400.0 if emi > 0 else np.nan
            per.append(r)
        p = pd.DataFrame(per)

        def q(c, f=np.nanmedian):
            return f(p[c].values) if c in p else np.nan

        def lnsd(c):
            v = p[c].values if c in p else np.array([])
            v = v[np.isfinite(v) & (v > 0)]
            return float(np.std(np.log(v))) if len(v) > 2 else np.nan

        rows.append(dict(
            box=name, lon=f"{lon_r[0]}–{lon_r[1]}", lat=f"{lat_r[0]}–{lat_r[1]}", season=sname,
            n_share=int(p["f_nonmarine"].notna().sum()) if "f_nonmarine" in p else 0,
            f_nonmarine_med=q("f_nonmarine"), f_nonmarine_p90=q("f_nonmarine", lambda v: np.nanpercentile(v, 90)),
            f_dust_med=q("f_dust"), f_ss_med=q("f_ss"), f_so4_med=q("f_so4"),
            AOD_med=q("AOD"), AAOD_over_AOD_med=np.nanmedian(p["AAOD"] / p["AOD"]) if "AAOD" in p else np.nan,
            sd_ln_AOD_ss=lnsd("AOD_ss"), sd_ln_MEC_ss=lnsd("MEC_ss"), sd_ln_tau_ss=lnsd("tau_ss_d"),
            MEC_ss_med=q("MEC_ss"), tau_ss_med_d=q("tau_ss_d"), **obs_box(lon_r, lat_r, months, ocean1)))
    tab = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT / "region_screen.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(tab.round(3).to_string(index=False))

    # maps
    fig, axes = plt.subplots(3, 4, figsize=(22, 11), constrained_layout=True)
    specs = [("fnm", "non-marine share (BC+OA+DU)/ΣAOD", "magma_r", 0, 0.3),
             ("fss", "sea-salt share SS/ΣAOD", "Blues", 0, 1),
             ("sdss", "model spread: sd of ln AOD_SS", "viridis", 0, 1.5)]
    for i, (key, lab, cmap, vmin, vmax) in enumerate(specs):
        for j, s in enumerate(["DJF", "MAM", "JJA", "SON"]):
            ax = axes[i, j]
            f = np.where(ocean, maps[s][key], np.nan)
            pc = ax.pcolormesh(LON, LAT, f, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest")
            ax.contour(LON, LAT, (~ocean).astype(float), levels=[0.5], colors="0.3", linewidths=0.6)
            for name, (lon_r, lat_r, sname) in BOXES.items():
                if sname not in (s, "SOND" if s == "SON" else "", "AMJ" if s == "MAM" else ""):
                    continue
                lo, hi = lon_r
                cur = "current" in name
                segs = [(lo, hi)] if lo <= hi else [(lo, 360), (0, hi)]
                for a, b in segs:
                    ax.add_patch(plt.Rectangle((a, lat_r[0]), b - a, lat_r[1] - lat_r[0], fill=False,
                                               ec="red" if cur else "cyan", lw=1.6 if cur else 1.1,
                                               ls="-" if cur else "--"))
            ax.set_title(f"{s}: {lab}", fontsize=10)
            ax.set_ylim(-75, 75)
            if j == 3:
                fig.colorbar(pc, ax=ax, shrink=0.85)
    fig.suptitle(f"SC8  AeroCom AP3 2010 ensemble median ({len(share_models)} models with all species AODs incl. "
                 "water). Red: current sea-salt boxes; cyan dashed: candidates (SON panels also show SOND, "
                 "MAM panels AMJ)", fontsize=12)
    fig.savefig(OUT / "SC8_region_screen.png", dpi=110)


if __name__ == "__main__":
    main()
