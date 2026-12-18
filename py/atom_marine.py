"""ATom in-situ check of the marine optical chain (docs/SEASALT_CONSTRAINT_PLAN.md 6.5).

From ATom Comprehensive Aerosol Properties V2 (Brock et al. 2021, ORNL DAAC 2111), per
profile over the ocean: sea-salt MEC (dry and ambient), sea-salt share of AOD, AE, column
SSA, aerosol-water share, free-tropospheric and fine share of the sea-salt mass. The
models are sampled at the profile position (nearest cell) and calendar month; model years
differ from 2016-18, so only ratios are compared.

File problems found (2026-12-14), handled here:
  * tau_sea_salt equals tau_dust, and the ambient sea-salt AOD sits in
    tau_biomass_burning: the ambient species taus are mislabelled. All optical depths are
    integrated here from the layer extinctions (ext_*), which are self-consistent.
  * mass is labelled STP, extinction ambient. `basis_check` tests the size distributions
    against the extinction with Mie theory.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ifs_dry

import ae_pair as ap
import xarray as xr

import cameo_toolbox as ct
import regional_aggregates as ra
import regions as reg

ROOT = Path(__file__).resolve().parents[1]
# SRC, OUT = ROOT / "Data" / "ATom", ROOT / "figure" / "seasalt_constraint"  # [2026-12-16, old]
SRC, OUT = ROOT / "Data" / "ATom", ap.OUT
BASE = ROOT / "Data" / "AP3_processed_monthly"
DZ = 1000.0
L550, L870, L440 = 5, 7, 3       # 550, 870, 440 nm
GROUPS = {"SH ocean 62-8S": None, "SAO box": "SAO_SOND", "SSPO box": "SSPO_AMJ", "STPO_W box": "STPO_W_AMJ"}


# --- Mie (Bohren & Huffman), only for the basis check -----------------------------------
def qext(x, m):
    nmax = int(x + 4 * x ** (1 / 3) + 2)
    nmx = int(max(nmax, abs(m * x)) + 15)
    d = np.zeros(nmx + 1, complex)
    for n in range(nmx, 0, -1):
        d[n - 1] = n / (m * x) - 1 / (d[n] + n / (m * x))
    p0, p1, c0, c1, q = np.cos(x), np.sin(x), -np.sin(x), np.cos(x), 0.0
    for n in range(1, nmax + 1):
        psi, chi = (2 * n - 1) / x * p1 - p0, (2 * n - 1) / x * c1 - c0
        xi, xi1 = complex(psi, -chi), complex(p1, -c1)
        a = ((d[n] / m + n / x) * psi - p1) / ((d[n] / m + n / x) * xi - xi1)
        b = ((m * d[n] + n / x) * psi - p1) / ((m * d[n] + n / x) * xi - xi1)
        q += (2 * n + 1) * (a + b).real
        p0, p1, c0, c1 = p1, psi, c1, chi
    return 2 / x**2 * q


def basis_check():
    """Slope of ln(ext_dry / ext_Mie(dN/dlogD)) on ln(ambient/STP density): 1 = STP, 0 = ambient."""
    f = xr.open_dataset(SRC / "ATom_60s_aerosol_data.nc", decode_times=False)
    D = f["Diameter"].values.astype(float)
    dl = np.gradient(np.log10(D))
    Q = np.array([qext(np.pi * d / 0.55, complex(1.52, 0)) for d in D])
    ext = np.nansum(f["dndlogd"].values * dl * np.pi / 4 * D**2 * Q, 1)      # cm-3 um2 = 1e-6 m-1
    obs = f["ext_dry_ambPT"].values[:, L550] * 1e6
    fac = f["ambient_pressure"].values / 1013.25 * 273.15 / f["ambient_temperature"].values
    ok = np.isfinite(ext * obs * fac) & (ext > 0) & (obs > 0)
    r = np.log(obs[ok] / ext[ok])
    lf = np.log(fac[ok])
    edges = [0.2, 0.35, 0.5, 0.65, 0.8, 1.1]
    med = [(np.median(r[(fac[ok] >= a) & (fac[ok] < b)]), np.median(lf[(fac[ok] >= a) & (fac[ok] < b)]))
           for a, b in zip(edges[:-1], edges[1:]) if ((fac[ok] >= a) & (fac[ok] < b)).sum() > 50]
    med = np.array(med)
    slope = np.polyfit(med[:, 1], med[:, 0], 1)[0]
    print("basis check: density factor -> obs/Mie:", {round(float(np.exp(l)), 2): round(float(np.exp(m)), 2) for m, l in med},
          f"slope {slope:.2f} (1 = STP number, 0 = ambient)")
    D3 = np.pi / 6 * D**3
    v = np.nansum(f["SS_dndlogd"].values * D3 * dl, 1)
    ms = (f["SS_fine_calc"] + f["SS_coarse_calc"]).values
    q = (v > 0.5) & np.isfinite(ms)
    print(f"sea-salt mass / sea-salt dry volume, samples with > 0.5 um3 cm-3: {np.nanmedian(ms[q] / v[q]):.2f} g cm-3 (n={q.sum()})")
    return slope


# --- profiles -----------------------------------------------------------------------------
def profiles(stp: bool) -> pd.DataFrame:
    d = xr.open_dataset(SRC / "ATom_aerosol_profiles.nc", decode_times=False)
    g = lambda v: d[v].values.astype(float)
    P, T = g("ambient_pressure"), g("ambient_temperature")
    fac = P / 1013.25 * 273.15 / T if stp else np.ones_like(P)
    ssf, ssc = g("Sea_Salt_fine") * fac, g("Sea_Salt_coarse") * fac          # ug m-3
    so4 = (np.nan_to_num(g("Sulfate_fine")) + np.nan_to_num(g("Sulfate_coarse"))) * fac
    mass = ssf + ssc
    tot = sum(np.nan_to_num(g(v)) for v in ("OA_fine", "OA_coarse", "Dust_fine", "Dust_coarse", "BC_SP2",
                                            "Nitrate_fine", "Alkali_salts_fine", "Alkali_salts_coarse")) * fac
    E = {k: g(v) for k, v in dict(amb="ext_ambRH", dry="ext_dry_ambPT", ss="ext_sea_salt_ambRH",
                                  ssd="ext_SS_dry_ambPT", h2o="ext_H2O_ambRH", so="ext_sulfate_organic_ambRH",
                                  du="ext_dust_ambRH", bb="ext_biomass_burning_ambRH").items()}
    # sea-salt layers count only where mass AND extinction exist
    ok = np.isfinite(mass) & np.isfinite(E["ss"][..., L550]) & np.isfinite(E["ssd"][..., L550])
    col = lambda x, m=None: np.nansum(np.where(m, x, np.nan) if m is not None else x, axis=1) * DZ
    t = pd.Timestamp("1904-01-01") + pd.to_timedelta(g("Mid_Date_Time_UTC"), unit="s")
    r = pd.DataFrame(dict(time=t, lat=g("mid_latitude"), lon=g("mid_longitude") % 360))
    r["month"], r["date"] = r.time.dt.month, r.time.dt.date
    r["full"] = ok[:, 0] & ok[:, 1] & (np.isfinite(E["amb"][..., L550]).sum(1) >= 6) & \
        np.isfinite(E["amb"][:, :3, L550]).all(1)
    r["AOD"], r["AOD_dry"] = col(E["amb"][..., L550]), col(E["dry"][..., L550])
    r["AOD440"], r["AOD870"] = col(E["amb"][..., L440]), col(E["amb"][..., L870])
    r["AOD_SS"], r["AOD_SS_dry"] = col(E["ss"][..., L550], ok), col(E["ssd"][..., L550], ok)
    r["AOD_SO4OA"], r["AOD_H2O"] = col(E["so"][..., L550]), col(E["h2o"][..., L550])
    r["AOD_DU_BB"] = col(E["du"][..., L550]) + col(E["bb"][..., L550])
    r["AAOD"] = col(g("abs_BC")[..., L550]) + col(g("abs_BrC")[..., L550])
    r["B_SS"], r["B_SSf"] = col(mass, ok) * 1e-6, col(ssf, ok) * 1e-6            # g m-2
    r["B_SSft"] = col(np.where(np.arange(13)[None] >= 2, mass, 0), ok) * 1e-6     # above 2 km
    r["B_SO4"], r["B_rest"] = col(so4) * 1e-6, col(tot) * 1e-6
    r["sconc"] = mass[:, 0]
    r["RH_ss"] = np.nansum(np.where(ok, mass * g("RHw_DLH"), 0), 1) / np.nansum(np.where(ok & np.isfinite(g("RHw_DLH")), mass, 0), 1)
    r["ocean"] = ~ct.point_is_land(r.lon.values, r.lat.values)
    return r


RATIOS = {  # name: (numerator, denominator)
    "MEC_SS": ("AOD_SS", "B_SS"), "MEC_SS_dry": ("AOD_SS_dry", "B_SS"), "f_SS": ("AOD_SS", "AOD"),
    "f_H2O": ("AOD_H2O", "AOD"), "growth_SS": ("AOD_SS", "AOD_SS_dry"), "ssfrac_ft": ("B_SSft", "B_SS"),
    "fine_mass_SS": ("B_SSf", "B_SS"), "AAOD_frac": ("AAOD", "AOD")}


def boot(g, num, den, n=2000, seed=0):
    """Ratio of means with a block bootstrap over flight days."""
    days = [x for _, x in g.groupby("date")[[num, den]]]
    s = np.array([[x[num].sum(), x[den].sum()] for x in days])
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(s), (n, len(s)))
    b = s[i].sum(1)
    lo, hi = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
    return s[:, 0].sum() / s[:, 1].sum(), lo, hi


def group(r, name):
    g = r.loc[r.full & r.ocean]
    box = GROUPS[name]
    if box is None:
        return g.loc[g.lat.between(-62, -8)]
    return g.loc[reg.points_in_region(g.lon.values, g.lat.values, box)]


# --- models at the profile positions --------------------------------------------------------
def sample(da, r):
    if "lat" not in da.dims:
        return None
    return da.sel(lat=xr.DataArray(r.lat.values, dims="p"), lon=xr.DataArray(r.lon.values, dims="p"), method="nearest")


def aerocom_at(r):
    V = ["od550aer", "od550ss", "od550so4", "loadss", "loadso4", "od865aer", "od870aer", "abs550aer",
         "od550aerh2o", "od550lt1aer", "od550lt1ss", "ssfrac_ft", "sconcss"]
    rows = []
    for model in ra.aerocom_model_names():
        rec = {}
        for v in V:
            da = ra._open_aerocom_var(model, v)
            if da is None or da.sizes.get("time") != 12:
                continue
            s = sample(da.sortby("lat").sortby("lon"), r).values
            rec[v] = s[r.month.values - 1, np.arange(len(r))]
        if {"od550aer", "od550ss", "loadss"} <= set(rec):
            rows.append(pd.DataFrame(rec).assign(model=model, p=r.index.values))
    return pd.concat(rows, ignore_index=True)


def ppe_at(r, pid):
    ds = ra.apply_burden_scale(ra.open_ensemble(pid), pid)
    V = [v for v in ("od550aer", "od550ss", "loadss", "od865aer", "abs550aer") if v in ds]
    mon = pd.to_datetime(ds.time.values).month
    out = {}
    for v in V:
        s = sample(ds[v], r).transpose("ens", "time", "p").values
        idx = np.array([int(np.where(mon == m)[0][-1]) for m in r.month])      # last 12 months for ICON
        out[v] = s[:, idx, np.arange(len(r))]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    slope = basis_check()
    stp = slope > 0.5
    print("mass treated as", "STP (converted to ambient)" if stp else "ambient")
    r = profiles(stp)
    r.to_parquet(SRC / "atom_profile_columns.parquet")
    print(f"{len(r)} profiles, {int(r.full.sum())} usable, {int((r.full & r.ocean).sum())} over ocean")
    print("sum of species / total ambient extinction (median):",
          round(float(((r.AOD_SS + r.AOD_SO4OA + r.AOD_DU_BB) / r.AOD)[r.full].median()), 3))
    rows = []
    for name in GROUPS:
        g = group(r, name)
        row = dict(group=name, n=len(g), days=g.date.nunique(), AOD=g.AOD.mean(), RH_ss=g.RH_ss.median(),
                   AE_550_870=-np.log(g.AOD.sum() / g.AOD870.sum()) / np.log(550 / 870))
        if g.date.nunique() >= 3:
            for k, (a, b) in RATIOS.items():
                row[k], row[k + "_lo"], row[k + "_hi"] = boot(g, a, b)
        rows.append(row)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "atom_summary.csv", index=False)
    print(S.round(3).T.to_string())

    sh = group(r, "SH ocean 62-8S")
    A = aerocom_at(sh)
    A.to_parquet(SRC / "aerocom_at_atom.parquet")          # as reported; readers call ifs_dry.to_dry
    A = ifs_dry.to_dry(A)                                  # [2026-12-17] IFS sea salt is reported at 80 % RH
    M = []
    for model, g in A.groupby("model"):
        ok = g[["od550aer", "od550ss", "loadss"]].notna().all(axis=1)
        g = g.loc[ok]
        od = "od870aer" if "od870aer" in g and g["od870aer"].notna().any() else "od865aer"
        lam = 870 if od == "od870aer" else 865
        d = dict(set="AeroCom", model=model, MEC_SS=g.od550ss.sum() / g.loadss.sum() / 1e3, f_SS=g.od550ss.sum() / g.od550aer.sum(),
                 AOD=g.od550aer.mean(), loadss=g.loadss.mean() * 1e3)
        for k, a, b in (("f_H2O", "od550aerh2o", "od550aer"), ("FMF", "od550lt1aer", "od550aer"), ("FMF_SS", "od550lt1ss", "od550ss")):
            if a in g and g[a].notna().any():
                d[k] = g[a].sum() / g[b].sum()
        if "ssfrac_ft" in g and g.ssfrac_ft.notna().any():
            d["ssfrac_ft"] = (g.ssfrac_ft * g.loadss).sum() / g.loadss.sum()
        if od in g and g[od].notna().any():
            d["AE"] = -np.log(g.od550aer.sum() / g[od].sum()) / np.log(550 / lam)
        M.append(d)
    for pid in ra.available_ppes():
        try:
            x = ppe_at(sh, pid)
        except Exception as exc:
            print(f"{pid}: not sampled ({type(exc).__name__}: {exc})")
            continue
        n = x["od550aer"].shape[0]
        D = pd.DataFrame(dict(set=pid, model=[str(i) for i in range(n)],
                              MEC_SS_dry=np.nansum(x["od550ss"], 1) / np.nansum(x["loadss"], 1) / 1e3,
                              AOD=np.nanmean(x["od550aer"], 1), loadss=np.nanmean(x["loadss"], 1) * 1e3))
        M.append(D)
    M = pd.concat([m if isinstance(m, pd.DataFrame) else pd.DataFrame([m]) for m in M], ignore_index=True)
    # reporting QC as in seasalt_constraint_run.py
    bad = (M.set == "AeroCom") & (M.f_SS < 0.1)
    print("AeroCom excluded (sea-salt share < 0.1):", M.loc[bad, "model"].tolist())
    M = M.loc[~bad].copy()
    M.loc[~M.AE.between(-0.5, 2.5), "AE"] = np.nan        # od870 / od550 mismatch (GEOS-Chem)
    M.to_csv(OUT / "models_at_atom.csv", index=False)
    print(M.loc[M.set == "AeroCom"].round(3).to_string(index=False))
    print(M.groupby("set").median(numeric_only=True).round(3).to_string())

    # figure SC9
    a, s0 = M.loc[M.set == "AeroCom"], S.iloc[0]
    fig, ax = plt.subplots(1, 4, figsize=(22, 5), constrained_layout=True)
    b = a.dropna(subset=["MEC_SS"]).sort_values("MEC_SS")
    ax[0].barh(b.model.str.slice(0, 28), b.MEC_SS, color="0.6")
    ax[0].axvspan(s0.MEC_SS_lo, s0.MEC_SS_hi, color="tab:orange", alpha=0.3)
    ax[0].axvline(s0.MEC_SS, color="tab:orange", label=f"ATom {s0.MEC_SS:.2f} (95 % over flight days)")
    ax[0].tick_params(axis="y", labelsize=7)
    ax[0].set(xlabel="ambient MEC$_{SS}$ [m² g⁻¹]", title="(a) AeroCom vs ATom, same places and months", xlim=(0, 12))
    ax[0].legend(fontsize=8, frameon=False)
    for pid, g in M.loc[M.set != "AeroCom"].groupby("set"):
        v = g.MEC_SS_dry.replace([np.inf, -np.inf], np.nan).dropna()
        if len(v):
            ax[1].hist(v, bins=40, histtype="step", label=pid)
    ax[1].axvspan(s0.MEC_SS_dry_lo, s0.MEC_SS_dry_hi, color="tab:orange", alpha=0.3)
    ax[1].axvline(s0.MEC_SS_dry, color="tab:orange", label=f"ATom {s0.MEC_SS_dry:.2f}")
    ax[1].set(xlabel="dry MEC$_{SS}$ [m² g⁻¹]", ylabel="members", title="(b) HAM PPEs (species AOD without water)")
    ax[1].legend(fontsize=8, frameon=False)
    ae = -np.log(sh.AOD / sh.AOD870) / np.log(550 / 870)
    ax[2].scatter(ae, sh.AOD_SS / sh.AOD, s=10, color="tab:orange", alpha=0.5, label=f"ATom profiles (n={len(sh)})")
    ax[2].scatter(a.AE, a.f_SS, marker="D", facecolor="w", edgecolor="k", label="AeroCom models at ATom")
    ax[2].set(xlabel="AE 550–870 nm", ylabel="AOD$_{SS}$ / AOD", title="(c) sea-salt share against AE", ylim=(0, 1.05))
    ax[2].legend(fontsize=8, frameon=False)
    c = a.dropna(subset=["ssfrac_ft"]).sort_values("ssfrac_ft")
    ax[3].barh(c.model.str.slice(0, 28), c.ssfrac_ft, color="0.6")
    ax[3].axvspan(s0.ssfrac_ft_lo, s0.ssfrac_ft_hi, color="tab:orange", alpha=0.3)
    ax[3].axvline(s0.ssfrac_ft, color="tab:orange", label=f"ATom {s0.ssfrac_ft:.3f}")
    ax[3].tick_params(axis="y", labelsize=7)
    ax[3].set(xlabel="share of sea-salt column above 2 km", title="(d) vertical distribution")
    ax[3].legend(fontsize=8, frameon=False)
    fig.suptitle("SC9  ATom in-situ check of the sea-salt chain, ocean 62–8°S (ATom-1 to 4, 2016–18)")
    fig.savefig(OUT / "SC9_atom_check.png", dpi=150)
    # AE relation: ATom profiles vs AeroCom
    from fire_constraint_run import fit
    print("f_SS ~ AE  ATom profiles:", fit(ae, sh.AOD_SS / sh.AOD))
    print("f_SS ~ AE  AeroCom      :", fit(a.AE, a.f_SS))


if __name__ == "__main__":
    main()
