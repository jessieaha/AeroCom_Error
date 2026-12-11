"""Data-flow graph of the whole workflow, for the dashboard flowchart layer.

[AUDIT 2026-11 Step 5] Every path comes from the config modules (``PPE_set``,
``icon_regional``, ``ppe_io``, ``regional_aggregates``, ``obs_homogenize``,
``dashboard.polygons``), not from hardcoded strings, so the chart follows the
code. ``node_detail`` reads only headers (netCDF4) and schemas (pyarrow);
results are cached in ``dashboard/cache/pipeline_nodes.json`` keyed on mtimes.

Node fields: id, label, stage (column), kind, paths, producer (script that
writes it), note. Edges: (from, to, what).
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import PPE_set as cfg
import regions as reg

ROOT = cfg.PROJECT_ROOT
# CACHE = Path(__file__).resolve().parent / "cache" / "pipeline_nodes.json"  # [2026-11-24 storage, old]
CACHE = Path(__file__).resolve().parent.parent / "Data" / "cache" / "dashboard" / "pipeline_nodes.json"
STAGES = ["Sources (read-only)", "Extract / regrid", "Regional tables", "Observations + homogenisation",
          "Plots / outputs"]


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def _icon_root() -> Path:
    import icon_regional as ir
    return ir._icon_root()


def nodes() -> List[dict]:
    import ppe_io
    import regional_aggregates as ra
    import obs_homogenize as oh
    from dashboard import extra_regions as xr_, polygons as P

    r24, r10 = cfg.get_run("pd2024"), cfg.get_run("pd2010")
    ens = lambda pid, g: str(cfg.ensemble_file(pid, g))
    N = [
        # ---- sources
        dict(id="src_echam2024", stage=0, kind="netcdf_member", label="ECHAM-HAM PPE 2024-25 (YBHATTI)",
             paths=[str(r24["root"])], member_glob=str(r24["root"] / "PPE_ENS_1"),
             file_globs=r24["file_globs"], dataset="pd2024",
             note=f"{len(list(Path(r24['root']).glob(cfg.PPE_PATTERN)))} PPE_ENS_* members; period {r24['period']}"),
        dict(id="src_echam2010", stage=0, kind="netcdf_member", label="ECHAM-HAM PPE 2010 (YBHATTI)",
             paths=[str(r10["root"])], member_glob=str(r10["root"] / "PPE_ENS_1"),
             file_globs=r10["file_globs"], dataset="pd2010",
             note="burden stream x pd2024 factor; hifreq stream not used (audit #15); no precip"),
        dict(id="src_icon", stage=0, kind="icon_native", label="ICON-HAM PPE 2024-25 (hjia, R2B4 native)",
             paths=[str(_icon_root())], dataset="icon2025",
             note="one folder per variable, ens_XXX_PD_<VAR>.nc; 2024-06..2025-08, last 12 months used"),
        dict(id="src_aerocom", stage=0, kind="aerocom_dir", label="AeroCom AP3 monthly 2010",
             paths=[str(ra.AEROCOM_DIR)], dataset="aerocom",
             note=f"{len(ra.aerocom_model_names())} models after exclusions"),
        dict(id="src_spex_l2", stage=0, kind="parquet_dir", label="SPEXone L2 extracts (LAND/OCEAN)",
             paths=sorted(glob.glob(str(ROOT / "Data" / "SPEXone" / "Extract*L2*")))[:1] or [str(ROOT / "Data" / "SPEXone")],
             pattern=str(ROOT / "Data" / "SPEXone" / "**" / "*.parquet"), dataset="spexone_l2"),
        dict(id="src_polder", stage=0, kind="parquet", label="POLDER-GRASP 2010 × AP3 collocation (3-hourly)",
             paths=[str(ppe_io.POLDER_PATH)], dataset="polder",
             note="obs AOD 440/550/870, AAOD 550 + 16 AeroCom models collocated"),
        dict(id="src_gpcp", stage=0, kind="netcdf_dir", label="GPCP V3.3 monthly precipitation",
             paths=[str(ROOT / "Data" / "Prec")], pattern=str(ROOT / "Data" / "Prec" / "GPCPMON_L3_*_V3.3.nc4"),
             dataset="gpcp", note="2010 and 2024-01..2025-06 (2025-07/08 missing)"),
        # ---- extract
        dict(id="ens_pd2024", stage=1, kind="netcdf_group", label="pd2024 monthly ensemble (scratch)",
             paths=[ens("pd2024", g) for g in ("optical", "burden", "emi", "precip", "meteo")],
             producer="py/ppe_extract_monthly.py --ppe pd2024", dataset="pd2024"),
        dict(id="ens_pd2010", stage=1, kind="netcdf_group", label="pd2010 monthly ensemble (scratch)",
             paths=[ens("pd2010", g) for g in ("optical", "burden", "emi")],
             producer="jobs/pd2010_extract.sbatch (py/ppe_extract_monthly.py --ppe pd2010)", dataset="pd2010"),
        dict(id="spex_regrid", stage=1, kind="parquet_dir", label="SPEXone regridded (1° bins, 3-hourly)",
             paths=[str(ppe_io.SPEXONE_DIR)], pattern=str(ppe_io.SPEXONE_DIR / "*.parquet"),
             producer="py/SPEXone_regrid_model.py (dashboard/spex_regrid.sbatch)", dataset="spexone",
             note="one file per month; *_1deg_* preferred over legacy (identical rows)"),
        # ---- regional tables
        dict(id="tab_ppe", stage=2, kind="parquet", label="ECHAM regional tables (monthly, seasonal)",
             paths=[str(cfg.REGIONAL_MONTHLY), str(cfg.REGIONAL_SEASONAL)],
             producer="py/ppe_regional_aggregates.py (regional_aggregates.build_monthly)", dataset="table"),
        dict(id="tab_icon", stage=2, kind="parquet", label="ICON regional tables (last 12 months)",
             paths=[str(cfg.REGIONAL_DIR / "icon2025_regional_monthly.parquet"),
                    str(cfg.REGIONAL_DIR / "icon2025_regional_seasonal.parquet")],
             producer="py/icon_regional.py", dataset="table_icon"),
        dict(id="tab_aerocom", stage=2, kind="parquet", label="AeroCom regional table (shared builder)",
             paths=[str(ra.AEROCOM_SEASONAL)], producer="py/regional_aggregates.py --source aerocom",
             dataset="table"),
        dict(id="tab_aerocom_old", stage=2, kind="parquet", label="AeroCom older long tables (notebooks)",
             # [2026-11-24 storage, old] paths=[str(ROOT / "tables" / "regional_seasonal_aggregates.parquet"),
             paths=[str(ROOT / "Data" / "tables" / "regional_seasonal_aggregates.parquet"),
                    # [2026-11-24 storage, old] str(ROOT / "tables" / "regional_seasonal_aggregates_du.parquet"),
                    str(ROOT / "Data" / "tables" / "regional_seasonal_aggregates_du.parquet"),
                    # [2026-11-24 storage, old] str(ROOT / "tables" / "aerocom_ss_seasonal.parquet")],
                    str(ROOT / "Data" / "tables" / "aerocom_ss_seasonal.parquet")],
             producer="py/build_regional_aggregates.py", dataset="table",
             note="older path; NaN-as-zero fixed in cameo_toolbox (audit #1) but tables not rebuilt"),
        dict(id="regions", stage=2, kind="csv", label="Region registry + drawn regions",
             paths=[str(ROOT / "py" / "regions.py"), str(reg.EXTRA_REGIONS_CSV)],
             producer="py/regions.py; dashboard 'Add polygon to main tables'", dataset="regions"),
        dict(id="polygons", stage=2, kind="parquet_dir", label="Drawn-polygon tables (dashboard cache)",
             paths=[str(P.CACHE)], pattern=str(P.CACHE / "*_seasonal.parquet"),
             producer="dashboard/aggregate_box.py (aggregate_box.sbatch)", dataset="table"),
        # ---- obs
        dict(id="obs_regional", stage=3, kind="parquet", label="Obs raw + homogenised per region / pairing",
             paths=[str(oh.OBS_REGIONAL)], producer="py/obs_homogenize.py", dataset="obs"),
        dict(id="obs_sampled", stage=3, kind="parquet", label="Model sampled at obs pixels (per member)",
             paths=[str(oh.OBS_SAMPLED)], producer="py/obs_homogenize.py", dataset="obs"),
        dict(id="aerocom_dash", stage=3, kind="parquet", label="AeroCom rows of registered drawn regions",
             paths=[str(xr_.AEROCOM_DASH["seasonal"])], producer="dashboard/extra_regions.register_polygon",
             dataset="table"),
        # ---- outputs
        dict(id="fig_dashboard", stage=4, kind="dir", label="Dashboard figures (+ constrained CSV)",
             paths=[str(ROOT / "figure" / "dashboard")], producer="dashboard/obsplots.py, aggplots.py"),
        dict(id="fig_notebooks", stage=4, kind="dir", label="Notebook figures (PPE_bb / ss / du)",
             paths=[str(ROOT / "figure" / d) for d in ("PPE_bb", "PPE_ss", "PPE_du")],
             producer="notebooks/AAOD_error_attribution_PPE.py, AOD_SS_ERROR_PPE.py, AOD_DUST_ERROR_PPE.py"),
        dict(id="audit", stage=4, kind="file", label="Audit 2026-11", paths=[str(ROOT / "docs" / "AUDIT_2026-11.md")]),
    ]
    for n in N:
        n["exists"] = [os.path.exists(p) for p in n["paths"]]
    return N


EDGES = [
    ("src_echam2024", "ens_pd2024", "hifreq_monthly / rad / burden / emi / vphysc / echam streams"),
    ("src_echam2010", "ens_pd2010", "burden / emi / rad streams"),
    ("src_spex_l2", "spex_regrid", "quality-filtered pixels → 1° bins"),
    ("ens_pd2024", "tab_ppe", "weights_from_defs + regional_columns"),
    ("ens_pd2010", "tab_ppe", "weights_from_defs + regional_columns (× burden factor)"),
    ("src_icon", "tab_icon", "spherical-triangle areas, _ratios"),
    ("src_aerocom", "tab_aerocom", "build_aerocom_monthly"),
    ("src_aerocom", "tab_aerocom_old", "older builder"),
    ("regions", "tab_ppe", "boxes / rings, season months"),
    ("regions", "tab_icon", ""),
    ("regions", "tab_aerocom", ""),
    ("ens_pd2024", "polygons", "drawn polygon"),
    ("ens_pd2010", "polygons", ""),
    ("src_icon", "polygons", ""),
    ("src_aerocom", "polygons", ""),
    ("polygons", "regions", "register"),
    ("polygons", "aerocom_dash", "register"),
    ("spex_regrid", "obs_regional", "SPEXone ↔ pd2024, icon2025"),
    ("src_polder", "obs_regional", "POLDER ↔ pd2010, AeroCom"),
    ("src_gpcp", "obs_regional", "precipitation"),
    ("tab_ppe", "obs_regional", "regional values for homogenisation"),
    ("tab_icon", "obs_regional", ""),
    ("tab_aerocom", "obs_regional", ""),
    ("ens_pd2024", "obs_sampled", "sample_at_obs"),
    ("ens_pd2010", "obs_sampled", "sample_at_obs"),
    ("src_polder", "obs_sampled", "collocated AeroCom columns"),
    ("tab_ppe", "fig_dashboard", ""),
    ("tab_icon", "fig_dashboard", ""),
    ("tab_aerocom", "fig_dashboard", ""),
    ("obs_regional", "fig_dashboard", "bands, homogenised, constrained"),
    ("obs_sampled", "fig_dashboard", "model vs obs"),
    ("polygons", "fig_dashboard", ""),
    ("tab_ppe", "fig_notebooks", ""),
    ("tab_icon", "fig_notebooks", ""),
    ("tab_aerocom_old", "fig_notebooks", ""),
]


def graph() -> dict:
    return {"stages": STAGES, "nodes": nodes(),
            "edges": [{"from": a, "to": b, "what": w} for a, b, w in EDGES]}


# ---------------------------------------------------------------------------
# Variable mapping (dashboard name <-> source name) and wavelength matrix
# ---------------------------------------------------------------------------
DERIVED = [
    ("SSA", "1 − AAOD550/AOD550 per cell; AOD > 0.01, AAOD > 1e-5, AAOD < 0.95·AOD, SSA 0.5–1.02 (then clipped to 1)"),
    ("MEC", "filtered AOD550 / (BC+OA+DU+SS+SO4 load × 1e3) per cell [m² g⁻¹]; mean of ratios"),
    ("MAC_total", "filtered AAOD550 / (total load × 1e3) per cell [m² g⁻¹]"),
    ("MAC_BC_OA", "filtered AAOD550 / ((BC+OA) load × 1e3) per cell [m² g⁻¹]"),
    ("MEC_ss / MEC_du / MEC_so4", "species AOD550 / species load × 1e3, where species AOD ≥ 1e-3"),
    ("AE_440_550", "−ln(AOD550_f / AOD440) / ln(550/440), filtered monthly-mean AODs, per cell"),
    ("AE_550_865", "−ln(AOD550_f / AOD865) / ln(550/865) (865 nm only; never 870)"),
    ("AE_550_870", "−ln(AOD550_f / AOD870) / ln(550/870) (AeroCom 870 nm, POLDER)"),
    ("ANG_550nm_865nm_f", "model-archived AE (time mean of instantaneous AE) where AOD > 0.01"),
    ("ANG_440nm_670nm_f", "ICON archived AE 440–670 nm where AOD > 0.01"),
    ("lifetime_*", "seasonal regional mean load / (mean emission × 86400) [day]; ratio of means (Zhong 2022/2023)"),
    ("lifetime (total)", "aerosol load / (primary emission + emi_SO4 + 0.5·SO2·96.06/64.07 + 0.5·DMS·96.06/62.13)"),
    ("precip", "ECHAM: precip_na × 86400 (snapshot mean); ICON: pr × 86400; AeroCom: monthly mean [mm/day]"),
    ("precip_acc", "ECHAM: (aprl + aprc) × 86400 (accumulated); ICON / AeroCom: = precip"),
]


def mapping_rows(dataset: str) -> List[dict]:
    rows = []
    if dataset in ("pd2024", "pd2010"):
        for name, (ham, group, units) in cfg.VAR_MAP.items():
            pref = cfg.preferred_group(dataset, name)
            if pref not in cfg.get_run(dataset)["file_globs"] and group not in cfg.get_run(dataset)["file_globs"]:
                continue
            scale = cfg.burden_scale_for(dataset, name)
            rows.append({"name": name, "source": ham, "stream": pref, "units": units,
                         "note": (f"× {scale:g} burden-stream factor" if scale not in (None, 1.0) else "")})
        if dataset == "pd2010":
            rows.append({"name": "burden_SO2 / burden_DMS", "source": "burden stream", "stream": "burden",
                         "units": "kg m-2", "note": "~250× low; gas lifetimes set to NaN (audit #21)"})
    elif dataset == "icon2025":
        import icon_regional as ir
        for name, folder in ir.ICON_VARS.items():
            rows.append({"name": name, "source": folder, "stream": f"{folder}/ens_XXX_PD_{folder}.nc",
                         "units": "", "note": "× 86400 → mm/day" if name == "precip" else ""})
    elif dataset == "aerocom":
        import regional_aggregates as ra
        for v in ra.AEROCOM_VARS:
            n = len(list((ra.AEROCOM_DIR / v).glob("*_processed.nc"))) if (ra.AEROCOM_DIR / v).is_dir() else 0
            rows.append({"name": v, "source": f"{v}/<model>_{v}_processed.nc", "stream": "AP3 monthly",
                         "units": "", "note": f"{n} model files"})
    elif dataset == "spexone":
        rows += [{"name": "AOD_550 / AAOD_550", "source": "aod_550nm / aaod_550nm", "stream": "regridded parquet",
                  "units": "1", "note": "quality filter as models"},
                 {"name": "SSA", "source": "1 − aaod_550nm / aod_550nm", "stream": "", "units": "1", "note": ""},
                 {"name": "AE_440_550", "source": "aod_440nm, AOD_550 (filtered)", "stream": "", "units": "", "note": ""},
                 {"name": "AE_550_865", "source": "AOD_550, aod_865nm", "stream": "", "units": "", "note": ""},
                 {"name": "AE_440_670 / AE_440_865", "source": "aod_440/670/865nm", "stream": "", "units": "", "note": ""}]
    elif dataset == "polder":
        rows += [{"name": "AOD_550 / AAOD_550", "source": "AOD_550 / AAOD_550", "stream": "collocation parquet",
                  "units": "1", "note": "quality filter as models"},
                 {"name": "AE_440_550", "source": "AOD_440, AOD_550", "stream": "", "units": "", "note": ""},
                 {"name": "AE_550_870", "source": "AOD_550, AOD_870", "stream": "", "units": "",
                  "note": "no 865 nm in POLDER; '550_865' requests return this pair"},
                 {"name": "<var>_<model>", "source": "AOD_440/550/870_<model>, AAOD_550_<model>",
                  "stream": "", "units": "", "note": "16 AeroCom models, 3-hourly collocated"}]
    elif dataset == "gpcp":
        rows.append({"name": "precip (obs)", "source": "sat_gauge_precip", "stream": "GPCPMON_L3_YYYYMM_V3.3.nc4",
                     "units": "mm day-1", "note": "weights_from_defs (ring/box + land/sea), 9 % uncertainty"})
    elif dataset in ("table", "table_icon", "obs"):
        rows += [{"name": n, "source": "derived", "stream": "", "units": "", "note": d} for n, d in DERIVED]
    elif dataset == "regions":
        for name, c in reg.REGIONS.items():
            rows.append({"name": name, "source": c.get("origin", "registry"),
                         "stream": f"lon {c['lon_range']} lat {c['lat_range']}",
                         "units": c.get("surface_type", ""),
                         "note": f"months {','.join(map(str, c['season_months']))}; species {','.join(c['species'])}"
                                 + ("; polygon ring" if c.get("ring") else "")})
    return rows


def wavelength_matrix() -> dict:
    """AOD/AAOD wavelengths and AE pairs per dataset (from configs and file schemas)."""
    import icon_regional as ir
    import pyarrow.parquet as pq
    import ppe_io
    import regional_aggregates as ra

    wl = lambda names, pre: sorted({int(n[len(pre):len(pre) + 3]) for n in names
                                    if n.startswith(pre) and n[len(pre):len(pre) + 3].isdigit()})
    echam_od = wl([k for k in cfg.VAR_MAP if k.endswith("aer")], "od")
    echam_abs = wl([k for k in cfg.VAR_MAP if k.endswith("aer")], "abs")
    icon_od = [550] if "od550aer" in ir.ICON_VARS else []
    aero_od = {w: len(list((ra.AEROCOM_DIR / f"od{w}aer").glob("*.nc"))) for w in (440, 550, 865, 870)
               if (ra.AEROCOM_DIR / f"od{w}aer").is_dir()}
    spex_cols = []
    f = ppe_io.spexone_file(2025, 3)
    if f is not None:
        spex_cols = pq.read_schema(f).names
    import re
    spex_od = sorted({int(m.group(1)) for c in spex_cols for m in [re.fullmatch(r"aod_(\d{3})nm", c)] if m})
    spex_abs = sorted({int(m.group(1)) for c in spex_cols for m in [re.fullmatch(r"aaod_(\d{3})nm", c)] if m})
    pold = pq.read_schema(ppe_io.POLDER_PATH).names if Path(ppe_io.POLDER_PATH).is_file() else []
    return {
        "ECHAM pd2024 / pd2010": {"AOD": echam_od, "AAOD": echam_abs,
                                  "AE computed": ["440–550", "550–865", "440–865"],
                                  "AE archived": ["550–865 (ANG_550nm_865nm)"]},
        "ICON icon2025": {"AOD": icon_od, "AAOD": [550],
                          "AE computed": [], "AE archived": ["440–670", "550–865"]},
        "AeroCom AP3 (models per wavelength)": {"AOD": aero_od, "AAOD": [550],
                                                "AE computed": ["440–550", "550–865 (4 models)", "550–870"],
                                                "AE archived": []},
        "SPEXone regridded": {"AOD": spex_od, "AAOD": spex_abs,
                              "AE computed": ["440–550", "550–865", "440–670", "440–865"], "AE archived": []},
        "POLDER-GRASP collocation": {"AOD": sorted({int(c[4:7]) for c in pold if c.startswith("AOD_") and c[4:7].isdigit() and len(c) == 7}),
                                     "AAOD": [550], "AE computed": ["440–550", "550–870", "440–870"],
                                     "AE archived": []},
        "literature (Zhong 2022/2023)": {"AOD": [440, 550], "AAOD": [550], "AE computed": ["440–550"],
                                         "AE archived": []},
    }


# ---------------------------------------------------------------------------
# Per-node detail (headers / schemas only)
# ---------------------------------------------------------------------------
def _nc_header(path: str) -> dict:
    import netCDF4 as nc
    with nc.Dataset(path) as d:
        dims = {k: len(v) for k, v in d.dimensions.items()}
        out = []
        for k, v in d.variables.items():
            if k in d.dimensions:
                continue
            out.append({"name": k, "dims": list(v.dimensions), "units": getattr(v, "units", ""),
                        "long_name": getattr(v, "long_name", "")})
    return {"file": path, "dims": dims, "variables": out}


def _pq_schema(path: str) -> dict:
    import pyarrow.parquet as pq
    meta = pq.read_metadata(path)
    names = pq.read_schema(path).names
    info = {"file": path, "rows": meta.num_rows, "columns": names}
    try:
        import pandas as pd
        small = [c for c in ("ppe_id", "region", "obs", "variable") if c in names]
        if small and meta.num_rows < 5_000_000:
            df = pd.read_parquet(path, columns=small)
            info["values"] = {c: sorted(map(str, df[c].dropna().unique()))[:60] for c in small}
    except Exception:
        pass
    return info


def _mtime(paths: List[str]) -> float:
    m = 0.0
    for p in paths:
        try:
            m = max(m, os.path.getmtime(p))
        except OSError:
            pass
    return m


def node_detail(node_id: str) -> dict:
    node = next((n for n in nodes() if n["id"] == node_id), None)
    if node is None:
        raise KeyError(node_id)
    key = f"{node_id}:{_mtime(node['paths']):.0f}"
    cache = {}
    if CACHE.is_file():
        try:
            cache = json.loads(CACHE.read_text())
        except Exception:
            cache = {}
    if key in cache:
        return cache[key]
    files = []
    kind = node["kind"]
    try:
        if kind == "netcdf_group":
            files = [_nc_header(p) for p in node["paths"] if os.path.exists(p)]
        elif kind == "netcdf_member":
            member = Path(node["member_glob"])
            for group, pattern in node.get("file_globs", {}).items():
                hits = sorted(member.glob(pattern))
                if hits:
                    h = _nc_header(str(hits[0]))
                    h["group"] = group
                    files.append(h)
        elif kind == "icon_native":
            root = Path(node["paths"][0])
            sample = root / "TAU_2D_550nm" / "ens_000_PD_TAU_2D_550nm.nc"
            if sample.is_file():
                files.append(_nc_header(str(sample)))
            files.append({"file": str(root), "folders": sorted(p.name for p in root.iterdir() if p.is_dir())})
        elif kind in ("parquet",):
            files = [_pq_schema(p) for p in node["paths"] if os.path.exists(p)]
        elif kind == "parquet_dir":
            hits = sorted(glob.glob(node.get("pattern", ""), recursive=True))
            files = [{"file": node["paths"][0], "n_files": len(hits),
                      "first": hits[0] if hits else "", "last": hits[-1] if hits else ""}]
            if hits:
                files.append(_pq_schema(hits[-1]))
        elif kind == "netcdf_dir":
            hits = sorted(glob.glob(node.get("pattern", "")))
            files = [{"file": node["paths"][0], "n_files": len(hits),
                      "first": hits[0] if hits else "", "last": hits[-1] if hits else ""}]
            if hits:
                files.append(_nc_header(hits[-1]))
        elif kind == "aerocom_dir":
            root = Path(node["paths"][0])
            files = [{"file": str(root), "variables_dirs": sorted(p.name for p in root.iterdir() if p.is_dir())}]
        elif kind == "dir":
            for p in node["paths"]:
                if os.path.isdir(p):
                    pngs = sorted(glob.glob(os.path.join(p, "**", "*.png"), recursive=True))
                    files.append({"file": p, "n_png": len(pngs), "latest": pngs[-5:]})
        elif kind in ("csv", "file"):
            files = [{"file": p, "exists": os.path.exists(p)} for p in node["paths"]]
    except Exception as exc:
        files.append({"error": str(exc)})
    out = {"node": node, "files": files, "mapping": mapping_rows(node.get("dataset", "")),
           "wavelengths": wavelength_matrix() if node.get("dataset") in
           ("pd2024", "pd2010", "icon2025", "aerocom", "spexone", "polder", "table", "table_icon", "obs") else None}
    cache[key] = out
    try:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        # CACHE.write_text(json.dumps(cache, default=str))  # [2026-11-30] old: a parallel read saw half a file
        tmp = CACHE.with_name(f"{CACHE.name}.{os.getpid()}.part")
        tmp.write_text(json.dumps(cache, default=str))
        os.replace(tmp, CACHE)
    except OSError:
        pass
    return out
