"""PPE ensemble monthly extract configuration.

Maps AeroCom-style names used by the analysis notebooks onto HAM variable
names in Pace PPE NetCDF streams. Several PPEs are registered in ``PPE_RUNS``;
each has its own read-only source root, file globs, period and burden scale.

Storage:
  * large, regenerable gridded data -> ``Data/PPE_ensemble/<ppe_id>/``
    ([2026-11-24] moved from ``/scratch-shared/jzhang1/PPE/``; scratch is purged)
    (``members/`` per-member extracts, ``ensemble/`` group NetCDFs with
    dims ens, time, lat, lon, ``provenance.csv``)
  * small regional tables -> ``Data/PPE_regional/`` in the project (see
    ``py/ppe_regional_aggregates.py``)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import regions as _regions

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

SRON_DRIVE = Path("/gpfs/work3/0/prjs1474")
PACE_PPE_OUTPUT = SRON_DRIVE / "ybhatti" / "Pace_PPE_Output"
PPE_2024_ROOT = PACE_PPE_OUTPUT / "PPE_Experiments"
# [AUDIT 2026-11 #14, old] members live under Processing/PD, not Processing
# PPE_2010_ROOT = PACE_PPE_OUTPUT / "2010_PPE" / "Collaboration" / "Processing"
PPE_2010_ROOT = PACE_PPE_OUTPUT / "2010_PPE" / "Collaboration" / "Processing" / "PD"
PPE_PATTERN = "PPE_ENS_*"

# [2026-11-24] old storage: intermediate files on scratch-shared and in the repo
# SCRATCH_ROOT = Path("/scratch-shared/jzhang1/PPE")
# SCRATCH_LOGS = SCRATCH_ROOT / "logs"
# # Fallback when scratch is not writable (local meteo-only extracts land here).
# LOCAL_SCRATCH = PROJECT_ROOT / "Data" / "PPE_scratch"
# [2026-11-24] every intermediate file lives under Data/ (home quota 200 GiB)
DATA_DIR = PROJECT_ROOT / "Data"
SCRATCH_ROOT = DATA_DIR / "PPE_ensemble"   # gridded ensemble extracts per PPE
LOG_DIR = DATA_DIR / "logs"                # SLURM and extract logs
SCRATCH_LOGS = LOG_DIR
LOCAL_SCRATCH = SCRATCH_ROOT                # the old fallback tree is merged into it
CACHE_DIR = DATA_DIR / "cache"             # dashboard map / field caches
TABLES_DIR = DATA_DIR / "tables"           # AeroCom and legacy regional tables

REGIONAL_DIR = PROJECT_ROOT / "Data" / "PPE_regional"
REGIONAL_MONTHLY = REGIONAL_DIR / "ppe_regional_monthly.parquet"
REGIONAL_SEASONAL = REGIONAL_DIR / "ppe_regional_seasonal.parquet"
REGIONAL_MANIFEST = REGIONAL_DIR / "manifest.json"

ANALYSIS_DIR = PROJECT_ROOT / "Data" / "PPE_analysis"

# Skip member files that are newer than their sources when False.
RENEW = False

# Classic CDI streams (burden, rad_monthly) need netCDF4; netCDF-4 streams also
# open with it. h5netcdf alone cannot read classic files.
XR_ENGINE = "netcdf4"
XR_WRITE_ENGINE = "netcdf4"

# ---------------------------------------------------------------------------
# Source file globs (relative to one PPE_ENS_* directory)
# Exclude restart_* and input symlinks such as megan_emission_factors.nc.
# ---------------------------------------------------------------------------
FILE_GLOBS_2024 = {
    "burden": "PPE_ENS_*_burden.nc",
    "emi": "PPE_ENS_*_emi.nc",
    "hifreq_monthly": "PPE_ENS_*_hifreq_monthly.nc",
    "rad_monthly": "PPE_ENS_*_rad_monthly.nc",
    "vphysc": "PPE_ENS_*_vphysc.nc",
    "echam": "PPE_ENS_*_echam.nc",
    # 3-hourly fallback only; never preferred. Pattern excludes *_hifreq_monthly.nc
    # and standalone ABS/TAU_*_hifreq.nc extracts.
    "hifreq": "PPE_ENS_*[0-9]_hifreq.nc",
}

# 2010 PPE: cdo monmean of the 2010 streams; no vphysc / echam.
# [AUDIT 2026-11 #15] A per-member PPE_ENS_*_2010_monthly_hifreq.nc exists
# (220/221 members, not PPE_ENS_71) with burden_*, TAU/ABS_2D_550nm,
# TAU_2D_865nm and ANG_550nm_865nm, so the old "no hifreq" note was wrong.
# It is NOT used: per-cell correlation (PPE_ENS_1, 12 months) is
#   hifreq TAU_2D_550nm vs rad TAU_2D_550nm      r = 0.43 (any month shift <= 0.43)
#   hifreq burden_DU   vs burden-stream DU        r = 0.27
#   rad TAU_COMP_DU    vs burden-stream DU        r = 0.996
# so rad and burden streams belong together and hifreq does not match them
# (in pd2024 hifreq vs rad od550 is r = 0.99). Open question for the PPE owner.
FILE_GLOBS_2010 = {
    "burden": "PPE_ENS_*_2010_monthly_burden.nc",
    "emi": "PPE_ENS_*_2010_monthly_emi.nc",
    "rad_monthly": "PPE_ENS_*_2010_monthly_rad.nc",
}

# Back-compat alias (2024 layout).
FILE_GLOBS = FILE_GLOBS_2024

EXCLUDE_NAME_SUBSTR = (
    "restart_",
    "megan_emission_factors",
)

# ---------------------------------------------------------------------------
# PPE run registry
# ---------------------------------------------------------------------------
# Aerosol burdens. The "burden" stream (burden_* in *_burden.nc) is labelled
# kg m-2 but is a constant factor below the monthly mean of the 3-hourly
# output (cdo monmean -> *_hifreq_monthly.nc, which also carries burden_*).
# In pd2024 the hifreq_monthly burdens correlate 0.975 with the dust optical
# depth per cell (burden stream: 0.51) and give AeroCom-like global burdens,
# lifetimes and dust MEC without any scaling, so pd2024 reads them directly.
# hifreq_monthly / burden-stream ratio, median over 33 pd2024 members (5-95%
# range within +-4%); used to calibrate runs that only have the burden stream:
AEROSOL_LOADS = ("loadss", "loadso4", "loadbc", "loadoa", "loaddust")
BURDEN_STREAM_FACTOR = {
    "loaddust": 227.4,
    "loadss": 257.4,
    "loadbc": 255.6,
    "loadoa": 250.8,
    "loadso4": 255.8,
}
# burden_scale: float (all aerosol loads) or {load var: factor}; applied to
# LOAD_SCALE_VARS at aggregation. None = not verified (builder refuses to run).
# Gas burdens (burden_SO2 / burden_DMS) are only in the burden stream and give
# realistic global SO2/DMS burdens unscaled. Checked by py/ppe_validate.py
# (Data/PPE_regional/validation_<ppe>.csv).
PPE_RUNS: Dict[str, dict] = {
    "pd2024": dict(
        label="ECHAM-HAM 2024-25 (YBHATTI)",
        root=PPE_2024_ROOT,
        period=("2024-08-01", "2025-07-31"),
        year_months=[(2024, m) for m in range(8, 13)] + [(2025, m) for m in range(1, 8)],
        file_globs=FILE_GLOBS_2024,
        group_preference={v: "hifreq_monthly" for v in AEROSOL_LOADS},
        has_precip=True,
        burden_scale=1.0,
        obs="SPEXone",
        color="#d62728",
        marker="o",
    ),
    "pd2010": dict(
        label="ECHAM-HAM 2010 (YBHATTI)",
        root=PPE_2010_ROOT,
        period=("2010-01-01", "2010-12-31"),
        year_months=[(2010, m) for m in range(1, 13)],
        file_globs=FILE_GLOBS_2010,
        # No precip stream in the 2010 extract; per-member vphysc/echam precip
        # requested from the PPE owner. Once delivered (any root with the same
        # PPE_ENS_* member directories), add e.g.
        #   file_globs["vphysc"] = "PPE_ENS_*_2010*vphysc*.nc"
        #   group_roots = {"vphysc": Path("/path/to/2010/precip/root")}
        # set has_precip=True, then rerun
        #   sbatch ppe_extract_monthly.sbatch --ppe pd2010 --renew
        #   python py/ppe_regional_aggregates.py --ppe pd2010
        has_precip=False,
        # Burden stream only (cdo monmean; correlates 0.997 with dust AOD):
        # calibrated with the pd2024 stream factor.
        # [AUDIT 2026-11 #21] The factor covers aerosol loads only. In pd2010
        # the burden stream is ~250x low for the gases as well (PPE_ENS_1
        # global SO2 0.0047 Tg, DMS 0.0016 Tg; pd2024 burden stream: 1.25 /
        # 0.63 Tg), so pd2010 lifetime_S / lifetime_naive (which use
        # burden_SO2 / burden_DMS) are not physical. No factor is applied here
        # because none is verified for 2010 gases; see gas_burden_valid.
        burden_scale=dict(BURDEN_STREAM_FACTOR),
        gas_burden_valid=False,
        obs="POLDER",
        color="#1f77b4",
        marker="s",
    ),
    # ICON-HAM PPE (hjia). Style reserved for combined BB/SS/DU panels once
    # unstructured R2B4 monthly fields are area-weighted into regions.py boxes.
    # Source: /projects/0/prjs1474/shared/tmp/for_jessie/ICON-HAM-PPE_24_25/PD
    # (~392 members; TAU/burden/emi/ddep/pr). Not extracted yet — do not pass
    # to ppe_extract_monthly until an ICON reader exists.
    "icon2025": dict(
        label="ICON-HAM 2024-25 (hjia)",
        root=Path("/projects/0/prjs1474/shared/tmp/for_jessie/ICON-HAM-PPE_24_25/PD"),
        # [AUDIT 2026-11 #5, old] whole run incl. 3 spin-up months
        # period=("2024-06-01", "2025-08-31"),
        # year_months=[(2024, m) for m in range(6, 13)] + [(2025, m) for m in range(1, 9)],
        # Analysis window = last 12 months (user decision 2026-11-21); the
        # file holds 2024-06 .. 2025-08 (icon_regional.keep_last_months).
        # [2026-12-07, old] months as stamped; ICON stamps each monthly mean at the END of its
        # interval (time 20240601 = May 2024 mean; icon_regional.icon_year_month), so the
        # file covers 2024-05 .. 2025-07 and the last 12 months are 2024-08 .. 2025-07
        # period=("2024-09-01", "2025-08-31"),
        # year_months=[(2024, m) for m in range(9, 13)] + [(2025, m) for m in range(1, 9)],
        # file_months=[(2024, m) for m in range(6, 13)] + [(2025, m) for m in range(1, 9)],
        period=("2024-08-01", "2025-07-31"),
        year_months=[(2024, m) for m in range(8, 13)] + [(2025, m) for m in range(1, 8)],
        file_months=[(2024, m) for m in range(5, 13)] + [(2025, m) for m in range(1, 8)],
        file_globs={},
        has_precip=True,
        burden_scale=1.0,
        obs="SPEXone",
        color="#2ca02c",
        marker="^",
        extractable=False,
    ),
}
DEFAULT_PPE = "pd2024"


def get_run(ppe_id: str) -> dict:
    if ppe_id not in PPE_RUNS:
        raise KeyError(f"Unknown PPE {ppe_id!r}; known: {sorted(PPE_RUNS)}")
    return PPE_RUNS[ppe_id]


def extractable_ppes() -> list:
    """PPE ids that ``ppe_extract_monthly`` can read (skip style-only stubs)."""
    return [p for p, run in PPE_RUNS.items() if run.get("extractable", True)]


def run_dirs(ppe_id: str) -> Dict[str, Path]:
    """Scratch layout for one PPE run."""
    get_run(ppe_id)
    base = SCRATCH_ROOT / ppe_id
    return {
        "base": base,
        "members": base / "members",
        "ensemble": base / "ensemble",
        "provenance": base / "provenance.csv",
        "logs": SCRATCH_LOGS,
    }


def ensemble_file(ppe_id: str, group: str) -> Path:
    """Preferred ensemble NetCDF path; falls back to the local scratch tree."""
    primary = run_dirs(ppe_id)["ensemble"] / f"{group}_monthly.nc"
    if primary.is_file():
        return primary
    local = LOCAL_SCRATCH / ppe_id / "ensemble" / f"{group}_monthly.nc"
    return local if local.is_file() else primary


def burden_scale_for(ppe_id: str, var: str):
    """Factor applied to aerosol load ``var`` of a run (None if unverified)."""
    scale = get_run(ppe_id)["burden_scale"]
    if scale is None or var not in LOAD_SCALE_VARS:
        return None if scale is None else 1.0
    if isinstance(scale, dict):
        return float(scale.get(var, 1.0))
    return float(scale)


def preferred_group(ppe_id: str, aerocom_name: str) -> str:
    """Source group searched first for a variable (run override or VAR_MAP)."""
    override = get_run(ppe_id).get("group_preference", {})
    return override.get(aerocom_name, VAR_MAP[aerocom_name][1])


# ---------------------------------------------------------------------------
# Variable map: AeroCom name -> (HAM name, preferred source group, units)
# Names in the output NetCDFs keep the AeroCom spelling so notebook formulas
# can be reused with an ``ens`` dimension.
# ---------------------------------------------------------------------------
# Burden / load (kg m-2); see burden_scale / group_preference above. HAM names
# are identical in the burden and hifreq_monthly streams.
BURDEN_VARS = {
    "loadss": ("burden_SS", "burden", "kg m-2"),
    "loadso4": ("burden_SO4", "burden", "kg m-2"),
    "loadbc": ("burden_BC", "burden", "kg m-2"),
    "loadoa": ("burden_OC", "burden", "kg m-2"),
    "loaddust": ("burden_DU", "burden", "kg m-2"),
    "burden_DMS": ("burden_DMS", "burden", "kg m-2"),
    "burden_SO2": ("burden_SO2", "burden", "kg m-2"),
}

# Aerosol loads that burden_scale applies to (see AEROSOL_LOADS above).
LOAD_SCALE_VARS = AEROSOL_LOADS

# Emissions (kg m-2 s-1). AeroCom sea-salt emission is ``emiss``.
EMI_VARS = {
    "emiss": ("emi_SS", "emi", "kg m-2 s-1"),
    "emiso2": ("emi_SO2", "emi", "kg m-2 s-1"),
    "emibc": ("emi_BC", "emi", "kg m-2 s-1"),
    "emioa": ("emi_OC", "emi", "kg m-2 s-1"),
    "emidust": ("emi_DU", "emi", "kg m-2 s-1"),
    "emi_SO4": ("emi_SO4", "emi", "kg m-2 s-1"),
    "emi_DMS": ("emi_DMS", "emi", "kg m-2 s-1"),
    # Time fraction with u* above the dust emission threshold (dust driver).
    "ustar_acrit": ("ustar_acrit", "emi", "%"),
}

# Optics. Prefer hifreq_monthly for column totals; rad_monthly for components.
# The 2010 PPE has no hifreq_monthly, so totals fall back to rad_monthly.
OPTICAL_VARS = {
    "od550aer": ("TAU_2D_550nm", "hifreq_monthly", "1"),
    "abs550aer": ("ABS_2D_550nm", "hifreq_monthly", "1"),
    "ANG_550nm_865nm": ("ANG_550nm_865nm", "hifreq_monthly", "1"),
    "od550ss": ("TAU_COMP_SS_550nm", "rad_monthly", "1"),
    "abs550ss": ("ABS_COMP_SS_550nm", "rad_monthly", "1"),
    "od550so4": ("TAU_COMP_SO4_550nm", "rad_monthly", "1"),
    "od550dust": ("TAU_COMP_DU_550nm", "rad_monthly", "1"),
    "abs550dust": ("ABS_COMP_DU_550nm", "rad_monthly", "1"),
    "od550bc": ("TAU_COMP_BC_550nm", "rad_monthly", "1"),
    "abs550bc": ("ABS_COMP_BC_550nm", "rad_monthly", "1"),
    "od550oa": ("TAU_COMP_OC_550nm", "rad_monthly", "1"),
    "abs550oa": ("ABS_COMP_OC_550nm", "rad_monthly", "1"),
    "od440aer": ("TAU_2D_440nm", "rad_monthly", "1"),
    "abs440aer": ("ABS_2D_440nm", "rad_monthly", "1"),
    "od865aer": ("TAU_2D_865nm", "rad_monthly", "1"),
}

# Precipitation. Store rate + mm day-1; keep echam large-scale/convective.
# vphysc "precip" is accumulated over the output interval (mm); the rate is
# "precip_na" (non-accumulated, kg m-2 s-1).
PRECIP_VARS = {
    "precip_na": ("precip_na", "vphysc", "kg m-2 s-1"),
    "aprl": ("aprl", "echam", "kg m-2 s-1"),
    "aprc": ("aprc", "echam", "kg m-2 s-1"),
}

# Derived precip (built in the extract script, not read from source).
PRECIP_DERIVED = {
    "precip": "mm day-1",  # precip_na * 86400
}

# Near-surface meteorology from the echam stream (pd2024). There is no friction
# velocity; stress_water = sqrt(ustrw^2 + vstrw^2) is the water-stress proxy.
# relhum is 47 hybrid levels in the source; the extract keeps only the lowest
# level as relhum_sfc (fraction, not percent).
METEO_VARS = {
    "relhum_sfc": ("relhum", "echam", "1"),
    "ustrw": ("ustrw", "echam", "Pa"),
    "vstrw": ("vstrw", "echam", "Pa"),
}
METEO_DERIVED = {
    "stress_water": "Pa",  # hypot(ustrw, vstrw)
}

# Deposition / wet / dry: required by the AeroCom notebooks but not posted in
# the PPE. Recorded as missing in provenance; never invent values.
MISSING_VARS = (
    "depss",
    "depso4",
    "depbc",
    "depoa",
    "depdust",
    "wetss",
    "dryss",
    "wetso4",
    "dryso4",
    "wetdu",
)

# Group -> AeroCom names written into that ensemble NetCDF.
# ustrw/vstrw stay in per-member files for freshness checks; the ensemble
# meteo file only carries the fields used in analysis.
GROUP_VARS = {
    "burden": list(BURDEN_VARS),
    "emi": list(EMI_VARS),
    "optical": list(OPTICAL_VARS),
    "precip": list(PRECIP_VARS) + list(PRECIP_DERIVED),
    "meteo": ["relhum_sfc", "stress_water"],
}

# Flat lookup: aerocom_name -> (ham_name, preferred_group, units)
VAR_MAP = {}
VAR_MAP.update(BURDEN_VARS)
VAR_MAP.update(EMI_VARS)
VAR_MAP.update(OPTICAL_VARS)
VAR_MAP.update(PRECIP_VARS)
VAR_MAP.update(METEO_VARS)

# Fallback search order when the preferred file is missing the variable.
# Groups absent from a run's file_globs are skipped.
SOURCE_FALLBACK = (
    "burden",
    "emi",
    "hifreq_monthly",
    "rad_monthly",
    "vphysc",
    "echam",
    "hifreq",  # last resort: 3-hourly -> monthly mean
)

# NetCDF encoding defaults for durable ensemble files.
ENS_CHUNK = {"ens": 32, "time": 12, "lat": 96, "lon": 192}

# Control member numeric id for the ``ens`` coordinate.
CONTROL_ENS_ID = -1

# ---------------------------------------------------------------------------
# Back-compat names for scripts written against the single 2024 PPE
# (PPE_precip_vs_GPCP.py, ppe_precip_gpcp.py).
# ---------------------------------------------------------------------------
PPE_ROOT = PPE_2024_ROOT
PPE_TIME: Tuple[str, str] = PPE_RUNS["pd2024"]["period"]
PPE_YEAR_MONTHS: List[Tuple[int, int]] = PPE_RUNS["pd2024"]["year_months"]
AAOD_REGIONS = _regions.ppe_view(["africa", "amazon", "outflow_af"], time_slice=PPE_TIME)
AAOD_REGION_COLORS = _regions.region_colors(["africa", "amazon", "outflow_af"])
