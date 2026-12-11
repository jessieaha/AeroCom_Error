# AeroCom and PPE error attribution

Analysis of AeroCom Phase III (2010) and the Pace ECHAM-HAM perturbed-parameter ensembles (2010 and Aug 2024–Jul 2025). The project compares regional aerosol optical depth, absorption, lifetime and mass extinction or absorption against SPEXone, POLDER-GRASP and GPCP.

**Audit 2026-11** — fixes, open data questions, methods choices compared with the papers, and before/after numbers: [`docs/AUDIT_2026-11.md`](docs/AUDIT_2026-11.md).

Region geometry and the land/sea mask live in one place: [`py/regions.py`](py/regions.py). Each box has `surface_type` (`land`, `ocean` or `all`). A notebook can pass a different `region_defs` dict into `build_regional` and recompute without editing that file.

## Quick start: run the dashboard

The dashboard is a FastAPI app with a browser page: maps of every model and observation month by month, region comparison (`/compare`), aggregate plots (`/plots`) and the workflow flowchart (`/flow`).

### 1. Get the code and a Python environment

```bash
git clone https://github.com/jessieaha/AeroCom_Error.git
cd AeroCom_Error
python3 -m venv .venv-1                 # Python 3.12 or 3.13
.venv-1/bin/pip install -r dashboard/requirements.txt
```

Or use the container instead of a venv (needs Apptainer): `dashboard/run_dashboard.sh build-image`, then add `--apptainer` to the run commands below.

### 2. Get the data

The data is **not in git** (`Data/` is git-ignored). Put it in `Data/` at the top of the repo, or symlink `Data` to a shared copy. Paths are set in `py/PPE_set.py`.

| Folder in `Data/` | Needed for | Size |
|---|---|---|
| `PPE_regional/`, `tables/`, `cache/dashboard/` | `/plots`, `/compare`, flowchart (regional tables of all models and observations) | ≈ 170 MB |
| `AP3_processed_monthly/` | AeroCom Phase III map layers (27 models, 2010) | ≈ 2.5 GB |
| `PPE_ensemble/` | ECHAM-HAM perturbed-parameter ensemble maps (2010, 2024–25) | ≈ 21 GB |
| `SPEXone_regridded/`, `Prec/`, `AP3_POLDER_Collocated/` | SPEXone, GPCP and POLDER-GRASP observation maps | ≈ 2.6 GB |

With only the first row the table-based pages work; the map layers need the rest. The ICON-HAM ensemble is read from its native files (`root` of `icon2025` in `py/PPE_set.py`). To get a copy of the data, contact the repository owner.

### 3. Start it

```bash
dashboard/run_dashboard.sh local              # on the machine you are on
dashboard/run_dashboard.sh srun --mem 32G     # SLURM, interactive (Ctrl-C ends it)
dashboard/run_dashboard.sh sbatch --mem 32G   # SLURM batch job; connection info in Data/logs/dashboard-<jobid>.out
dashboard/run_dashboard.sh --help             # all options (--apptainer, --port, --cpus, --time, --partition, --account)
```

The script prints the port (8765, or the next free one) and the ssh command to reach it. Then open `http://127.0.0.1:8765`.

### 4. Reach it from your laptop (HPC)

```bash
# dashboard on the login node
ssh -L 8765:127.0.0.1:8765 <user>@<login-host>
# dashboard on a compute node (the node name is printed by the script)
ssh -J <user>@<login-host> -L 8765:127.0.0.1:8765 <user>@<node>
```

From VS Code Remote on another node, run `ssh -N -L 8765:127.0.0.1:8765 <node> &` in its terminal and forward port 8765 in the Ports tab.

**Memory.** 8 GB is enough for browsing maps; reserve 32 GB when aggregating drawn regions across all ensembles (see [Dashboard](#dashboard)).

## Data flow

Three PPEs plus AeroCom feed the same regional tables and BB / SS / DU notebooks.
Figure inventory by aerosol type: [`docs/FIGURE_MATRIX_BB_SS_DU.md`](docs/FIGURE_MATRIX_BB_SS_DU.md).

```mermaid
flowchart TB
  subgraph sources [Read-only sources]
    echam24["ECHAM PPE 2024-25<br/>YBHATTI / PPE_Experiments"]
    echam10["ECHAM PPE 2010<br/>YBHATTI / 2010_PPE/.../PD"]
    icon25["ICON-HAM PPE 2024-25<br/>hjia / ICON-HAM-PPE_24_25/PD"]
    aero["AeroCom AP3 monthly<br/>Data/AP3_processed_monthly"]
  end
  subgraph extract [Extract]
    ex24["ppe_extract_monthly<br/>pd2024"]
    ex10["ppe_extract_monthly<br/>pd2010"]
    exIcon["icon_regional.py<br/>native R2B4 cell weights"]
  end
  subgraph tables [Regional tables]
    reg["regions.py boxes"]
    build["regional_aggregates / box_sensitivity"]
    pq["ppe_regional_*.parquet<br/>+ aerocom overlay"]
  end
  subgraph obs [Observations]
    spex["SPEXone regridded<br/>↔ pd2024, icon2025"]
    pold["POLDER-GRASP 2010<br/>↔ pd2010, AeroCom"]
    gpcp["GPCP V3.3"]
    oh["obs_homogenize.py<br/>raw + homogenised"]
  end
  subgraph figs [Standard figures — no homog]
    bb["BB: figure/PPE_bb"]
    ss["SS: figure/PPE_ss"]
    du["DU: figure/PPE_du"]
    dep["dry/wet: figure/dep"]
  end
  echam24 --> ex24
  echam10 --> ex10
  icon25 --> exIcon
  ex24 --> build
  ex10 --> build
  exIcon --> build
  aero --> build
  reg --> build
  build --> pq
  pq --> bb
  pq --> ss
  pq --> du
  aero --> dep
  spex --> oh
  pold --> oh
  gpcp --> oh
  pq --> oh
```

| Ensemble | `ppe_id` | Root | In plots today |
| --- | --- | --- | --- |
| ECHAM-HAM 2024-25 (YBHATTI) | `pd2024` | `…/Pace_PPE_Output/PPE_Experiments` | yes |
| ECHAM-HAM 2010 (YBHATTI) | `pd2010` | `…/2010_PPE/Collaboration/Processing/PD` | yes |
| ICON-HAM 2024-25 (hjia) | `icon2025` | `…/ICON-HAM-PPE_24_25/PD` | yes (native-grid regional means, last 12 months 2024-09..2025-08; first 3 = spin-up) |
| AeroCom AP3 | — | `Data/AP3_processed_monthly/` | diamonds on combined panels |

| Step | Where |
| --- | --- |
| PPE source files | Read-only ensembles above. Monthly 2-D extracts → `Data/PPE_ensemble/<ppe_id>/` (moved from `/scratch-shared/jzhang1/PPE/` on 2026-11-24). |
| AeroCom source files | `Data/AP3_processed_monthly/` |
| Build | `python py/ppe_regional_aggregates.py` (ECHAM); `python py/icon_regional.py` (ICON-HAM); `python py/regional_aggregates.py --source aerocom` (AeroCom, same code as the PPE tables); AeroCom box sensitivity via `python py/box_sensitivity.py`; `python py/obs_homogenize.py` (SPEXone / POLDER / GPCP raw + homogenised). SLURM: `jobs/rebuild_regional.sbatch`, `jobs/aerocom_obs_regional.sbatch` |
| AeroCom shared table | `tables/aerocom_regional_seasonal.parquet` |
| Obs tables | `Data/PPE_regional/obs_regional.parquet` (raw, homogenised, a, b, R², uncertainty), `obs_sampled.parquet` (per member: regional vs sampled at obs) |
| PPE tables | `Data/PPE_regional/ppe_regional_{monthly,seasonal}.parquet` |
| AeroCom wide table | `tables/aerocom_regional_seasonal.parquet` |
| Legacy long AeroCom table | `python py/build_regional_aggregates.py --legacy` |
| Notebooks | `notebooks/AOD_SS_ERROR_PPE.py`, `AAOD_error_attribution_PPE.py`, `AOD_DUST_ERROR_PPE.py`, and the AeroCom attribution scripts |
| Figure matrix | [`docs/FIGURE_MATRIX_BB_SS_DU.md`](docs/FIGURE_MATRIX_BB_SS_DU.md) |

`py/ppe_regional_aggregates.py` re-exports `regional_aggregates`. Quality filter `"ppe"` (AOD > 0.01) is the default. Pass `quality="aerocom"` for the stricter AOD > 0.05 filter.

Lifetimes are burden divided by emission after the regional mean. Sea salt plus sulfate uses primary sea salt and sulfate plus half of the SO2 and DMS emissions, converted to sulfate mass (`ppe_io.add_lifetime_drivers`). The PPE extract has no deposition fluxes. AeroCom deposition lifetimes are drawn only when those columns exist.

## Storage layout

Since 2026-11-24 every intermediate file lives under `Data/` in this repo (home quota 200 GiB; nothing on scratch, which Snellius purges). Paths come from `py/PPE_set.py`.

| Path | Contents | Constant |
|---|---|---|
| `Data/PPE_ensemble/<ppe_id>/` | monthly ensemble NetCDF extracts (`ensemble/`, `members/`, `provenance.csv`) | `SCRATCH_ROOT` |
| `Data/PPE_regional/` | PPE, ICON and observation regional tables | `REGIONAL_DIR` |
| `Data/tables/` | AeroCom and older regional tables (`tables/` is a symlink to it) | `TABLES_DIR` |
| `Data/cache/dashboard/` | dashboard map caches and drawn polygons (`dashboard/cache` is a symlink) | `CACHE_DIR` |
| `Data/logs/` | SLURM and extract logs (`logs/` is a symlink) | `LOG_DIR` |
| `Data/archive/` | downloaded zip/tar archives whose extracted copies sit in `Data/` (not synced) | – |

Superseded scripts and backups are in `legacy/` (see `legacy/README.md`).

**Copy to ADA (VU).** ADA does not accept SSH from Snellius, so the copy is pulled from ADA: `jobs/sync_from_snellius.sh` (setup steps in its header; dry run by default, `--run` to copy, `--pyro` to add `~/pyro`).

## Species figure book

`PYTHONPATH=py:. python py/figure_book.py` (about 3 min on a login node; reads the seasonal tables only) writes `figure/species_book/{bb,du,ss}/`:
- numbered density figures: A = optics (species and columnar MAC vs 1 − SSA, MEC vs AE), B = 1/τ vs AE, vs precipitation and the plane 1/τ = a·Pr + b·AE + c, C = correlation screen (Pearson r), D = model drivers after the species summary (emissions, dust fraction, rBC, burdens; strongest pairs from `driver_screen.csv`, plus AOD_DU vs E_DU, SSA vs dust_frac, AAOD vs E_BC+OA, SSA vs rBC, AOD_SS vs E_SS always);
- `CAPTIONS.md` with the caption and the fit table (slope, R², n, constrained value) of every figure;
- `fits.csv`, `correlation_screen.csv`, `plane_screen.csv`.
- `figure/species_book/figure_book.pdf`: the whole book in one PDF (conventions, every figure with caption and fit table, per-species summary).

MAC vs 1 − SSA is fitted through the origin (MAC = MEC·(1 − SSA), so the slope is an effective MEC). Every fit reports Pearson r, R² = 1 − Σ(y − ŷ)²/Σ(y − ȳ)² and RMSE = √(Σ(y − ŷ)²/n).

Each source uses the AE pair it provides (ECHAM 440–550 or 550–865 from AODs, ICON archived, AeroCom 440–550 or 550–870), and a constrained value is drawn only when the observation has the same pair and the fit is significant.

## Maps

Boxed regional maps use `cameo_toolbox.fake_uba_map` through `plot_boxed_field` (Plate Carrée, so the rectangles stay straight). Maps with no analysis box use `uba_map_flex(..., projection_type="curved")` through `plot_curved_field`.

## Dashboard

A local page draws the monthly fields and the same area-weighted regional mean as the seasonal tables. Leaflet, the draw tool, the coastline and the country borders are stored in the repo, so the page does not download a basemap.

Start it with `dashboard/run_dashboard.sh` (`--help` for all options). It prints the port and the ssh command for your laptop.

| Command | Where it runs |
|---|---|
| `dashboard/run_dashboard.sh` | `auto`: here if already inside a SLURM allocation, otherwise like `srun` |
| `dashboard/run_dashboard.sh local` | this node (a compute node you are on; on the login node use it for maps only) |
| `dashboard/run_dashboard.sh srun --mem 32G` | interactive allocation (default rome, 8 CPUs, 16 GB, 4 h); Ctrl-C ends it |
| `dashboard/run_dashboard.sh sbatch` | batch job that survives a closed terminal; connection line in `Data/logs/dashboard-<jobid>.out` |
| `… --apptainer` | any of the above inside `Data/containers/dashboard.sif` instead of `.venv-1` |
| `dashboard/run_dashboard.sh build-image` | builds the image from `dashboard/apptainer.def` (versions pinned to `.venv-1`; the repo is bind-mounted, so code changes need no rebuild) |

From a laptop: login node `ssh -L 8765:127.0.0.1:8765 <user>@<login-host>`; compute node `ssh -J <user>@<login-host> -L 8765:127.0.0.1:8765 <user>@<node>`; then open `http://127.0.0.1:8765`. The script moves to the next free port if 8765 is taken. The old direct command still works:

```bash
PYTHONPATH=py:. .venv-1/bin/python -m uvicorn dashboard.app:app --host 127.0.0.1 --port 8765
```

**Fit statistics on /plots.** Every preset plot shows a table under the figure with one row per drawn line: n, slope, intercept, Pearson r, R² (1 − Σ(y−ŷ)²/Σ(y−ȳ)²), RMSE and the slope p-value (rows with p ≥ 0.05 are faded). Legends show `r`, `R²` and `RMSE`; Save also writes `<name>_fits.csv`.

| Control | What it does |
| --- | --- |
| Dataset | `pd2024`, `pd2010`, ICON-HAM 2024–25 (hjia, `icon2025`), one AeroCom model, SPEXone, or POLDER-GRASP 2010 |
| Months | Annual mean (every month in that dataset) or any subset, averaged together |
| Member | Ensemble mean, or one PPE member. ICON ensemble mean reads every native-grid member the first time |
| Land / sea border | Coastline, on by default |
| Country borders | Optional |
| Region boxes | Dropdown adds one `py/regions.py` box at a time |
| Drawn polygon | Area-weighted mean with the land/sea mask. ICON uses native R2B4 cell areas; the picture is a 1° bin |
| Months / slider | "Select all months" tick box, Reset (back to the annual mean), and a month slider with ▶ play. The slider loads every month of the current field once (`/api/field_stack`) with one colour range for all months; native SPEXone loads one overpass month at a time |
| Map lines (top right of the map) | ⇄ Show flowchart button; Coastline, Country borders, Lakes tick boxes (lines repeat on every world copy). Colour map selector in the colour-scale box (default, viridis, coolwarm, …) |
| Region comparison (`/compare`) | One region at a time, hover for values: bias heatmap (PPE ensemble medians and every AeroCom model, against the paired obs; homogenised when valid), monthly cycle (PPE median + 16–84 % band, one line per AeroCom model, monthly SPEXone / POLDER / GPCP), monthly model-vs-obs scatter. Needs `tables/aerocom_regional_monthly.parquet` and `Data/PPE_regional/obs_monthly.parquet` (`jobs/monthly_tables.sbatch`) |
| Flowchart layer | Switches the map to the workflow flowchart (`/flow`). Hover a box: where it is saved, which script writes it. Click: variables (from file headers / parquet schemas), dashboard ↔ source name mapping, derivations, and the wavelength / Ångström-pair matrix. Missing paths are red |
| Click map | Latitude, longitude and cell value for the loaded field (field image repeats at lon ±360) |
| Go to aggregate plots | Opens `/plots`. **Species presets with observations** (seasonal tables, one point per member/model): MAC vs 1−SSA, MEC vs AE, lifetime vs AE, lifetime vs AE + precipitation (plane fit), model vs obs. Layers: obs ± retrieval uncertainty, raw + homogenised obs, constrained value on each source's fit (Monte Carlo 16–84 %). Ångström pair selectable (sources without it are left out and listed). Save writes PNG + CSV of constrained values under `figure/dashboard/<species>/`. The free x–y monthly plot is still there |

SPEXone offers **regridded** (resolution in the filename, e.g. `…_0.5deg_v4_0.parquet`; legacy files without a token are 1°) or **native overpass** from `Data/SPEXone/Extract*L2*`. **Submit SPEXone regrid (SLURM)** runs `dashboard/spex_regrid.sbatch` for 0.1 / 0.5 / 1°. POLDER is the 2010 collocation file, reduced to 1° with the same quality filter as the notebooks. The first request builds `dashboard/cache/`.

A saved polygon has an annual cycle: for each month, the area-weighted spatial mean and the spatial standard deviation inside the box (y-axis labelled). **Annual cycle** uses the dataset and variable currently selected.

Saving a polygon stores its **season months** and species tags. **Aggregate on this node** or **Submit SLURM job (48 GB, 8 CPUs)** runs `dashboard/aggregate_box.py`, which calls the same `py/` code as the registry boxes: ECHAM pd2024/pd2010 (`weights_from_defs` with the polygon ring + `regional_columns`), ICON (`icon_regional._one_member`, last 12 months), AeroCom (`build_aerocom_monthly`), seasons from the polygon's months, then SPEXone/POLDER/GPCP and homogenisation (`py/obs_homogenize.py`). Outputs: `{slug}_monthly.parquet`, `{slug}_seasonal.parquet`, `{slug}_obs.parquet`, `{slug}_sampled.parquet`. **Add polygon to main tables** appends PPE/ICON rows to the pipeline tables, AeroCom rows to `aerocom_dashboard_seasonal.parquet`, obs rows to `obs_regional.parquet`, and the ring to `extra_regions.csv` (pipeline rebuilds use the ring, not its bounding box; drawn regions are not returned by `regions.source_regions` unless `include_dashboard=True`).

| What | Peak memory | What to reserve |
| --- | --- | --- |
| Dashboard, maps, one-variable annual cycle | about 2 GB | 8 GB is enough |
| One ECHAM drawn box, all variables, 8 members at a time | about 4–8 GB | |
| ICON drawn box, one native file at a time | about 2–4 GB | |
| pd2024 + pd2010 + ICON together | about 8 GB, with 5 GB of pd2024 NetCDF on disk | **32 GB** |
| Same job plus a notebook | | **64 GB** |

When the SLURM job finishes, open **Go to aggregate plots**. The drawn name is passed through and the scatter uses the new monthly table.

## Notebook efficiency

The older attribution scripts used to reopen every model file and repeat time handling, masks and regional means in each file. Those helpers now call `aerocom_data`, `notebook_setup.aggregate_region` and `ppe_io`. The PPE notebooks read the parquet and only plot. An older notebook can do the same: call `build_regional` once, then keep its attribution algebra.
