"""Local FastAPI app for the AeroCom / PPE map dashboard.

Run on the login node (bound to localhost only):

    cd /home/jzhang1/AeroCom_Error
    PYTHONPATH=py:. .venv-1/bin/python -m uvicorn dashboard.app:app --host 127.0.0.1 --port 8765

Then from your laptop:

    ssh -L 8765:127.0.0.1:8765 <user>@<host>
    # open http://127.0.0.1:8765
"""

from __future__ import annotations

import sys
import threading
import uuid as _uuid  # [2026-11-24] fit-statistics tokens

import numpy as np
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "py"), str(ROOT)]

from dashboard import data as D  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="AeroCom / PPE map dashboard", version="0.1")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/figures", StaticFiles(directory=ROOT / "figure"), name="figures")


# ---------------------------------------------------------------------------
# [2026-11-30] robustness
# * an uncaught error used to come back as the plain text "Internal Server
#   Error", which the pages then failed to parse as JSON ("Unexpected token
#   'I'"); now every error is JSON {"detail": "..."} and the traceback is logged
# * NetCDF/HDF5 is not thread-safe and uvicorn runs sync endpoints in a thread
#   pool: two requests reading files at once (map + compare, map + flowchart)
#   could fail at random. Endpoints that open NetCDF files run one at a time.
# ---------------------------------------------------------------------------
import functools as _functools
import logging as _logging
import traceback as _traceback

from fastapi import Request as _Request
from fastapi.responses import JSONResponse as _JSONResponse

_LOG = _logging.getLogger("dashboard")
_DATA_LOCK = threading.RLock()


@app.exception_handler(Exception)
async def _json_errors(request: _Request, exc: Exception):
    _LOG.error("%s %s failed:\n%s", request.method, request.url.path, _traceback.format_exc())
    return _JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}",
                                                   "path": request.url.path})


def _serialized(fn):
    """Run a (sync) endpoint while holding the data lock."""
    @_functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _DATA_LOCK:
            return fn(*args, **kwargs)
    return wrapper


class RegionMeanRequest(BaseModel):
    dataset: str
    var: str
    ring: List[List[float]] = Field(..., description="[[lon, lat], ...] in degrees")
    months: Optional[List[int]] = None
    surface_type: str = "all"
    model: Optional[str] = None
    ens: Optional[int] = None


class PolygonRequest(BaseModel):
    name: str
    ring: List[List[float]]
    surface_type: str = "all"
    season_months: Optional[List[int]] = None  # [AUDIT 2026-11 D3]
    species: Optional[List[str]] = None


class AnnualRequest(BaseModel):
    dataset: str
    var: str
    ring: List[List[float]]
    surface_type: str = "all"
    ens: Optional[int] = None
    model: Optional[str] = None  # AeroCom model


class JobRequest(BaseModel):
    slug: str
    where: str = "slurm"
    mem_gb: int = 48  # [AUDIT 2026-11] job also runs AeroCom + obs


class FigureRequest(BaseModel):
    dataset: str
    var: str
    months: List[int]
    rings: List[dict] = Field(default_factory=list)
    vmin: float
    vmax: float
    ens: Optional[int] = None
    model: Optional[str] = None
    cmap: str = "default"
    spex_mode: str = "regridded"
    spex_res: float = 1.0
    spex_year: Optional[int] = None


@app.post("/api/figure.png")
@_serialized  # [2026-11-30] NetCDF reads one at a time
def figure_png(body: FigureRequest):
    from dashboard.figure_export import render_figure
    try:
        png = render_figure(
            body.dataset, body.var, body.months, body.rings,
            body.vmin, body.vmax, ens=body.ens, model=body.model, cmap=body.cmap,
            spex_mode=body.spex_mode, spex_res=body.spex_res, spex_year=body.spex_year,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(content=png, media_type="image/png")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/plots")
def plots_page():
    return FileResponse(STATIC / "plots.html")


@app.get("/validate")
def validate_page():
    return FileResponse(STATIC / "validate.html")


# [2026-12-16] ATom aircraft profiles; small tables held in memory, no NetCDF, so no data lock
@app.get("/atom")
def atom_page():
    return FileResponse(STATIC / "atom.html")


@app.get("/api/atom/options")
def atom_options() -> dict:
    from dashboard import atom
    return atom.options()


@app.get("/api/atom/profiles")
def atom_profiles() -> list[dict]:
    from dashboard import atom
    return atom.points()


@app.get("/api/atom/profiles/{p}")
def atom_profile(p: int) -> dict:
    from dashboard import atom
    try:
        return atom.profile(p)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/atom/selection")
def atom_selection(
    campaigns: str = Query("", description="comma-separated, e.g. ATom-1,ATom-3; empty = all"),
    region: str = Query("all", description="all, an ATom corridor or a sea-salt box"),
    ocean_only: bool = Query(True),
) -> dict:
    from dashboard import atom
    names = [c for c in campaigns.split(",") if c]
    try:
        return atom.selection(names, region, ocean_only)
    except atom.UnknownRegionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


class CompareRequest(BaseModel):
    var: str
    month: int
    region: str = ""
    ring: Optional[List[List[float]]] = None
    surface_type: str = "all"


@app.post("/api/compare")
@_serialized  # [2026-11-30] NetCDF reads one at a time
def compare_month(body: CompareRequest):
    from dashboard.compare import compare_month as _compare
    try:
        return _compare(body.var, body.month, body.region, body.ring, body.surface_type)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/validate")
@_serialized  # [2026-11-30] NetCDF reads one at a time
def validate_json(
    region: str = Query(...),
    var: str = Query("od550aer"),
    month: int = Query(1),
):
    from dashboard.compare import validation
    try:
        return validation(region, var, month)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


_PLOT_LOCK = threading.Lock()


@app.get("/api/notebook_plot.png")
@_serialized  # [2026-11-30] NetCDF reads one at a time
def notebook_plot(
    kind: str = Query(...),
    species: str = Query(...),
    style: str = Query("scatter"),
):
    """Notebook PNG already stored under figure/PPE_*, when this plot matches one."""
    from dashboard import aggplots
    path = aggplots.notebook_figure(species, kind, style)
    if path is None:
        raise HTTPException(status_code=404, detail="no saved notebook figure for this plot")
    return FileResponse(path, media_type="image/png", headers={"X-Plot-Note": str(path)})


@app.get("/api/plot_columns")
def plot_columns(species: str = Query("ss")):
    from dashboard import aggplots
    return {"columns": aggplots.list_plot_columns(species)}


@app.get("/api/figures")
def figure_list(species: str = Query("ss")):
    from dashboard import aggplots
    return {"species": species, "figures": aggplots.list_saved_figures(species)}


@app.get("/api/plot.png")
def plot_png(
    kind: str = Query("xy", description="preset kind, or xy when x and y are set"),
    species: str = Query(..., description="bb | ss | du | total | marine"),
    regions: str = Query(..., description="comma-separated region names"),
    months: Optional[str] = Query(None, description="comma-separated months 1-12"),
    style: str = Query("scatter"),
    lifetime_source: str = Query("emission"),
    timeseries_var: Optional[str] = Query(None),
    save: int = Query(0),
    x: Optional[str] = Query(None, description="x-axis column"),
    y: Optional[str] = Query(None, description="y-axis column"),
):
    from dashboard import aggplots
    names = [r.strip() for r in regions.split(",") if r.strip()]
    month_list = [int(m) for m in months.split(",") if m.strip()] if months else None
    legacy = {"optics": "mec_ae", "lifetime": "lifetime_ae"}
    kind_use = legacy.get(kind, kind)
    try:
        with _PLOT_LOCK:
            png, saved, note = aggplots.render(
                kind_use, species, names,
                months=month_list, style=style,
                lifetime_source=lifetime_source,
                timeseries_var=timeseries_var,
                save=bool(save),
                x=x, y=y,
            )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    headers = {}
    if saved is not None:
        headers["X-Saved-Path"] = str(saved)
    if note:
        headers["X-Plot-Note"] = note[:500].encode("latin-1", "replace").decode("latin-1")
    return Response(content=png, media_type="image/png", headers=headers)


@app.get("/api/obsplot.png")
def obsplot_png(
    kind: str = Query(..., description="mac_ssa | mec_ae | lifetime_ae | lifetime_ae_pr | model_obs"),
    species: str = Query(...),
    regions: str = Query(...),
    ae_pair: Optional[str] = Query(None),
    sources: str = Query("pd2024,icon2025,pd2010,AeroCom"),
    layers: str = Query("band,homog,constrained"),
    inverse: int = Query(1, description="1: plot 1/tau, 0: tau"),
    precip_col: str = Query("precip_acc"),
    save: int = Query(0),
):
    """[AUDIT 2026-11 Step 4] Seasonal species plots with observation layers."""
    from dashboard import obsplots
    names = [r.strip() for r in regions.split(",") if r.strip()]
    try:
        with _PLOT_LOCK:
            png, saved, note, rows = obsplots.render(
                kind, species, names, ae_pair=ae_pair or None,
                sources=[x for x in sources.split(",") if x],
                layers=[x for x in layers.split(",") if x],
                inverse=bool(inverse), precip_col=precip_col, save=bool(save),
            )
            fit_rows = obsplots.last_fit_stats()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    headers = {"X-Plot-Note": note[:900].encode("latin-1", "replace").decode("latin-1")}
    if saved is not None:
        headers["X-Saved-Path"] = str(saved)
    if rows:
        import json as _json
        headers["X-Constrained"] = _json.dumps(rows, default=float)[:3500]
    # [2026-11-24] fit statistics of every drawn line: fetched by token (too big for a header)
    token = _uuid.uuid4().hex[:12]
    _FIT_STATS[token] = fit_rows
    while len(_FIT_STATS) > 32:
        _FIT_STATS.pop(next(iter(_FIT_STATS)))
    headers["X-Fit-Token"] = token
    return Response(content=png, media_type="image/png", headers=headers)


_FIT_STATS: dict = {}


@app.get("/api/fitstats/{token}")
def fit_stats(token: str):
    """[2026-11-24] n, slope, intercept, Pearson r, R², RMSE, p of every line in a preset plot."""
    if token not in _FIT_STATS:
        raise HTTPException(status_code=404, detail="unknown or expired token")
    clean = lambda v: (None if isinstance(v, float) and not np.isfinite(v) else
                       (float(v) if isinstance(v, (np.floating, np.integer)) else v))
    return [{k: clean(v) for k, v in r.items()} for r in _FIT_STATS[token]]


@app.get("/api/obsplot_options")
def obsplot_options():
    from dashboard import obsplots
    return {"kinds": list(obsplots.KINDS), "ae_pairs": {k: v[0] for k, v in obsplots.AE_PAIRS.items()},
            "default_ae": obsplots.DEFAULT_AE, "sources": list(obsplots.SOURCES),
            "precip_cols": obsplots.PRECIP_COLS, "pairing": obsplots.PAIR}


@app.get("/api/polygons")
def list_polygons():
    """[AUDIT 2026-11] saved drawn polygons and whether their tables exist."""
    import json as _json
    from dashboard import polygons as P
    out = []
    for path in sorted(P.CACHE.glob("*.json")):
        if path.name.endswith("_status.json"):
            continue
        try:
            spec = _json.loads(path.read_text())
        except Exception:
            continue
        slug = spec.get("slug", path.stem)
        out.append({**spec, "has_tables": P.seasonal_path(slug).is_file(),
                    "has_obs": P.obs_path(slug).is_file()})
    return {"polygons": out}


@app.get("/api/resources")
def resources():
    from dashboard.jobs import MEMORY
    return MEMORY


@app.post("/api/polygons")
def save_polygon(body: PolygonRequest):
    from dashboard.polygons import save_polygon as _save
    try:
        return _save(body.name, body.ring, body.surface_type, body.season_months, body.species)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/annual_cycle")
@_serialized  # [2026-11-30] NetCDF reads one at a time
def annual_cycle(body: AnnualRequest):
    from dashboard.annual import annual_cycle as _cycle
    try:
        return _cycle(body.dataset, body.var, body.ring, body.surface_type, body.ens, body.model)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs")
def start_job(body: JobRequest):
    from dashboard import jobs
    try:
        if body.where == "local":
            return jobs.start_local(body.slug)
        if body.where == "slurm":
            return jobs.submit_slurm(body.slug, body.mem_gb)
        raise ValueError("where must be local or slurm")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/jobs/{slug}")
def job_status(slug: str):
    from dashboard.polygons import read_status
    return read_status(slug)


@app.get("/api/meta")
def meta():
    try:
        return D.meta_payload()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/field")
@_serialized  # [2026-11-30] NetCDF reads one at a time
def field(
    dataset: str = Query(..., description="pd2024 | pd2010 | aerocom | spexone | polder | icon2025"),
    var: str = Query(...),
    months: Optional[str] = Query(None, description="comma-separated months, e.g. 6,7,8"),
    ens: Optional[int] = Query(None, description="PPE member id; omit for ensemble mean"),
    model: Optional[str] = Query(None, description="AeroCom model id"),
    spex_mode: str = Query("regridded", description="regridded | native"),
    spex_res: float = Query(1.0, description="SPEXone regrid resolution in degrees"),
    spex_year: Optional[int] = Query(None, description="Year for native SPEXone overpass"),
):
    month_list = None
    if months:
        month_list = [int(x) for x in months.split(",") if x.strip()]
    try:
        return D.field_payload(
            dataset, var, months=month_list, ens=ens, model=model,
            spex_mode=spex_mode, spex_res=spex_res, spex_year=spex_year,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/field_stack")
@_serialized  # [2026-11-30] NetCDF reads one at a time
def field_stack(
    dataset: str = Query(...), var: str = Query(...),
    ens: Optional[int] = Query(None), model: Optional[str] = Query(None),
    spex_mode: str = Query("regridded"), spex_res: float = Query(1.0),
    spex_year: Optional[int] = Query(None),
):
    """[2026-11-23] All months of one field for the map month slider."""
    try:
        return D.field_stack(dataset, var, ens=ens, model=model, spex_mode=spex_mode,
                             spex_res=spex_res, spex_year=spex_year)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class SpexRegridRequest(BaseModel):
    year: int = 2025
    res: float = 1.0


class RegisterRegionRequest(BaseModel):
    slug: str
    species: List[str] = Field(default_factory=lambda: ["du", "ss", "bb", "total", "marine"])
    season_months: Optional[List[int]] = None


@app.post("/api/pipeline/register")
def register_region(body: RegisterRegionRequest):
    """Append a finished drawn polygon to extra_regions.csv and the main parquet tables."""
    from dashboard.extra_regions import register_polygon
    try:
        out = register_polygon(body.slug, body.species, body.season_months)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    D.meta_payload.cache_clear()
    return out


@app.get("/api/spex_status")
def spex_status():
    """[2026-11-30] SPEXone months on disk (native L2, regridded per resolution) and running regrid jobs."""
    from dashboard import obsmap
    return obsmap.spex_status()


@app.get("/api/backend")
def backend_info():
    """[2026-11-30] Backend setup for the flowchart page: every API route with the
    function and module that serve it, the scripts behind them, and how to run."""
    import inspect
    routes = []
    for r in app.routes:
        fn = getattr(r, "endpoint", None)
        methods = sorted(getattr(r, "methods", None) or [])
        if fn is None or not getattr(r, "path", "").startswith(("/api", "/compare", "/flow", "/plots", "/validate")) \
                and getattr(r, "path", "") != "/":
            continue
        doc = (inspect.getdoc(fn) or "").split("\n")[0]
        params = []
        try:
            for name, prm in inspect.signature(fn).parameters.items():
                ann = getattr(prm.annotation, "__name__", str(prm.annotation))
                params.append(f"{name}: {ann}")
        except (TypeError, ValueError):
            pass
        routes.append({"path": r.path, "methods": methods, "function": fn.__name__,
                       "module": "dashboard/app.py", "doc": doc, "params": params})
    scripts = [
        ("dashboard/app.py", "FastAPI app: every /api route below"),
        ("dashboard/run_dashboard.sh", "launcher: local / srun / sbatch, venv or Apptainer"),
        ("dashboard/apptainer.def", "Apptainer image recipe (Data/containers/dashboard.sif)"),
        ("dashboard/data.py", "map fields, region means, datasets/variables (/api/meta, /api/field, /api/region_mean)"),
        ("dashboard/nc_reader.py", "ECHAM PPE NetCDF reads (Data/PPE_ensemble)"),
        ("dashboard/iconmap.py", "ICON native-grid reads, 1° binning, cache"),
        ("dashboard/obsmap.py", "SPEXone / POLDER maps and region values; /api/spex_status"),
        ("dashboard/annual.py", "annual cycle of a polygon (/api/annual_cycle)"),
        ("dashboard/compare.py", "Show compare all (/api/compare, /api/validate)"),
        ("dashboard/region_compare.py", "/compare page data (/api/region_compare)"),
        ("dashboard/aggplots.py", "free x-y and older species plots (/api/plot.png)"),
        ("dashboard/obsplots.py", "species presets with observations (/api/obsplot.png, /api/fitstats)"),
        ("dashboard/polygons.py, extra_regions.py", "save drawn polygons, add them to the main tables"),
        ("dashboard/aggregate_box.py (+ .sbatch)", "drawn-box aggregation, local or SLURM (/api/jobs)"),
        ("dashboard/jobs.py, spex_regrid.sbatch, py/SPEXone_regrid_model.py", "SLURM submission: drawn box, SPEXone regrid"),
        ("dashboard/pipeline_graph.py", "this flowchart (/api/pipeline, /api/pipeline/node/{id})"),
    ]
    run = [
        {"how": "local, project venv", "cmd": "dashboard/run_dashboard.sh local",
         "when": "a compute node you are on, or the login node for map browsing"},
        {"how": "local, Apptainer", "cmd": "dashboard/run_dashboard.sh local --apptainer",
         "when": "same, inside Data/containers/dashboard.sif (no venv needed)"},
        {"how": "interactive SLURM", "cmd": "dashboard/run_dashboard.sh srun --mem 32G [--apptainer]",
         "when": "allocates a node (rome, 8 CPUs, 16 GB, 4 h by default) and runs there; Ctrl-C ends it"},
        {"how": "batch SLURM", "cmd": "dashboard/run_dashboard.sh sbatch [--apptainer] [--time 08:00:00]",
         "when": "survives a closed terminal; connection line in Data/logs/dashboard-<jobid>.out"},
        {"how": "automatic", "cmd": "dashboard/run_dashboard.sh",
         "when": "local inside an allocation, otherwise srun"},
        {"how": "build the image", "cmd": "dashboard/run_dashboard.sh build-image", "when": "after changing apptainer.def"},
        {"how": "reach it from a laptop", "cmd": "ssh -L 8765:127.0.0.1:8765 jzhang1@snellius.surf.nl  "
                                                 "(compute node: add -J jzhang1@snellius.surf.nl … jzhang1@<node>)",
         "when": "the launcher prints the exact line with node and port"},
    ]
    setup = {
        "server": "FastAPI + uvicorn, one process, sync endpoints in a thread pool; NetCDF endpoints serialised",
        "python": sys.version.split()[0], "executable": sys.executable,
        "project_root": str(ROOT), "pythonpath": "py/ and the repo root (PYTHONPATH=py:.)",
        "caches": str(ROOT / "Data" / "cache" / "dashboard"), "logs": str(ROOT / "Data" / "logs"),
        "static": "dashboard/static (index.html map, plots.html, compare.html, flow.html; Leaflet stored in the repo)",
    }
    return {"setup": setup, "routes": routes, "scripts": [{"path": a, "role": b} for a, b in scripts], "run": run}


@app.post("/api/spex_regrid")
def spex_regrid(body: SpexRegridRequest):
    from dashboard import jobs
    try:
        return jobs.submit_spex_regrid(body.year, body.res)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# [AUDIT 2026-11 D13, old] @app.get("/api/pipeline")
# [AUDIT 2026-11 D13, old] def pipeline_paths():
# [AUDIT 2026-11 D13, old]     """Absolute paths shown on the pipeline map overlay."""
# [AUDIT 2026-11 D13, old]     root = ROOT
# [AUDIT 2026-11 D13, old]     try:
# [AUDIT 2026-11 D13, old]         from dashboard import iconmap
# [AUDIT 2026-11 D13, old]         icon_path = str(iconmap._root())
# [AUDIT 2026-11 D13, old]     except Exception:
# [AUDIT 2026-11 D13, old]         icon_path = str(root / "Data" / "ICON")
# [AUDIT 2026-11 D13, old]     return {
# [AUDIT 2026-11 D13, old]         "nodes": [
# [AUDIT 2026-11 D13, old]             {"id": "spex_l2", "label": "SPEXone L2", "path": str(root / "Data" / "SPEXone")},
# [AUDIT 2026-11 D13, old]             {"id": "spex_regrid", "label": "SPEXone regridded", "path": str(root / "Data" / "SPEXone_regridded")},
# [AUDIT 2026-11 D13, old]             {"id": "polder", "label": "POLDER", "path": str(root / "Data" / "AP3_POLDER_Collocated")},
# [AUDIT 2026-11 D13, old]             {"id": "ensemble", "label": "PPE ensemble NetCDF", "path": "/scratch-shared/jzhang1/PPE"},
# [AUDIT 2026-11 D13, old]             {"id": "icon", "label": "ICON-HAM", "path": icon_path},
# [AUDIT 2026-11 D13, old]             {"id": "regional", "label": "Regional parquet", "path": str(root / "Data" / "PPE_regional")},
# [AUDIT 2026-11 D13, old]             {"id": "polygons", "label": "Drawn-box tables", "path": str(root / "dashboard" / "cache" / "polygons")},
# [AUDIT 2026-11 D13, old]             {"id": "figures", "label": "Figures", "path": str(root / "figure")},
# [AUDIT 2026-11 D13, old]         ],
# [AUDIT 2026-11 D13, old]     }


@app.get("/api/pipeline")
def pipeline_graph():
    """[AUDIT 2026-11 Step 5] Workflow graph; paths come from the config modules."""
    from dashboard import pipeline_graph as PG
    g = PG.graph()
    for n in g["nodes"]:
        n["path"] = n["paths"][0] if n["paths"] else ""
    return g


@app.get("/api/pipeline/node/{node_id}")
@_serialized  # [2026-11-30] NetCDF reads one at a time
def pipeline_node(node_id: str):
    """Variables (headers / schemas), name mapping and wavelength matrix for one node."""
    from dashboard import pipeline_graph as PG
    try:
        return PG.node_detail(node_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"unknown node {exc}") from exc


@app.get("/api/region_compare")
@_serialized  # [2026-11-30] NetCDF reads one at a time
def region_compare(region: str = Query(...), ae_pair: str = Query("AE_440_550"),
                   precip_col: str = Query("precip_acc")):
    """[2026-11-23] One-region heatmap / monthly cycle / scatter data for /compare."""
    from dashboard import region_compare as RC
    try:
        with _PLOT_LOCK:
            return RC.payload(region, ae_pair=ae_pair, precip_col=precip_col)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/compare")
def compare_page():
    return FileResponse(STATIC / "compare.html")


@app.get("/flow")
def flow_page():
    return FileResponse(STATIC / "flow.html")


@app.post("/api/region_mean")
@_serialized  # [2026-11-30] NetCDF reads one at a time
def region_mean(body: RegionMeanRequest):
    try:
        return D.region_mean_payload(
            dataset=body.dataset,
            var=body.var,
            ring=body.ring,
            months=body.months,
            surface_type=body.surface_type,
            model=body.model,
            ens=body.ens,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
