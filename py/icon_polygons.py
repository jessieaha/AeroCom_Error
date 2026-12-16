"""ICON rows in the drawn-polygon tables of the dashboard.  [2026-12-16]

fix        Tables written before 2026-12-16 hold ICON one month late (the time stamp is the end of the monthly mean).
           Shifts those rows back by a month and rebuilds the ICON seasonal means. Originals: polygons/_before_icon_fix/.
add NAME.. Aggregates ICON over polygons that have no ICON rows yet, all in one pass over the files.
           Raw files: set ICON_PPE_ROOT when the original folder is not readable.
Run: sbatch jobs/icon_polygons.sbatch
"""
from __future__ import annotations

import os
import shutil
import sys

import pandas as pd

import ppe_io
import regional_aggregates as ra
from dashboard import aggregate_box as ab
from dashboard.polygons import CACHE, monthly_path, read_polygon, seasonal_path

BACKUP = CACHE / "_before_icon_fix"
FIRST_WRONG_MONTH, FIRST_RIGHT_MONTH = pd.Timestamp("2024-09-01"), pd.Timestamp("2024-08-01")


def store(slug: str, icon: pd.DataFrame) -> None:
    """Replace the ICON rows of one polygon's monthly and seasonal tables."""
    spec = read_polygon(slug)
    defs = ab.region_def(spec)
    BACKUP.mkdir(exist_ok=True)
    for path in (monthly_path(slug), seasonal_path(slug)):
        if not (BACKUP / path.name).exists():
            shutil.copy2(path, BACKUP / path.name)
    seasonal = ra.seasonal_from_monthly(icon.drop(columns="lifetime_src", errors="ignore"), seasons={spec["name"]: defs[spec["name"]]["season_months"]})
    for path, new in ((monthly_path(slug), icon), (seasonal_path(slug), seasonal)):
        old = pd.read_parquet(path)
        new = ppe_io.add_budget_columns(new)
        keep = [c for c in old.columns if c in new.columns] + [c for c in new.columns if c not in old.columns]
        ab._write_parquet(pd.concat([old.loc[old.ppe_id != "icon2025"], new[keep]], ignore_index=True, sort=False), path)
    print(f"{slug}: {len(icon)} ICON months, {icon.time.min():%Y-%m} to {icon.time.max():%Y-%m}; {len(seasonal)} seasonal rows")


def fix() -> None:
    for path in sorted(CACHE.glob("*_monthly.parquet")):
        if path.name.endswith("_obs_monthly.parquet"):
            continue
        slug = path.name.removesuffix("_monthly.parquet")
        table = pd.read_parquet(path)
        icon = table.loc[table.ppe_id == "icon2025"].copy()
        if icon.empty:
            continue
        icon["time"] = pd.to_datetime(icon["time"])
        first = icon["time"].min()
        if first == FIRST_RIGHT_MONTH:
            print(f"{slug}: already right")
        elif first == FIRST_WRONG_MONTH:
            icon["time"] = icon["time"] - pd.DateOffset(months=1)
            store(slug, icon)
        else:
            print(f"{slug}: ICON starts {first:%Y-%m}, not touched")


def add(slugs: list[str]) -> None:
    defs = {}
    for slug in slugs:
        defs.update(ab.region_def(read_polygon(slug)))
    monthly = ab.aggregate_icon(defs, workers=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    for slug in slugs:
        store(slug, monthly.loc[monthly.region == read_polygon(slug)["name"]].copy())


if __name__ == "__main__":
    if sys.argv[1] == "fix":
        fix()
    else:
        add(sys.argv[2:])
