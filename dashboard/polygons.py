"""Saved drawn polygons and where their tables live."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Optional

# CACHE = Path(__file__).resolve().parent / "cache" / "polygons"  # [2026-11-24 storage, old]
CACHE = Path(__file__).resolve().parent.parent / "Data" / "cache" / "dashboard" / "polygons"


def slugify(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    if not slug:
        raise ValueError("polygon needs a name")
    return slug[:80]


def polygon_path(slug: str) -> Path:
    return CACHE / f"{slug}.json"


def status_path(slug: str) -> Path:
    return CACHE / f"{slug}_status.json"


def seasonal_path(slug: str) -> Path:
    return CACHE / f"{slug}_seasonal.parquet"


def monthly_path(slug: str) -> Path:
    return CACHE / f"{slug}_monthly.parquet"


def obs_path(slug: str) -> Path:
    """[AUDIT 2026-11 D1] raw + homogenised obs per pairing / variable."""
    return CACHE / f"{slug}_obs.parquet"


def sampled_path(slug: str) -> Path:
    """[AUDIT 2026-11 D1] per member/model: regional value and value sampled at obs."""
    return CACHE / f"{slug}_sampled.parquet"


def save_polygon(name: str, ring: List[List[float]], surface_type: str = "all",
                 season_months: Optional[List[int]] = None,
                 species: Optional[List[str]] = None) -> dict:
    if len(ring) < 4:
        raise ValueError("polygon needs at least 3 vertices")
    slug = slugify(name)
    CACHE.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name.strip(),
        "slug": slug,
        "ring": [[float(lon), float(lat)] for lon, lat in ring],
        "surface_type": surface_type or "all",
        # [AUDIT 2026-11 D3] the season is part of the region definition
        "season_months": sorted({int(m) for m in (season_months or range(1, 13))}),
        "species": list(species or ["bb", "ss", "du", "total", "marine"]),
    }
    polygon_path(slug).write_text(json.dumps(payload))
    return payload


def read_polygon(slug: str) -> dict:
    path = polygon_path(slugify(slug))
    if not path.is_file():
        raise FileNotFoundError(f"no saved polygon {slug}")
    return json.loads(path.read_text())


def read_status(slug: str) -> dict:
    path = status_path(slugify(slug))
    if not path.is_file():
        return {"slug": slugify(slug), "state": "absent"}
    return json.loads(path.read_text())
