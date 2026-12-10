"""Shared 1° lat/lon grid for ICON binning and the observation maps."""

from __future__ import annotations

import numpy as np

LAT = np.arange(-89.5, 90.0, 1.0)
LON = np.arange(0.5, 360.0, 1.0)


def bin_indices(lon, lat):
    """Cell indices on the 1° grid. Longitude may be −180..180 or 0..360."""
    lon = np.mod(np.asarray(lon, dtype=float), 360.0)
    lat = np.asarray(lat, dtype=float)
    ix = np.floor(lon).astype(np.int32) % LON.size
    iy = np.clip(np.floor(lat + 90.0).astype(np.int32), 0, LAT.size - 1)
    return iy, ix


def grid_for(res: float = 1.0):
    """(LAT, LON) cell centres of a regular ``res``-degree grid (0..360 lon)."""
    res = float(res)
    return (np.arange(-90.0 + res / 2, 90.0, res), np.arange(res / 2, 360.0, res))


def bin_indices_res(lon, lat, res: float = 1.0):
    """Cell indices on the ``res``-degree grid of ``grid_for``."""
    lat_c, lon_c = grid_for(res)
    lon = np.mod(np.asarray(lon, dtype=float), 360.0)
    lat = np.asarray(lat, dtype=float)
    ix = np.floor(lon / res).astype(np.int64) % lon_c.size
    iy = np.clip(np.floor((lat + 90.0) / res).astype(np.int64), 0, lat_c.size - 1)
    return iy, ix
