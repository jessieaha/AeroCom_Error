"""Layer table for the dashboard's ATom page.  [2026-12-16]

One light read of the 8 MB profile file (seconds, < 1 GB), so the dashboard itself never opens NetCDF for ATom.
Sea-salt mass is converted from STP to ambient as in py/atom_marine.py and checked against its 'sconc'.
Out: Data/ATom/atom_profile_layers.parquet (profile, altitude, sea salt, RH, extinction)
Run: PYTHONPATH=py:. .venv-1/bin/python py/atom_dashboard_table.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from atom_marine import L550, SRC


def main() -> None:
    col = pd.read_parquet(SRC / "atom_profile_columns.parquet")
    with xr.open_dataset(SRC / "ATom_aerosol_profiles.nc", decode_times=False) as d:
        get = lambda v: d[v].values.astype(float)  # noqa: E731
        density = get("ambient_pressure") / 1013.25 * 273.15 / get("ambient_temperature")
        fine, coarse = get("Sea_Salt_fine") * density, get("Sea_Salt_coarse") * density
        alt = d["mid_altitude"].values.astype(float)
        fields = dict(ss_mass=fine + coarse, ss_fine=fine, rh=get("RHw_DLH"),
                      ext=get("ext_ambRH")[..., L550] * 1e6, ext_ss=get("ext_sea_salt_ambRH")[..., L550] * 1e6)
    n, k = fields["rh"].shape
    out = pd.DataFrame({"p": np.repeat(col.index.to_numpy(), k), "alt": np.tile(alt, n), **{v: x.ravel() for v, x in fields.items()}})
    low = out.loc[out.alt == alt[0], "ss_mass"].to_numpy()
    if not np.allclose(low, col.sconc.to_numpy(), equal_nan=True, rtol=1e-4):
        raise SystemExit("lowest-layer sea salt differs from atom_profile_columns.parquet: rerun py/atom_marine.py")
    out.astype({c: "float32" for c in out.columns[1:]}).to_parquet(SRC / "atom_profile_layers.parquet")
    print(out.describe().round(3).to_string())


if __name__ == "__main__":
    main()
