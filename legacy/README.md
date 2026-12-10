# Legacy files (moved 2026-11-24)

Moved with `git mv`, so `git log --follow legacy/<path>` shows the history.
A file was moved only if nothing in `py/`, `dashboard/`, `jobs/`, the current
notebooks, `README.md` or `docs/` imports, calls or runs it.

| now | was | why legacy |
|---|---|---|
| `notebooks/AAOD_error_attribution.ipynb.backup_AeroCom` | `notebooks/` | backup copy of a notebook |
| `notebooks/AOD_error_attribution.ipynb.backup_AeroCom` | `notebooks/` | backup copy of a notebook |
| `notebooks/AOD_error_attribution_backup.ipynb` | `notebooks/` | backup copy of a notebook |
| `notebooks/_patch_aaod_cache.py` | `notebooks/` | one-off script that patched cells of an old notebook |
| `notebooks/test_exclusion_and_filtering.py` | `notebooks/` | old test script, not part of any workflow |
| `notebooks/test_models.ipynb` | `notebooks/` | old exploration notebook (only named in a docstring of `py/build_regional_aggregates.py`) |
| `py/CHANGES_SUMMARY.md`, `py/ERROR_HANDLING_GUIDE.md` | `py/` | notes on an earlier refactor; superseded by `docs/AUDIT_2026-11.md` |
| `py/test_prec_eval.py`, `py/test_prec.ipynb`, `py/make_test_prec_notebook.py` | `py/` | precipitation test trio; replaced by `notebooks/PPE_precip_vs_GPCP.py` |
| `root/CHANGES_LOCATION.txt`, `root/ERROR_HANDLING_IMPLEMENTATION.md` | repo root | notes on an earlier refactor |
| `root/extract_data_ap3.sh` | repo root | one-off AP3 extraction script, not referenced |
| `scratch_nbtest/` | repo root | scratch notebook tests |
| `tests/test_spexone_*.py` | `logs/` | test scripts that sat in the log folder (logs moved to `Data/logs/repo/`) |

Not moved, although nothing references them (they may be run by hand):
`py/linear_ref.py`, `py/interp_POLDER_AERCOM.py`, `py/interp_SPEXONE_oopp_month.py`,
`py/error_attr.py`, `py/sea_salt.py`, `py/african_outflow.py`,
`py/build_monthly_regional_aggregates.py`, `py/download_omi_hcho.py`.
