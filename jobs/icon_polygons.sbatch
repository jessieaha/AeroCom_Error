#!/bin/bash
#SBATCH -J icon_poly
#SBATCH -p rome
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=28G
#SBATCH -t 01:00:00
#SBATCH -o Data/logs/%x-%j.out
#SBATCH -e Data/logs/%x-%j.err
# ICON over the four ATom corridors, then the month correction of older box tables. Submit from the repo root.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4 PYTHONPATH="${PWD}/py:${PWD}"
export ICON_PPE_ROOT="${ICON_PPE_ROOT:-/projects/prjs2432/ICON-HAM-PPE_24_25/PD}"
.venv-1/bin/python -u -W ignore py/icon_polygons.py add ATOM_PAC_S ATOM_PAC_N ATOM_ATL_S ATOM_ATL_N STPO_AMJ
.venv-1/bin/python -u -W ignore py/icon_polygons.py fix
