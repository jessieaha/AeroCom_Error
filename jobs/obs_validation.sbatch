#!/bin/bash
#SBATCH -J obs_val
#SBATCH -p rome
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=28G
#SBATCH -t 01:30:00
#SBATCH -o Data/logs/%x-%j.out
#SBATCH -e Data/logs/%x-%j.err
# SPEXone, POLDER and VIIRS against AERONET and ships. Submit from the repo root.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HDF5_USE_FILE_LOCKING=FALSE MPLBACKEND=Agg PYTHONPATH="${PWD}/py:${PWD}"
.venv-1/bin/python -u -W ignore py/obs_validation.py
