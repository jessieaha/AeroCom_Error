#!/bin/bash
#SBATCH -J era5_met
#SBATCH -p rome
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=56G
#SBATCH -t 03:00:00
#SBATCH -o Data/logs/%x-%j.out
#SBATCH -e Data/logs/%x-%j.err
# ERA5 humidity, mixing height, daily wind, and ERA5 at the ATom profiles (public copy); ~55 GB read, nothing raw stored.
# Account-independent: submit from the repo root (jzhang1 or jzhang2).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH}" | tr ':' '\n' | grep -v '/sw/arch/' | paste -sd: - || true)"
fi
PY=.venv-1/bin/python; DEPS=Data/pydeps
export HDF5_USE_FILE_LOCKING=FALSE PYTHONPATH="${PWD}/py:${PWD}:${PWD}/${DEPS}" OMP_NUM_THREADS=1
[[ -d ${DEPS}/numcodecs ]] || $PY -m pip install -q --no-deps --target "${DEPS}" numcodecs typing_extensions
$PY -u -W ignore py/era5_met_check.py; rc=$?
echo "Finished $(date -Is) rc=${rc}"; exit ${rc}
