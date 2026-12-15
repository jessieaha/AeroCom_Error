#!/bin/bash
#SBATCH -J ss_final
#SBATCH -p rome
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=28G
#SBATCH -t 02:00:00
#SBATCH -o Data/logs/%x-%j.out
#SBATCH -e Data/logs/%x-%j.err
# Account-independent: submit from the repo root (jzhang1 or jzhang2).
#   sbatch jobs/seasalt_final.sbatch            everything
#   sbatch jobs/seasalt_final.sbatch noboxes    skip the ATom-corridor aggregation
# ICON is not aggregated over the corridors (raw files readable from jzhang1 only).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH}" | tr ':' '\n' | grep -v '/sw/arch/' | paste -sd: - || true)"
fi
export HDF5_USE_FILE_LOCKING=FALSE MPLBACKEND=Agg PYTHONPATH="${PWD}/py:${PWD}"
PY=.venv-1/bin/python; rc=0
if [[ "${1:-}" != noboxes ]]; then
  for b in ATOM_PAC_S ATOM_PAC_N ATOM_ATL_S ATOM_ATL_N; do
    echo "=== ${b} $(date -Is)"; $PY -u -W ignore -m dashboard.aggregate_box "${b}" pd2024,pd2010,aerocom || rc=1
  done
fi
for s in obs_aod_check seasalt_final; do echo "=== ${s} $(date -Is)"; $PY -u -W ignore "py/${s}.py" || { echo "FAILED ${s}"; rc=1; }; done
echo "Finished $(date -Is) rc=${rc}"; exit ${rc}
