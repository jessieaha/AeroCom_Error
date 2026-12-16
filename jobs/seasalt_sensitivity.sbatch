#!/bin/bash
#SBATCH -J ss_sens
#SBATCH -p rome
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=28G
#SBATCH -t 01:00:00
#SBATCH -o Data/logs/%x-%j.out
#SBATCH -e Data/logs/%x-%j.err
# Sensitivity and verification of the sea-salt constraint. Submit from the repo root (jzhang1 or jzhang2).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH}" | tr ':' '\n' | grep -v '/sw/arch/' | paste -sd: - || true)"
fi
export HDF5_USE_FILE_LOCKING=FALSE MPLBACKEND=Agg PYTHONPATH="${PWD}/py:${PWD}"
PY=.venv-1/bin/python; rc=0
for s in ${1:-seasalt_sensitivity seasalt_appendix}; do echo "=== ${s} $(date -Is)"; $PY -u -W ignore "py/${s}.py" || { echo "FAILED ${s}"; rc=1; }; done
echo "Finished $(date -Is) rc=${rc}"; exit ${rc}
