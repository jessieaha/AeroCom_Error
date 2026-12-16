#!/bin/bash
#SBATCH -J ss_ae440
#SBATCH -p rome
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=28G
#SBATCH -t 02:00:00
#SBATCH -o Data/logs/%x-%j.out
#SBATCH -e Data/logs/%x-%j.err
# Whole sea-salt chain, verification and OSSE with one AE pair (py/ae_pair.py).  [2026-12-16]
#   sbatch jobs/seasalt_ae_rerun.sbatch              AE 440-550 nm -> figure/seasalt_constraint
#   sbatch jobs/seasalt_ae_rerun.sbatch 550-865 DIR  earlier pair, for a regression test -> DIR
# Submit from the repo root (jzhang2).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH}" | tr ':' '\n' | grep -v '/sw/arch/' | paste -sd: - || true)"
fi
export HDF5_USE_FILE_LOCKING=FALSE MPLBACKEND=Agg PYTHONPATH="${PWD}/py:${PWD}" AE_PAIR="${1:-440-550}"
[[ -n "${2:-}" ]] && export SS_OUT="$2"
PY=.venv-1/bin/python; rc=0
run() { echo "=== $* $(date -Is)"; $PY -u -W ignore "py/$1.py" "${@:2}" || { echo "FAILED $1"; rc=1; }; }
run obs_aod_check                 # photometer correction
run seasalt_constraint_run        # relations, leave-one-out of the earlier chain
run seasalt_final                 # chain, ships, wind
run seasalt_page members          # members inside the observed range, read by the next script
run seasalt_extras_constraint
run seasalt_sensitivity
run seasalt_appendix
run seasalt_exact_osse
if [[ "${AE_PAIR}" == 440-550 ]]; then
  run obs_validation; run seasalt_share_ae440; run seasalt_osse_detail; run seasalt_spexone_check; run seasalt_regions
fi
echo "Finished $(date -Is) rc=${rc}"; exit ${rc}
