#!/bin/bash
#SBATCH -J ss_ifsdry
#SBATCH -p rome
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=28G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# Sea-salt chain, verification, OSSE and lifetime tests with the IFS sea salt as dry mass (py/ifs_dry.py).  [2026-12-17]
#   sbatch jobs/seasalt_ifs_dry.sbatch              used factor (CAMEO Table 3, 4.29)
#   sbatch jobs/seasalt_ifs_dry.sbatch 4.3 DIR      another factor -> DIR (1 = as reported)
cd "${SLURM_SUBMIT_DIR}"; mkdir -p logs
export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '/sw/arch/' | paste -sd: -)"
export HDF5_USE_FILE_LOCKING=FALSE MPLBACKEND=Agg PYTHONPATH="${PWD}/py:${PWD}"
[[ -n "${1:-}" ]] && export IFS_SS_FACTOR="$1"
[[ -n "${2:-}" ]] && export SS_OUT="$2"
rc=0
run() { echo "=== $* $(date +%T)"; .venv-1/bin/python -u -W ignore "py/$1.py" "${@:2}" || { echo "FAILED $1"; rc=1; }; }
[[ -z "${2:-}" ]] && run atom_marine
run seasalt_constraint_run; run seasalt_final; run seasalt_page members; run seasalt_extras_constraint; run seasalt_sensitivity
run seasalt_appendix; run seasalt_exact_osse; run seasalt_share_ae440; run seasalt_osse_detail; run seasalt_regions
run seasalt_lifetime_predictor; run seasalt_drywet
[[ -z "${2:-}" ]] && { run seasalt_burden_only; run seasalt_so4; run smoke_salt_split; }
echo "Finished $(date +%T) rc=${rc}"
