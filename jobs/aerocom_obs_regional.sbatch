#!/bin/bash
#SBATCH -J aerocom_obs_regional
#SBATCH -p rome
#SBATCH -A vuc17235
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
# [2026-11-24 storage, old] #SBATCH -o /scratch-shared/jzhang1/logs/%x-%j.out
#SBATCH -o /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/%x-%j.out
# [2026-11-24 storage, old] #SBATCH -e /scratch-shared/jzhang1/logs/%x-%j.err
#SBATCH -e /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/%x-%j.err

# [AUDIT 2026-11 Step 3b] After jobs/rebuild_regional.sbatch:
#   1. AeroCom AP3 seasonal table for every registry region through the SAME
#      code as the PPE tables (regional_aggregates.build_aerocom_monthly:
#      quality filter, per-cell ratios, finite-cell normalisation)
#      -> tables/aerocom_regional_seasonal.parquet
#      (the dashboard used the older long tables, audit #1 / #11)
#   2. SPEXone / POLDER raw + homogenised obs for every registry region and
#      pairing -> Data/PPE_regional/obs_regional.parquet, obs_sampled.parquet
# Memory: one AeroCom model at a time (~2-4 GB); pd2024 gridded samples
# ~0.2 GB per variable; POLDER table ~2 M rows. 48 GB (billed ~27 CPUs).

set -euo pipefail
PROJECT_ROOT="/home/jzhang1/AeroCom_Error"
VENV="${PROJECT_ROOT}/.venv-1"
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH}" | tr ':' '\n' | grep -v '/sw/arch/' | paste -sd: - || true)"
fi
source "${VENV}/bin/activate"
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/py:${PROJECT_ROOT}/notebooks:${PYTHONPATH:-}"
echo "host=$(hostname)  date=$(date -Is)"
[[ -f tables/aerocom_regional_seasonal.parquet ]] && cp -p tables/aerocom_regional_seasonal.parquet tables/pre_audit_2026-11/ || true
python -u py/regional_aggregates.py --source aerocom
python -u py/obs_homogenize.py
echo "Finished $(date -Is)"
