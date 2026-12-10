#!/bin/bash
#SBATCH -J monthly_tables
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

# [2026-11-23] Monthly tables for the interactive region comparison (/compare):
#   tables/aerocom_regional_monthly.parquet   every AeroCom model, every month
#   Data/PPE_regional/obs_monthly.parquet     SPEXone / POLDER / GPCP monthly regional means
# Same code paths as the seasonal tables. 8 CPUs / 48 GB (billed ~27 CPUs).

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
python -u py/regional_aggregates.py --source aerocom --monthly
python -u py/obs_homogenize.py --monthly-only
echo "Finished $(date -Is)"
