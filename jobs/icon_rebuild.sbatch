#!/bin/bash
#SBATCH -J icon_rebuild
#SBATCH -p rome
#SBATCH -A vuc17235
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH -t 06:00:00
#SBATCH -o /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/%x-%j.out
#SBATCH -e /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/%x-%j.err

# [2026-12-07] Rebuild the ICON regional tables after the month fix
# (icon_regional.icon_year_month: ICON stamps monthly means at the interval end),
# then the observation pairing (SPEXone / GPCP now Aug 2024 - Jul 2025 for ICON).
# Old tables are copied to Data/PPE_regional/pre_icon_month_fix_2026-12-07/ first.
set -euo pipefail
PROJECT_ROOT="/gpfs/home4/jzhang1/AeroCom_Error"
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH}" | tr ':' '\n' | grep -v '/sw/arch/' | paste -sd: - || true)"
fi
source "${PROJECT_ROOT}/.venv-1/bin/activate"
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE
export PYTHONPATH="${PROJECT_ROOT}/py:${PROJECT_ROOT}:${PROJECT_ROOT}/notebooks"
cd "${PROJECT_ROOT}"
echo "host=$(hostname)  date=$(date -Is)"

BK=Data/PPE_regional/pre_icon_month_fix_2026-12-07; mkdir -p "$BK"
cp -p Data/PPE_regional/icon2025_regional_*.parquet Data/PPE_regional/obs_*.parquet "$BK"/
rm -f Data/PPE_regional/_icon_weights.pkl   # cached month axis is the old one

python -u py/icon_regional.py --workers 24
python -u py/obs_homogenize.py
echo "Finished $(date -Is)"
