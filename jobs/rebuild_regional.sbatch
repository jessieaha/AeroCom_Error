#!/bin/bash
#SBATCH -J rebuild_regional
#SBATCH -p rome
#SBATCH -A vuc17235
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH -t 10:00:00
# [2026-11-24 storage, old] #SBATCH -o /scratch-shared/jzhang1/logs/%x-%j.out
#SBATCH -o /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/%x-%j.out
# [2026-11-24 storage, old] #SBATCH -e /scratch-shared/jzhang1/logs/%x-%j.err
#SBATCH -e /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/%x-%j.err

# [AUDIT 2026-11 Step 2b] Rebuild the regional tables after the py/ fixes and
# the pd2010 re-extract. Old tables are copied to Data/PPE_regional/pre_audit_2026-11/
# and tables/pre_audit_2026-11/ first, for the before/after comparison.
#   1. ECHAM pd2024 + pd2010  -> Data/PPE_regional/ppe_regional_{monthly,seasonal}.parquet
#   2. ICON icon2025 (last 12 months) -> Data/PPE_regional/icon2025_regional_*.parquet
#   3. box_sensitivity (AeroCom overlay) -> tables/aerocom_box_sensitivity_seasonal.parquet
# ECHAM reads members in batches of 8 (ENS_BATCH): ~10-20 GB per PPE.
# ICON: 24 worker processes, one native member file at a time (~2-3 GB each).

set -euo pipefail
PROJECT_ROOT="/home/jzhang1/AeroCom_Error"
VENV="${PROJECT_ROOT}/.venv-1"
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH}" | tr ':' '\n' | grep -v '/sw/arch/' | paste -sd: - || true)"
fi
source "${VENV}/bin/activate"
export OMP_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/py:${PROJECT_ROOT}/notebooks:${PYTHONPATH:-}"
echo "host=$(hostname)  date=$(date -Is)"

BK=Data/PPE_regional/pre_audit_2026-11; mkdir -p "$BK" tables/pre_audit_2026-11
[[ -n "$(ls -A "$BK" 2>/dev/null)" ]] || cp -p Data/PPE_regional/*.parquet Data/PPE_regional/*.json "$BK"/
[[ -n "$(ls -A tables/pre_audit_2026-11 2>/dev/null)" ]] || cp -p tables/*.parquet tables/pre_audit_2026-11/

python -u py/ppe_regional_aggregates.py --ppe pd2024 pd2010
python -u py/icon_regional.py --workers 24
python -u py/box_sensitivity.py
echo "Finished $(date -Is)"
