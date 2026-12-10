#!/bin/bash
#SBATCH -J pd2010_extract
#SBATCH -p rome
#SBATCH -A vuc17235
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=100G
#SBATCH -t 08:00:00
# [2026-11-24 storage, old] #SBATCH -o /scratch-shared/jzhang1/PPE/logs/%x-%j.out
#SBATCH -o /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/%x-%j.out
# [2026-11-24 storage, old] #SBATCH -e /scratch-shared/jzhang1/PPE/logs/%x-%j.err
#SBATCH -e /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/%x-%j.err

# [AUDIT 2026-11 Step 2] Re-extract the ECHAM-HAM PPE 2010 monthly ensemble.
# /scratch-shared/jzhang1/PPE/pd2010/ensemble/ only has optical_monthly.nc;
# burden_monthly.nc and emi_monthly.nc are gone and members/ is empty.
#
# Changes vs the earlier extract (py/PPE_set.py, see docs/AUDIT_2026-11.md):
#   * root = .../2010_PPE/Collaboration/Processing/PD (221 PPE_ENS_* members);
#     the old root (.../Processing) holds no PPE_ENS_* directly
#   * streams unchanged: burden + emi + rad (loads x pd2024 burden-stream
#     factor at aggregation). The 2010 hifreq stream is NOT used: it does not
#     match the rad/burden streams of the same member (audit #15).
#   * no precip stream exists for 2010 (has_precip=False, unchanged)
# --renew overwrites the old optical_monthly.nc too, so all groups come from
# one consistent run. Source trees are read-only.
#
# Memory: one member reads ~1.9 GB rad + ~0.1 GB others; 20 workers ~ 50-75 GB
# peak, then the group concat (optical ~2.3 GB on disk). 100 GB (billed ~57 CPUs) leaves margin.

set -euo pipefail
PROJECT_ROOT="/home/jzhang1/AeroCom_Error"
VENV="${PROJECT_ROOT}/.venv-1"
# [2026-11-24 storage, old] mkdir -p /scratch-shared/jzhang1/PPE/logs
mkdir -p /gpfs/home4/jzhang1/AeroCom_Error/Data/logs
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH}" | tr ':' '\n' | grep -v '/sw/arch/' | paste -sd: - || true)"
fi
source "${VENV}/bin/activate"
export OMP_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
cd "${PROJECT_ROOT}"
echo "host=$(hostname)  date=$(date -Is)  cpus=${SLURM_CPUS_PER_TASK:-?}"

python -u py/ppe_extract_monthly.py --ppe pd2010 --renew --workers "${SLURM_CPUS_PER_TASK:-8}"

# quick check of what was written
python - <<'PY'
import netCDF4 as nc, glob
# [2026-11-24 storage, old] for f in sorted(glob.glob("/scratch-shared/jzhang1/PPE/pd2010/ensemble/*_monthly.nc")):
for f in sorted(glob.glob("/gpfs/home4/jzhang1/AeroCom_Error/Data/PPE_ensemble/pd2010/ensemble/*_monthly.nc")):
    d = nc.Dataset(f)
    print(f, dict(d.dimensions.items()) and {k: len(v) for k, v in d.dimensions.items()}, sorted(d.variables)[:40])
PY
echo "Finished $(date -Is)"
