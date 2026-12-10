#!/bin/bash
#SBATCH -J dashbox
#SBATCH -p rome
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
# [2026-11-24 storage, old] #SBATCH -o /scratch-shared/jzhang1/logs/dashbox-%j.out
#SBATCH -o /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/dashbox-%j.out
# [2026-11-24 storage, old] #SBATCH -e /scratch-shared/jzhang1/logs/dashbox-%j.err
#SBATCH -e /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/dashbox-%j.err

# Aggregate one drawn polygon (pd2024, pd2010, ICON, AeroCom + SPEXone/POLDER)
# without blocking the dashboard. [AUDIT 2026-11] 8 CPUs (ICON workers) / 48 GB
# (billed ~27 CPUs): ECHAM pd2024 all groups in memory ~8 GB, ICON 8 workers x
# ~2-3 GB, AeroCom one model at a time.
#
#   sbatch dashboard/aggregate_box.sbatch <slug> [pd2024,pd2010,icon2025,aerocom]
#
# Uses .venv-1. To run inside an image instead:
#   APPTAINER_IMAGE=/path/to/env.sif sbatch dashboard/aggregate_box.sbatch <slug>
# The image must provide python with xarray, netCDF4, pandas and matplotlib.
# The project and scratch directories are bind-mounted.

set -euo pipefail

PROJECT_ROOT="/home/jzhang1/AeroCom_Error"
VENV="${PROJECT_ROOT}/.venv-1"
SLUG="${1:?polygon slug required}"
SOURCES="${2:-}"

if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  cleaned="$(echo "${LD_LIBRARY_PATH}" | tr ':' '\n' | grep -v '/sw/arch/' | paste -sd: - || true)"
  export LD_LIBRARY_PATH="${cleaned}"
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HDF5_USE_FILE_LOCKING=FALSE
export MPLBACKEND=Agg
export PYTHONPATH="${PROJECT_ROOT}/py:${PROJECT_ROOT}"
cd "${PROJECT_ROOT}"

echo "host=$(hostname)  date=$(date -Is)  slug=${SLUG}"
echo "cpus=${SLURM_CPUS_PER_TASK:-?}  mem=${SLURM_MEM_PER_NODE:-?}MB"

run_py() {
  python -u -m dashboard.aggregate_box "${SLUG}" ${SOURCES}
}

if [[ -n "${APPTAINER_IMAGE:-}" ]]; then
  echo "apptainer=${APPTAINER_IMAGE}"
  apptainer exec --bind /home/jzhang1,/scratch-shared,/projects "${APPTAINER_IMAGE}" \
    bash -lc "cd ${PROJECT_ROOT} && export PYTHONPATH=${PYTHONPATH} && python -u -m dashboard.aggregate_box ${SLUG}"
else
  # shellcheck disable=SC1091
  source "${VENV}/bin/activate"
  echo "python=$(command -v python)"
  run_py
fi

echo "Finished $(date -Is)"
