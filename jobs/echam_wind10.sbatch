#!/bin/bash
#SBATCH -J echam_wind10
#SBATCH -p rome
#SBATCH -A vuc17235
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=28G
#SBATCH -t 01:00:00
#SBATCH -o /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/%x-%j.out
#SBATCH -e /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/%x-%j.err
# Monthly 10 m wind per ECHAM member and ocean box (one 2-D field per member file).
set -euo pipefail
ROOT="/gpfs/home4/jzhang1/AeroCom_Error"; cd "${ROOT}"
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH}" | tr ':' '\n' | grep -v '/sw/arch/' | paste -sd: - || true)"
fi
source .venv-1/bin/activate
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE PYTHONPATH="${ROOT}/py"
python -u py/echam_wind10_regional.py --workers "${SLURM_CPUS_PER_TASK}"
echo "Finished $(date -Is)"
