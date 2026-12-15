#!/bin/bash
#SBATCH -J ss_extras
#SBATCH -p rome
#SBATCH -A vuc17235
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=28G
#SBATCH -t 02:00:00
#SBATCH -o /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/%x-%j.out
#SBATCH -e /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/%x-%j.err
# Non-wind sea-salt constraints: scripts given as arguments run in order, e.g.
#   sbatch jobs/seasalt_extras.sbatch ap3_extra_vars atom_marine
set -euo pipefail
ROOT="/gpfs/home4/jzhang1/AeroCom_Error"; cd "${ROOT}"
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH}" | tr ':' '\n' | grep -v '/sw/arch/' | paste -sd: - || true)"
fi
source .venv-1/bin/activate
export HDF5_USE_FILE_LOCKING=FALSE MPLBACKEND=Agg PYTHONPATH="${ROOT}/py"
rc=0
for s in "$@"; do echo "=== ${s} $(date -Is)"; python -u -W ignore "py/${s}.py" || { echo "FAILED ${s}"; rc=1; }; done
echo "Finished $(date -Is)"; exit ${rc}
