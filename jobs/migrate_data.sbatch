#!/bin/bash
#SBATCH -J migrate_data
#SBATCH -p staging
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH -t 04:00:00
#SBATCH -o Data/logs/%x-%j.out
# Copy Data/ to the project space (copy only: nothing is deleted or replaced).
# Submit from the repo root on an account in prjs2432 (jzhang2).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
DST=${DST:-/projects/prjs2432/AeroCom_Error/Data}
umask 007
mkdir -p "${DST}"
rsync -aH --no-group --no-perms --chmod=Dg+rwxs,Fg+rw,o= --stats "$(readlink -f Data)/" "${DST}/"
echo "files: $(find "${DST}" -type f | wc -l)  size: $(du -sh "${DST}" | cut -f1)"
echo "Finished $(date -Is)"
