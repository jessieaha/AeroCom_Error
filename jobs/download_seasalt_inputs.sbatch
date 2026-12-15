#!/bin/bash
#SBATCH -J ss_download
#SBATCH -p staging
#SBATCH -A vuc17235
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -t 06:00:00
#SBATCH -o /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/%x-%j.out
#SBATCH -e /gpfs/home4/jzhang1/AeroCom_Error/Data/logs/%x-%j.err

# Inputs for docs/SEASALT_CONSTRAINT_PLAN.md 6.5 (ATom) and 6.7 (AeroCom extras).
# Network only, so it runs on the staging partition.
#   1. ATom aerosol properties V2 -> Data/ATom/ (Earthdata login from ~/.netrc)
#   2. AeroCom AP3 2010 monthly files in jobs/ap3_extra_files.txt ("<bytes> <path>")
#      -> Data/AP3_raw_extra/ ; every file size is checked against the server's
set -uo pipefail
ROOT="/gpfs/home4/jzhang1/AeroCom_Error"
SERVER="j.zhang3@vu.nl@aerocom-users.met.no"
BASE="/metno/aerocom-users-database"
LIST="${ROOT}/jobs/ap3_extra_files.txt"
DEST="${ROOT}/Data/AP3_raw_extra"
cd "${ROOT}"; mkdir -p "${DEST}"; rc=0
echo "host=$(hostname) date=$(date -Is)"

bash jobs/download_atom.sh || rc=1
ls -l Data/ATom

todo="$(mktemp)"; trap 'rm -f "${todo}"' EXIT
check() { : > "${todo}"
  while read -r size path; do
    [[ "$(stat -c %s "${DEST}/${path}" 2>/dev/null || echo -1)" == "${size}" ]] || echo "${path}" >> "${todo}"
  done < "${LIST}"; }
for try in 1 2 3; do
  check; n=$(wc -l < "${todo}"); echo "try ${try}: ${n} of $(wc -l < "${LIST}") AeroCom files to fetch"
  (( n == 0 )) && break
  ssh -o BatchMode=yes -o ServerAliveInterval=60 "${SERVER}" "cd ${BASE} && tar -chf - -T -" < "${todo}" | tar -xf - -C "${DEST}"
done
check
if [[ -s "${todo}" ]]; then echo "INCOMPLETE:"; cat "${todo}"; rc=1; else echo "all AeroCom files present, sizes match"; fi
du -sh "${DEST}"; echo "Finished $(date -Is) rc=${rc}"; exit ${rc}
