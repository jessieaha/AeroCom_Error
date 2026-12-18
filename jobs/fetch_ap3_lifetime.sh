#!/bin/bash
# Fetch the files of jobs/ap3_lifetime_files.txt ("<bytes> <path>") from met.no, same transfer and size check as
# jobs/download_seasalt_inputs.sbatch. Network only.  Run: nohup nice bash jobs/fetch_ap3_lifetime.sh > log 2>&1 &
set -uo pipefail
ROOT="/gpfs/home4/jzhang1/AeroCom_Error"; SERVER="j.zhang3@vu.nl@aerocom-users.met.no"; BASE="/metno/aerocom-users-database"
LIST="${ROOT}/jobs/ap3_lifetime_files.txt"; DEST="${ROOT}/Data/AP3_raw_extra"
todo="$(mktemp)"; trap 'rm -f "${todo}"' EXIT
check() { : > "${todo}"; while read -r size path; do
  [[ "$(stat -c %s "${DEST}/${path}" 2>/dev/null || echo -1)" == "${size}" ]] || echo "${path}" >> "${todo}"; done < "${LIST}"; }
for try in 1 2 3; do
  check; echo "$(date -Is) try ${try}: $(wc -l < "${todo}") of $(wc -l < "${LIST}") files to fetch"
  [[ -s "${todo}" ]] || break
  ssh -o BatchMode=yes -o ServerAliveInterval=60 "${SERVER}" "cd ${BASE} && tar -chf - -T -" < "${todo}" | tar -xf - -C "${DEST}"
done
check; if [[ -s "${todo}" ]]; then echo INCOMPLETE; cat "${todo}"; else echo "all files present, sizes match"; fi
