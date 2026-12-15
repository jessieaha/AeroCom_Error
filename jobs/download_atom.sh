#!/bin/bash
# Download the ATom "Comprehensive Aerosol Properties, 2016-2018, Version 2" (Brock et al.,
# ORNL DAAC, doi:10.3334/ORNLDAAC/2111) into Data/ATom/.
#
#   ATom_aerosol_profiles.nc   1 km layers 0-13 km per aircraft profile + integrated AOD
#   ATom_60s_aerosol_data.nc   60 s composition-resolved mass (sea salt, sulfate, OA, BC, dust,
#                              nitrate), dry and ambient extinction/absorption, size distributions
#
# The dataset is openly shared but ORNL DAAC serves it behind NASA Earthdata Login.
# One-time setup (your own account, https://urs.earthdata.nasa.gov):
#   printf 'machine urs.earthdata.nasa.gov login <user> password <pass>\n' >> ~/.netrc
#   chmod 600 ~/.netrc
# then:  bash jobs/download_atom.sh
set -euo pipefail
ROOT="/gpfs/home4/jzhang1/AeroCom_Error"
DEST="${ROOT}/Data/ATom"
BASE="https://data.ornldaac.earthdata.nasa.gov/protected/atom/ATom_Aerosol_Properties_V2"
mkdir -p "${DEST}"
[[ -f "${HOME}/.netrc" ]] || { echo "No ~/.netrc with an Earthdata entry; see the header of this script."; exit 1; }
COOK="$(mktemp)"; trap 'rm -f "${COOK}"' EXIT
for f in data/ATom_aerosol_profiles.nc data/ATom_60s_aerosol_data.nc \
         comp/ATom_Aerosol_Properties_V2.pdf comp/Data_Dictionary_ATom_Aerosol_Properties.xlsx; do
  out="${DEST}/$(basename "${f}")"
  [[ -s "${out}" && $(stat -c %s "${out}") -gt 10000 ]] && { echo "have ${out}"; continue; }
  # [2026-12-14, old] --location-trusted would forward the login to every redirect host;
  # ~/.netrc (-n) already supplies it to urs.earthdata.nasa.gov only
  # curl -sS -f -n -L --location-trusted -c "${COOK}" -b "${COOK}" -o "${out}" "${BASE}/${f}"
  curl -sS -f -n -L -c "${COOK}" -b "${COOK}" -o "${out}" "${BASE}/${f}" \
    && echo "ok   ${out} ($(stat -c %s "${out}") bytes)" || { echo "FAIL ${f}"; rm -f "${out}"; }
done
