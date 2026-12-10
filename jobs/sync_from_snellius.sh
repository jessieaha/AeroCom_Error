#!/bin/bash
# [2026-11-24] Copy the Snellius work to ADA (VU). RUN THIS ON ADA, not on Snellius.
#
# Why a pull: ada.labs.vu.nl does not accept SSH from outside the VU network
# (port 22 is filtered from Snellius), while Snellius accepts SSH from anywhere
# with a key registered in the SURF portal. So ADA connects to Snellius.
#
# One-time setup on ADA:
#   ssh-keygen -t ed25519 -N "" -C "ada->snellius" -f ~/.ssh/id_ed25519_snellius
#   cat ~/.ssh/id_ed25519_snellius.pub   # add it at https://portal.cua.surf.nl (SSH keys)
#   cat >> ~/.ssh/config <<'EOF'
#   Host snellius
#     HostName snellius.surf.nl
#     User jzhang1
#     IdentityFile ~/.ssh/id_ed25519_snellius
#   EOF
#   ssh snellius hostname                 # test (wait a few minutes after adding the key)
#
# Usage on ADA (inside tmux/screen; ~62 GB AeroCom_Error, ~13 GB pyro):
#   bash sync_from_snellius.sh            # dry run: lists what would be copied, with totals
#   bash sync_from_snellius.sh --run      # copy AeroCom_Error
#   bash sync_from_snellius.sh --run --pyro   # also copy ~/pyro
# Re-running only copies what changed; --partial resumes interrupted files.

set -euo pipefail
REMOTE="${REMOTE:-snellius}"
DEST="${DEST:-$HOME}"            # target parent directory on ADA
RUN=0; PYRO=0
for a in "$@"; do
  case "$a" in
    --run) RUN=1 ;;
    --pyro) PYRO=1 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done

OPTS=(-aH --partial --info=progress2,stats2 --human-readable)
(( RUN )) || OPTS+=(--dry-run)
EXCLUDES=(--exclude .venv-1/ --exclude .venv/ --exclude __pycache__/ --exclude Data/archive/
          --exclude .ipynb_checkpoints/)

echo "== AeroCom_Error -> $DEST/AeroCom_Error  (archives and venv excluded)"
rsync "${OPTS[@]}" "${EXCLUDES[@]}" "$REMOTE:/gpfs/home4/jzhang1/AeroCom_Error/" "$DEST/AeroCom_Error/"

if (( PYRO )); then
  echo "== pyro -> $DEST/pyro"
  rsync "${OPTS[@]}" "${EXCLUDES[@]}" "$REMOTE:/gpfs/home4/jzhang1/pyro/" "$DEST/pyro/"
fi

(( RUN )) || echo "Dry run only. Add --run to copy."
# After copying: rebuild the Python env on ADA (python -m venv .venv-1 &&
# .venv-1/bin/pip install -r requirements_venv_restore.txt). Paths in py/PPE_set.py
# are relative to the repo except the read-only Snellius sources (prjs1474),
# which do not exist on ADA.
