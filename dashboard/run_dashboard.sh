#!/bin/bash
# [2026-11-24] Start the dashboard: here, on a SLURM compute node, or as a batch
# job; with the project venv or inside the Apptainer image.
#
#   dashboard/run_dashboard.sh [MODE] [options]
#
# MODE
#   auto        (default) local if already inside a SLURM allocation, else srun
#   local       run uvicorn on this node (a compute node you are on, or the
#               login node for map browsing only)
#   srun        interactive SLURM allocation, dashboard in the foreground;
#               Ctrl-C ends the job
#   sbatch      batch job that survives a closed terminal; connection info in
#               Data/logs/dashboard-<jobid>.out (scancel <jobid> to stop)
#   build-image build the Apptainer image from dashboard/apptainer.def
#
# Options
#   --apptainer          run inside the image (default: .venv-1)
#   --image PATH         image (default Data/containers/dashboard.sif)
#   --port N             first port to try (default 8765; next free one is used)
#   --cpus N             SLURM CPUs (default 8)
#   --mem SIZE           SLURM memory (default 16G; 32G for drawn-box aggregation
#                        on the node, see README memory table)
#   --time HH:MM:SS      SLURM time (default 04:00:00)
#   --partition NAME     SLURM partition (default rome)
#   --account NAME       SLURM account (default: your default account)
#   --public             listen on 0.0.0.0 instead of 127.0.0.1 (no password on
#                        the dashboard: anyone on the cluster network can open it)
#
# Reaching the page from a laptop
#   login node:   ssh -L 8765:127.0.0.1:8765 <user>@snellius.surf.nl
#   compute node: ssh -J <user>@snellius.surf.nl -L 8765:127.0.0.1:8765 <user>@<node>
#                 (Snellius lets you ssh to a node while your job runs on it)
# The script prints the exact command with the node name and port.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${ROOT}/dashboard/run_dashboard.sh"
MODE="auto"
RUNTIME="venv"
IMAGE="${DASHBOARD_IMAGE:-${ROOT}/Data/containers/dashboard.sif}"
PORT=8765
CPUS=16
MEM="32G"
TIME="4-23:00:00"
PARTITION="rome"
ACCOUNT=""
HOST="127.0.0.1"
LOGIN_HOST="snellius.surf.nl"

usage() { sed -n '2,36p' "${SELF}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

case "${1:-}" in
  auto|local|srun|sbatch|build-image) MODE="$1"; shift ;;
  -h|--help) usage 0 ;;
esac
while [[ $# -gt 0 ]]; do
  case "$1" in
    --apptainer) RUNTIME="apptainer" ;;
    --image) IMAGE="$2"; shift ;;
    --port) PORT="$2"; shift ;;
    --cpus) CPUS="$2"; shift ;;
    --mem) MEM="$2"; shift ;;
    --time) TIME="$2"; shift ;;
    --partition) PARTITION="$2"; shift ;;
    --account) ACCOUNT="$2"; shift ;;
    --public) HOST="0.0.0.0" ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 2 ;;
  esac
  shift
done

# options passed on when the script re-runs itself inside an allocation
pass_opts() {
  local o=(--port "${PORT}" --image "${IMAGE}")
  [[ "${RUNTIME}" == "apptainer" ]] && o+=(--apptainer)
  [[ "${HOST}" == "0.0.0.0" ]] && o+=(--public)
  echo "${o[@]}"
}
slurm_opts() {
  local o=(-p "${PARTITION}" -N 1 --ntasks=1 --cpus-per-task="${CPUS}" --mem="${MEM}" -t "${TIME}" -J dashboard )
  [[ -n "${ACCOUNT}" ]] && o+=(--account="${ACCOUNT}")
  echo "${o[@]}"
}

free_port() {
  local p="$1"
  while (exec 3<>"/dev/tcp/127.0.0.1/${p}") 2>/dev/null; do p=$((p + 1)); done
  echo "${p}"
}

serve() {
  mkdir -p "${ROOT}/Data/logs" "${ROOT}/Data/cache/matplotlib"
  if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then  # same clean-up as the sbatch jobs
    LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH}" | tr ':' '\n' | grep -v '/sw/arch/' | paste -sd: - || true)"
    export LD_LIBRARY_PATH
  fi
  export PYTHONPATH="${ROOT}/py:${ROOT}"
  export MPLBACKEND=Agg HDF5_USE_FILE_LOCKING=FALSE
  export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
  cd "${ROOT}"

  local port node where
  port="$(free_port "${PORT}")"
  node="$(hostname -s)"
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    where="compute node ${node} (job ${SLURM_JOB_ID}, ${SLURM_CPUS_PER_TASK:-?} CPUs, ${SLURM_MEM_PER_NODE:-?} MB)"
  else
    where="${node} (no SLURM allocation)"
    case "${node}" in int*|login*)
      echo "NOTE: login node. Fine for maps; aggregation and big plots belong on a compute node (run_dashboard.sh srun)." ;;
    esac
  fi
  echo "=================================================================="
  echo " AeroCom_Error dashboard on ${where}"
  echo " runtime: ${RUNTIME}$([[ "${RUNTIME}" == apptainer ]] && echo " (${IMAGE})")"
  echo " listening on ${HOST}:${port}"
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    echo " laptop:  ssh -J ${USER}@${LOGIN_HOST} -L ${port}:127.0.0.1:${port} ${USER}@${node}"
  else
    echo " laptop:  ssh -L ${port}:127.0.0.1:${port} ${USER}@${LOGIN_HOST}"
  fi
  echo "          then open http://127.0.0.1:${port}"
  # echo " VS Code: forward port ${port} in the Ports tab (remote host = ${node})"  # [2026-11-30, old]
  echo " VS Code on this node (${node}): forward port ${port} in the Ports tab"
  echo " VS Code on another node: in its terminal run"
  echo "          ssh -N -L ${port}:127.0.0.1:${port} ${node} &"
  echo "          then forward port ${port} in the Ports tab"
  echo "=================================================================="

  local cmd=(-m uvicorn dashboard.app:app --host "${HOST}" --port "${port}")
  if [[ "${RUNTIME}" == "apptainer" ]]; then
    [[ -f "${IMAGE}" ]] || { echo "image not found: ${IMAGE} (run: dashboard/run_dashboard.sh build-image)" >&2; exit 1; }
    local binds=("${ROOT}")
    for d in /gpfs /projects /home; do [[ -d "$d" ]] && binds+=("$d"); done
    exec apptainer exec --cleanenv \
      --env "PYTHONPATH=${PYTHONPATH},MPLBACKEND=Agg,HDF5_USE_FILE_LOCKING=FALSE,OMP_NUM_THREADS=${OMP_NUM_THREADS},MPLCONFIGDIR=${ROOT}/Data/cache/matplotlib" \
      --bind "$(IFS=,; echo "${binds[*]}")" --pwd "${ROOT}" "${IMAGE}" python "${cmd[@]}"
  else
    exec "${ROOT}/.venv-1/bin/python" "${cmd[@]}"
  fi
}

if [[ "${MODE}" == "auto" ]]; then
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then MODE=local; else MODE=srun; fi
fi
case "${MODE}" in
  local)
    serve ;;
  srun)
    command -v srun >/dev/null || { echo "srun not found; use 'local'" >&2; exit 1; }
    echo "requesting: $(slurm_opts)"
    # shellcheck disable=SC2046
    exec srun $(slurm_opts) --pty "${SELF}" local $(pass_opts) ;;
  sbatch)
    mkdir -p "${ROOT}/Data/logs"
    # shellcheck disable=SC2046
    jid=$(sbatch --parsable $(slurm_opts) -o "${ROOT}/Data/logs/dashboard-%j.out" \
          --wrap "\"${SELF}\" local $(pass_opts)")
    echo "submitted job ${jid}. Once it runs, the connection line is in:"
    echo "  ${ROOT}/Data/logs/dashboard-${jid}.out"
    echo "stop with: scancel ${jid}" ;;
  build-image)
    mkdir -p "$(dirname "${IMAGE}")"
    export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${ROOT}/Data/containers/cache}"
    export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${TMPDIR:-/tmp}}"
    mkdir -p "${APPTAINER_CACHEDIR}"
    echo "building ${IMAGE} from dashboard/apptainer.def"
    apptainer build --force "${IMAGE}" "${ROOT}/dashboard/apptainer.def" \
      || apptainer build --force --fakeroot "${IMAGE}" "${ROOT}/dashboard/apptainer.def"
    apptainer test "${IMAGE}" && echo "image ready: ${IMAGE}" ;;
esac
