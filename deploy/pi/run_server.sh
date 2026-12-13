#!/bin/bash
# Started by hgaim-v11.service. Reads /etc/hgaim-v11.conf (EnvironmentFile).
set -euo pipefail
SOCKET="${HGAIM_SOCKET_OVERRIDE:-$HGAIM_SOCKET}"
# BLAS reads its thread count when numpy is imported, so set it before Python starts.
export OPENBLAS_NUM_THREADS="${HGAIM_THREADS:-3}" OMP_NUM_THREADS="${HGAIM_THREADS:-3}"
args=(serve --checkpoint "$HGAIM_MODEL" --backend numpy --socket "$SOCKET"
      --socket-mode "${HGAIM_SOCKET_MODE:-660}" --threads "${HGAIM_THREADS:-3}" --neural "${HGAIM_NEURAL:-auto}"
      --soft-memory-mb "${HGAIM_SOFT_MEMORY_MB:-220}" --min-free-mb "${HGAIM_MIN_FREE_MB:-150}"
      --max-seconds "${HGAIM_MAX_SECONDS:-12}" --max-new-tokens "${HGAIM_MAX_NEW_TOKENS:-80}")
[ "${HGAIM_WEIGHTS_INT8:-1}" = "1" ] && args+=(--int8)
# shellcheck disable=SC2206
extra=(${HGAIM_EXTRA_ARGS:-})
[ ${#extra[@]} -eq 0 ] && extra=(--neural "${HGAIM_NEURAL:-auto}")
APP_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
exec "${PYTHON:-/usr/bin/python3}" -I -X utf8 "$APP_DIR/run_hgai11.py" "${args[@]}" "${extra[@]}"
