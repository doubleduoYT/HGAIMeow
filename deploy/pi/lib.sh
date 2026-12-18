#!/bin/bash
# Shared settings for the HGAIM v11 Raspberry Pi scripts.
# Every path can be overridden (the test suite runs these scripts in a sandbox).
set -euo pipefail
ROOT="${HGAIM_ROOT:-}"
CONF="${HGAIM_CONF:-$ROOT/etc/hgaim-v11.conf}"
APP="${HGAIM_APP:-$ROOT/opt/hgaim-v11}"
STATE_DIR="${HGAIM_STATE:-$ROOT/var/lib/hgaim-v11}"
SYSTEMCTL="${SYSTEMCTL:-systemctl}"
PYTHON="${PYTHON:-/usr/bin/python3}"
LOG_TAG=hgaim-v11
# shellcheck disable=SC1090
[ -f "$CONF" ] && . "$CONF"
V10_SERVICE="${V10_SERVICE:-hgaim.service}"
V11_SERVICE="${V11_SERVICE:-hgaim-v11.service}"
mkdir -p "$STATE_DIR"

log() {
  local msg="[$(date '+%F %T')] $*"
  echo "$msg" | tee -a "$STATE_DIR/events.log" >&2
  command -v logger >/dev/null 2>&1 && logger -t "$LOG_TAG" "$*" || true
}

state_set() { echo "$1" > "$STATE_DIR/state"; }   # v10 | v11 | rolled-back
state_get() { cat "$STATE_DIR/state" 2>/dev/null || echo v10; }

healthcheck() {   # healthcheck <socket>
  if [ -n "${HEALTHCHECK_CMD:-}" ]; then "$HEALTHCHECK_CMD" "$1"; return; fi
  "$PYTHON" "$APP/current/run_hgai11.py" healthcheck --socket "$1" --format "${HEALTH_FORMAT:-plain}" \
    --timeout "${HEALTH_TIMEOUT:-45}" --max-rss-mb "${HEALTH_MAX_RSS_MB:-0}"
}

wait_healthy() {  # wait_healthy <socket> <tries>
  local i
  for ((i = 1; i <= $2; i++)); do
    if healthcheck "$1" >>"$STATE_DIR/health.log" 2>&1; then return 0; fi
    sleep "${HEALTH_RETRY_SLEEP:-10}"
  done
  return 1
}
