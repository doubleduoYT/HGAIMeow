#!/bin/bash
# Stop v11 and bring the v10 server back on its socket.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; . "$HERE/lib.sh"
REASON="manual"; [ "${1:-}" = --reason ] && REASON="${2:-manual}"
log "rollback ($REASON): stopping $V11_SERVICE, starting $V10_SERVICE"
$SYSTEMCTL disable --now hgaim-v11-watchdog.timer >/dev/null 2>&1 || true
$SYSTEMCTL stop "$V11_SERVICE" || true
$SYSTEMCTL reset-failed "$V11_SERVICE" >/dev/null 2>&1 || true
if $SYSTEMCTL start "$V10_SERVICE"; then
  state_set rolled-back
  log "rollback done: $V10_SERVICE active"
else
  log "ERROR: $V10_SERVICE did not start - check 'systemctl status $V10_SERVICE'"
  exit 1
fi
