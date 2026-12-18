#!/bin/bash
# Run by hgaim-v11-watchdog.timer: health-check v11 while it serves; after
# WATCHDOG_FAILS consecutive failures roll back to v10.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; . "$HERE/lib.sh"
[ "$(state_get)" = v11 ] || exit 0
fails=$(cat "$STATE_DIR/fails" 2>/dev/null || echo 0)
if healthcheck "$HGAIM_SOCKET" >>"$STATE_DIR/health.log" 2>&1; then
  echo 0 > "$STATE_DIR/fails"; exit 0
fi
fails=$((fails + 1)); echo "$fails" > "$STATE_DIR/fails"
log "watchdog: health check failed ($fails/${WATCHDOG_FAILS:-3})"
if [ "$fails" -ge "${WATCHDOG_FAILS:-3}" ]; then
  "$HERE/rollback.sh" --reason "watchdog-$fails-failures"
fi
