#!/bin/bash
# Replace the v10 server with v11 on the SAME socket path, so bot.service and
# botpro.service keep working unchanged. Rolls back automatically on failure.
#   sudo deploy/pi/switch_to_v11.sh            # requires an approved model
#   sudo deploy/pi/switch_to_v11.sh --allow-unapproved   # v11 then answers like v10 (neural off)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; . "$HERE/lib.sh"
ALLOW=0; [ "${1:-}" = --allow-unapproved ] && ALLOW=1
st=$("$PYTHON" "$APP/current/run_hgai11.py" status --checkpoint "$APP/models/current.npz" 2>/dev/null || echo '{}')
if ! echo "$st" | grep -q '"deploy_allowed": true'; then
  if [ "$ALLOW" = 1 ]; then log "model not approved: switching with --allow-unapproved (neural replies stay off)";
  else log "model is not approved for deployment; refusing to switch (see run_hgai11.py status)"; exit 3; fi
fi
log "switch: stopping $V10_SERVICE, starting $V11_SERVICE on $HGAIM_SOCKET"
echo "$(date +%s)" > "$STATE_DIR/switched_at"
$SYSTEMCTL stop "$V10_SERVICE"
if $SYSTEMCTL start "$V11_SERVICE" && wait_healthy "$HGAIM_SOCKET" "${SWITCH_TRIES:-6}"; then
  state_set v11; echo 0 > "$STATE_DIR/fails"
  $SYSTEMCTL enable --now hgaim-v11-watchdog.timer >/dev/null 2>&1 || true
  log "switch ok: v11 is serving $HGAIM_SOCKET (watchdog enabled)"
else
  log "switch failed health check; rolling back"
  "$HERE/rollback.sh" --reason switch-health-failed
  exit 1
fi
