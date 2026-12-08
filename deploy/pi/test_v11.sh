#!/bin/bash
# Run v11 on a separate test socket next to the live v10 server, compare the
# socket framing with v10 and run the health check. The bots are not affected.
#   deploy/pi/test_v11.sh [--format plain|line|json|json-line|length]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; . "$HERE/lib.sh"
FMT="${1:-}"; [ "$FMT" = --format ] && FMT="$2"; FMT="${FMT:-${HEALTH_FORMAT:-plain}}"
mkdir -p "$(dirname "$HGAIM_TEST_SOCKET")"  # /run is emptied at boot
rm -f "$HGAIM_TEST_SOCKET"
HGAIM_SOCKET_OVERRIDE="$HGAIM_TEST_SOCKET" bash -c "set -a; . '$CONF'; set +a; exec '$APP/current/deploy/pi/run_server.sh'" \
  >"$STATE_DIR/test_server.log" 2>&1 &
pid=$!
trap 'kill $pid 2>/dev/null || true' EXIT
for _ in $(seq 60); do [ -S "$HGAIM_TEST_SOCKET" ] && break; sleep 1; done
[ -S "$HGAIM_TEST_SOCKET" ] || { log "test server did not start"; cat "$STATE_DIR/test_server.log"; exit 1; }
log "test server up (pid $pid, rss $(ps -o rss= -p $pid | awk '{print int($1/1024)}') MB)"
HEALTH_FORMAT="$FMT" healthcheck "$HGAIM_TEST_SOCKET"
if [ -S "$HGAIM_SOCKET" ]; then
  "$PYTHON" "$APP/current/scripts/hgaim_socket_probe.py" compare --a "$HGAIM_SOCKET" --b "$HGAIM_TEST_SOCKET" --format "$FMT" \
    || { log "v10 and v11 reply framing differ for format=$FMT"; exit 1; }
else
  log "v10 socket $HGAIM_SOCKET not found; framing comparison skipped"
fi
log "test passed"
