#!/usr/bin/env bash
# HGAIM experimental release installer for the Raspberry Pi (hgaim.service).
#
#   sudo bash install.sh --experimental            (from an extracted, verified bundle)
#
# What it does, in order; any failure after the switch restores the previous
# service configuration exactly and restarts it:
#   1. one deployment at a time (flock), and never while the production updater runs
#   2. verifies every bundle file (SHA256SUMS) and the pinned model hash (RELEASE.json)
#   3. checks the live service: user, socket (path, mode, owner), Python, numpy/sentencepiece,
#      and that the new server fits in memory once the old one is stopped
#   4. stages into a versioned directory (a failed earlier attempt is moved aside, never reused)
#   5. builds the optional native int8 kernel as the service user (numpy fallback if it can't)
#   6. backs up `systemctl cat` and every drop-in of the service
#   7. replaces only the experimental drop-in (99-hgaim-experimental.conf, the name the live
#      server uses so it sorts after every other drop-in), checks that systemd's *effective*
#      ExecStart is the new one (no later drop-in overrides it), restarts the service (old model
#      stops first: never two models in RAM), keeps socket path, mode and owner
#   8. readiness: polls the socket until the new process (new MainPID, running from the new
#      directory) answers ping; then health: no torch, RSS limit, fast answers in seconds, open
#      questions within the request deadline, plain-text (v10), JSON and streaming framing,
#      socket mode unchanged, metadata
#   9. success: records the result; failure: rollback + verification that the old service is up
#  An install interrupted after the switch (power loss, kill) leaves a pending marker: the next
#  run restores that backup first, then installs.
#
# It never changes approval metadata, never touches other services, and has no --force.
# Every path/command below can be overridden by environment variables (test_v11_pi_deploy.py).
set -euo pipefail
umask 022

SERVICE="${HGAIM_SERVICE:-hgaim.service}"
SVC_USER="${HGAIM_USER:-doubleduo}"
BASE="${HGAIM_BASE:-/home/doubleduo/bot}"
SOCKET="${HGAIM_SOCKET:-$BASE/hgaimeow-v10-preview/hgaim.sock}"
PY="${HGAIM_PY:-$BASE/hgaimeow-v11/.venv/bin/python}"
DROPIN_DIR="${HGAIM_DROPIN_DIR:-/etc/systemd/system/$SERVICE.d}"
STATE="${HGAIM_STATE:-/var/lib/hgaim-experimental-update}"
LOCK="${HGAIM_LOCK:-/run/lock/hgaim-deploy.lock}"
BUSY_FLAG="${HGAIM_BUSY_FLAG:-/run/hgaim-deploy.busy}"
SYSTEMCTL="${SYSTEMCTL:-systemctl}"
PROD_UPDATER="${HGAIM_PROD_UPDATER:-hgaim-autoupdate.service}"
NEED_MB="${HGAIM_NEED_MB:-180}"
MAX_RSS_MB="${HGAIM_MAX_RSS_MB:-300}"
START_WAIT="${HGAIM_START_WAIT:-240}"
# Serving limits (the values the live rt2 service runs with); override per install if needed.
MAX_SECONDS="${HGAIM_MAX_SECONDS:-60}"
MAX_NEW_TOKENS="${HGAIM_MAX_NEW_TOKENS:-256}"
REQUEST_TIMEOUT="${HGAIM_REQUEST_TIMEOUT:-90}"
MAX_PROMPT_TOKENS="${HGAIM_MAX_PROMPT_TOKENS:-320}"
# Context budget (RT2.2, reports/release/rt22): the 512-token window is shared by prompt and reply; the prompt may
# use it up to a reply reserve, the reply gets the rest (up to MAX_NEW_TOKENS). The prompt is shortened further
# when its uncached part would take longer than PREFILL_SECONDS on this Pi (speed measured by the server itself).
# A reply kept out of the context keeps the user's turn (names, numbers and requests stay in the window).
MIN_REPLY_TOKENS="${HGAIM_MIN_REPLY_TOKENS:-128}"
PREFILL_SECONDS="${HGAIM_PREFILL_SECONDS:-12}"
CONTEXT_FLAGS="${HGAIM_CONTEXT_FLAGS:---keep-user-turns}"
# Health: a 4-turn conversation that fills the window must give its first token within this many seconds.
CONTEXT_PROBE_SECONDS="${HGAIM_CONTEXT_PROBE_SECONDS:-30}"
DROP_NAME=99-hgaim-experimental.conf
# Earlier experimental drop-ins (installer rt2 and before, the v1 25k installer). Removed at
# the switch; the backup keeps them and a rollback restores them.
LEGACY_DROPS="90-hgaim-experimental.conf 99-experimental-25k.conf"
PENDING="$STATE/pending-switch"

die() { echo "install: $*" >&2; exit "${2:-1}"; }
log() { echo "[$(date '+%F %T')] $*"; }
as_user() {
  if [ -n "${HGAIM_RUNAS:-}" ]; then $HGAIM_RUNAS "$@"
  elif [ "$(id -u)" = 0 ]; then runuser -u "$SVC_USER" -- "$@"
  else "$@"; fi
}

[ "${1:-}" = "--experimental" ] || die "requires --experimental (this is not a production install)" 2
if [ "${HGAIM_REQUIRE_ROOT:-1}" = 1 ] && [ "$(id -u)" != 0 ]; then die "run with sudo" 2; fi
SRC="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$STATE" "$(dirname "$LOCK")"

# ---- 1. one deployment at a time --------------------------------------------------------
exec 9>"$LOCK"
flock -n 9 || die "another HGAIM deployment holds $LOCK; try again later" 75
if $SYSTEMCTL is-active --quiet "$PROD_UPDATER" 2>/dev/null; then
  die "$PROD_UPDATER is running; try again later" 75
fi
: > "$BUSY_FLAG"
switched=0
BK=""
TAG=""

wait_ready() {  # socket present, unit active and the server answers ping
  local i
  for ((i = 0; i < START_WAIT; i++)); do
    if [ -S "$SOCKET" ] && $SYSTEMCTL is-active --quiet "$SERVICE" && "${HGAIM_SYS_PY:-python3}" - "$SOCKET" <<'PY' 2>/dev/null
import socket, sys
s = socket.socket(socket.AF_UNIX); s.settimeout(5); s.connect(sys.argv[1])
s.sendall(b'{"cmd": "ping"}\n'); d = s.recv(4096)
sys.exit(0 if b"pong" in d else 1)
PY
    then return 0; fi
    sleep 1
  done
  return 1
}

restore_from() {  # $1: backup dir. Put back the drop-ins exactly as they were and restart.
  mkdir -p "$DROPIN_DIR"
  rm -f "${DROPIN_DIR:?}/${DROP_NAME:?}" "${DROPIN_DIR:?}/.${DROP_NAME:?}.tmp"
  cp -a "$1/dropins/." "$DROPIN_DIR/" 2>/dev/null || true
  $SYSTEMCTL daemon-reload
  $SYSTEMCTL restart "$SERVICE" || true
  wait_ready || true
}
finish() {
  rc=$?
  if [ "$switched" = 1 ]; then rollback || true; rc=1; fi
  rm -f "$BUSY_FLAG"
  exit "$rc"
}
trap finish EXIT

# ---- 1b. recover an install that was interrupted after its switch -------------------------
if [ -f "$PENDING" ]; then
  ptag=""; pbk=""
  read -r ptag pbk < "$PENDING" || true
  if [ -n "$pbk" ] && [ -d "$pbk/dropins" ]; then
    log "an interrupted install of ${ptag:-?} left an unverified switch; restoring $pbk first"
    restore_from "$pbk"
    "${HGAIM_SYS_PY:-python3}" - "$STATE/failed-${ptag:-unknown}.json" "${ptag:-unknown}" "$pbk" <<'PY' || true
import json, sys, time
json.dump({"tag": sys.argv[2], "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "backup": sys.argv[3],
           "reason": "interrupted"}, open(sys.argv[1], "w"), indent=1)
PY
  fi
  rm -f "${PENDING:?}"
fi

# ---- 2. bundle integrity -----------------------------------------------------------------
cd "$SRC"
[ -f SHA256SUMS ] && [ -f RELEASE.json ] || die "bundle incomplete (SHA256SUMS / RELEASE.json missing)"
sha256sum --quiet -c SHA256SUMS || die "bundle checksum mismatch"
read -r TAG MODEL_SHA < <("${HGAIM_SYS_PY:-python3}" -c '
import json,sys
r=json.load(open("RELEASE.json"))
a=r["authorization"]
assert a["experimental_approved"] is True and a["production_approved"] is False, "authorization"
assert r["channel"]=="experimental", "channel"
print(r["tag"], r["model_sha256"])')
[[ "$TAG" =~ ^v11-pi-ml-[A-Za-z0-9.-]+$ ]] || die "unexpected tag: $TAG"
echo "$MODEL_SHA  hgai11_int8.npz" | sha256sum --quiet -c - || die "model hash differs from RELEASE.json"
if [ -n "${HGAIM_PINNED_MODEL_SHA256:-}" ] && [ "$MODEL_SHA" != "$HGAIM_PINNED_MODEL_SHA256" ]; then
  die "model hash is not the authorized one"
fi
log "bundle $TAG verified (model $MODEL_SHA)"

# ---- 3. preflight on the live system ------------------------------------------------------
$SYSTEMCTL is-active --quiet "$SERVICE" || die "$SERVICE is not running; refusing to change it"
[ "$($SYSTEMCTL show -p User --value "$SERVICE")" = "$SVC_USER" ] || die "unexpected service user"
[ -S "$SOCKET" ] || die "expected live socket not found: $SOCKET"
MODE="$(stat -c %a "$SOCKET")"
OWNER="$(stat -c %U:%G "$SOCKET")"
case "$MODE" in 600|660|666|700|770) ;; *) die "unexpected socket mode $MODE" ;; esac
[ -x "$PY" ] || die "Python environment not found: $PY"
as_user env HGAI_NO_TORCH=1 "$PY" -c 'import numpy, sentencepiece' || die "numpy/sentencepiece missing in $PY"
avail_kb=$(awk '/^MemAvailable:/{print $2}' "${HGAIM_MEMINFO:-/proc/meminfo}")
cur=$($SYSTEMCTL show -p MemoryCurrent --value "$SERVICE" 2>/dev/null || echo 0)
case "$cur" in ''|*[!0-9]*) cur=0 ;; esac
free_mb=$(( avail_kb / 1024 + cur / 1048576 ))
[ "$free_mb" -ge "$NEED_MB" ] || die "not enough memory: ${free_mb} MB available after stopping the old server < ${NEED_MB} MB"
log "preflight ok: socket mode $MODE owner $OWNER, ~${free_mb} MB for the new server"

# ---- 4. versioned staging ---------------------------------------------------------------
DEST="$BASE/hgaim-experimental-$TAG"
active_dir() { sed -n 's/^WorkingDirectory=//p' "$DROPIN_DIR/$DROP_NAME" 2>/dev/null | tail -1; }
if [ -d "$DEST" ] && [ "$(active_dir)" = "$DEST" ] && $SYSTEMCTL is-active --quiet "$SERVICE"; then
  log "$TAG is already the active experimental release"; exit 0
fi
for stale in "$BASE"/hgaim-experimental-*.staging.*; do
  [ -e "$stale" ] && { log "removing stale staging dir $stale"; rm -rf -- "$stale"; }
done
if [ -e "$DEST" ]; then
  aside="$DEST.failed-$(date +%Y%m%d%H%M%S)"
  log "an earlier attempt left $DEST; moving it to $aside"
  mv -- "$DEST" "$aside"
fi
STAGE="$DEST.staging.$$"
mkdir -p "$STAGE"
cp -a "$SRC/." "$STAGE/"
mkdir -p "$STAGE/kernel"
chown -R "$SVC_USER:" "$STAGE" 2>/dev/null || chown -R "$SVC_USER" "$STAGE"
if as_user env HGAI_KERNEL_DIR="$STAGE/kernel" "$PY" "$STAGE/run_hgai11.py" build-kernel --optional > "$STAGE/kernel/build.json" 2>&1; then
  log "native kernel: $(cat "$STAGE/kernel/build.json")"
fi
as_user env HGAI_NO_TORCH=1 "$PY" -c "import sys; sys.path.insert(0, '$STAGE'); import hgai11.engine, hgai11.server" \
  || die "runtime does not import with $PY"
mv -- "$STAGE" "$DEST"

# ---- 6. backup -------------------------------------------------------------------------
BK="$STATE/backup-$(date +%Y%m%d%H%M%S)-$TAG"
mkdir -p "$BK/dropins"
$SYSTEMCTL cat "$SERVICE" > "$BK/service.txt" 2>&1 || true
[ -d "$DROPIN_DIR" ] && cp -a "$DROPIN_DIR/." "$BK/dropins/" 2>/dev/null || true
chmod -R go-rwx "$BK"
log "previous service configuration saved in $BK"

rollback() {
  log "ROLLBACK: restoring the previous service configuration from $BK"
  restore_from "$BK"
  if $SYSTEMCTL is-active --quiet "$SERVICE" && [ -S "$SOCKET" ]; then
    echo "Experimental deployment failed; previous service configuration restored."
  else
    echo "Experimental deployment failed AND the previous service did not come back; check: journalctl -u $SERVICE" >&2
  fi
  "${HGAIM_SYS_PY:-python3}" - "$STATE/failed-$TAG.json" "$TAG" "$BK" <<'PY' || true
import json, sys, time
json.dump({"tag": sys.argv[2], "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "backup": sys.argv[3]},
          open(sys.argv[1], "w"), indent=1)
PY
  rm -f "${PENDING:?}"
  switched=0
}

# ---- 7. switch (the old process stops before the new one loads) --------------------------
mkdir -p "$DROPIN_DIR"
tmp="$DROPIN_DIR/.$DROP_NAME.tmp"
cat > "$tmp" <<EOF
# HGAIM experimental release $TAG (installed $(date -u +%FT%TZ)); previous configuration: $BK
[Service]
WorkingDirectory=$DEST
Environment=HGAI_NO_TORCH=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HGAI_KERNEL_DIR=$DEST/kernel PYTHONDONTWRITEBYTECODE=1
ExecStart=
ExecStart=$PY -u $DEST/run_hgai11.py serve --checkpoint $DEST/hgai11_int8.npz --backend numpy --int8 --kernel auto --neural on --threads 1 --socket $SOCKET --socket-mode $MODE --soft-memory-mb 220 --min-free-mb 100 --max-seconds $MAX_SECONDS --max-new-tokens $MAX_NEW_TOKENS --request-timeout $REQUEST_TIMEOUT --max-prompt-tokens $MAX_PROMPT_TOKENS --min-reply-tokens $MIN_REPLY_TOKENS --prefill-seconds $PREFILL_SECONDS $CONTEXT_FLAGS
EOF
old_pid="$($SYSTEMCTL show -p MainPID --value "$SERVICE" 2>/dev/null || echo 0)"
echo "$TAG $BK" > "$PENDING"
switched=1
for legacy in $LEGACY_DROPS; do
  [ "$legacy" = "$DROP_NAME" ] || rm -f "${DROPIN_DIR:?}/${legacy:?}"
done
mv -f "$tmp" "$DROPIN_DIR/$DROP_NAME"
$SYSTEMCTL daemon-reload
eff="$($SYSTEMCTL show -p ExecStart --value "$SERVICE" 2>/dev/null || true)"
case "$eff" in
  *"$DEST/run_hgai11.py serve"*) log "effective ExecStart is the new release" ;;
  *) die "effective ExecStart is not the new release (a later drop-in overrides it): $eff" ;;
esac
$SYSTEMCTL restart "$SERVICE"
wait_ready || die "service did not answer ping within ${START_WAIT}s"
new_pid="$($SYSTEMCTL show -p MainPID --value "$SERVICE" 2>/dev/null || echo 0)"
case "$new_pid" in ''|0|*[!0-9]*) die "no MainPID after restart" ;; esac
[ "$new_pid" != "$old_pid" ] || die "MainPID unchanged ($new_pid): the service was not restarted"
if [ -r "/proc/$new_pid/cmdline" ]; then
  tr '\0' ' ' < "/proc/$new_pid/cmdline" | grep -qF "$DEST/run_hgai11.py" \
    || die "process $new_pid does not run the new release"
fi
log "new server pid $new_pid (was $old_pid) answers"

# ---- 8. health ---------------------------------------------------------------------------
[ "$(stat -c %a "$SOCKET")" = "$MODE" ] || die "socket mode changed to $(stat -c %a "$SOCKET") (expected $MODE)"
[ "$(stat -c %U:%G "$SOCKET")" = "$OWNER" ] || die "socket owner changed"
HEALTH="$STATE/health-$TAG.json"
HC_TIMEOUT=$((REQUEST_TIMEOUT + 15))
if ! as_user "$PY" "$DEST/run_hgai11.py" healthcheck --socket "$SOCKET" --format json --timeout "$HC_TIMEOUT" \
      --fast-seconds "${HGAIM_FAST_SECONDS:-5}" --max-rss-mb "$MAX_RSS_MB" --forbid-torch \
      --expect "12*12는?=144" --expect "Gunsaw 개발자는 누구야?=Orsoniks" --expect "8개씩 7줄이면 모두 몇 개야?=56" \
      --open-question "오늘 저녁 뭐 먹을까?" --open-question "该怎么开始学编程？" \
      --context-probe-seconds "$CONTEXT_PROBE_SECONDS" > "$HEALTH"; then
  cat "$HEALTH" >&2
  die "health check failed"
fi
as_user "$PY" "$DEST/run_hgai11.py" healthcheck --socket "$SOCKET" --format plain --timeout "$HC_TIMEOUT" \
  --fast-seconds "${HGAIM_FAST_SECONDS:-5}" --question "12*12" --expect "12*12=144" > "$STATE/health-plain-$TAG.json" \
  || { cat "$STATE/health-plain-$TAG.json" >&2; die "plain-text (v10 framing) check failed"; }
as_user "$PY" - "$DEST" "$SOCKET" > "$STATE/info-$TAG.json" <<'PY' || die "metadata check failed"
import json, sys
sys.path.insert(0, sys.argv[1])
from hgai11.server import request
want = json.load(open(sys.argv[1] + "/RELEASE.json"))["checkpoint"]
r = json.loads(request(sys.argv[2], "", fmt="json", extra={"cmd": "info"}, raise_on_timeout=True))["info"]
c = r["checkpoint"]
assert r["profile"] == want["profile"] and c["step"] == want["step"] and c["mode"] == want["mode"], (want, c)
assert r["stats"]["errors"] == 0, "server errors during the health check"
assert not (c.get("approved") or {}).get("neural"), "runtime must not claim production approval"
assert r["torch_loaded"] is False, "torch loaded"
# Streaming framing: the deltas of a Hybrid stream add up to the final reply.
import socket
s = socket.socket(socket.AF_UNIX); s.settimeout(60); s.connect(sys.argv[2])
s.sendall(json.dumps({"prompt": "안녕!", "stream": True, "request_id": "install-check"}).encode() + b"\n")
buf, ev = b"", []
while not (ev and ev[-1].get("done")):
    c = s.recv(65536)
    assert c, "stream ended without a done line"
    buf += c
    while b"\n" in buf:
        line, buf = buf.split(b"\n", 1)
        ev.append(json.loads(line))
assert ev[-1]["reply"].strip() and "".join(e["delta"] for e in ev[:-1]) == ev[-1]["reply"], ev
assert all(e.get("request_id") == "install-check" for e in ev)
r["stream_check"] = {"events": len(ev), "finish_reason": ev[-1].get("finish_reason")}
print(json.dumps(r, ensure_ascii=False))
PY
rm -f "${PENDING:?}"
switched=0
echo "$TAG" > "$STATE/current-tag"
cp "$HEALTH" "$STATE/installed-$TAG.json"
rm -f "$STATE/failed-$TAG.json"
# Keep the active release, the one before it (rollback) and at most two failed attempts.
n=0
for d in $(ls -1dt "$BASE"/hgaim-experimental-*.failed-* 2>/dev/null || true); do
  n=$((n + 1)); [ "$n" -le 2 ] || rm -rf -- "$d"
done
log "health: $(cat "$HEALTH")"
echo "Experimental release $TAG is running. Previous configuration: $BK"
echo "To restore it by hand: sudo rm $DROPIN_DIR/$DROP_NAME; sudo cp -a $BK/dropins/. $DROPIN_DIR/; sudo systemctl daemon-reload; sudo systemctl restart $SERVICE"
