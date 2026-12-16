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
#   7. replaces only the experimental drop-in, restarts the service (old model stops first:
#      never two models in RAM), keeps socket path, mode and owner
#   8. health check: no torch, RSS limit, fast answers in seconds, an open question within the
#      request deadline, plain-text (v10) and JSON framing, socket mode unchanged, metadata
#   9. success: records the result; failure: rollback + verification that the old service is up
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
DROP_NAME=90-hgaim-experimental.conf
LEGACY_DROPS="99-experimental-25k.conf"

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
finish() {
  rc=$?
  if [ "$switched" = 1 ]; then rollback || true; rc=1; fi
  rm -f "$BUSY_FLAG"
  exit "$rc"
}
trap finish EXIT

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
  mkdir -p "$DROPIN_DIR"
  rm -f "$DROPIN_DIR/$DROP_NAME"
  cp -a "$BK/dropins/." "$DROPIN_DIR/" 2>/dev/null || true
  $SYSTEMCTL daemon-reload
  $SYSTEMCTL restart "$SERVICE" || true
  local i
  for ((i = 0; i < START_WAIT; i++)); do
    if [ -S "$SOCKET" ] && $SYSTEMCTL is-active --quiet "$SERVICE"; then break; fi
    sleep 1
  done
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
ExecStart=$PY -u $DEST/run_hgai11.py serve --checkpoint $DEST/hgai11_int8.npz --backend numpy --int8 --kernel auto --neural on --threads 1 --socket $SOCKET --socket-mode $MODE --soft-memory-mb 220 --min-free-mb 100 --max-seconds 10 --max-new-tokens 64 --request-timeout 25
EOF
switched=1
for legacy in $LEGACY_DROPS; do rm -f "$DROPIN_DIR/$legacy"; done
mv -f "$tmp" "$DROPIN_DIR/$DROP_NAME"
$SYSTEMCTL daemon-reload
$SYSTEMCTL restart "$SERVICE"
for ((i = 0; i < START_WAIT; i++)); do
  if [ -S "$SOCKET" ] && $SYSTEMCTL is-active --quiet "$SERVICE"; then break; fi
  sleep 1
done
[ -S "$SOCKET" ] && $SYSTEMCTL is-active --quiet "$SERVICE" || die "service did not come up within ${START_WAIT}s"

# ---- 8. health ---------------------------------------------------------------------------
[ "$(stat -c %a "$SOCKET")" = "$MODE" ] || die "socket mode changed to $(stat -c %a "$SOCKET") (expected $MODE)"
[ "$(stat -c %U:%G "$SOCKET")" = "$OWNER" ] || die "socket owner changed"
HEALTH="$STATE/health-$TAG.json"
if ! as_user "$PY" "$DEST/run_hgai11.py" healthcheck --socket "$SOCKET" --format json --timeout 40 \
      --fast-seconds "${HGAIM_FAST_SECONDS:-5}" --max-rss-mb "$MAX_RSS_MB" --forbid-torch \
      --expect "12*12는?=144" --expect "Gunsaw 개발자는 누구야?=Orsoniks" \
      --open-question "오늘 저녁 뭐 먹을까?" --open-question "该怎么开始学编程？" > "$HEALTH"; then
  cat "$HEALTH" >&2
  die "health check failed"
fi
as_user "$PY" "$DEST/run_hgai11.py" healthcheck --socket "$SOCKET" --format plain --timeout 40 \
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
print(json.dumps(r, ensure_ascii=False))
PY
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
