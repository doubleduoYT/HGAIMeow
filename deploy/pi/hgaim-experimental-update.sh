#!/usr/bin/env bash
# Automatic updater for HGAIM *experimental* runtime releases of the one owner-authorized
# model (installed as /usr/local/sbin/hgaim-experimental-update, run by
# hgaim-experimental-update.timer). Production releases are not handled here.
#
# The target release is read from the owner-committed pointer deploy/pi/EXPERIMENTAL_RELEASE.json
# (POINTER_URL), not guessed from the tag list: a tag's trailing rtN counts runtime revisions
# within one model lineage, so it cannot order releases across lineages, and picking the
# highest rtN would pin the Pi to whichever lineage happens to have had the most runtime
# revisions. The pointer names exactly one tag and one model hash, and it changes only when
# the owner commits it.
#
# A release is installed only if
#   - the pointer names a different tag than the installed one, and that archive has not
#     already failed with the same hash,
#   - the archive matches the release SHA256SUMS, every bundle file matches the bundle
#     SHA256SUMS, and the model is byte-identical to the hash the pointer authorizes,
#   - the bundle's RELEASE.json names the same tag and the same model hash as the pointer,
#     and says experimental_approved=true, production_approved=false.
# The bundle's installer then does the guarded switch with backup, health check and rollback.
#
# Exit codes: 0 nothing to do / installed, 75 busy (retried on the next timer run),
# 1 failed (recorded; the same archive is never retried automatically).
set -euo pipefail
umask 077
CONF="${HGAIM_UPDATE_CONF:-/etc/hgaim/experimental-update.conf}"
# shellcheck disable=SC1090
[ -f "$CONF" ] && . "$CONF"
REPO="${REPO:-doubleduoYT/HGAIMeow}"
POINTER_URL="${POINTER_URL:-https://raw.githubusercontent.com/doubleduoYT/HGAIMeow/ccr-f27b1a57-lk8ug6/deploy/pi/EXPERIMENTAL_RELEASE.json}"
STATE="${HGAIM_STATE:-/var/lib/hgaim-experimental-update}"
ASSET="${ASSET:-hgaim-experimental.tar.gz}"
API="${API:-https://api.github.com}"
CURL="${CURL:-curl}"
SYSTEMCTL="${SYSTEMCTL:-systemctl}"
PROD_UPDATER="${HGAIM_PROD_UPDATER:-hgaim-autoupdate.service}"
log() { echo "[hgaim-experimental-update] $*"; }

mkdir -p "$STATE/failed"
exec 8>"$STATE/updater.lock"
flock -n 8 || { log "another updater run is active"; exit 0; }
if [ -e "$STATE/attempted" ] || [ -e "$STATE/installed" ]; then
  # Markers of the first (one-shot) updater: they named no release, so they are kept
  # for the record but no longer block newer runtime releases.
  [ -e "$STATE/legacy-markers-noted" ] || { log "legacy one-shot markers found; kept, not used"; : > "$STATE/legacy-markers-noted"; }
fi
if $SYSTEMCTL is-active --quiet "$PROD_UPDATER" 2>/dev/null; then log "$PROD_UPDATER is running; later"; exit 0; fi

work="$(mktemp -d "${TMPDIR:-/var/tmp}/hgaim-exp.XXXXXX")"
trap 'rm -rf -- "$work"' EXIT
cd "$work"

# ---- the authorized target ---------------------------------------------------------------
if ! $CURL -fsSL --connect-timeout 15 --max-time 60 "$POINTER_URL" -o pointer.json; then
  log "release pointer not reachable; later"; exit 0
fi
pointer="$(python3 - <<'PY'
import json
p = json.load(open("pointer.json"))
assert p.get("channel") == "experimental", "pointer channel is not experimental"
sha = p["model"]["int8_npz_sha256"]
assert len(sha) == 64 and all(c in "0123456789abcdef" for c in sha), "bad model hash"
print(p["tag"], sha)
PY
)" || { log "release pointer is not usable"; exit 1; }
read -r TAG MODEL_SHA256 <<<"$pointer"
# rtN orders runtime revisions inside one lineage only; it is not used to choose a release.
[[ "$TAG" =~ ^v11-pi-ml-[A-Za-z0-9.-]+-experimental-[0-9]+-rt[0-9]+$ ]] || { log "pointer tag has an unexpected shape: $TAG"; exit 1; }
[ "$(cat "$STATE/current-tag" 2>/dev/null || true)" != "$TAG" ] || { log "$TAG already installed"; exit 0; }
log "pointer authorizes $TAG (model $MODEL_SHA256)"

if ! $CURL -fsSL --connect-timeout 15 --max-time 60 -H "Accept: application/vnd.github+json" \
     "$API/repos/$REPO/releases/tags/$TAG" -o release.json; then
  log "release $TAG not reachable; later"; exit 0
fi
urls="$(python3 - "$ASSET" <<'PY'
import json, sys
r = json.load(open("release.json"))
assert not r.get("draft"), "release is a draft"
a = {x["name"]: x["browser_download_url"] for x in r.get("assets", [])}
print(a[sys.argv[1]], a["SHA256SUMS"])
PY
)" || { log "release $TAG has no usable assets"; exit 1; }
read -r URL SUMS_URL <<<"$urls"

# ---- integrity ---------------------------------------------------------------------------
$CURL -fsSL --connect-timeout 15 --max-time 60 "$SUMS_URL" -o SHA256SUMS
want="$(awk -v f="$ASSET" '$2==f && $1 ~ /^[0-9a-f]{64}$/ {print $1}' SHA256SUMS)"
[ "$(printf '%s\n' "$want" | grep -c .)" = 1 ] || { log "SHA256SUMS has no single entry for $ASSET"; exit 1; }
if [ -e "$STATE/failed/$TAG-$want" ]; then
  log "$TAG ($want) failed before; not retried automatically (remove $STATE/failed/$TAG-$want to retry)"; exit 0
fi
$CURL -fsSL --connect-timeout 15 --max-time 900 "$URL" -o "$ASSET"
echo "$want  $ASSET" | sha256sum --quiet -c - || { log "archive hash mismatch"; exit 1; }
mkdir bundle
tar --no-same-owner --no-same-permissions -xzf "$ASSET" -C bundle
cd bundle
sha256sum --quiet -c SHA256SUMS
echo "$MODEL_SHA256  hgai11_int8.npz" | sha256sum --quiet -c - || { log "model is not the authorized one"; exit 1; }
python3 - "$TAG" "$MODEL_SHA256" <<'PY'
import json, sys
r = json.load(open("RELEASE.json"))
assert r["tag"] == sys.argv[1], "tag mismatch"
assert r["model_sha256"] == sys.argv[2], "bundle model hash differs from the pointer"
a = r["authorization"]
assert a["experimental_approved"] is True and a["production_approved"] is False
PY
chmod -R a+rX .
rc=0
HGAIM_PINNED_MODEL_SHA256="$MODEL_SHA256" bash ./install.sh --experimental || rc=$?
if [ "$rc" = 0 ]; then log "$TAG installed"; exit 0; fi
if [ "$rc" = 75 ]; then log "deployment busy; later"; exit 0; fi
date -u +%FT%TZ > "$STATE/failed/$TAG-$want"
log "$TAG failed (exit $rc); previous configuration restored by the installer"
exit 1
