#!/usr/bin/env bash
# Automatic updater for HGAIM *experimental* runtime releases of the one owner-authorized
# model (installed as /usr/local/sbin/hgaim-experimental-update, run by
# hgaim-experimental-update.timer). Production releases are not handled here.
#
# Picks the newest non-draft release whose tag matches TAG_RE, and installs it only if
#   - it is not the current one and has not already failed with the same archive hash,
#   - the archive matches the release SHA256SUMS, every bundle file matches the bundle
#     SHA256SUMS, and the model is byte-identical to the authorized one (MODEL_SHA256),
#   - RELEASE.json says experimental_approved=true, production_approved=false.
# The bundle's installer then does the guarded switch with health check and rollback.
#
# Exit codes: 0 nothing to do / installed, 75 busy (retried on the next timer run),
# 1 failed (recorded; the same archive is never retried automatically).
set -euo pipefail
umask 077
CONF="${HGAIM_UPDATE_CONF:-/etc/hgaim/experimental-update.conf}"
# shellcheck disable=SC1090
[ -f "$CONF" ] && . "$CONF"
REPO="${REPO:-doubleduoYT/HGAIMeow}"
TAG_RE="${TAG_RE:-^v11-pi-ml-25k-experimental-49477336808-rt[0-9]+$}"
MODEL_SHA256="${MODEL_SHA256:-2480e1b96a3fd9e9878bba166b53880e002ec85be750304ee47495862db8f0af}"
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
if ! $CURL -fsSL --connect-timeout 15 --max-time 60 -H "Accept: application/vnd.github+json" \
     "$API/repos/$REPO/releases?per_page=30" -o releases.json; then
  log "release list not reachable; later"; exit 0
fi
pick="$(python3 - "$TAG_RE" "$ASSET" <<'PY'
import json, re, sys
pat, asset = re.compile(sys.argv[1]), sys.argv[2]
best = None
for r in json.load(open("releases.json")):
    if r.get("draft") or not pat.match(r.get("tag_name", "")):
        continue
    urls = {a["name"]: a["browser_download_url"] for a in r.get("assets", [])}
    if asset not in urls or "SHA256SUMS" not in urls:
        continue
    n = int(re.search(r"(\d+)$", r["tag_name"]).group(1))
    if best is None or n > best[0]:
        best = (n, r["tag_name"], urls[asset], urls["SHA256SUMS"])
print("" if best is None else " ".join(best[1:]))
PY
)"
[ -n "$pick" ] || { log "no matching release"; exit 0; }
read -r TAG URL SUMS_URL <<<"$pick"
[ "$(cat "$STATE/current-tag" 2>/dev/null || true)" != "$TAG" ] || { log "$TAG already installed"; exit 0; }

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
python3 - "$TAG" <<'PY'
import json, sys
r = json.load(open("RELEASE.json"))
assert r["tag"] == sys.argv[1], "tag mismatch"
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
