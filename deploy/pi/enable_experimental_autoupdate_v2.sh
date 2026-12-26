#!/usr/bin/env bash
# Opt in to automatic HGAIM experimental runtime updates (replaces the one-shot updater).
#   sudo bash enable_experimental_autoupdate_v2.sh [--now]
#
# Installs /usr/local/sbin/hgaim-experimental-update (from this release), its config, the
# service + timer (every 15 min), and a drop-in that makes the production updater skip a
# run while an HGAIM deployment is in progress (/run/hgaim-deploy.busy). --now runs the
# updater once in the foreground and prints the result.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "Run with sudo"; exit 1; }
for c in curl sha256sum tar flock systemctl python3 runuser; do command -v "$c" >/dev/null || { echo "missing: $c"; exit 1; }; done
src="$(cd "$(dirname "$0")" && pwd)"
# The timer is turned back on only over a verified experimental install: the installer's
# recorded health result for the current tag, no unfinished switch, and a live server that
# answers ping now. Otherwise nothing is changed.
st=/var/lib/hgaim-experimental-update
SOCK="${HGAIM_SOCKET:-/home/doubleduo/bot/hgaimeow-v10-preview/hgaim.sock}"
tag="$(cat "$st/current-tag" 2>/dev/null || true)"
[ -n "$tag" ] && [ -f "$st/installed-$tag.json" ] || {
  echo "No verified experimental install recorded (run the release's install.sh --experimental first)"; exit 1; }
[ ! -e "$st/pending-switch" ] || { echo "An unfinished install is pending; run install.sh again first"; exit 1; }
systemctl is-active --quiet hgaim.service || { echo "hgaim.service is not running"; exit 1; }
python3 - "$SOCK" <<'PY' || { echo "the server at $SOCK does not answer ping"; exit 1; }
import socket, sys
s = socket.socket(socket.AF_UNIX); s.settimeout(10); s.connect(sys.argv[1])
s.sendall(b'{"cmd": "ping"}\n')
sys.exit(0 if b"pong" in s.recv(4096) else 1)
PY
echo "verified install: $tag"
[ -f "$src/hgaim-experimental-update.sh" ] || { echo "hgaim-experimental-update.sh must be next to this script"; exit 1; }
install -d -m 700 /var/lib/hgaim-experimental-update
install -d -m 755 /etc/hgaim
install -m 700 "$src/hgaim-experimental-update.sh" /usr/local/sbin/hgaim-experimental-update
# The target release comes from the owner-committed pointer, so the config names no tag and
# no model hash. A config from an earlier version pinned one lineage by regex and one model
# hash: it is replaced (a copy is kept) because those keys would hold the Pi on that lineage.
CONF_FILE=/etc/hgaim/experimental-update.conf
if [ -f "$CONF_FILE" ] && grep -qE '^[[:space:]]*(TAG_RE|MODEL_SHA256)=' "$CONF_FILE"; then
  cp -a "$CONF_FILE" "$CONF_FILE.pinned-$(date +%Y%m%d%H%M%S)"
  echo "replaced the single-lineage config (old copy kept next to it)"
  rm -f "$CONF_FILE"
fi
if [ ! -f "$CONF_FILE" ]; then
  cat > "$CONF_FILE" <<'CONF'
# Experimental runtime releases of the one owner-authorized model.
# Which release that is comes from the pointer below, committed by the owner.
REPO=doubleduoYT/HGAIMeow
POINTER_URL='https://raw.githubusercontent.com/doubleduoYT/HGAIMeow/ccr-f27b1a57-lk8ug6/deploy/pi/EXPERIMENTAL_RELEASE.json'
CONF
  chmod 644 "$CONF_FILE"
fi
cat > /etc/systemd/system/hgaim-experimental-update.service <<'UNIT'
[Unit]
Description=Install HGAIM experimental runtime releases (the one owner-authorized model)
After=network-online.target
Wants=network-online.target
[Service]
Type=oneshot
ExecStart=/usr/local/sbin/hgaim-experimental-update
TimeoutStartSec=1200
Nice=10
UNIT
cat > /etc/systemd/system/hgaim-experimental-update.timer <<'UNIT'
[Unit]
Description=Check for HGAIM experimental runtime releases
[Timer]
OnBootSec=3min
OnUnitActiveSec=15min
RandomizedDelaySec=60
[Install]
WantedBy=timers.target
UNIT
# The production updater must not restart hgaim.service in the middle of an experimental
# switch: it skips its run (ExecCondition, not a failure) while the busy flag exists.
install -d -m 755 /etc/systemd/system/hgaim-autoupdate.service.d
cat > /etc/systemd/system/hgaim-autoupdate.service.d/50-hgaim-deploy-lock.conf <<'UNIT'
[Service]
ExecCondition=/bin/sh -c 'test ! -e /run/hgaim-deploy.busy'
UNIT
systemctl daemon-reload
systemctl enable --now hgaim-experimental-update.timer
echo "experimental updater enabled (timer: $(systemctl is-active hgaim-experimental-update.timer))"
if [ "${1:-}" = "--now" ]; then
  systemctl start hgaim-experimental-update.service || true
  journalctl -u hgaim-experimental-update.service -n 60 --no-pager || true
  st=/var/lib/hgaim-experimental-update
  echo "--- current tag: $(cat $st/current-tag 2>/dev/null || echo none)"
  ls -1t $st/health-*.json 2>/dev/null | head -1 | xargs -r cat
  echo
  systemctl --no-pager status hgaim.service | head -12 || true
fi
