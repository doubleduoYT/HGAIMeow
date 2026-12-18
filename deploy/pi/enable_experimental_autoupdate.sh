#!/bin/bash
# One-time opt-in for the exact owner-approved experimental release.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "Run with sudo"; exit 1; }
for c in curl sha256sum tar flock systemctl; do command -v "$c" >/dev/null; done
install -d -m 700 /var/lib/hgaim-experimental-update
cat > /usr/local/sbin/hgaim-experimental-update <<'UPDATE'
#!/bin/bash
set -euo pipefail
umask 077
state=/var/lib/hgaim-experimental-update
exec 9>"$state/lock"
flock -n 9 || exit 0
[ ! -e "$state/installed" ] && [ ! -e "$state/attempted" ] || exit 0
base=https://github.com/doubleduoYT/HGAIMeow/releases/download/v11-pi-ml-25k-experimental-49477336808
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
if ! curl -fsSL --connect-timeout 15 --max-time 60 "$base/SHA256SUMS" -o SHA256SUMS; then exit 0; fi
curl -fsSL --connect-timeout 15 --max-time 300 "$base/hgaim-25k-experimental.tar.gz" -o hgaim-25k-experimental.tar.gz
grep -E '^[0-9a-f]{64}  hgaim-25k-experimental\.tar\.gz$' SHA256SUMS > expected
[ "$(wc -l < expected)" = 1 ]
sha256sum -c expected
mkdir bundle
tar --no-same-owner --no-same-permissions -xzf hgaim-25k-experimental.tar.gz -C bundle
cd bundle
sha256sum -c MODEL_SHA256SUMS
python3 - <<'PY'
import json
a=json.load(open("authorization.json"))
assert a["artifact_id"]==16899812724 and a["run_id"]==49477336808
assert a["experimental_approved"] is True and a["production_approved"] is False
PY
touch "$state/attempted"
bash install.sh --experimental
touch "$state/installed"
systemctl disable hgaim-experimental-update.timer
UPDATE
chmod 700 /usr/local/sbin/hgaim-experimental-update
cat > /etc/systemd/system/hgaim-experimental-update.service <<'UNIT'
[Unit]
Description=Install explicitly authorized HGAIM 25k experimental candidate
After=network-online.target
Wants=network-online.target
[Service]
Type=oneshot
ExecStart=/usr/local/sbin/hgaim-experimental-update
TimeoutStartSec=900
UNIT
cat > /etc/systemd/system/hgaim-experimental-update.timer <<'UNIT'
[Unit]
Description=Poll for exact HGAIM experimental release
[Timer]
OnBootSec=1min
OnUnitActiveSec=5min
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now hgaim-experimental-update.timer
systemctl start --no-block hgaim-experimental-update.service
