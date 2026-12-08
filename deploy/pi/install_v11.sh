#!/bin/bash
# Install HGAIM v11 on a Raspberry Pi 3B (Debian 13, arm64) WITHOUT PyTorch.
#
#   sudo deploy/pi/install_v11.sh --model /path/hgai11_int8.npz [--sums SHA256SUMS.txt] [--user doubleduo]
#
# What it does:
#   - apt: python3-numpy python3-sentencepiece (small; no pip, no PyTorch)
#   - copies the code to /opt/hgaim-v11/releases/<id> and points /opt/hgaim-v11/current at it
#   - installs the model as /opt/hgaim-v11/models/<name>, current.npz -> it
#   - installs the systemd units (NOT started, NOT enabled) and /etc/hgaim-v11.conf (kept if present)
# What it does NOT do: touch the v10 directory, run_hgai.py, hgaim.service or the bots.
# Switching is a separate, explicit step (switch_to_v11.sh) that requires an approved model.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; SRC="$(cd "$HERE/../.." && pwd)"
MODEL=""; SUMS=""; USER_NAME=""; SKIP_APT=0
while [ $# -gt 0 ]; do case "$1" in
  --model) MODEL="$2"; shift 2;; --sums) SUMS="$2"; shift 2;; --user) USER_NAME="$2"; shift 2;;
  --skip-apt) SKIP_APT=1; shift;; *) echo "unknown option $1"; exit 2;; esac; done
. "$HERE/lib.sh"
[ -n "$MODEL" ] && [ -f "$MODEL" ] || { echo "--model <file.npz> is required"; exit 2; }
case "$MODEL" in *.npz) ;; *) echo "model must be a .npz from 'run_hgai11.py export-npz' (no PyTorch on the Pi)"; exit 2;; esac

arch="$(uname -m)"; [ "$arch" = aarch64 ] || log "warning: expected aarch64, found $arch"
avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 0)
log "memory available: ${avail} MB"

if [ -n "$SUMS" ]; then
  want=$(grep " $(basename "$MODEL")\$" "$SUMS" | awk '{print $1}')
  have=$(sha256sum "$MODEL" | awk '{print $1}')
  [ -n "$want" ] && [ "$want" = "$have" ] || { log "checksum mismatch for $MODEL"; exit 1; }
  log "checksum ok"
fi

if [ "$SKIP_APT" = 0 ]; then
  if ! "$PYTHON" -c "import numpy, sentencepiece" 2>/dev/null; then
    # Small Debian packages (a few MB). Unlike a PyTorch install this does not exhaust 1 GB of RAM.
    apt-get install -y --no-install-recommends python3-numpy python3-sentencepiece
  fi
fi
"$PYTHON" -c "import numpy, sentencepiece; print('numpy', numpy.__version__, 'sentencepiece ok')"

id="$(date +%Y%m%d-%H%M%S)-$(git -C "$SRC" rev-parse --short HEAD 2>/dev/null || echo local)"
dest="$APP/releases/$id"
mkdir -p "$dest" "$APP/models"
# Runtime files only.
for f in run_hgai11.py hgai_core.py build_dataset.py hgaim_v16_grounded.py hgaim_v16_client.py nyang_style_v14.py \
         train.txt train_v10_extra.txt train_en.txt knowledge.json game_facts_v13.json personality.json; do
  if [ -e "$SRC/$f" ]; then cp -a "$SRC/$f" "$dest/"; fi
done
cp -a "$SRC/hgai11" "$dest/"; mkdir -p "$dest/deploy" "$dest/scripts"; cp -a "$SRC/deploy/pi" "$dest/deploy/"
cp -a "$SRC/scripts/hgaim_socket_probe.py" "$dest/scripts/"
if [ -d "$SRC/data/knowledge" ]; then mkdir -p "$dest/data"; cp -a "$SRC/data/knowledge" "$dest/data/"; fi
find "$dest" -name __pycache__ -prune -exec rm -rf {} +
chmod +x "$dest"/deploy/pi/*.sh
cp -a "$MODEL" "$APP/models/$(basename "$MODEL")"
ln -sfn "$APP/models/$(basename "$MODEL")" "$APP/models/current.npz.new" && mv -Tf "$APP/models/current.npz.new" "$APP/models/current.npz"
if [ -L "$APP/current" ]; then ln -sfn "$(readlink "$APP/current")" "$APP/previous"; fi
ln -sfn "$dest" "$APP/current.new" && mv -Tf "$APP/current.new" "$APP/current"
log "installed release $id"

mkdir -p "$(dirname "$CONF")"
if [ ! -f "$CONF" ]; then
  cp "$HERE/hgaim-v11.conf.example" "$CONF"
  [ -z "$USER_NAME" ] || sed -i "s/^HGAIM_USER=.*/HGAIM_USER=$USER_NAME/; s/^HGAIM_GROUP=.*/HGAIM_GROUP=$USER_NAME/" "$CONF"
  log "wrote $CONF - set HGAIM_SOCKET to the v10 socket path (deploy/pi/detect_v10.sh shows it)"
fi
. "$CONF"
unit_dir="${HGAIM_UNIT_DIR:-$ROOT/etc/systemd/system}"; mkdir -p "$unit_dir"
for u in hgaim-v11.service hgaim-v11-rollback.service hgaim-v11-watchdog.service hgaim-v11-watchdog.timer; do
  sed -e "s/^User=.*/User=${HGAIM_USER}/; s/^Group=.*/Group=${HGAIM_GROUP}/" \
      -e "s/^Conflicts=.*/Conflicts=${V10_SERVICE}/" \
      -e "s/OPENBLAS_NUM_THREADS=[0-9]*/OPENBLAS_NUM_THREADS=${HGAIM_THREADS}/; s/OMP_NUM_THREADS=[0-9]*/OMP_NUM_THREADS=${HGAIM_THREADS}/" \
      "$HERE/$u" > "$unit_dir/$u"
done
mkdir -p "$ROOT$(dirname "$HGAIM_TEST_SOCKET")"; chown "$HGAIM_USER:$HGAIM_GROUP" "$ROOT$(dirname "$HGAIM_TEST_SOCKET")" 2>/dev/null || true
chown -R "$HGAIM_USER:$HGAIM_GROUP" "$STATE_DIR" 2>/dev/null || true
$SYSTEMCTL daemon-reload
"$PYTHON" "$APP/current/run_hgai11.py" status --checkpoint "$APP/models/current.npz" || true
log "done. Next: deploy/pi/test_v11.sh (side-by-side test, bots unaffected), then switch_to_v11.sh"
