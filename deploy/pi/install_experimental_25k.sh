#!/usr/bin/env bash
# Explicit one-candidate experimental install. Never changes approval metadata.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "Run with sudo"; exit 1; }
[ "${1:-}" = "--experimental" ] || { echo "Requires --experimental"; exit 2; }
src="$(cd "$(dirname "$0")" && pwd)"
cd "$src"; sha256sum -c MODEL_SHA256SUMS
service=hgaim.service
user=doubleduo
socket=/home/doubleduo/bot/hgaimeow-v10-preview/hgaim.sock
py=/home/doubleduo/bot/hgaimeow-v11/.venv/bin/python
systemctl is-active --quiet "$service"
[ "$(systemctl show -p User --value "$service")" = "$user" ] || { echo "Unexpected service user"; exit 1; }
[ -S "$socket" ] || { echo "Expected live socket not found"; exit 1; }
[ -x "$py" ] || { echo "Existing Python environment not found"; exit 1; }
sudo -u "$user" "$py" -c 'import numpy, sentencepiece'
dir=/home/doubleduo/bot/hgaim-experimental-49477336808
drop=/etc/systemd/system/hgaim.service.d/99-experimental-25k.conf
[ ! -e "$dir" ] && [ ! -e "$drop" ] || { echo "Already staged or installed; refusing overwrite"; exit 1; }
# Preserve previous unit configuration, model and runtime untouched.
install -d -m 755 "$dir"
cp -a "$src/." "$dir/"
chown -R "$user:$user" "$dir"
systemctl cat "$service" > "$dir/previous-service.txt"
chmod 600 "$dir/previous-service.txt"
mkdir -p "$(dirname "$drop")"
switched=0
rollback() {
  if [ "$switched" -eq 1 ]; then
    rm -f "$drop"
    systemctl daemon-reload
    systemctl restart "$service"
    echo "Experimental deployment failed; previous service configuration restored."
  fi
}
trap rollback EXIT
mode="$(stat -c %a "$socket")"
[ "$mode" = 660 ] || [ "$mode" = 666 ] || [ "$mode" = 770 ] || { echo "Unexpected socket mode: $mode"; exit 1; }
# Stop old process before starting candidate to avoid two models in Pi RAM.
switched=1
cat > "$drop" <<EOF
[Service]
WorkingDirectory=$dir
ExecStart=
ExecStart=$py -u $dir/run_hgai11.py serve --checkpoint $dir/hgai11_int8.npz --backend numpy --int8 --neural on --threads 1 --socket $socket --socket-mode $mode --soft-memory-mb 220 --min-free-mb 150 --max-seconds 12 --max-new-tokens 80
Environment=OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
EOF
systemctl daemon-reload
systemctl restart "$service"
for i in $(seq 1 60); do
  if [ -S "$socket" ] && systemctl is-active --quiet "$service"; then break; fi
  sleep 1
done
sudo -u "$user" "$py" "$dir/run_hgai11.py" healthcheck --socket "$socket" --format json --timeout 30 --max-rss-mb 300
sudo -u "$user" "$py" - "$dir" "$socket" <<'PY'
import json,sys
sys.path.insert(0,sys.argv[1])
from hgai11.server import request
r=json.loads(request(sys.argv[2],"",fmt="json",extra={"cmd":"info"}))
assert r["info"]["profile"]=="pi-ml",r
assert r["info"]["checkpoint"]["step"]==3000,r
print(json.dumps(r,ensure_ascii=False))
PY
switched=0
trap - EXIT
echo "Experimental candidate running. To restore: sudo rm $drop; sudo systemctl daemon-reload; sudo systemctl restart $service"
