#!/usr/bin/env bash
# Raspberry Pi 3B: memory and speed of the Track B ~100M GQA model as INT8 and INT4
# (separate research track; nothing here touches the 26.45M service).
#
#   bash deploy/pi/pi_bench_100m.sh [TOKENIZER_SOURCE.npz]
#   ARCHS="C-gqa5-640x16 E-gqa7-896x10" THREADS=1,3 ACT=0,1 bash deploy/pi/pi_bench_100m.sh
#
# Random weights with the exact layout of a trained export (scripts/make_random_npz.py, numpy only,
# no PyTorch): RSS and tokens/s are those of a trained model of the same shape; quality is not measured.
# The 26.45M shape (v11-pi-26M) is measured the same way as the on-device reference.
#
# Safety: no sudo, no service is stopped, restarted or reconfigured; nice 10 / idle I/O; every
# configuration starts only with MemAvailable >= 450 MB (checked before creation too);
# each process is limited to 60 minutes; files go to $WORK only and the npz files are deleted at the end.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
WORK=${WORK:-/tmp/hgaim-bench100m-$(date +%Y%m%d-%H%M%S)}
ARCHS=${ARCHS:-"C-gqa5-640x16 v11-pi-26M"}
QUANTS=${QUANTS:-"int8 int4"}
THREADS=${THREADS:-1,3}
ACT=${ACT:-0,1}
LIMIT=${LIMIT:-3600}
PROMPT=${PROMPT:-128}
NEW=${NEW:-32}
log() { echo "[pi_bench_100m] $*"; }
mkdir -p "$WORK"
for c in python3 gcc; do command -v "$c" >/dev/null || { log "missing $c"; exit 2; }; done
python3 -c "import numpy" 2>/dev/null || { log "python3-numpy missing"; exit 2; }
if python3 -c "import torch" 2>/dev/null; then log "note: torch is importable here; this script never imports it"; fi

SERVICE=${HGAIM_SERVICE:-hgaim.service}
SRC=${1:-}
# The deployed model: the --checkpoint of hgaim.service (installed by install_experimental.sh as
# /home/doubleduo/bot/hgaim-experimental-<TAG>/hgai11_int8.npz). Older layouts are tried last.
[ -f "$SRC" ] || SRC=$(systemctl show -p ExecStart --value "$SERVICE" 2>/dev/null | tr ' ;' '\n\n' | grep -A1 -x -- '--checkpoint' | tail -1 || true)
if [ ! -f "$SRC" ] && [ -r /var/lib/hgaim-experimental-update/current-tag ]; then
  SRC="${HGAIM_BASE:-/home/doubleduo/bot}/hgaim-experimental-$(cat /var/lib/hgaim-experimental-update/current-tag)/hgai11_int8.npz"
fi
[ -f "$SRC" ] || SRC=$(readlink -f /opt/hgaim-v11/models/current.npz 2>/dev/null || true)
[ -f "$SRC" ] || { log "pass the deployed hgai11_int8.npz as the first argument (only its tokenizer is copied; it is opened read-only)"; exit 2; }
log "tokenizer source (read-only): $SRC"
# Keep core 0 for the running service: the bench runs on cores 1-3 only (CPUS to change).
CPUS=${CPUS:-1-3}
SVC_BEFORE=$(systemctl is-active "$SERVICE" 2>/dev/null || echo unknown)
free_mb=$(df -Pm "$WORK" | awk 'NR==2{print $4}')
[ "$free_mb" -ge 400 ] || { log "need 400 MB free in $WORK (have $free_mb MB)"; exit 2; }

export HGAI_KERNEL_DIR="$WORK/kernel" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HGAI_KERNEL_DIR"
RUN=(timeout --foreground "$LIMIT" nice -n 10)
command -v ionice >/dev/null && RUN+=(ionice -c 3)
command -v taskset >/dev/null && RUN+=(taskset -c "$CPUS")
{
  echo "{\"model\": \"$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || uname -m)\", \"machine\": \"$(uname -m)\","
  echo " \"os\": \"$(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-?}")\", \"mem_total_mb\": $(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo),"
  echo " \"governor\": \"$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo ?)\","
  echo " \"throttled\": \"$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2 || echo ?)\","
  echo " \"service\": \"$SERVICE\", \"service_active\": \"$SVC_BEFORE\", \"cpus\": \"$CPUS\", \"weights\": \"random (memory and speed only, not quality)\", \"code\": \"$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo local)\"}"
} > "$WORK/device.json"
cat "$WORK/device.json"
"${RUN[@]}" python3 "$ROOT/run_hgai11.py" build-kernel | tee "$WORK/kernel.json"

cool() {
  local t
  for _ in $(seq 1 30); do
    t=$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo 0)
    [ "$t" -lt 78000 ] && return 0
    log "SoC $((t / 1000)) C: waiting to cool"; sleep 20
  done
  return 1
}

: > "$WORK/results.jsonl"
for arch in $ARCHS; do
  for q in $QUANTS; do
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    [ "$avail" -ge 450 ] && cool || { log "skip $arch $q before file creation"; continue; }
    npz="$WORK/$arch.$q.npz"
    "${RUN[@]}" python3 "$ROOT/scripts/make_random_npz.py" --arch "$arch" --quant "$q" --tokenizer-from "$SRC" --out "$npz" | tee -a "$WORK/files.jsonl"
    for th in ${THREADS//,/ }; do
      for act in ${ACT//,/ }; do
        if [ "$SVC_BEFORE" = active ] && ! systemctl is-active --quiet "$SERVICE"; then
          log "ABORT: $SERVICE stopped being active during the bench"; rm -f "$npz"; exit 3; fi
        avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
        if [ "$avail" -lt 450 ]; then log "skip $arch $q t$th act$act: MemAvailable $avail MB < 450"; continue; fi
        cool || { log "skip $arch $q t$th act$act: too hot"; continue; }
        log "$arch $q decode-threads $th act_q8 $act"
        out=$(HGAI_DECODE_THREADS=$th HGAI_ACT_Q8=$([ "$act" = 1 ] && echo 1 || echo "") "${RUN[@]}" \
              python3 "$ROOT/scripts/arch_study_v12.py" --_measure "$npz" "$PROMPT" "$NEW" 1 auto 2>"$WORK/err.txt" | tail -1) \
          || { log "failed: $(tail -3 "$WORK/err.txt")"; continue; }
        echo "{\"arch\": \"$arch\", \"quant\": \"$q\", \"decode_threads\": $th, \"act_q8\": $act, \"temp_c\": $(( $(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo 0) / 1000 )), \"m\": $out}" \
          | tee -a "$WORK/results.jsonl"
      done
    done
    rm -f "$npz"
  done
done
rm -rf "$HGAI_KERNEL_DIR"
python3 - "$WORK/results.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print("| arch | quant | threads | int act | RSS after load MB | peak RSS MB | prefill tok/s | decode tok/s |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    m = r["m"]
    if m["kernel_threads"] != r["decode_threads"] or m["kernel_act_q8"] != bool(r["act_q8"]):
        print("Skipped requested configuration because the loaded kernel did not enable it", file=sys.stderr)
        continue
    print(f"| {r['arch']} | {r['quant']} | {r['decode_threads']} | {r['act_q8']} | {m['rss_after_load_mb']} | {m['rss_peak_mb']} | "
          f"{m['prefill_tokens_per_s']} | {m['decode_tokens_per_s']} |")
PY
tar -czf "$WORK.tar.gz" -C "$(dirname "$WORK")" "$(basename "$WORK")"
log "done: $WORK.tar.gz (numbers and the device model only)"
