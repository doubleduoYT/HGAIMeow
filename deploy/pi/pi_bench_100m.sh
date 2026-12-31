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
ARCHS=${ARCHS:-"E-gqa7-896x10 v11-pi-26M"}
QUANTS=${QUANTS:-"int8 int4"}
THREADS=${THREADS:-1,3}
ACT=${ACT:-0,1}
LIMIT=${LIMIT:-3600}
MIN_AVAIL=${MIN_AVAIL:-200}   # MB of MemAvailable kept for the running service and the system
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
        # Sampler (1 s): SoC temperature, MemAvailable, swap in use, pages swapped in/out, throttling. It stops the
        # measurement (never anything else) when MemAvailable falls below MIN_AVAIL MB, so the service keeps its memory.
        S="$WORK/sample.$arch.$q.t$th.a$act.tsv"; : > "$S"
        HGAI_DECODE_THREADS=$th HGAI_ACT_Q8=$([ "$act" = 1 ] && echo 1 || echo "") "${RUN[@]}" \
          python3 "$ROOT/scripts/arch_study_v12.py" --_measure "$npz" "$PROMPT" "$NEW" 1 auto >"$WORK/out.txt" 2>"$WORK/err.txt" &
        mp=$!
        while kill -0 "$mp" 2>/dev/null; do
          a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
          printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%s.%N)" "$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo 0)" "$a" \
            "$(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo)" \
            "$(awk '/^pswpin/{i=$2}/^pswpout/{o=$2}END{print i" "o}' /proc/vmstat)" \
            "$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2 || echo ?)" >> "$S"
          if [ "$a" -lt "$MIN_AVAIL" ]; then log "MemAvailable $a MB < $MIN_AVAIL: stopping this measurement only"; kill "$mp" 2>/dev/null || true; fi
          sleep 1
        done
        wait "$mp" || { log "failed: $(tail -3 "$WORK/err.txt")"; continue; }
        out=$(tail -1 "$WORK/out.txt")
        env=$(python3 - "$S" <<'PY'
import json, sys
rows = [l.split("\t") for l in open(sys.argv[1]) if l.strip()]
t = [int(r[1]) / 1000 for r in rows]; a = [int(r[2]) for r in rows]; sw = [int(r[3]) for r in rows]
io = [tuple(map(int, r[4].split())) for r in rows if len(r[4].split()) == 2]
print(json.dumps({"temp_start_c": t[0] if t else None, "temp_max_c": max(t) if t else None, "temp_end_c": t[-1] if t else None,
                  "mem_available_min_mb": min(a) if a else None, "swap_used_start_mb": sw[0] if sw else None,
                  "swap_used_max_mb": max(sw) if sw else None,
                  "pages_swapped_in": io[-1][0] - io[0][0] if len(io) > 1 else None,
                  "pages_swapped_out": io[-1][1] - io[0][1] if len(io) > 1 else None,
                  "throttled": sorted({r[5].strip() for r in rows}), "seconds": round(float(rows[-1][0]) - float(rows[0][0]), 1) if rows else None}))
PY
)
        echo "{\"arch\": \"$arch\", \"quant\": \"$q\", \"decode_threads\": $th, \"act_q8\": $act, \"env\": $env, \"m\": $out}" \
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
print("| arch | quant | threads | int act | start s | RSS after load MB | peak RSS MB | prefill tok/s | first token s | decode tok/s |"
      " temp start/max C | min MemAvailable MB | swap max MB | pages swapped in/out | throttled |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    m = r["m"]
    if m["kernel_threads"] != r["decode_threads"] or m["kernel_act_q8"] != bool(r["act_q8"]):
        print("Skipped requested configuration because the loaded kernel did not enable it", file=sys.stderr)
        continue
    e = r.get("env") or {}
    print(f"| {r['arch']} | {r['quant']} | {r['decode_threads']} | {r['act_q8']} | {m['load_s']} | {m['rss_after_load_mb']} | {m['rss_peak_mb']} | "
          f"{m['prefill_tokens_per_s']} | {m['first_token_s']} | {m['decode_tokens_per_s']} | {e.get('temp_start_c')}/{e.get('temp_max_c')} | "
          f"{e.get('mem_available_min_mb')} | {e.get('swap_used_max_mb')} | {e.get('pages_swapped_in')}/{e.get('pages_swapped_out')} | "
          f"{','.join(e.get('throttled') or [])} |")
PY
tar -czf "$WORK.tar.gz" -C "$(dirname "$WORK")" "$(basename "$WORK")"
log "done: $WORK.tar.gz (numbers and the device model only)"
