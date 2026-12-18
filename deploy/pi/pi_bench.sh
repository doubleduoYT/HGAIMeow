#!/usr/bin/env bash
# Raspberry Pi runtime benchmark (read-only for the running service).
#
#   bash deploy/pi/pi_bench.sh [MODEL.npz]        # default: the model hgaim-v11 is serving
#   PROBE_URL=http://127.0.0.1:3000/ bash deploy/pi/pi_bench.sh   # also time a local web page
#   THREADS=1,2,3,4 ACT=0,1 bash deploy/pi/pi_bench.sh            # what is measured (defaults)
#
# Measures the INT8 model and an INT4 copy made from it with numpy (no PyTorch), on 1-4 decode
# threads with the float kernel (current service) and the integer kernel (HGAI_ACT_Q8), and how
# much CPU and scheduling delay another process loses meanwhile. Then top-1 agreement of INT4 and
# integer decode against the current INT8 float output. Results: one directory and one .tar.gz.
#
# What it does NOT do: stop, restart or reconfigure hgaim-v11 or any other service, install
# packages, need sudo, or write outside its own work directory (under /tmp unless WORK is set).
# Safety: the benchmark runs at nice 10 / idle I/O priority; each configuration starts only with
# MemAvailable above model size + 200 MB; it waits for the SoC to cool below 78 C (skips if not);
# the whole run is limited to 45 minutes. Ctrl-C stops it; nothing needs cleaning up afterwards
# except the work directory.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
WORK=${WORK:-/tmp/hgaim-bench-$(date +%Y%m%d-%H%M%S)}
THREADS=${THREADS:-1,2,3,4}
ACT=${ACT:-0,1}
LIMIT=${LIMIT:-2700}
mkdir -p "$WORK"
log() { echo "[pi_bench] $*"; }

for c in python3 gcc; do command -v "$c" >/dev/null || { log "missing $c (the installer already needs python3-numpy, python3-sentencepiece, gcc)"; exit 2; }; done
python3 -c "import numpy" 2>/dev/null || { log "python3-numpy missing"; exit 2; }

MODEL=${1:-}
if [ -z "$MODEL" ]; then
  MODEL=$(systemctl show -p ExecStart --value hgaim-v11 2>/dev/null | tr ' ' '\n' | grep -A1 -- '--checkpoint' | tail -1 || true)
  [ -f "$MODEL" ] || MODEL=$(readlink -f /opt/hgaim-v11/models/current.npz 2>/dev/null || true)
  [ -f "$MODEL" ] || MODEL=$(ls -t /opt/hgaim*/**/hgai11_int8.npz /opt/hgaim*/hgai11_int8.npz 2>/dev/null | head -1 || true)
fi
[ -f "$MODEL" ] || { log "no model found; pass the .npz path as the first argument"; exit 2; }
log "model: $MODEL"

free_mb=$(df -Pm "$WORK" | awk 'NR==2{print $4}')
[ "$free_mb" -ge 200 ] || { log "need 200 MB free in $WORK (have $free_mb MB)"; exit 2; }
load1=$(cut -d' ' -f1 /proc/loadavg)
log "load average now: $load1; MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB; service: $(systemctl is-active hgaim-v11 2>/dev/null || echo unknown)"

export HGAI_KERNEL_DIR="$WORK/kernel" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HGAI_KERNEL_DIR"
RUN=(timeout "$LIMIT" nice -n 10 ionice -c 3)
command -v ionice >/dev/null || RUN=(timeout "$LIMIT" nice -n 10)

{
  echo "{\"model\": \"$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || uname -m)\", \"machine\": \"$(uname -m)\","
  echo " \"kernel\": \"$(uname -r)\", \"os\": \"$(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-?}")\","
  echo " \"cpu\": \"$(awk -F: '/CPU part/{print $2; exit}' /proc/cpuinfo | tr -d ' ')\", \"governor\": \"$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo ?)\","
  echo " \"max_khz\": \"$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null || echo ?)\","
  echo " \"throttled\": \"$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2 || echo ?)\", \"code\": \"$(cat "$ROOT/.bench_commit" 2>/dev/null || echo local)\","
  echo " \"model_file\": \"$(basename "$MODEL")\", \"service_active\": \"$(systemctl is-active hgaim-v11 2>/dev/null || echo unknown)\"}"
} > "$WORK/device.json"
cat "$WORK/device.json"

log "building the kernel into $HGAI_KERNEL_DIR (the service's own kernel is not touched)"
"${RUN[@]}" python3 "$ROOT/run_hgai11.py" build-kernel | tee "$WORK/kernel.json"

log "making an INT4 copy with numpy"
"${RUN[@]}" python3 "$ROOT/run_hgai11.py" requant-int4 --src "$MODEL" --out "$WORK/model_int4.npz" | tee "$WORK/requant.json"

log "speed, memory and effect on other processes (threads $THREADS, kernels $ACT)"
"${RUN[@]}" python3 "$ROOT/scripts/pi_bench.py" --out "$WORK/bench.json" --threads "$THREADS" --act "$ACT" \
  ${PROBE_URL:+--probe-url "$PROBE_URL"} "$MODEL" "$WORK/model_int4.npz" | tee "$WORK/bench.txt"

log "agreement with the current INT8 float output"
"${RUN[@]}" python3 "$ROOT/scripts/quant_study.py" --ref "$MODEL" "$WORK/model_int4.npz" --new-tokens 16 --out "$WORK/agree_float.json" | tail -2
"${RUN[@]}" python3 "$ROOT/scripts/quant_study.py" --ref "$MODEL" "$MODEL" "$WORK/model_int4.npz" --new-tokens 16 --act-q8 --out "$WORK/agree_integer.json" | tail -3

rm -f "$WORK/model_int4.npz"
rm -rf "$HGAI_KERNEL_DIR"
tar -czf "$WORK.tar.gz" -C "$(dirname "$WORK")" "$(basename "$WORK")"
log "done: $WORK.tar.gz (contains no conversations, no keys, only numbers and the device model)"
log "nothing was changed for the service; to try a setting later, it goes into /etc/hgaim-v11.conf (HGAI_DECODE_THREADS, HGAI_ACT_Q8) after review"
