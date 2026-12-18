#!/usr/bin/env bash
# Measure INT8 vs INT4 runtime files ON the Raspberry Pi (read-only for the service).
#
#   bash deploy/pi/measure_pi.sh OUT_DIR file1.npz [file2.npz ...]
#   REF=/path/fp32.npz bash deploy/pi/measure_pi.sh OUT_DIR int8.npz int4.npz   # + agreement with fp32
#
# What it does: builds the native kernel into a temporary directory (the service's own
# kernel is not touched), then measures each file in its own process with one thread:
# RSS after load, peak RSS, prompt and decode speed, and (with REF) top-1 agreement.
# It does not stop, restart or reconfigure hgaim-v11, installs nothing, and needs no
# PyTorch: python3-numpy, python3-sentencepiece and gcc (already used by the installer).
# It refuses to start a measurement when MemAvailable is below the file size + 200 MB,
# so a running service is never pushed into swap or the OOM killer.
set -euo pipefail
OUT=${1:?usage: measure_pi.sh OUT_DIR file.npz [...]}
shift
[ "$#" -ge 1 ] || { echo "no .npz given" >&2; exit 2; }
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$OUT"
KDIR=$(mktemp -d)
trap 'rm -rf "$KDIR" "$OUT/.one"' EXIT
export HGAI_KERNEL_DIR=$KDIR OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

{
  echo "{"
  echo "\"model\": \"$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || uname -m)\","
  echo "\"machine\": \"$(uname -m)\", \"kernel\": \"$(uname -r)\","
  echo "\"mem_total_kb\": $(awk '/MemTotal/{print $2}' /proc/meminfo), \"mem_available_kb\": $(awk '/MemAvailable/{print $2}' /proc/meminfo),"
  echo "\"throttled\": \"$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2 || echo unknown)\","
  echo "\"temp\": \"$(vcgencmd measure_temp 2>/dev/null | cut -d= -f2 || echo unknown)\","
  echo "\"service_active\": \"$(systemctl is-active hgaim-v11 2>/dev/null || echo unknown)\""
  echo "}"
} > "$OUT/device.json"
cat "$OUT/device.json"

python3 "$ROOT/run_hgai11.py" build-kernel | tee "$OUT/kernel.json"

for f in "$@"; do
  need_kb=$(( $(stat -c %s "$f") / 1024 + 200 * 1024 ))
  avail_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  if [ "$avail_kb" -lt "$need_kb" ]; then
    echo "skip $f: MemAvailable ${avail_kb} kB < ${need_kb} kB needed" | tee -a "$OUT/skipped.txt"
    continue
  fi
  name=$(basename "$f" .npz)
  rm -rf "$OUT/.one"; mkdir -p "$OUT/.one"; ln -s "$(readlink -f "$f")" "$OUT/.one/$name.npz"
  # decode on 1 core (the current service setting) and on 3 cores (HGAI_DECODE_THREADS=3)
  for dt in 1 3; do
    HGAI_DECODE_THREADS=$dt python3 "$ROOT/scripts/arch_study_v12.py" --measure-dir "$OUT/.one" --prompt-tokens 128 \
      --new-tokens 32 --threads "$dt" --out "$OUT/runtime_${name}_decode${dt}.json" | tail -1
  done
  # integer decode (int8 activations, HGAI_ACT_Q8=1), one core: speed here, agreement below
  HGAI_ACT_Q8=1 python3 "$ROOT/scripts/arch_study_v12.py" --measure-dir "$OUT/.one" --prompt-tokens 128 \
    --new-tokens 32 --threads 1 --out "$OUT/runtime_${name}_actq8.json" | tail -1
done
if [ -n "${REF:-}" ]; then
  avail_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  need_kb=$(( ($(stat -c %s "$REF") + $(stat -c %s "$1")) / 1024 + 200 * 1024 ))
  if [ "$avail_kb" -ge "$need_kb" ]; then
    python3 "$ROOT/scripts/quant_study.py" --ref "$REF" "$@" --new-tokens 16 --out "$OUT/quant.json" | tail -3
    python3 "$ROOT/scripts/quant_study.py" --ref "$REF" "$@" --new-tokens 16 --act-q8 --out "$OUT/quant_actq8.json" | tail -3
  else
    echo "skip agreement: MemAvailable ${avail_kb} kB < ${need_kb} kB" | tee -a "$OUT/skipped.txt"
  fi
fi
echo "results in $OUT (send device.json, runtime_*.json, quant.json and quant_actq8.json)"
echo "Add HGAI_DECODE_THREADS=3 to /etc/hgaim-v11.conf (read by the service as EnvironmentFile) only if runtime_*_decode3 is faster here."
echo "HGAI_ACT_Q8=1 changes the numbers slightly: use it only if runtime_*_actq8 is faster AND quant_actq8.json agreement stays close to quant.json."
