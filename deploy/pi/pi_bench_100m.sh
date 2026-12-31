#!/usr/bin/env bash
# Raspberry Pi 3B: memory and speed of the Track B ~100M GQA model as INT8 and INT4
# (separate research track; nothing here touches the 26.45M service).
#
#   bash deploy/pi/pi_bench_100m.sh [TOKENIZER_SOURCE.npz]
#   ARCHS="C-gqa5-640x16 E-gqa7-896x10" THREADS=1,3 ACT=0,1 MMAP=0,1 bash deploy/pi/pi_bench_100m.sh
#   # the lead candidate, repeated: 105M INT8, 3 threads, integer activations off, mmap x prefill threads
#   ARCHS=E-gqa7-896x10 QUANTS=int8 THREADS=3 ACT=0 MMAP=0,1 PREFILL=1,mt REPEAT=3 bash deploy/pi/pi_bench_100m.sh
#
# Output equality (KERNEL_CHECK=1, default): before the matrix, the deployed 26M model and each random-weight
# shape are run greedily with the previous kernel (deploy/pi/ref/q8kern_24e108a.c: before threaded prefill and
# the 2-row NEON dot) and the current one, single- and multi-threaded prefill; the generated tokens and their
# log-probability are compared (kernel_check.jsonl, "equal" per model). The check fixes the prompt path to the
# native kernel (HGAI_PREFILL_KERNEL=native) so the threaded prefill is what is compared. Greedy decoding throughout.
#
# Each row also records the CPU governor, the process's PSS (shared pages divided among users,
# /proc/self/smaps_rollup), VmSwap and the swap pages moved while it ran; REPEAT runs every configuration
# N times (rows carry "rep") and the table gives the median and range over the repeats.
#
# Every row records the real ARM clock (vcgencmd measure_clock arm, else scaling_cur_freq) sampled each
# second, the core voltage and the decoded throttling flags: an under-voltage run (0x50005: under-voltage
# and throttling now) is marked in the table, so numbers from a weak power supply are not mistaken for the board's.
#
# Random weights with the exact layout of a trained export (scripts/make_random_npz.py, numpy only,
# no PyTorch): RSS and tokens/s are those of a trained model of the same shape; quality is not measured.
# The 26.45M shape (v11-pi-26M) is measured the same way as the on-device reference.
#
# Safety: no sudo, no service is stopped, restarted or reconfigured; nice 10 / idle I/O; cores 1-3 only;
# a configuration starts only when MemAvailable covers its expected peak RSS plus MIN_AVAIL (64 MB kept for the
# service and the system), and is stopped (only it) if MemAvailable falls below MIN_AVAIL while it runs;
# a configuration that does not fit is recorded as skipped with the memory it lacked (itself a result);
# SWAP_TEST=1 (opt-in) lets it start anyway to measure swapping, with the stop guard at 32 MB;
# each process is limited to 60 minutes; files go to $WORK only and the npz files are deleted at the end.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
WORK=${WORK:-/tmp/hgaim-bench100m-$(date +%Y%m%d-%H%M%S)}
ARCHS=${ARCHS:-"E-gqa7-896x10 v11-pi-26M"}
QUANTS=${QUANTS:-"int8 int4"}
THREADS=${THREADS:-1,3}
ACT=${ACT:-0,1}
MMAP=${MMAP:-0,1}   # 1: weights mapped from the npz file (HGAI_WEIGHTS_MMAP=1), 0: read into memory (the old loader)
PREFILL=${PREFILL:-mt}   # mt: prompt on the decode threads (current default); 1: prompt on one thread (HGAI_PREFILL_THREADS=1)
REPEAT=${REPEAT:-1}
KERNEL_CHECK=${KERNEL_CHECK:-1}
LIMIT=${LIMIT:-3600}
SWAP_TEST=${SWAP_TEST:-0}
MIN_AVAIL=${MIN_AVAIL:-$([ "$SWAP_TEST" = 1 ] && echo 32 || echo 64)}   # MB of MemAvailable kept for the service and the system
# expected peak RSS (MB) per shape and quantization: x86 dry run of this script (random weights, same layout)
need_mb() { case "$1.$2" in E-gqa7-896x10.int8) echo 160;; E-gqa7-896x10.int4) echo 130;; v11-pi-26M.int8) echo 80;;
            v11-pi-26M.int4) echo 70;; *) echo 200;; esac; }
skip() { log "skip $1 $2 t$3 act$4: $5"; echo "{\"arch\": \"$1\", \"quant\": \"$2\", \"decode_threads\": $3, \"act_q8\": $4, \"skipped\": \"$5\"}" >> "$WORK/results.jsonl"; }
governor() { cat /sys/devices/system/cpu/cpu1/cpufreq/scaling_governor 2>/dev/null || echo "?"; }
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
# Real ARM clock in MHz: the firmware's measurement (what the core runs at, throttling included), else the kernel's.
arm_mhz() {
  local hz
  hz=$(vcgencmd measure_clock arm 2>/dev/null | cut -d= -f2 || true)
  if [ -n "$hz" ] && [ "$hz" -gt 0 ] 2>/dev/null; then echo $(( hz / 1000000 )); return; fi
  echo $(( $(cat /sys/devices/system/cpu/cpu1/cpufreq/scaling_cur_freq 2>/dev/null || echo 0) / 1000 ))
}
RUN=(timeout --foreground "$LIMIT" nice -n 10)
command -v ionice >/dev/null && RUN+=(ionice -c 3)
command -v taskset >/dev/null && RUN+=(taskset -c "$CPUS")
{
  echo "{\"model\": \"$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || uname -m)\", \"machine\": \"$(uname -m)\","
  echo " \"os\": \"$(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-?}")\", \"mem_total_mb\": $(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo),"
  echo " \"governor\": \"$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo ?)\","
  echo " \"throttled\": \"$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2 || echo ?)\","
  echo " \"arm_mhz_now\": \"$(arm_mhz)\", \"arm_mhz_max\": \"$(( $(cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq 2>/dev/null || echo 0) / 1000 ))\","
  echo " \"core_volts\": \"$(vcgencmd measure_volts core 2>/dev/null | cut -d= -f2 || echo ?)\", \"swap_total_mb\": $(awk '/SwapTotal/{print int($2/1024)}' /proc/meminfo),"
  echo " \"service\": \"$SERVICE\", \"service_active\": \"$SVC_BEFORE\", \"cpus\": \"$CPUS\", \"weights\": \"random (memory and speed only, not quality)\", \"code\": \"$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo local)\"}"
} > "$WORK/device.json"
cat "$WORK/device.json"
"${RUN[@]}" python3 "$ROOT/run_hgai11.py" build-kernel | tee "$WORK/kernel.json"
OLD_SRC="$ROOT/deploy/pi/ref/q8kern_24e108a.c"
if [ "$KERNEL_CHECK" = 1 ] && [ -f "$OLD_SRC" ]; then
  HGAI_KERNEL_SRC="$OLD_SRC" HGAI_KERNEL_DIR="$WORK/kernel_old" "${RUN[@]}" python3 "$ROOT/run_hgai11.py" build-kernel | tee "$WORK/kernel_old.json"
fi

cool() {
  local t
  for _ in $(seq 1 30); do
    t=$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo 0)
    [ "$t" -lt 78000 ] && return 0
    log "SoC $((t / 1000)) C: waiting to cool"; sleep 20
  done
  return 1
}

# Output equality: the same model and prompt, greedy, through the previous and the current kernel, with the
# prompt on one thread and on the decode threads. One line per run in kernel_check.jsonl; "equal" when the
# tokens and their log-probability match the previous kernel's single-threaded run.
kcheck() {
  local name=$1 npz=$2 ref="" line kern th pf
  for cfg in "old 1 1" "old 3 1" "new 1 1" "new 3 1" "new 3 mt"; do
    set -- $cfg; kern=$1; th=$2; pf=$3
    line=$( { [ "$kern" = old ] && export HGAI_KERNEL_SRC="$OLD_SRC" HGAI_KERNEL_DIR="$WORK/kernel_old"; true; } && \
      HGAI_PREFILL_KERNEL=native HGAI_PREFILL_THREADS=$([ "$pf" = 1 ] && echo 1 || echo "") HGAI_DECODE_THREADS=$th "${RUN[@]}" \
      python3 "$ROOT/scripts/arch_study_v12.py" --_measure "$npz" "$PROMPT" 16 1 auto 2>>"$WORK/err.txt" | tail -1 ) || line=""
    [ -n "$line" ] || { log "kernel check $name $cfg failed"; continue; }
    python3 - "$name" "$kern" "$th" "$pf" "$line" "$WORK/kernel_check.jsonl" <<'PY'
import json, sys
name, kern, th, pf, line, path = sys.argv[1:7]
m = json.loads(line)
rows = [json.loads(l) for l in open(path)] if __import__("os").path.exists(path) else []
ref = next((r for r in rows if r["model"] == name and r["kernel"] == "old" and r["threads"] == 1), None)
row = {"model": name, "kernel": kern, "threads": int(th), "prefill": pf, "kernel_used": m["kernel"],
       "prefill_threads": m["prefill_threads"], "prefill_kernel": m["prefill_kernel"], "tokens_sha": m["tokens_sha"],
       "logprob": m["logprobs_head"], "tokens_head": m["tokens_head"]}
if ref is not None:
    row["equal"] = ref["tokens_sha"] == m["tokens_sha"] and all(abs(a - b) <= 1e-3 * max(1, abs(a)) for a, b in zip(ref["logprob"], row["logprob"]))
print(json.dumps(row))
open(path, "a").write(json.dumps(row) + "\n")
PY
  done
}

: > "$WORK/results.jsonl"
: > "$WORK/kernel_check.jsonl"
if [ "$KERNEL_CHECK" = 1 ] && [ -f "$WORK/kernel_old.json" ]; then kcheck deployed-26M "$SRC"; fi
for arch in $ARCHS; do
  for q in $QUANTS; do
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    need=$(( $(need_mb "$arch" "$q") + MIN_AVAIL ))
    if [ "$avail" -lt "$need" ] && [ "$SWAP_TEST" != 1 ]; then
      skip "$arch" "$q" 0 0 "MemAvailable $avail MB < $need MB (expected peak RSS + $MIN_AVAIL MB kept): does not fit beside the running services"; continue; fi
    cool || { skip "$arch" "$q" 0 0 "SoC too hot"; continue; }
    npz="$WORK/$arch.$q.npz"
    "${RUN[@]}" python3 "$ROOT/scripts/make_random_npz.py" --arch "$arch" --quant "$q" --tokenizer-from "$SRC" --out "$npz" | tee -a "$WORK/files.jsonl"
    sync "$npz" 2>/dev/null || sync   # written just now: flush it so writeback does not run during the load
    if [ "$KERNEL_CHECK" = 1 ] && [ -f "$WORK/kernel_old.json" ]; then kcheck "$arch.$q" "$npz"; fi
    for rep in $(seq 1 "$REPEAT"); do
    for pf in ${PREFILL//,/ }; do
    for mm in ${MMAP//,/ }; do
    for th in ${THREADS//,/ }; do
      for act in ${ACT//,/ }; do
        if [ "$SVC_BEFORE" = active ] && ! systemctl is-active --quiet "$SERVICE"; then
          log "ABORT: $SERVICE stopped being active during the bench"; rm -f "$npz"; exit 3; fi
        avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
        if [ "$avail" -lt "$need" ] && [ "$SWAP_TEST" != 1 ]; then skip "$arch" "$q" "$th" "$act" "MemAvailable $avail MB < $need MB"; continue; fi
        cool || { skip "$arch" "$q" "$th" "$act" "SoC too hot"; continue; }
        log "$arch $q decode-threads $th act_q8 $act mmap $mm prefill $pf rep $rep"
        gov=$(governor)
        # Sampler (1 s): SoC temperature, MemAvailable, swap in use, pages swapped in/out, throttling. It stops the
        # measurement (never anything else) when MemAvailable falls below MIN_AVAIL MB, so the service keeps its memory.
        S="$WORK/sample.$arch.$q.t$th.a$act.m$mm.p$pf.r$rep.tsv"; : > "$S"
        HGAI_WEIGHTS_MMAP=$([ "$mm" = 1 ] && echo 1 || echo "") HGAI_PREFILL_THREADS=$([ "$pf" = 1 ] && echo 1 || echo "") \
        HGAI_DECODE_THREADS=$th HGAI_ACT_Q8=$([ "$act" = 1 ] && echo 1 || echo "") "${RUN[@]}" \
          python3 "$ROOT/scripts/arch_study_v12.py" --_measure "$npz" "$PROMPT" "$NEW" 1 auto >"$WORK/out.txt" 2>"$WORK/err.txt" &
        mp=$!
        while kill -0 "$mp" 2>/dev/null; do
          a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
          printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%s.%N)" "$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo 0)" "$a" \
            "$(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo)" \
            "$(awk '/^pswpin/{i=$2}/^pswpout/{o=$2}END{print i" "o}' /proc/vmstat)" \
            "$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2 || echo ?)" "$(arm_mhz)" >> "$S"
          if [ "$a" -lt "$MIN_AVAIL" ]; then log "MemAvailable $a MB < $MIN_AVAIL: stopping this measurement only"; kill "$mp" 2>/dev/null || true; fi
          sleep 1
        done
        wait "$mp" || { skip "$arch" "$q" "$th" "$act" "stopped or failed (MemAvailable guard $MIN_AVAIL MB, or error: $(tail -1 "$WORK/err.txt" | tr -d '"\\' | cut -c1-120))"; continue; }
        out=$(tail -1 "$WORK/out.txt")
        env=$(python3 - "$S" <<'PY'
import json, sys
rows = [l.split("\t") for l in open(sys.argv[1]) if l.strip()]
t = [int(r[1]) / 1000 for r in rows]; a = [int(r[2]) for r in rows]; sw = [int(r[3]) for r in rows]
io = [tuple(map(int, r[4].split())) for r in rows if len(r[4].split()) == 2]
mhz = sorted(int(r[6]) for r in rows if len(r) > 6 and r[6].strip().isdigit() and int(r[6]) > 0)
def flags(v):
    try: x = int(v, 16)
    except ValueError: return []
    names = {0: "under-voltage now", 1: "freq capped now", 2: "throttled now", 3: "soft temp limit now",
             16: "under-voltage occurred", 17: "freq cap occurred", 18: "throttling occurred", 19: "soft temp limit occurred"}
    return [n for b, n in names.items() if x >> b & 1]
print(json.dumps({"temp_start_c": t[0] if t else None, "temp_max_c": max(t) if t else None, "temp_end_c": t[-1] if t else None,
                  "mem_available_min_mb": min(a) if a else None, "swap_used_start_mb": sw[0] if sw else None,
                  "swap_used_max_mb": max(sw) if sw else None,
                  "pages_swapped_in": io[-1][0] - io[0][0] if len(io) > 1 else None,
                  "pages_swapped_out": io[-1][1] - io[0][1] if len(io) > 1 else None,
                  "throttled": sorted({r[5].strip() for r in rows}),
                  "throttled_flags": sorted({f for r in rows for f in flags(r[5].strip())}),
                  "arm_mhz_min": mhz[0] if mhz else None, "arm_mhz_median": mhz[len(mhz) // 2] if mhz else None,
                  "arm_mhz_max": mhz[-1] if mhz else None, "seconds": round(float(rows[-1][0]) - float(rows[0][0]), 1) if rows else None}))
PY
)
        echo "{\"arch\": \"$arch\", \"quant\": \"$q\", \"decode_threads\": $th, \"act_q8\": $act, \"mmap\": $mm, \"prefill\": \"$pf\", \"rep\": $rep, \"governor\": \"$gov\", \"env\": $env, \"m\": $out}" \
          | tee -a "$WORK/results.jsonl"
      done
    done
    done
    done
    done
    rm -f "$npz"
  done
done
rm -rf "$HGAI_KERNEL_DIR"
python3 - "$WORK/results.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print("| arch | quant | threads | int act | mmap | prefill | rep | governor | PSS MB (anon/file) | VmSwap MB | start s | RSS after load MB | peak RSS MB | anon/file MB | prefill tok/s (kernel, threads) |"
      " first token s | decode tok/s | ARM MHz min/median | temp start/max C | min MemAvailable MB | swap max MB | pages swapped in/out | throttled |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
low_power = False
for r in rows:
    if "skipped" in r:
        print(f"| {r['arch']} | {r['quant']} | {r['decode_threads'] or '-'} | {r['act_q8'] if r['decode_threads'] else '-'} | skipped: {r['skipped']} |")
        continue
    m = r["m"]
    if m["kernel_threads"] != r["decode_threads"] or m["kernel_act_q8"] != bool(r["act_q8"]):
        print("Skipped requested configuration because the loaded kernel did not enable it", file=sys.stderr)
        continue
    e = r.get("env") or {}
    fl = e.get("throttled_flags") or []
    low_power = low_power or any(f.startswith(("under-voltage", "freq cap", "throttl")) for f in fl)
    p = m.get("pss_end") or {}
    print(f"| {r['arch']} | {r['quant']} | {r['decode_threads']} | {r['act_q8']} | {r.get('mmap', 0)} | {r.get('prefill', 'mt')} | "
          f"{r.get('rep', 1)} | {r.get('governor', '?')} | {p.get('pss')} ({p.get('pss_anon')}/{p.get('pss_file')}) | {m.get('vm_swap_mb')} | {m['load_s']} | {m['rss_after_load_mb']} | "
          f"{m['rss_peak_mb']} | {m.get('rss_anon_mb')}/{m.get('rss_file_mb')} | "
          f"{m['prefill_tokens_per_s']} ({m.get('prefill_kernel')}, {m.get('prefill_threads')}) | {m['first_token_s']} | {m['decode_tokens_per_s']} | "
          f"{e.get('arm_mhz_min')}/{e.get('arm_mhz_median')} | {e.get('temp_start_c')}/{e.get('temp_max_c')} | "
          f"{e.get('mem_available_min_mb')} | {e.get('swap_used_max_mb')} | {e.get('pages_swapped_in')}/{e.get('pages_swapped_out')} | "
          f"{','.join(e.get('throttled') or [])} {'; '.join(fl)} |")
# Median and range over the repeats of each configuration.
import statistics
groups = {}
for r in rows:
    if "skipped" not in r:
        groups.setdefault((r["arch"], r["quant"], r["decode_threads"], r["act_q8"], r.get("mmap", 0), r.get("prefill", "mt")), []).append(r["m"])
if any(len(v) > 1 for v in groups.values()):
    print("\n| arch | quant | threads | int act | mmap | prefill | n | load s median (min-max) | first token s median (min-max) | decode tok/s median (min-max) | PSS MB median |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    def mr(v):
        v = [x for x in v if x is not None]
        return f"{statistics.median(v):.2f} ({min(v):.2f}-{max(v):.2f})" if v else "-"
    for k, ms in groups.items():
        pss = [(m.get("pss_end") or {}).get("pss") for m in ms]
        pss = [x for x in pss if x is not None]
        print(f"| {' | '.join(map(str, k))} | {len(ms)} | {mr([m['load_s'] for m in ms])} | {mr([m['first_token_s'] for m in ms])} | "
              f"{mr([m['decode_tokens_per_s'] for m in ms])} | {statistics.median(pss) if pss else '-'} |")
import os
kc = os.path.join(os.path.dirname(sys.argv[1]), "kernel_check.jsonl")
if os.path.exists(kc):
    ks = [json.loads(l) for l in open(kc) if l.strip()]
    print("\n| model | kernel | threads | prefill | prefill path | tokens sha | equal to previous kernel, 1 thread |")
    print("|---|---|---|---|---|---|---|")
    for k in ks:
        print(f"| {k['model']} | {k['kernel']} | {k['threads']} | {k['prefill']} | {k['prefill_kernel']} x{k['prefill_threads']} | {k['tokens_sha']} | {k.get('equal', 'reference')} |")
    if any(k.get("equal") is False for k in ks):
        print("\nWARNING: the current kernel's output differs from the previous kernel's (see kernel_check.jsonl).")
if low_power:
    print("\nWARNING: under-voltage or throttling during the run: these numbers are not the board's normal speed. "
          "Re-run with a 5.1 V / 2.5 A supply (vcgencmd get_throttled should print 0x0).")
PY
tar -czf "$WORK.tar.gz" -C "$(dirname "$WORK")" "$(basename "$WORK")"
log "done: $WORK.tar.gz (numbers and the device model only)"
