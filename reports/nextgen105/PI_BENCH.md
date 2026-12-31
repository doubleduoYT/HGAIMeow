# 105M (E-gqa7-896x10) on the Raspberry Pi 3B: how the runtime is measured

The 105M model is a separate track. Nothing here changes the 26.45M service (REL12A with RT2) or its
automatic update.

## Two measurements, kept apart

1. **Runtime only (now).** Random weights with the exact tensor layout of a trained export
   (`scripts/make_random_npz.py`).
   - Measured: memory, start time, prefill and decode speed, SoC temperature, swap.
   - Not measured: quality. Random weights say nothing about replies.
2. **Quality (after pretraining and SFT).** The trained checkpoint, with the same scorer and sets as the 26M
   models. Until then no quality number exists for the 105M model.

## Running it on the Pi, isolated from the services

One command from your PC: it logs in over SSH, makes a temporary sparse checkout (about 7 MB: `deploy/pi`,
`scripts`, `hgai11`, `hgai12` and the top-level files), runs INT8 and INT4 for the 105M and 26M shapes, prints the
table, keeps the result archive in `/tmp`, and removes the checkout. Replace `PI_USER@PI_HOST` (for example
`doubleduo@raspberrypi.local`).

```bash
ssh -t PI_USER@PI_HOST 'set -e; D=$(mktemp -d /tmp/hgaim-bench-src.XXXXXX); trap "rm -rf \"$D\"" EXIT; git clone -q --depth 1 --filter=blob:none --sparse -b ccr-f27b1a57-lk8ug6 https://github.com/doubleduoYT/HGAIMeow.git "$D" && cd "$D" && git sparse-checkout set deploy/pi scripts hgai11 hgai12 && echo "commit $(git rev-parse --short HEAD)" && ARCHS="E-gqa7-896x10 v11-pi-26M" QUANTS="int8 int4" THREADS=1,3 ACT=0,1 bash deploy/pi/pi_bench_100m.sh; ls -1t /tmp/hgaim-bench100m-*.tar.gz 2>/dev/null | head -1'
```

To copy the result archive back to the PC afterwards:

```bash
scp "PI_USER@PI_HOST:$(ssh PI_USER@PI_HOST 'ls -1t /tmp/hgaim-bench100m-*.tar.gz | head -1')" .
```

- It needs `git`, `python3`, `python3-numpy` and `gcc` on the Pi (all present for the HGAIM service). It checks for
  them and stops if one is missing; it installs nothing.
- To measure swapping as well (the service may be slower for a few minutes), put `SWAP_TEST=1` before `ARCHS=`.
- The same steps without SSH, on the Pi itself: run the part between the quotes.

What the script does and does not do:
- **No root needed.** No `sudo`. It never stops, restarts or reconfigures `hgaim.service` or any other service,
  and it aborts if `hgaim.service` stops being active.
- **CPU and I/O.** It runs on cores 1–3 only (`taskset`), so core 0 is left to the service. It uses `nice 10`
  and idle I/O priority.
- **Heat.** It waits while the SoC is above 78 °C.
- **Memory.**
  - A configuration starts only when MemAvailable covers its expected peak RSS plus 64 MB kept for the system.
    Expected peak RSS: E-gqa7 INT8 160 MB, INT4 130 MB; 26M INT8 80 MB, INT4 70 MB.
  - A 1-second sampler stops that measurement alone if MemAvailable drops below 64 MB.
  - A configuration that does not fit is written to the table as `skipped`, with the memory it lacked. That
    is a result too. With about 209 MB available while the services run, E-gqa7 INT8 (needs 224 MB) is
    expected to be skipped and INT4 (194 MB) to run.
- **Swap test (opt-in).** `SWAP_TEST=1` starts configurations that do not fit, to measure what swapping
  costs, with the stop guard at 32 MB. Run it only when a slower service for a few minutes is acceptable.
- **Files.** Everything goes to `/tmp/hgaim-bench100m-*`. The random npz files are deleted after each shape.
  The only output is a small tar.gz of numbers and the device model.

Each row of the result table gives:
- start (load) seconds;
- RSS after load and peak RSS;
- prefill tokens/s and first-token seconds;
- decode tokens/s;
- SoC temperature at start and maximum;
- minimum MemAvailable;
- swap used (maximum) and pages swapped in/out;
- the throttling flags.

## x86 dry run of the same script (not a Pi; checks the script and the memory model)

3 decode threads, INT8 activations, 32-token prompt:

| shape | quant | RSS after load MB | peak RSS MB | prefill tok/s | decode tok/s |
|---|---|---|---|---|---|
| 26M | INT4 | 62.4 | 66.5 | 896 | 135 |
| E-gqa7 105M | INT4 | 118.6 | 125.3 | 215 | 47 |
| E-gqa7 105M | INT8 | 146 | 153 | 224 | 91 |

On the x86 runner the 105M model decodes 3–4 times slower than the 26M one. The Pi's own numbers replace these
once the script has run there.

## First Raspberry Pi 3B measurement (owner, 2026-12-31, `hgaim-bench100m-20261231-172058.tar.gz`)

**Raw files:** `reports/nextgen105/raw/20261231-172058/`. These are `results.jsonl`, `device.json`, `kernel.json`
and the per-second samples. The tables below are computed from those files.

**Device and conditions:**
- Raspberry Pi 3 Model B Rev 1.2, aarch64, Debian 13 (trixie), 856 MB RAM.
- Code `dd6f950`. The NEON kernel was built with `-mcpu=native`.
- `hgaim.service` stayed active. The bench ran on cores 1–3.
- **Power.** `get_throttled` was `0x50005` in every sample: under-voltage now, throttled now, and both have
  occurred. The owner's separate check showed the ARM clock at **600 MHz**.
- **Governor.** The script recorded `ondemand` at the start; the owner switched it to `performance` during the
  run.
- **Temperature.** 48–55 °C, so the throttling was caused by the supply, not by heat.
- **Memory.** About **1 GB of swap was already in use** before the first measurement (1,078 MB). MemAvailable
  stayed between 115 and 213 MB.
- Random weights: speed and memory only.

| model | weights | decode threads | int8 activations | load s | swap in / out during load MB | peak RSS MB | prefill tok/s | first token s (128-token prompt) | decode tok/s |
|---|---|---|---|---|---|---|---|---|---|
| 105M | INT8 | 1 | off | 11.5 | 22 / 0 | 144.5 | 4.2 | 53.8 | 1.75 |
| 105M | INT8 | 1 | on | 159.3 | 233 / 175 | 139.9 | 2.0 | 66.7 | 1.52 |
| 105M | INT8 | 3 | off | 175.8 | 215 / 187 | 141.2 | 4.4 | 29.1 | **4.15** |
| 105M | INT8 | 3 | on | 174.3 | 203 / 182 | 140.0 | 4.4 | 29.2 | 3.88 |
| 105M | INT4 | 1 | off | 6.9 | 17 / 24 | 116.6 | 4.2 | 30.3 | 1.44 |
| 105M | INT4 | 1 | on | 70.1 | 92 / 77 | 116.4 | 4.4 | 29.4 | 2.91 |
| 105M | INT4 | 3 | off | 42.1 | 84 / 44 | 116.5 | 4.3 | 29.9 | 2.11 |
| 105M | INT4 | 3 | on | 26.6 | 68 / 48 | 116.7 | 4.3 | 29.5 | 3.26 |
| 26M | INT8 | 1 | off | 1.6 | 0 / 0 | 68.1 | 20.6 | 6.2 | 5.74 |
| 26M | INT8 | 1 | on | 1.6 | 0 / 0 | 68.0 | 20.7 | 6.2 | 7.37 |
| 26M | INT8 | 3 | off | 1.6 | 0 / 0 | 68.0 | 20.5 | 6.3 | **7.68** |
| 26M | INT8 | 3 | on | 1.7 | 0 / 0 | 68.1 | 19.6 | 6.6 | 7.25 |
| 26M | INT4 | 1 | off | 1.6 | 0 / 0 | 63.0 | 19.6 | 6.6 | 4.52 |
| 26M | INT4 | 1 | on | 1.6 | 1 / 0 | 63.0 | 20.0 | 6.4 | 7.44 |
| 26M | INT4 | 3 | off | 1.4 | 0 / 0 | 63.0 | 20.7 | 6.2 | 6.51 |
| 26M | INT4 | 3 | on | 1.5 | 0 / 0 | 63.0 | 20.7 | 6.2 | **8.45** |

"Swap during load" is the change in `pswpin`/`pswpout` from the start of each sample file to the end of the load,
in 4 KB pages converted to MB.

### What the raw data shows

1. **Load time is swap traffic, not computation.**
   - The same 102 MB INT8 file loaded in 11.5 s once and in 159–176 s three times.
   - The slow loads moved 200–230 MB in and 175–190 MB out of swap. The 11.5 s load moved 22 MB.
   - The 26M model, which fits beside the services, always loaded in 1.4–1.7 s with no swap traffic.
   - At about 2–3 MB/s of SD-card swap, 400 MB of traffic is the 160 seconds.
   - Cause: the old loader copies all weights into anonymous memory (about 131 MB) while only 115–150 MB is
     available. The kernel therefore swaps out the services' pages (already 1 GB in swap) and reads them back.
2. **Prefill ran on one thread in every configuration.**
   - 105M: 4.2–4.4 tok/s whatever the thread count.
   - 26M: 19.6–20.7 tok/s whatever the thread count.
   - That puts 29 s (105M) and 6.2 s (26M) before the first token of a 128-token prompt.
3. **Decode threads help.**
   - 105M INT8: 1.75 → 4.15 tok/s with 3 threads (×2.4).
   - 26M INT8: 5.74 → 7.68 tok/s.
4. **The best int8-activation setting depends on the weights.**
   - INT8 weights: on is slower at 3 threads (4.15 → 3.88). At 1 thread it was also slower, but that run had the
     worst swap.
   - INT4 weights: on is faster (105M 2.11 → 3.26; 26M 6.51 → 8.45). It skips the 4-bit to float conversion.
   - **The best 105M setting is INT8, 3 threads, activations off: 4.15 tok/s.** It is the default now.
   - **The fastest 26M setting is INT4, 3 threads, activations on: 8.45 tok/s.** That is 10% above INT8 at 3
     threads.
5. **105M decode was still disturbed by swap after loading.** Over a whole 105M run, 50–80k pages were swapped
   in, against 0.3–2k for 26M. Part of the 105M decode speed was lost to the same memory pressure.
6. **Not measured:** the real ARM clock per row. This script version did not record it; the new one does. The
   600 MHz figure comes from the owner's separate check.

### Changes made after this run

| change | where | effect measured off the Pi (x86, 1 core per thread) |
|---|---|---|
| **105M default: INT8, decode 3 threads, int8 activations off** | `hgai12/npmodel.py` (`NumpyLM12.default_decode_threads = 3`; `HGAI_DECODE_THREADS` and `HGAI_ACT_Q8` still override) | the configuration that was fastest on the Pi |
| **Prompt processing on the decode thread pool** | `hgai11/native/q8kern.c` (`q8_matmul_rows4_mt`, `q4_matmul_rows4_mt`) and `hgai11/q8native.py`; `HGAI_PREFILL_THREADS=1` turns it off | 105M prefill 172 → 365 tok/s; a 2688×896 layer at 128 tokens 18.3 → 6.6 ms; bit-identical to one thread (each row is computed by one thread) |
| **NEON prefill micro-kernel: 4 rows × 2 tokens** | `dot4x2` in `q8kern.c` | every widened weight is loaded once per two tokens, and every activation once per four rows; checked on Cortex-A53 code under qemu (`q8kern_test.c`, 3-thread case included) |
| **Weights mapped from the npz** (`HGAI_WEIGHTS_MMAP=1`) | `hgai11/npmodel.py` (`NpzMap`) | 105M INT8: anonymous memory after load 131 → 30 MB, the rest is clean file pages that the kernel drops instead of swapping; load 0.14 → 0.04 s; same tokens (tested) |
| **Prefix KV cache for 105M** | `hgai12/npmodel.py` (it was off) | 10 KB per token with 2 KV heads: 384 tokens ≈ 4 MB; the system prompt and earlier turns are not processed again; same tokens (tested) |
| **Bench: real clock, voltage, decoded throttle flags, mmap on/off** | `deploy/pi/pi_bench_100m.sh` | each row gives the ARM MHz (min/median from `vcgencmd measure_clock arm`), and the table warns when under-voltage or throttling occurred; `MMAP=0,1` compares the loaders; the fresh npz is synced before it is loaded |

**26M checks:**
- **3 threads.** The thread pool and threaded prefill are the same code for 26M; the bench measures it with
  `THREADS=1,3`.
- **Int8 activations (REL12A, 480 decode positions in 8 languages, step by step against float activations):**
  - top-1 agreement **0.983**;
  - mean KL 0.0002.

  The quality cost is small. Whether the service should use them depends on the Pi's speed at a normal clock.
  The service is not changed.

### The 60-second limit and long context on 105M

At the measured rates (600 MHz, prefill on one thread):

| request | prefill | 128-token reply | total |
|---|---|---|---|
| 128-token prompt, nothing cached (measured) | 29.1 s | ~31 s | ~60 s, at the limit |
| 192-token prompt, nothing cached | ~44 s | ~31 s | ~75 s, over 60 s |
| 320-token prompt, nothing cached | ~73 s | ~31 s | ~104 s, over 60 s |
| next turn, ~40 new tokens, earlier ones cached | ~9 s | ~31 s | ~40 s |

**What changes this:**
- the threaded prefill (about 2–2.5× on 3 cores);
- the prefix cache for 105M (follow-up turns process only their new tokens);
- the RT2.2 prefill cap, which shortens the prompt when its uncached part would take longer than the limit the
  server measures on the device;
- a normal clock (about 2× on compute).

**Proposed limits for a 105M service, to confirm at a normal clock:**
- prompt window 256;
- reply reserve 96;
- `--max-new-tokens 128`;
- `--prefill-seconds 20`;
- the long-conversation health probe (first token ≤ 30 s).

Above 60 s, the request is cut by its deadline and the user gets a partial reply. Nothing is deployed for 105M.

### Next measurement: mmap × prompt threads, kernel equality, repeats (correct power supply)

**Lead candidate:** 105M INT8, decode 3 threads, int8 activations off. It is confirmed only by repeated
measurements at a normal clock (command A).

**Command A (lead candidate, 3 repeats; about 40–60 min):**

```bash
ssh -t PI_USER@PI_HOST 'set -e; vcgencmd get_throttled; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor; D=$(mktemp -d /tmp/hgaim-bench-src.XXXXXX); trap "rm -rf \"$D\"" EXIT; git clone -q --depth 1 --filter=blob:none --sparse -b ccr-f27b1a57-lk8ug6 https://github.com/doubleduoYT/HGAIMeow.git "$D" && cd "$D" && git sparse-checkout set deploy/pi scripts hgai11 hgai12 && ARCHS="E-gqa7-896x10 v11-pi-26M" QUANTS=int8 THREADS=3 ACT=0 MMAP=0,1 PREFILL=1,mt REPEAT=3 bash deploy/pi/pi_bench_100m.sh; ls -1t /tmp/hgaim-bench100m-*.tar.gz | head -1'
```

**Command B (the whole matrix once, for INT4 and 1 thread as well):** the same, with
`QUANTS="int8 int4" THREADS=1,3 ACT=0,1 MMAP=0,1 PREFILL=1,mt REPEAT=1`.

**Recorded per row** (`results.jsonl`, the table and the sample files):

| what | how |
|---|---|
| real CPU clock | `vcgencmd measure_clock arm` sampled every second: min / median / max |
| governor | `scaling_governor` at the start of each row (and in `device.json`) |
| throttling | `vcgencmd get_throttled`, decoded flags; a warning line when under-voltage or a cap occurred |
| swap I/O | `pswpin` / `pswpout` moved during the row, swap in use at start and max, the process's `VmSwap` |
| memory | RSS after load and peak, anon / file split, **PSS** (anon / file) from `/proc/self/smaps_rollup` |
| speed | load s, prompt tok/s (path and threads), **first-token latency**, decode tok/s |
| repeats | `REPEAT=N`: each row carries `rep`; a second table gives the median and range per configuration |

**Output equality (`kernel_check.jsonl`, `KERNEL_CHECK=1` by default).** Before the matrix, the script runs
greedy decoding on the same models and prompt with:
- the previous kernel (`deploy/pi/ref/q8kern_24e108a.c`, before threaded prefill and the 2-row NEON dot);
- the current kernel, with the prompt on 1 thread and on 3 threads (forced through the native path).

It compares the generated tokens and their log-probability with the previous kernel's single-thread run, for:
- the deployed 26M model (real weights);
- each random-weight shape.

`equal: false` anywhere prints a warning under the table.

**Checked off the Pi (x86, 2026-12-31):** all equal. That covers:
- the deployed 26M;
- random 26M and 105M, INT8 and INT4;
- old 1/3 threads, new 1/3 threads, threaded prefill.

The 2-row NEON dot exists only on ARM, so the Pi run is the check that counts.

**Decision rule for the 105M defaults:**
- **mmap:** kept if load time and first-token latency are no worse in the median of 3, and PSS anon is lower.
- **threaded prefill:** kept if first-token latency improves in the median of 3, and `kernel_check` is equal.
- **The service is not changed by this run.**

**Before the run:**
- `get_throttled` should print `throttled=0x0`. If it does not, the table says so in its last column and in a
  warning line.
- Swap already in use is recorded at the start of each row. With about 1 GB swapped out before the first run,
  load times mostly measure swap traffic. A reboot before the bench, or at least the swap figure in
  `device.json`, keeps the runs comparable.

**Not approved by this run:** any 105M deployment. Quality needs trained weights (the 250M-token milestone and
its SFT comparison), and speed needs a run at a normal clock.
