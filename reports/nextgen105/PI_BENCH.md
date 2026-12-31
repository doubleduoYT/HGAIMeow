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

## First Raspberry Pi 3B measurement (owner, 2026-12-31, archive `hgaim-bench100m-20261231-172058.tar.gz`)

**Source.** The owner's report of the run, from code `dd6f950`.
- The archive itself did not reach this repository's build environment. Once its `results.jsonl`,
  `device.json` and `sample.*.tsv` are added under `reports/nextgen105/raw/20261231-172058/`, the table below is
  regenerated from them and checked against the per-second samples.
- Until then, the numbers are the ones the owner reported, not re-read from the raw files.

**Device and conditions:**
- Raspberry Pi 3B Rev 1.2, ARM64, Debian 13, 856 MiB RAM.
- The HGAIM service and the other server services kept running.
- **Under-voltage.** `get_throttled` = `0x50005`, which means under-voltage now, throttled now, under-voltage
  occurred and throttling occurred. A separate check showed the real ARM clock at **600 MHz**, half the 3B's
  1.2 GHz.
- The governor was changed to `performance` during the run.
- Random weights: speed and memory only, no quality.
- Heavy swap I/O during the 105M runs.

| model | weights | best decode tok/s | configuration | peak RSS MB | prefill tok/s |
|---|---|---|---|---|---|
| 105M (E-gqa7-896x10) | INT8 | **4.15** | 3 threads, int8 activations off | 144.5 | about 4.4 |
| 105M | INT4 | 3.26 | 3 threads, int8 activations on | 116.7 | |
| 26M (v11-pi) | INT8 | 7.68 | | | about 20.7 |
| 26M | INT4 | 8.45 | | | |

The longest model load was **175.84 s**.

### What the numbers say

1. **They are a lower bound.**
   - At 600 MHz with under-voltage, every compute-bound figure is roughly half of what a correctly powered Pi 3B
     gives.
   - Memory-bound parts (decode reading every weight once per token) lose less.
   - Nothing here is a final speed. A re-run on a 5.1 V / 2.5 A supply (`get_throttled` = `0x0`) is needed.
2. **INT8 is the better weight format for 105M on this board.**
   - INT8 decodes faster than INT4 (4.15 vs 3.26 tok/s). At this clock, unpacking 4-bit weights costs more
     compute than the memory it saves.
   - INT4 is still the smaller choice (116.7 vs 144.5 MB) if memory becomes the limit.
3. **Prefill was not using the other cores.**
   - The 105M model processed prompts at about 4.4 tok/s, the same as its decode.
   - At `dd6f950`, prompt processing ran on one thread: a BLAS call with `OPENBLAS_NUM_THREADS=1`, or the
     native kernel on one core. Only decode used the 3-thread pool.
   - This is the largest fixable cost: a 192-token prompt took about 44 s before the first token.
4. **The 26M model is not 4× faster than the 105M one (7.68 vs 4.15).**
   - Per-token work outside the matmuls is the same for both: Python, sampling, and the 32K-vocabulary
     output head.
   - That fixed cost limits the small model.
5. **Load time (175.84 s) is a memory-pressure effect, not computation.** The same load takes 0.14 s on x86.
   - The old loader read every weight into anonymous memory: about 131 MB for 105M INT8.
   - With about 209 MB available beside the services, the kernel had to swap pages out to the SD card to
     make room.
   - The bench had also just written the 100 MB npz, so its dirty pages were being written back at the same
     time.
   - The swap counters in the raw samples (`pages_swapped_in/out` during the load) will confirm or refute
     this when the archive is added.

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

### Next measurement (correct power supply)

```bash
ssh -t PI_USER@PI_HOST 'set -e; vcgencmd get_throttled; D=$(mktemp -d /tmp/hgaim-bench-src.XXXXXX); trap "rm -rf \"$D\"" EXIT; git clone -q --depth 1 --filter=blob:none --sparse -b ccr-f27b1a57-lk8ug6 https://github.com/doubleduoYT/HGAIMeow.git "$D" && cd "$D" && git sparse-checkout set deploy/pi scripts hgai11 hgai12 && ARCHS="E-gqa7-896x10 v11-pi-26M" QUANTS="int8 int4" THREADS=1,3 ACT=0,1 MMAP=0,1 bash deploy/pi/pi_bench_100m.sh; ls -1t /tmp/hgaim-bench100m-*.tar.gz | head -1'
```

- `get_throttled` should print `throttled=0x0` before the run. If it does not, the table says so in its last
  column and in a warning line.
- With `MMAP=0,1`, the number of configurations doubles. Use `MMAP=1 THREADS=3 ACT=0` for a short run of the
  chosen defaults.

**Not approved by this run:** any 105M deployment. Quality needs trained weights (the 250M-token milestone and
its SFT comparison), and speed needs a run at a normal clock.
