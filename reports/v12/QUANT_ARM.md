# INT4 weights, ARM compatibility and Pi 3B memory (2026-12-18)

## What was added

- **Group-wise INT4** (`hgai11/npmodel.py`: `quant_q4`, `dequant_q4`; `export-npz --quant int4`).
  Symmetric −7..7, two weights per byte, one float32 scale per 32 weights of a row
  (0.625 bytes per weight). Linear layers only: the embedding, which is also the tied
  output head, stays INT8 because its errors go straight into every logit.
- **Native kernel** (`hgai11/native/q8kern.c`): `q4_matmul` (decode; NEON path for
  ARMv7/ARM64, a portable path elsewhere), `q4_matmul_rows4` and `q4_dequant`
  (prompt processing). The library's self-check covers both INT8 and INT4; a library
  without the INT4 symbols is still used for INT8 files and INT4 falls back to numpy.
- The runtime keeps INT4 packed in memory (`NumpyLM(weights="int8")` loads either kind
  of file; `NumpyLM12` too). Tests: `test_v12_quant.py` (packing, kernel vs numpy,
  fp32 vs packed paths, greedy generation identical between numpy and native).
- `scripts/quant_study.py`: per-file load/RSS/speed plus teacher-forced top-1
  agreement and KL against an FP32 export of the same checkpoint (numpy only).
- `.github/workflows/arm_compat_v12.yml` (started by `ARM_COMPAT.json`): exports on
  x86, then runs the unit tests, the 100M candidates and the 25k model on GitHub's
  **native ARM64 runner** and on **ARMv7 under QEMU** with Debian packages only.
- `deploy/pi/measure_pi.sh`: the same measurement on the Raspberry Pi itself. It
  does not touch the running service, builds the kernel into a temporary directory and
  refuses to load a file when `MemAvailable` is below its size + 200 MB.

## Results so far (x86, this container; NOT Raspberry Pi numbers)

Deployed 25k model (26.45M params), one thread, native kernel:

| file | weights MB | RSS after load | decode tok/s | top-1 vs FP32 | mean KL |
|---|---|---|---|---|---|
| INT8 (deployed format) | 25.5 | 66.5 MB | 104 | 0.995 | 0.0006 |
| INT4 (linears) + INT8 embedding | 20.3 | 61.2 MB | 73 | 0.953 | 0.012 |

100M GQA candidate C (640×16, 10 query / 2 KV heads, random weights: memory and speed only):

| file | weights MB | RSS after load | peak RSS | prefill tok/s | decode tok/s |
|---|---|---|---|---|---|
| INT8 | 95.0 | 137.7 MB | 148.0 MB | 309 | 28.9 |
| INT4 | 66.5 | 109.4 MB | 119.4 MB | 320 | 16.8 |

Reading:
- For the 26M model INT4 saves only 5 MB (the 12.3M-parameter embedding stays INT8) and
  costs 4 points of top-1 agreement: **not worth it for the deployed model**.
- For a 100M model INT4 saves ~29 MB of RSS (−20 %). On x86 decode is slower because
  this CPU is not memory-bound and unpacking costs instructions; on the Pi 3B
  (Cortex-A53, ~2 GB/s effective bandwidth) decode is memory-bound, so INT4 may be
  faster there. **That has to be measured on the Pi** (`deploy/pi/measure_pi.sh`);
  the ARM64 runner (Neoverse) is closer than x86 but still not a Cortex-A53.
- INT4 quality for the 100M model cannot be measured until a 100M checkpoint is
  trained; the 25k result above is the only trained-weights evidence.

## ARM64: GitHub native Arm runner (Neoverse-N2, Ubuntu 24.04 packages only; run 50251090258)

Not a Raspberry Pi: Neoverse-N2 has far more memory bandwidth and cache than a Cortex-A53.
It shows that the NEON INT8 and INT4 kernels build, pass their self-check and the unit tests
(29 tests OK, 5 skipped that need a released file) with Debian/Ubuntu `python3-numpy`,
`python3-sentencepiece` and `gcc`, without PyTorch.

| file | MB | RSS after load | peak RSS | prefill tok/s | decode tok/s |
|---|---|---|---|---|---|
| B-gqa3-768x12 INT8 | 96.0 | 134.2 | 140.3 | 101.5 | 33.8 |
| B-gqa3-768x12 INT4 | 68.7 | 106.9 | 113.0 | 102.0 | 24.0 |
| C-gqa5-640x16 INT8 | 95.2 | 131.8 | 136.7 | 96.0 | 32.8 |
| C-gqa5-640x16 INT4 | 66.7 | 103.2 | 108.2 | 98.3 | 23.4 |
| E-gqa7-896x10 INT8 | 101.1 | 139.4 | 143.6 | 101.4 | 32.6 |
| E-gqa7-896x10 INT4 | 73.4 | 111.7 | 116.0 | 100.3 | 23.4 |
| v11 26M shape INT8 | 25.5 | 61.2 | 67.5 | 467.3 | 104.7 |
| v11 26M shape INT4 | 20.3 | 56.0 | 62.2 | 459.6 | 84.0 |

Deployed 25k model on ARM64 against its FP32 export: INT8 top-1 0.990 (KL 0.0006),
123 tok/s; INT4 top-1 0.948 (KL 0.012), 96 tok/s. Same picture as x86.

Conclusion so far: INT4 is the memory option (−27 to −28 MB for a 100M model, −20 %),
not a speed option on these CPUs; the NEON INT4 kernel unpacks nibbles per 16 weights
and the A53 lacks the dot-product instructions that would make that cheap. Whether the
Pi 3B's low bandwidth turns this around is exactly what `measure_pi.sh` measures.

## ARMv7 (32-bit) under QEMU (Debian bookworm `linux/arm/v7`, numpy 1.24.2; same run)

Correctness only: QEMU user emulation makes every speed number meaningless (2-3 tok/s here).

- `armv7l`, 32-bit Python: the kernel builds with `-mcpu=native -mfpu=neon-fp-armv8`, passes its
  self-check (int8, int4) and the 6 `test_v12_quant` tests of that commit.
- 25k model against FP32 on 32-bit: INT8 top-1 0.9896 (KL 0.0006), INT4 top-1 0.9479 (KL 0.0121),
  the same as on ARM64: the 32-bit NEON paths compute the same numbers.
- 100M candidate C loads and generates as INT8 (RSS after load 164.6 MB) and INT4 (135.9 MB) in a
  32-bit process; under QEMU the Python interpreter itself adds ~30 MB compared with ARM64.

Integer decode on 32-bit (rerun 50256188261, ARM_COMPAT rev 2; act kernel v1, before the 4-row
kernel): the 6 tests including `IntegerDecode` and `Threads` pass; 25k INT8 integer decode top-1
0.9844 (KL 0.0009), INT4 integer decode 0.9479 (KL 0.0122): the same as on ARM64. RSS after a
generation 107.8 MB (INT8) / 102.4 MB (INT4), unchanged by the option.

The Raspberry Pi 3B runs Raspberry Pi OS in either 32-bit (armv7l) or 64-bit (aarch64): both builds
are now covered for correctness. Speed, temperature and memory on the board still come only from
`deploy/pi/measure_pi.sh`.

## Integer decode and 3 decode threads on ARM64 (run 50256188261, Neoverse-N2, same packages)

Integer decode (`HGAI_ACT_Q8=1`): activations quantized to int8 per block of 32, integer dot
products (`vmull_s8`/`vpadal`) instead of converting every weight to float. Off by default.
Agreement is measured on the decode path itself (token by token), against the FP32 export.

| 25k model | decode tok/s | top-1 vs FP32 | KL |
|---|---|---|---|
| INT8, float decode (current service) | 124.1 | 0.9896 | 0.0006 |
| INT8, integer decode | **289.6** | 0.9844 | 0.0008 |
| INT4, float decode | 97.6 | 0.9479 | 0.0121 |
| INT4, integer decode | 255.1 | 0.9531 | 0.0122 |

| decode tok/s (prompt 128, 32 new) | float, 1 thread | float, 3 threads | integer, 1 thread |
|---|---|---|---|
| B-gqa3-768x12 INT8 / INT4 | 33.6 / 24.1 | 73.3 / 57.2 | 82.4 / 69.4 |
| C-gqa5-640x16 INT8 / INT4 | 32.9 / 23.5 | 69.0 / 54.2 | 75.8 / 65.4 |
| E-gqa7-896x10 INT8 / INT4 | 32.7 / 23.6 | 73.7 / 56.9 | 83.5 / 70.0 |
| 25k model INT8 / INT4 | 106.8 / 86.8 | 187.8 / 164.1 | 201.9 / 187.4 (26M shape) |

RSS and prefill are unchanged by either option (prefill does not use them).

Reading: on this core the float conversion, not memory, limits decode: integer decode is ×2.3
(INT8) to ×2.8 (INT4) on one core and costs 0.5 point of top-1 agreement for INT8 (KL +0.0002);
three threads give ×2.1 without changing any number. A Cortex-A53 has a weaker float unit and far
less memory bandwidth, so both gains may shrink or grow there; `deploy/pi/measure_pi.sh` measures
all three settings on the board. Neither option is turned on for the service by this work.

x86 (this container): integer decode is slower than AVX float there (INT8 70 vs 102 tok/s) and is
not meant for it; agreement INT8 0.990, INT4 0.958. Kernel results are exact against the rounded
activations on x86 and on aarch64/armv7 builds under QEMU (C test), and threaded integer decode is
bit-identical to one thread.

## Measuring on the Pi itself: `deploy/pi/pi_bench.sh`

Everything above is x86, a Neoverse-N2 server core or QEMU: none of it is Raspberry Pi 3B validation.
`deploy/pi/pi_bench.sh` measures on the board, without touching the service:

- the model hgaim-v11 is serving (from its `--checkpoint`, else `/opt/hgaim-v11/models/current.npz`),
  and an INT4 copy made from it with numpy (`run_hgai11.py requant-int4`; 25k: top-1 vs FP32 0.958);
- decode threads 1/2/3/4 × float decode (the current service) / integer decode (`HGAI_ACT_Q8`):
  tok/s, prefill, RSS, SoC temperature;
- **impact on neighbours**: a probe process (the bots' stand-in) does fixed CPU work and 5 ms sleeps
  during each configuration; its work rate and wake-up lateness are compared with an idle baseline
  (optionally also the latency of a local web page, `PROBE_URL`);
- top-1 agreement of INT4 and integer decode against the current INT8 float output (prompts from the
  repository, not user data).

Safety: nice 10, idle I/O priority, no sudo, no service restart, no package install; each configuration
starts only with MemAvailable ≥ model + 200 MB and SoC < 78 °C; 45-minute limit; the INT4 copy and the
compiled kernel are deleted at the end. Output: `/tmp/hgaim-bench-<time>/` and a `.tar.gz` of it.

One line (replace `<commit>` with the commit to measure; the archive is ~1.7 MB from codeload.github.com):

```
S=<commit>; cd /tmp && curl -fsSL https://codeload.github.com/doubleduoYT/HGAIMeow/tar.gz/$S | tar -xz && echo $S > HGAIMeow-$S/.bench_commit && bash HGAIMeow-$S/deploy/pi/pi_bench.sh
```

Turning either option on is a separate decision after these numbers: set `HGAI_DECODE_THREADS` /
`HGAI_ACT_Q8=1` in `/etc/hgaim-v11.conf` (commented examples in `deploy/pi/hgaim-v11.conf.example`)
only if decode is faster **and** the neighbour probe loses little; three threads leave one core free.

Cortex-A53 specific kernel: `dot4_q8a` / `dot4_q4a` process 4 weight rows per pass of the activation
block (activations loaded once per 4 rows, one accumulator per row so the result is the same for any
thread count). Its effect on the A53 is what `pi_bench.sh` reports; on x86/QEMU it is exact (C test).

## Integer decode together with 1-4 decode threads (ARM64, run 50271089140, ARM_COMPAT rev 3)

GitHub Arm runner (Neoverse-N2, 4 vCPU), `deploy/pi/pi_bench.sh` on the deployed 25k model with the
4-row integer kernel (commit 6b89a33). **Not a Raspberry Pi**: the A53 has a weaker core, less memory
bandwidth and the bots beside it; the same script gives the Pi's own numbers.

| 25k decode tok/s | 1 thread | 2 threads | 3 threads | 4 threads |
|---|---|---|---|---|
| INT8 float decode (current service) | 122.0 | 194.7 | 246.6 | 187.1 |
| INT8 integer decode | 277.4 | 330.5 | **357.9** | 239.0 |
| INT4 float decode | 95.6 | 159.6 | 206.3 | 137.3 |
| INT4 integer decode | 259.2 | 330.0 | 363.3 | 281.3 |

- Same tokens in every configuration of one file (`tokens_sha` identical across threads and kernels
  for INT8: integer decode chose the same greedy tokens on this prompt); agreement with INT8 float
  output: INT8 integer top-1 1.000 (KL 0.0002), INT4 0.958 (KL 0.0136), INT4 integer 0.958 (0.0140).
- RSS peak 69.6 MB (INT8) / 64.5 MB (INT4) in every configuration: neither option costs memory.
- Prefill (~575 tok/s) is unchanged by both options, as designed.
- 4 threads is slower than 3 on a 4-core machine (the 4th thread competes with everything else);
  the neighbour probe saw no CPU slowdown here (×0.99–1.00) and scheduling delay p95 rose only at
  4 threads (0.06 → 0.3–0.75 ms). On the Pi, where the bots share the 4 cores, 3 threads at most.
- Integer decode helps most on one thread (×2.3); with 3 threads the combination gives ×2.9 over
  the current service setting.

100M candidates, integer decode with 3 decode threads (prompt 128, 32 new), next to the earlier rows:

| decode tok/s | float, 1 thread | float, 3 threads | integer, 1 thread | **integer, 3 threads** | RSS peak |
|---|---|---|---|---|---|
| B-gqa3-768x12 INT8 / INT4 | 33.6 / 24.1 | 73.3 / 57.2 | 82.4 / 69.4 | 116.0 / 111.8 | 140 / 113 MB |
| C-gqa5-640x16 INT8 / INT4 | 32.9 / 23.5 | 69.0 / 54.2 | 75.8 / 65.4 | 101.3 / 92.7 | 137 / 108 MB |
| E-gqa7-896x10 INT8 / INT4 | 32.7 / 23.6 | 73.7 / 56.9 | 83.5 / 70.0 | 122.5 / 118.7 | 144 / 116 MB |

ARMv7 (32-bit, QEMU, same run): the 4-row integer kernel builds and passes all 9 `test_v12_quant` tests
(including the thread and integer-decode tests); 25k agreement against FP32 is unchanged (INT8 0.9896,
INT4 0.9479, INT8 integer 0.9844, INT4 integer 0.9479). Correctness only: QEMU speeds mean nothing.

Nothing is enabled for the service by these measurements.

## The trained model, not a study export (ARM64 + ARMv7, run 51272965472, 2026-12-23)

Every table above measures models exported for the architecture study. This run measured the
**checkpoint the Pi serves** — the REL-7 RSA SFT model released as the experimental build — on the
native ARM64 runner and under ARMv7 QEMU, one decode thread, native kernel:

| 26.45M trained, 1 thread | file MB | RSS after generate | ARM64 decode tok/s | ARMv7 QEMU | top-1 vs FP32 | mean KL |
|---|---|---|---|---|---|---|
| INT8, float activations (what the service runs today) | 26.23 | 77.6 | 117.1 | 3.80 | 0.9844 | 0.0012 |
| **INT8, integer activations (`HGAI_ACT_Q8=1`)** | 26.23 | 77.3 | **243.0** | 16.29 | **0.9896** | 0.0014 |
| INT4, float activations | 21.05 | 72.1 | 94.3 | 3.09 | 0.9427 | 0.0193 |
| INT4, integer activations | 21.05 | 72.0 | 232.7 | 15.03 | 0.9375 | 0.0193 |

x86 for scale: 96.9 (INT8) and 75.8 (INT4) tok/s with float activations. QEMU speeds are emulation,
not an ARMv7 device; their value here is that the integer path agrees to the same four decimals on a
32-bit machine as on a 64-bit one.

Two conclusions, both about the model that is actually deployed:

- **Integer decode is the setting to run, INT4 is not.** On ARM64 integer activations give ×2.1 and
  slightly *better* agreement with FP32 than float activations (0.9896 vs 0.9844; the KL difference,
  0.0012 → 0.0014, is in the noise). INT4 buys 5.2 MB of file and 5 MB of RSS for 4.2 points of
  top-1 agreement and 16× the KL, and once activations are integer it is no longer faster. For a
  26.45M model that already fits in 77 MB of RSS, that trade is not worth taking.
- Together with the earlier thread measurements, the gap between the current service setting and the
  measured best on an ARM64 core is roughly ×2 to ×3. `deploy/pi/hgaim-v11.conf.example` now records
  the ARM numbers next to `HGAI_ACT_Q8`, but **nothing is switched on here**: the A53 has a weaker
  core and shares it with the bots, so `deploy/pi/pi_bench.sh` on the Pi decides.

### On the Raspberry Pi itself: integer decode did not help (2026-12-23)

The ×2 above is a Neoverse core. On the Pi (`HG`, under-voltage throttling, website and bots on the
same four A53 cores) the same switch was measured through the live socket, three fixed prompts in
Raw mode with a 64-token budget, before and after adding `HGAI_ACT_Q8=1` to the service:

| | prompt 1 | prompt 2 | prompt 3 | total |
|---|---|---|---|---|
| float activations | 2.4 s | 4.4 s | 4.9 s | 11.6 s |
| integer activations | 8.1 s | 2.1 s | 6.6 s | 16.8 s |

Wall time per prompt is not comparable one to one — each reply stops at its own token count and the
cores are shared — but there is no sign of the ARM64 speed-up, so the flag was **removed again** and
the service runs float activations. The A53 is the machine that decides, as this file already said;
what the ARM64 runner proves is that the integer path is correct, not that it is faster everywhere.

For the architecture choice, the 100M GQA candidates on the same runner, one thread:

| 100M candidate, INT8 | decode float | decode integer | RSS peak | INT4 RSS peak |
|---|---|---|---|---|
| B-gqa3-768x12 | 31.9 | 65.3 | 140.4 | 113.0 |
| C-gqa5-640x16 | 31.5 | 60.2 | 136.9 | 108.3 |
| E-gqa7-896x10 | 31.1 | 66.3 | 143.8 | 116.1 |

All three fit a 1 GB Pi 3B in INT8 (137–144 MB) and leave more room in INT4, so memory does not
decide between them. Speed does: on this runner a 100M candidate decodes at about a quarter of the
26.45M model's rate, and the A53 is several times slower again. If the next-generation comparison
selects a 100M candidate, the Pi 3B build will need INT4 or a lower token budget, and that is a
quality decision rather than a packaging one.
