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

ARM64 and ARMv7 results: filled in from the `arm_compat_v12.yml` run.
