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
