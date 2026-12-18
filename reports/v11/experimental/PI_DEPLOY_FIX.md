# HGAIM V11 pi-ml 25k on Raspberry Pi 3B: deployment failure, fixes, release rt2

Status: code, tests and the release workflow are done. **Not yet verified on the Raspberry Pi**:
this work has no SSH access to the Pi (Tailscale address, not reachable from the build
environment). Every number below marked *x86* was measured on an x86 container or GitHub
runner, not on the Pi. The Pi numbers in the "before" column come from the owner's server log.

The model is unchanged (same `hgai11_int8.npz`, sha256 `2480e1b9…8f0af`). It stays
**experimental, not production-approved**: the automatic quality gate failed, `approved` stays
`null`, `deploy_allowed` stays `false`. Only the runtime, the installer and the updater changed.

## 1. Root causes (from the code, reproduced with the real checkpoint)

| Symptom on the Pi | Cause in the code | Evidence |
|---|---|---|
| RSS 307–312 MB for a 26 MB INT8 model; 85 s from start to "loaded" | `hgai_core.py` (v10 retrieval, imported by the v11 engine) did `import torch` at module level whenever PyTorch is installed in the interpreter, even when serving an `.npz` with NumPy | x86, same checkpoint: RSS 585 MB and 19 s import with torch importable; **107 MB and 0.5 s** with the torch import blocked. The only other large allocations are the INT8 weights (25.5 MB), KV cache (12 MB) and the v10 retriever. Whether torch is present in the Pi's venv can be checked with the first line of the install command below. |
| Every request slower than 30 s | (a) the INT8 path converted **every weight matrix to a new FP32 array for every generated token** (≈26.5 M conversions + 106 MB of fresh allocations per token); (b) the KV cache was rebuilt with `np.concatenate` per token; (c) on a Pi already above its available RAM (307 MB vs 282 MB available) those allocations page-fault and swap | `npmodel._Linear.__call__` / `_logits` / `NpKVCache.update` before this change |
| "empty reply" ×3, `seconds: 90.07` | The health-check client stops at its own 30 s timeout and returned the bytes received so far (none), so a **timeout was reported as an empty reply**. The server kept generating after the client left. | 90.07 s = 3 × 30 s; `request()` swallowed `socket.timeout` |
| Each question waited for the previous one | One global model lock, no request deadline: a request queued behind a slow one waited without limit. The `--max-seconds 12` budget covered only neural generation (two attempts) and not queue wait, v10 fallback or the first forward pass. | `HGAIServer.handle_text` |
| `안녕!`, `Gunsaw 개발자는 누구야?` went through the transformer | Greetings had no rule; reviewed game cards were paraphrased by the model with two attempts | x86 trace: `neural+exact`, `neural+source` |
| "memory guard … sessions cleared" every request | Soft limit 220 MB below the startup RSS; clearing sessions frees nothing measurable; logged every request | `_memory_guard` |
| First install refused socket mode `600` | `install_experimental_25k.sh` accepted only 660/666/770 | fixed in place and in the new installer |
| Foreign-language questions answered with unrelated (older model: Korean political/historical) text | The relevance checks only understood Korean/English words; ja/zh/ru/es/pt replies were checked for script only | x86: `お手伝いできるかにゃ?` was accepted for "How do I start learning programming?" |

Not causes: tokenizer (0.4 MB), socket protocol (all framings unchanged and tested), BLAS
threads (already 1), attention math, special tokens.

## 2. Changes (commit `2d85273` and the follow-up commit)

Runtime (`hgai11/`):
- `run_hgai11.py serve` sets `HGAI_NO_TORCH=1` for `.npz` serving; `hgai_core` honours it. The server reports `torch_loaded` in `info`; the health check can fail on it (`--forbid-torch`).
- `npmodel.py`: INT8 weights stay INT8 (no persistent FP32 copy). Decode uses the optional native kernel `hgai11/native/q8kern.c` (NEON on ARM, built on the Pi at install time, ctypes, self-checked; NumPy fallback). The NumPy fallback dequantizes into one reused scratch buffer. Prompt processing dequantizes once per layer into the scratch buffer and uses BLAS. Preallocated, reused KV cache. Logits are computed in chunks into a reused buffer. `last_perf` records prefill, first-token, tokens/s and the stop reason.
- `engine.py`: fast routes before anything else (greetings in 8 languages, bare project names `HGSoft/HGAIM/HGAI/덥듀`, keyboard noise → clarification); reviewed cards are answered as written (`route=knowledge`, `detail=card-source/card-knowledge`); one neural time budget = min(`max_seconds`, request deadline − fallback reserve). An attempt is skipped when the measured speed says it cannot finish in time. Generation never starts after the deadline. Load fails if the model and tokenizer vocabularies differ.
- `server.py`: `--request-timeout` (from receipt to reply, queue wait included). While another request holds the model, greetings/arithmetic/identity are answered at once (stateless); other requests wait only as long as their deadline allows, then get a short "busy" reply. Never an empty reply. `ping`/`info` don't take the model lock. A client that connects and sends nothing is dropped after 10 s. Memory guard: gc + `malloc_trim`, logged when it starts and at most every 10 min. `info` adds `peak_rss_mb`, recent per-request latencies with `perf`, and `startup_s`.
- `checks.py`: ja/zh/ru/es/pt content-overlap check, `ungrounded_info` for factual questions about named things, politics/history drift words in 7 languages, fragment check. A failed reply falls back to a reviewed reply in the asker's language (`LIMITED`, `CLARIFY`, intents): no invented facts.
- `run_hgai11.py healthcheck`: reports `timeout` separately from `empty reply`; per-question timings, routes and perf; `--fast-seconds`, `--open-question`, `--expect`, `--forbid-torch`, RSS after the questions. Also new: `build-kernel`, `bench-np` (one process per mode).

Deployment (`deploy/pi/`):
- `install_experimental.sh` (shipped as `install.sh` in the bundle): global `flock` shared by all HGAIM deployments, refuses while `hgaim-autoupdate.service` runs, verifies every bundle file and the pinned model hash. Checks user, socket path/mode/owner, Python, numpy/sentencepiece and memory. Versioned staging: a failed earlier directory is moved aside and stale `*.staging.*` directories are removed. Native kernel build is optional. Backs up `systemctl cat` and every drop-in, replaces only `90-hgaim-experimental.conf` (removes the legacy `99-experimental-25k.conf`), and restarts so the old model stops before the new one loads. Health check: JSON and plain framing, socket mode/owner unchanged, metadata, no torch, RSS ≤ 300 MB, no server errors. Rollback restores the drop-ins **byte for byte** and verifies the old service is back. No `--force`, no health check bypass.
- `hgaim-experimental-update.sh` + `enable_experimental_autoupdate_v2.sh`: the timer picks the newest `v11-pi-ml-25k-experimental-49477336808-rtN` release, pins the model hash, and requires `experimental_approved=true, production_approved=false`. A failed archive is remembered and not retried automatically. The one-shot updater's `attempted`/`installed` markers no longer block. The production updater gets an `ExecCondition` drop-in so it skips a run while a deployment holds `/run/hgaim-deploy.busy`.
- `install_experimental_25k.sh` (v1): socket mode 600 accepted.

Release: `.github/workflows/package_experimental_rt.yml`, triggered by `deploy/pi/EXPERIMENTAL_RELEASE.json`. It verifies the artifact and model hashes, cross-compiles the kernel for Cortex-A53 (aarch64 and armv7) and runs it under qemu, builds the bundle, runs `test_v11_pi` + `test_v11_pi_deploy` on the real checkpoint without PyTorch, serves the bundle with the exact Pi command line, writes `ci_x86_report.json`, and publishes a new prerelease. It refuses to run if the tag exists, and changes no existing release.

## 3. Measurements

Same checkpoint, `--threads 1`, measured on an x86 container (Intel Xeon), not a Pi:

| | before (code at e2c9686) | after |
|---|---|---|
| RSS after load (server) | 585 MB (torch importable) / 107 MB (torch blocked) | **110 MB** |
| Peak RSS after 11 health questions | — | **134 MB** |
| Startup to "loaded" | 19.9 s | **0.55 s** |
| `안녕!` / `12*12는?` / `Gunsaw 개발자는 누구야?` | 0.19 s neural / 0.00 s / 0.39 s neural | 0.000 / 0.001 / 0.004 s (rule / rule / knowledge) |
| Open questions (zh/ja/ru/ko), whole request | 0.4–0.6 s | 0.47–0.91 s (generation + checks + fallback) |

`bench-np`, one process per mode, 119-token prompt, 48 new tokens (x86):

| mode | weights | peak RSS | prefill | tokens/s |
|---|---|---|---|---|
| INT8 + native kernel | 25.5 MB | 83 MB | 0.052 s | 95 |
| INT8 + NumPy (scratch) | 25.5 MB | 85 MB | 0.052 s | 80 |
| FP32 | 100.9 MB | 159 MB | 0.052 s | 106 |

On x86 FP32 is slightly faster (large caches, high bandwidth). On a Cortex-A53, decode is
bound by memory bandwidth: INT8 reads 4× fewer bytes per token. That is the reason for the
native kernel, but **its Pi speed is not measured yet**. The kernel's ARM correctness is
verified: it was cross-compiled for Cortex-A53 (aarch64 NEON, armv7 NEON, generic C) and
checked against a double-precision reference under qemu (max relative error 2.7e-6).

FP32 vs INT8 agreement on the real checkpoint: greedy tokens on ko/en/ja prompts match ≥ 90 %
(`test_int8_greedy_matches_fp32_on_real_prompts`). All INT8 paths agree with each other to
1.2e-5 in the logits.

Pi measurements will come from the installer itself:
`/var/lib/hgaim-experimental-update/health-<tag>.json` (RSS, peak, startup, per-question
seconds, prefill/first-token/tokens-per-second) and `info-<tag>.json`.

### Release rt2 (GitHub Actions, run 49681255031, x86 runner, Intel Xeon Platinum 8573C: not a Pi)

Release `v11-pi-ml-25k-experimental-49477336808-rt2` (prerelease, runtime commit `3d6fda9`):
- model sha256 `2480e1b9…8f0af`, identical to the previous release
- `RELEASE.json` keeps `production_approved=false` and `deploy_allowed=false`; `checkpoint_meta.approved=null`
- `test_v11_pi` + `test_v11_pi_deploy` on the real checkpoint without PyTorch: 29 tests OK
- ARM kernel under qemu (aarch64 and armv7): OK

Health check with the Pi command line:
- RSS 120.8 MB after load, peak 142.9 MB
- startup 0.75 s
- fast answers 0–6 ms; open questions 0.61–0.75 s
- native kernel; torch not loaded

`bench-np` on the runner:

| mode | peak RSS | tokens/s |
|---|---|---|
| INT8 + native | 90.9 MB | 73 |
| INT8 + NumPy | 94.5 MB | 101 |
| FP32 | 165.9 MB | 117 |

The previous release `v11-pi-ml-25k-experimental-49477336808` was not modified.

## 4. Tests

`test_v11_pi.py` (23 tests: INT8 correctness, FP32/INT8 agreement, no FP32 copies, scratch
bound, KV cache reuse, subprocess memory regression, no torch, request deadline, skipped
attempts, fast routes never call the model, 8-language fallbacks, rejection of the known bad
outputs, socket mode 600, framings and JSON keys, silent client, timeout vs empty, the real
checkpoint served with the Pi command line).

`test_v11_pi_deploy.py` (6 tests in a sandbox with a fake `systemctl` that really starts the
server):
- success keeps socket mode 600, backs up, replaces the legacy drop-in, and is idempotent
- a broken runtime fails the health check, the rollback restores the drop-ins byte for byte, the old server answers again, and a fixed bundle with the same tag reinstalls past a stale staging directory and a failed directory
- an install is refused (exit 75, nothing changed) while another deployment holds the lock or the production updater runs
- a tampered bundle or the wrong model is refused
- an unexpected socket mode is refused
- updater: newest non-draft `rtN`, failure memory, model hash pinning

Full local suite: 145 tests OK.

## 5. Install on the Pi (opt-in, one command from Termux)

After the `v11-pi-ml-25k-experimental-49477336808-rt2` release exists, run this one command from Termux. It:
1. reports whether torch is in the venv
2. downloads the two scripts and checks them against the pinned hashes
3. installs the updater
4. runs it once in the foreground; the installer backs up, switches, runs the health check, and rolls back on failure

```
ssh -t doubleduo@100.77.196.60 'set -e; /home/doubleduo/bot/hgaimeow-v11/.venv/bin/python -c "import importlib.util as u; print(\"torch in venv:\", bool(u.find_spec(\"torch\")))"; T=v11-pi-ml-25k-experimental-49477336808-rt2; U=https://github.com/doubleduoYT/HGAIMeow/releases/download/$T; d=$(mktemp -d); cd "$d"; curl -fsSLO "$U/enable_experimental_autoupdate_v2.sh"; curl -fsSLO "$U/hgaim-experimental-update.sh"; printf "%s  %s\n%s  %s\n" 591728497294800e87f78ecb86e5c8f6f07ded21a4f49b041a77bf7973d1e8d9 enable_experimental_autoupdate_v2.sh aa0edb2e0ee4346d56451be3a5c8c3511229da83f3bef703a7d1627aec59b75d hgaim-experimental-update.sh | sha256sum -c -; sudo bash enable_experimental_autoupdate_v2.sh --now'
```

## 6. Remaining issues

- **No Pi verification yet**: deployment success on the Pi can only be claimed from the files in section 3 or the `--now` output.
- **Model quality is unchanged and weak.** In every x86 test, the neural answers to open questions failed the checks (wrong language, off-topic, repetition, invented numbers), so users get honest fallbacks ("still learning", v10 replies). This is a model limitation (25k pretraining steps, 26 M parameters), not a runtime one; it needs more training, not runtime changes.
- With fast answers taking priority while the model is busy, a greeting answered during another request's generation is not added to that session's history.
- If the Pi has no C compiler, the NumPy INT8 path is used (correct, slower on A53; measured by `health-*.json`).
- The production updater (`hgaim-autoupdate.service`) is not in this repository. Coordination relies on the shared busy flag (`ExecCondition`) and on the installer refusing to run while that updater is active.
