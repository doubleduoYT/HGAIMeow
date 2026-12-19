# Training operations: runner telemetry, BF16 availability, FP32 speed, auto-continued pretraining

Status 2026-12-18. The running 50k → 100k continuation (run 50157104882, `continue_pi_ml.yml`, 8 fixed
sessions) is **not** touched by anything here: a running workflow keeps the files of its own commit.

## 1. Runner records (`scripts/runner_telemetry.py`, `reports/v12/runner_telemetry.json`)

Read-only scan of the job logs of every pi-ml training run (8 runs, 22 jobs). Pretraining sessions only,
batch 8 × 512 tokens, 4 threads, 285-minute budget:

| CPU model (Azure, 4 vCPU) | BF16 autocast | sessions | steps / min | steps per session |
|---|---|---|---|---|
| Intel Xeon 6975P-C | on (AMX-BF16) | 2 | 41.7 | ~11,900 |
| AMD EPYC 9V45 | on (AVX512-BF16) | 3 | 32.6 | ~9,000–9,600 |
| AMD EPYC 9V74 | on (AVX512-BF16) | 1 | 20.4 | (3,114: target reached) |
| Intel Xeon Platinum 8573C | **off** | 2 | 17.6 | ~5,000 |
| AMD EPYC 9V74 | **off** | 1 | **8.9** | **2,543** (run 50157104882, session 3) |

Session 3 of the 100k run fell on the slowest combination seen: FP32 on an EPYC 9V74 host, 4.7× slower
than session 1. That, not a training problem, is why the run gained only 2,543 steps in that session.

From now on every session prints and stores the full record (`scripts/runner_probe.py`): CPU model, vCPUs,
threads per core, hypervisor, kernel, the speed-relevant flags (avx2, fma, avx512f/bw/vnni/bf16, avx_vnni,
amx_tile/bf16/int8), torch's own CPU capability (`AVX512` / `AVX2`), the BF16 decision and the thread
count, plus start/end step, wall minutes, steps per minute and validation loss (`scripts/session_record.py`
→ `work/reports/runner_sessions.jsonl`, carried from session to session in the artifacts).

## 2. Why the same CPU model sometimes has BF16 and sometimes not

| CPU model | BF16 probe | runner image | image provisioner | run |
|---|---|---|---|---|
| EPYC 9V74 | avx512_bf16 | 20261129.15.1 | 20261111.635 | 49825746619 s4 |
| EPYC 9V74 | none | 20261214.36.1 | 20261207.648 | 49825746619 eval, 50157104882 s3 |
| Xeon Platinum 8573C | none | 20261129.15.1 | 20261111.635 | 49825746619 s1, s2, eval |
| Xeon Platinum 8573C | amx_bf16 | 20261214.36.1 | 20261207.648 | 50054285322 eval |

What the evidence says:

- The physical CPUs all have native BF16 (Zen 4 EPYC 9V74 has AVX512-BF16; Emerald Rapids 8573C has AMX).
  The flag is missing because the **virtual machine does not expose it**: on Azure, the hypervisor decides
  per VM size / host configuration which CPUID features a guest sees, and `/proc/cpuinfo` shows only those.
- It is **not the runner image**: the 9V74 lost BF16 with the newer image while the 8573C gained it with
  the same newer image. One image, both outcomes.
- Our code is consistent with what the VM shows: `hgai11.train.cpu_has_native_bf16()` and the workflow probe
  read the same flags, and with the flag hidden the instructions are unusable to the guest anyway
  (oneDNN dispatches on CPUID), so forcing BF16 autocast there would run emulated BF16 and be slower.
- Open point: the 9V74 FP32 session (8.9 steps/min) is also far slower than FP32 on the 8573C (17.6) and
  than this container with AVX-512 disabled (23.7, see §3). So that VM probably also hid AVX-512 (torch
  falls back to AVX2 kernels) and/or shared its cores (SMT siblings, noisy neighbours). The old logs did not
  record the flags or the threads per core needed to tell; the new probe records them, so the next slow
  session will say which.

Nothing on our side selects the host: GitHub-hosted `ubuntu-latest` runners are assigned per job. The
remedy is to not depend on a fixed number of sessions (§4).

## 3. Safe FP32 speed-ups (`scripts/bench_train_cpu.py`, `reports/v12/bench_train_cpu.json`)

Real model shape (preset pi, 32k vocabulary, batch 8 × 512), random tokens, median of 10 steps, 4 threads,
this container (Xeon with AMX/AVX-512), each variant in a fresh process, same initial weights and batches:

| variant | steps / min | vs FP32 | final loss |
|---|---|---|---|
| FP32 (current) | 34.0 | 1.00 | 10.44653 |
| FP32 + fused AdamW | 34.1 | 1.00 | 10.44653 |
| FP32 + `torch.compile` | 33.9 | 1.00 | 10.44653 |
| BF16 autocast (native) | 56.2 | 1.65 | 10.44653 |
| FP32, AVX2 only (ATen/oneDNN/MKL limited to AVX2) | 23.7 | — | 10.44657 |
| FP32 + fused AdamW, AVX2 only | 24.4 | +3 % | 10.44657 |
| FP32, 3 threads / 2 threads | 26.2 / 18.0 | slower | — |

Conclusions:

- No safe FP32 change gives a real gain: fused AdamW is within noise (+3 % at most, AVX2), `torch.compile`
  gives nothing on this model. Neither was adopted; the update rule stays exactly as it is.
- Lower precision on FP32 hosts (emulated BF16, FP16) is not safe or not faster, and changing batch size,
  sequence length or evaluation cadence would change the training itself. None of that was done.
- The one adaptive change: on hosts that expose SMT siblings (threads per core > 1), each session times a
  few real steps with the vCPU count and with the physical-core count and keeps the faster (the vCPU
  count unless the other is > 5 % faster). The thread count changes speed only. On hosts without SMT
  nothing is timed.
- The real lever is the session count: a slow host costs time, not progress, once sessions continue
  until the target (§4).

## 4. Pretraining that always reaches its target (`pretrain_auto_v12.yml`)

`continue_pi_ml.yml` has a fixed 8 sessions; if hosts are slow, the run ends short of the target and then
runs SFT on whatever it has. The new workflow (generated by `scripts/gen_pretrain_auto.py`, checked by
`test_v12_training_ops.py`):

- Trigger: committing `PRETRAIN_AUTO.json` on the development branch only (never on `main`).
- Up to **40 sessions** chained; session k runs only while session k−1 reported `done == false` and either
  succeeded or still advanced the step (a session that failed after saving progress is continued, one
  that made no progress stops the chain). After the target every later session is skipped (no runner
  time). 40 sessions cover 100k further steps even at the slowest rate seen (2.5k per session).
- Exact resume: every session loads `hgai11_pretrain.last.pt` and refuses to start if it has no optimizer
  state; step, RNG, data counters and the LR plan are restored (`hgai11/train.py`). An unfinished plan
  keeps its own schedule; `lr`/`warmup` only start a new segment after a finished plan.
- Newest checkpoint only: the newest session artifact of the run (by number), else the configured source
  (`latest:<prefix>` = the newest artifact of that run). A listed artifact that fails to download is an
  error, never a silent fall-back to an older checkpoint.
- Kept in every session artifact (90-day retention instead of 30):
  `hgai11_pretrain.last.pt` (latest, with optimizer), `hgai11_pretrain.pt` (lowest validation loss so far),
  `hgai11_pretrain.best_before.pt` (the best checkpoint from before this continuation, copied once and
  carried along), the pretraining log, progress and runner records. Earlier artifacts and releases are
  never deleted or modified.
- No overlap: the same concurrency group as `continue_pi_ml.yml`, so a new run waits for a running one,
  and the config job also refuses to start while any other pi-ml training run is queued or in progress.
- After the target: SFT + evaluation start only if the newest checkpoint is at the target step. Either one
  SFT with full answer-level evaluation (`pi_ml_sft_eval.yml`) or the A/B/C/D ablation
  (`sft_ablation_v12.yml`, now callable with another config, `sft_init` and `require_step`).
  The SFT starting point is explicit: `"sft_init": "last"` = the target-step checkpoint.
- Never publishes a release and never deploys (checked by a test over all four workflow files).
- The chaining expressions were checked on GitHub with a mock chain (`chain_selftest.yml`; no training).

For 150k / 200k: set `source_run_id` to the finished 100k run, `source_artifact` to `latest:auto-pretrain`,
`target_step` to 150000 or 200000, `lr`/`warmup` for the new segment.

## 5. Important for the 100k evaluation: which checkpoint SFT starts from

`continue_pi_ml.yml` (and the 50k ablation) start SFT from `hgai11_pretrain.pt`, the **lowest-validation-loss**
file. In the 100k run that file is still the step-49,250 checkpoint (val 4.2863): after the LR re-warmup to
3e-4 at step 50,000 validation loss rose to 4.58 and has been falling since (4.40 at step 73,443), but has
not gone below 4.2863. If it never does, the SFT that run 50157104882 performs at its end is effectively
"49k + SFT", not "100k + SFT". Its result will be labelled that way and not taken as the 100k evaluation.
(Validation uses 4 batches, so differences under ~0.02 are noise; 4.40 vs 4.29 is not.)

The 100k evaluation therefore runs from `PRETRAIN_AUTO.json` with `"sft_init": "last"`, `"require_step": 100000`
(`SFT_ABLATION_100K.json`), the same four SFT mixes, settings and evaluation as the 50k ablation, so the
results compare directly. Nothing is approved, released or deployed from it without a separate decision.

## 6. Result: run 50157104882 reached step 100,000 (2026-12-19 09:20 UTC)

| session | CPU | BF16 | steps | steps / min | val_loss at end | best_val |
|---|---|---|---|---|---|---|
| 1 | Xeon 6975P-C | on | 50,000 → 61,899 | 41.7 | — | 4.2863 (step 49,250) |
| 2 | EPYC 9V45 | on | 61,899 → 70,900 | 31.6 | 4.427 | 4.2863 |
| 3 | EPYC 9V74 | off | 70,900 → 73,443 | 8.9 | 4.396 | 4.2863 |
| 4 | EPYC 7763 | off | 73,443 → 76,230 | 9.8 | 4.378 | 4.2863 |
| 5 | EPYC 9V74 | **on** | 76,230 → 82,034 | 20.4 | 4.318 | 4.2863 |
| 6 | EPYC 7763 | off | 82,034 → 84,863 | 9.9 | 4.2745 | 4.2745 (new) |
| 7 | Xeon Platinum 8573C | on (AMX) | 84,863 → 94,445 | 33.6 | 4.2061 | 4.2061 |
| 8 | EPYC 9V45 | on | 94,445 → 100,000 | 32.8 | 4.1843 | **4.1800 (step 99,500)** |

- Target reached inside the 8 fixed sessions (by the last one); 409.6M tokens processed in total (not all unique).
- Sessions 3 (FP32) and 5 (BF16) ran on the same CPU model, EPYC 9V74: a second direct case for §2.
- The lowest-validation-loss file is now step 99,500 (4.1800), so the run's own evaluate job SFTs from
  a ~100k checkpoint after all (not 49,250 as feared in §5). `PRETRAIN_AUTO.json` (run 50320693420) still
  starts after it: its first session finds step 100,000 and trains nothing, then the A/B/C/D ablation runs
  from the step-100,000 checkpoint (`sft_init: last`).

## 7. First 100k SFT result (run 50157104882, evaluate job; unapproved)

SFT 5,000 steps (LR 2e-4, 32 validation batches, default set + personality) from the step-99,500
checkpoint, evaluated with `eval_v12.py` next to the deployed 25k model on the same runner. The 50k
retry (run 50054285322, same SFT settings, from step 49,250) is the like-for-like comparison:

| | SFT best val | Raw strict | Raw partial | Raw correct | Guarded strict | Hybrid strict |
|---|---|---|---|---|---|---|
| deployed 25k (same runner) | — | 0.028 | 0.172 | 0.056 | 0.061 | 0.179 |
| 50k pretrain + SFT (50054285322) | 3.302 | 0.093 | 0.302 | 0.138 | 0.097 | 0.192 |
| **100k pretrain + SFT** | **3.287** | 0.087 | 0.274 | 0.087 | 0.098 | 0.187 |

- Automated screen: **not passed** (`raw_skill_keyword_screen` false; every other check true, INT8 top-1
  agreement 0.989). Not approved, not released, not deployed.
- Pretraining validation loss improved clearly (4.286 → 4.180) and SFT validation loss slightly
  (3.302 → 3.287), but **answer-level quality did not improve over 50k**: Raw and Guarded strict are within
  one SFT seed's noise, and Raw "correct" is lower (0.087 vs 0.138). Still ~3× the deployed 25k in Raw.
  More pretraining alone is not moving answer quality at this model size; the A/B/C/D ablation from the
  step-100,000 checkpoint (run 50320693420, running) shows whether the newer SFT data does.

## 8. A/B/C/D SFT ablation from the step-100,000 checkpoint (run 50320693420; unapproved research)

Auto run behaviour as designed: config found no other pi-ml run active, session 1 found step 100,000 and
trained nothing (`plan: done`), and every SFT job logged `init from hgai11_pretrain.last.pt (pretrain step
100000)`. Same mixes, SFT settings and evaluation as the 50k ablation (run 50232887045, `INPUT_DATA.md`).
Best-validation and final SFT checkpoints were the same step in every variant again.

"all strict" over every set, next to the deployed 25k model evaluated in the same run:

| variant | Raw 50k → 100k | Guarded 50k → 100k | Hybrid 50k → 100k |
|---|---|---|---|
| deployed 25k (same run) | 0.062 → 0.066 | 0.138 → 0.143 | 0.287 → 0.307 |
| A (existing SFT + persona) | 0.153 → 0.154 | 0.219 → 0.210 | 0.332 → 0.336 |
| B (+ inputs, state) | 0.175 → 0.192 | 0.235 → 0.230 | 0.337 → 0.349 |
| C (+ halluc) | 0.185 → 0.197 | 0.233 → **0.258** | 0.334 → **0.364** |
| D (balanced mix) | 0.191 → **0.200** | 0.225 → 0.248 | 0.338 → **0.364** |

100k detail (Raw / Guarded): greeting C .696/.739, D .587/.652; unknown input C .320/.495, D .338/.467;
language consistency .625–.659 everywhere; severe repetition in Raw A .052, B .047, C .040, D .041;
invented numbers in Raw 234 (D) – 300 (A) vs 458 for the deployed 25k; formulas 9 (D) – 49 (A) vs 90.
Arithmetic stays ~0 in Raw/Guarded (0.875 in Hybrid = calculator route, same as the 25k model).
Conversation-state repro: variants repeat the previous reply 0–2 times in 12 turns (deployed 25k: 0).

Reading:

- **Every quality target is still missed** by every variant (greeting ≥.95, arithmetic ≥.90, unknown ≥.90,
  language ≥.98, severe repetition <.01). No candidate; nothing approved, released or deployed.
- 100k vs 50k: small gains for the new-data mixes (B/C/D +0.01 to +0.03 strict); A unchanged. The deployed
  model also scored slightly higher in this run (newer runtime, language-routing fixes since the 50k run),
  so the like-for-like gain over the same-run 25k baseline is +0.003 to +0.03: inside one SFT seed's noise
  except C/D in Guarded/Hybrid. Consistent with §7: doubling pretraining barely moves answer quality at 26M.
- C and D are the best mixes at 100k; C is best on greeting/unknown in Guarded, D on invented numbers and
  formulas. Neither is a clear winner.
- Remaining failures are not pretraining length: language consistency (~0.64) is flat across 25k/50k/100k,
  Raw arithmetic is 0 (the model does not compute), and copying the previous reply after an
  "unknown word" turn persists (see `WEB_DIAGNOSIS.md`, `INPUT_DATA.md` next steps).
