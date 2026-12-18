# HGAIM V12 major upgrade — audit and roadmap (2026-12-17)

Two independent tracks: **A** = the deployed 26.45M model, continued (package `hgai11`);
**B** = a new ~100M model trained from scratch (package `hgai12`). Nothing in `hgai11` imports `hgai12`,
Track B checkpoints are never loaded by the Pi service, and no release, deployment or approval
record was created by this work.

## 1. Audit (verified against the repository and Actions)

| item | value | evidence |
|---|---|---|
| parameters | 26,450,304 | `hgai12.archcalc` reproduces it from the config (unit test) |
| tokenizer / context | 32,000 SentencePiece / 512 | `CONTINUE_PI_ML.json`, checkpoint asserts |
| processed tokens at 50k | 204.8M = 50,000 steps × 8 × 512 (processed, not unique) | session settings |
| V12 corpus | 220,814,530 unique tokens, 237,235 documents | data run 49777148926 (artifact 17013058263, archived as release 487026348) |
| best 50k candidate | Raw strict 0.093 / partial 0.302 (25k: 0.028 / 0.172) | run 50054285322, `TRAINING_50K.md` |
| active training | run 50157104882: 50k → 100k pretraining, session 1 of up to 8 | started 2026-12-17 21:06 UTC |
| other agents' work | branches `feature/hgaim-v1x-*`, `chatgpt/ai-approval-evidence`; open PRs #6–#19 | not touched |
| website / API code | not in this repository (private `HGAI` repository) | not touched |

Bottlenecks and regressions found:
1. **Noisy SFT checkpoint selection** (4 validation batches) kept a step-200 checkpoint in the first 50k SFT. Fixed: 32
   batches (default ≥ 32 used since), and the final SFT checkpoint is now evaluated too (`continue_pi_ml.yml`, de7f148).
2. **Personality**: warm expressions rose (Raw 11% → 35%) but suit the feeling only 3.5% of the time, and "no
   expressions" requests are obeyed in 50% (Raw). Next SFT data work.
3. **Weak languages** in Raw: en, es, ru strict ≤ 0.09 at 50k; es fell in Guarded.
4. **Compute**: CPU runners train the 26.45M model at ~3.6k tok/s and a 100M model at ~1.2–1.4k tok/s (bf16,
   4 cores, measured below). 2B tokens of a 100M model ≈ 16–20 days of one runner: see Track B.

## 2. Track A (26.45M) plan

| milestone | status |
|---|---|
| 50k | done; best candidate unapproved (automated screen failed on the skill keyword check) |
| 100k | running (run 50157104882); SFT with personality, LR 2e-4, 32 validation batches; best-val and final checkpoints both evaluated from the next run on |
| 150k, 200k | only if 100k improves held-out answers over 50k (not just loss) |

At every milestone: pretraining and SFT checkpoints kept (artifacts + `ckpt-archive-*` prereleases before expiry),
same held-out sets (635 answer items, 153 personality items), LR / validation loss / processed tokens / runner
CPU recorded in `TRAINING_50K.md` (100k report to follow).

## 3. Track B (~100M from scratch)

Architecture (all candidates): RMSNorm, RoPE, SwiGLU, tied embeddings, KV cache, **grouped-query attention**
(new), 1,024-token context, the same 32K tokenizer. Parameter counts are computed and checked against the real
tensors; runtime numbers are **measured** with the int8 numpy runtime in a fresh process (no torch), 1 thread,
native int8 kernel, random weights, 192-token prompt + 64 new tokens. Host: 4-core Xeon container (x86, AVX512-BF16).
**These are not Raspberry Pi measurements.**

| candidate | params | int8 MB | int4 MB* | KV fp32 @1024 | peak RSS (runtime only) | prefill tok/s | decode tok/s | train tok/s (bf16) | days for 2B tokens, 1 runner |
|---|---|---|---|---|---|---|---|---|---|
| A MHA 768×12 | 109.5M | 105.0 | 52.8 | 72 MB | 173.1 MB | 260 | 25.6 | 1,160 | 19.9 |
| B GQA 12:4, 768×12 | 100.1M | 95.9 | 48.2 | 24 MB | 151.6 MB | 269 | 28.4 | 1,384 | 16.7 |
| C GQA 10:2, 640×16 | 99.1M | 95.1 | 47.9 | 16 MB | 147.5 MB | 253 | 28.3 | 1,380 | 16.8 |
| D GQA 8:2, 512×24 | 98.2M | 94.3 | 47.5 | 24 MB | 148.0 MB | 241 | 27.5 | 1,262 | 18.3 |
| E GQA 14:2, 896×10 | 105.5M | 101.1 | 50.8 | 10 MB | 155.0 MB | 299 | 28.8 | 1,415 | 16.4 |
| F untied 640×14 | 109.8M | 105.3 | 53.0 | 14 MB | (no numpy runtime for untied heads) | – | – | 1,425 | 16.2 |
| reference: deployed 26.45M (ctx 512) | 26.5M | 25.5 | 12.9 | 24 MB @1024 | 76.3 MB | 1,009 | 96.4 | 3,597 | 6.4 |

\* int4 is arithmetic only (per-row scales); there is no int4 runtime yet.
Training compute (6·N·D plus attention): 1.2–1.5 ×10¹⁸ FLOPs for 2B tokens.

What this says, and what it does not:
- GQA cuts the KV cache 3–7× (72 → 10–24 MB at 1,024 tokens) and was also faster to decode here; MHA (A) costs
  ~22 MB more peak RSS than B. GQA is the right default.
- The bare runtime of a 100M int8 model peaks at ~150 MB on x86. The deployed 26.45M service peaks at ~122 MB on
  the Pi (server-reported) against 76 MB for the bare runtime here, i.e. ~46 MB of server overhead. Adding that to
  ~150 MB suggests ~200 MB for a 100M service — **a projection**: the 220 MB soft limit would be tight, and it must
  be measured on the Pi (ARMv7/ARM64) before any claim. fp16 KV would save 8–12 MB.
- Decode is ~3.4× slower than the 26.45M model on x86; on a Pi 3B that ratio would make 100M decoding several
  times slower than today. int4 halves the bytes read per token and is the main lever to investigate.
- Training 2B tokens on free CPU runners would take ~16–20 runner-days serially (≈ 80–100 sessions of 285 min).
  Not started: needs a decision on compute (GPU time, e.g. Colab, or parallel runners with data sharding).
- Quality ranking needs training: **pilot 1 (run 50185062125)** trains every candidate on the same 4.9M V12
  tokens with the same seed and 32 held-out batches. Results will be added here.

## 4. Data (section 5 of the request)

Already in place and reused: license-checked registry with expected licenses and `MANIFEST.json`
(`data/sources/registry.json`, 30 sources), PII masking and quality rules (`hgai11/dataprep.py`), MinHash
near-duplicate removal, evaluation-overlap index (`EvalGuard`, used by every training path), per-language token
statistics and unique vs processed tokens (`scripts/v12_data_report.py`), dataset archives with sha256
(`ckpt-archive-*`). Next: new sources for conversation, QA, math, code and translation in es/pt/ru/ja/zh
(probe + license review first), keeping raw text alongside tokens where licenses allow redistribution.

## 5. Community learning (HGAI Grow)

Backend implemented and tested (`hgai_grow/`, `reports/v12/HGAI_GROW.md`): consent, PII/spam/poisoning checks,
duplicates, contamination checks, rate limits, named moderators, audit log, versioned JSONL exports. Not deployed;
the website part belongs in the HGAI repository.

## 6. Not done in this round (and why)

- Website and API changes (sections 10 UI, 12): the code is in the private HGAI repository; nothing there was changed.
- int4 runtime, NEON int4 kernels, Pi measurements of Track B: need the Pi (owner) for ARM numbers.
- Full 2B-token training: blocked on compute decision (above) and on the pilot results.
- Corpus expansion build: next data build after source review; the current build is in use by the 100k run.

## Track B pilot results (CI, 2026-12-18; small-scale research, unapproved)

Pilot: run 50185062125, 7 candidates. Runtime measurements: rerun 50185733629 (the original runtime job failed on a missing tokenizer, fixed in ddcbd20).

Each candidate trained 1,200 planned steps × 4,096 tokens on the same data with a fixed seed. Validation used 32 batches.

| candidate | params | steps done | tokens | val loss | train tok/s | bf16 | runner CPU |
|---|---|---|---|---|---|---|---|
| A-mha-768x12 | 109.5M | 1200 | 4.92M | 6.334 | 1145 | yes | Xeon 6975P |
| B-gqa3-768x12 | 100.1M | **918** (time limit) | 3.76M | 6.405 | 218 | no | EPYC 7763 |
| C-gqa5-640x16 | 99.1M | 1200 | 4.92M | 6.398 | 352 | no | Xeon 8573C |
| D-gqa4-512x24 | 98.2M | **889** (time limit) | 3.64M | 6.618 | 212 | no | EPYC 7763 |
| E-gqa7-896x10 | 105.5M | 1200 | 4.92M | **6.320** | 736 | yes | EPYC 9V45 |
| F-untied-640x14 | 109.8M | 1200 | 4.92M | 6.418 | 460 | yes | EPYC 9V74 |
| v11-pi-26M (reference) | 26.5M | 1200 | 4.92M | 6.439 | 2748 | yes | Xeon 6975P |

Runtime, int8 numpy, 1 thread, x86 CI runner (**not a Raspberry Pi**):

| candidate | int8 MB | RSS after load | peak RSS | prefill tok/s | decode tok/s |
|---|---|---|---|---|---|
| A-mha-768x12 | 105.0 | 157.9 | 177.7 | 229 | 16.4 |
| B-gqa3-768x12 | 95.9 | 145.9 | 154.3 | 198 | 18.0 |
| C-gqa5-640x16 | 95.1 | 143.0 | 152.9 | 247 | 18.1 |
| D-gqa4-512x24 | 94.3 | 141.2 | 152.5 | 232 | 17.5 |
| E-gqa7-896x10 | 101.1 | 151.0 | 159.7 | 210 | 17.7 |
| F-untied-640x14 | 105.3 | – (not measured) | – | – | – |
| v11-pi-26M | 25.5 | 72.0 | 80.4 | 690 | 58.2 |

### Reading

- **The losses do not choose an architecture.**
  - At about 5M tokens (0.25% of the planned 2B), every candidate is between 6.32 and 6.44, including the 26M reference.
  - B and D stopped early on slower fp32 runners, so their numbers cover fewer tokens.
  - The differences are within what runner and step-count variation can explain.
- **GQA saves memory as calculated.** MHA (A) peaks at 177.7 MB; the GQA candidates at the same scale peak at about 152–160 MB.
- **Decode speed is about a third of the 26M model's** on the same machine: about 17–18 vs 58 tok/s.
  - On a Pi 3B that would be far below interactive speed, unless the Pi numbers turn out very differently.
  - That has to be measured on the Pi, not projected.
- **Training throughput:**
  - Without bf16/AMX, these runners do 210–350 tok/s, so 2B tokens would take months.
  - Even on the fastest runner (1,145 tok/s, A on Xeon 6975P), 2B tokens take about 20 days of continuous runner time.
- **Next step for Track B:**
  1. A longer pilot of two candidates (C and E) on the same runner type, for 50–100M tokens.
  2. A Raspberry Pi runtime measurement of the int8 exports.

  Full training is not started.
