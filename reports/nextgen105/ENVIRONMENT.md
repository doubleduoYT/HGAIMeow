# 105M training environment: runners, precision, threads, batch, GPU, corpus (2026-12-31)

The pretraining run 52868673463 keeps going. It was not stopped or restarted, and its checkpoints are untouched. Everything below was
measured beside it. Its own sessions use the workflow pinned at its start commit, so the changes here
take effect only in a later run that resumes from its last session.

## 1. GitHub-hosted runners (nextgen_bench.yml, run 52918729995)

**Setup:**
- Four jobs sampled the runner pool.
- A throwaway 105M model on random tokens: no checkpoint is read or written. Token values do not change the speed.
- Block 512, a full step (forward, backward, AdamW).
- Every runner had 4 vCPUs (2 cores with SMT), and torch picked 2 threads by default.

**Tokens/s** (micro-batch 2 / 4 / 8):

| CPU | native bf16 | fp32 2 thr | fp32 4 thr | bf16 2 thr | bf16 4 thr |
|---|---|---|---|---|---|
| Intel Xeon 6975P-C | yes (AMX) | 406 / 428 / 449 | 437 / 452 / 442 | 1087 / **1359** / 1258 | 1001 / 1105 / 1078 |
| AMD EPYC 9V45 | yes | 259 / 270 / 264 | 250 / 252 / 264 | 766 / **819** / 759 | 737 / 799 / 793 |
| AMD EPYC 9V74 | yes | 243 / 252 / 254 | 223 / 230 / 235 | 452 / 432 / 436 | 448 / **463** / 455 |
| Intel Xeon Platinum 8573C | no | 346 / 371 / 383 | **385** / 383 / 384 | — | — |

**Findings:**
- **Precision is the only setting that matters.** bf16 is 1.8–3.0× fp32 where the CPU has it. On the CPU without it,
  emulated bf16 would be slower, and `--amp auto` already falls back to fp32 there. Which CPU a session gets decides its speed:
  450 to 1,360 tokens/s.
- **Threads: 2 is right.** These runners have 2 physical cores. 4 threads gained at most 5% and often lost
  (bf16 on the 6975P: −19%).
- **Micro-batch:** 4 is the best or close to it everywhere, but the spread is under 10%. Changing the plan's batch of 8 is
  not worth it. `--micro-batch 4` (gradient accumulation; same data and schedule) is available for a later run.
- **Session 1 (231 tok/s, bf16 off) was a slow draw.** It is slower than any fp32 row here, likely a slower or busier host.
  From the next run on, each session logs its CPU, vCPUs and native bf16 (`machine` in status.json and in the start line).

**Duration, recomputed.** Assume the four sampled CPUs are equally likely, with the best setting each (`--amp auto`,
2 threads, micro-batch 4):

| | speed | 883M tokens (4-pass guard) | 2B tokens |
|---|---|---|---|
| mean of the samples | ~750 tok/s | ~14 days | ~31 days |
| worst sample (8573C, fp32) | ~385 tok/s | ~27 days | ~60 days |
| best sample (6975P, bf16) | ~1,360 tok/s | ~7.5 days | ~17 days |

- Sessions run back to back, one at a time, about 4.7 hours each.
- This replaces the 100-day figure in STATUS.md, which assumed every session would be as slow as session 1.

## 2. Free GPU: resuming the same run

**Code (`hgai12/pretrain.py`).**

| option | what it does | default |
|---|---|---|
| `--device cpu\|cuda\|auto` | moves the model, then loads the optimizer state onto it | cpu |
| `--threads` | torch threads | 0 = torch's own choice |
| `--micro-batch` | gradient accumulation within a step | 0 = whole batch at once |

On a GPU, precision is bf16 where the GPU has it. Otherwise it is fp16 with loss scaling, and the scaler state is saved in the checkpoint.

What stays the same:
- model and AdamW state;
- step and token count;
- the plan (batch 8 × 512, lr 4e-4, warmup 2,000, cosine to 2B tokens);
- the data position (numpy RNG state and the tokens-by-language counter);
- the corpus and the 32K tokenizer.

A checkpoint written on a GPU resumes on the CPU runners, and the reverse.

**Tests:**
- Resuming with another micro-batch and thread count reproduces the same weights in fp32: same RNG state and counters,
  weights within 1e-4 (`test_hgai12_pretrain`).
- In bf16, thread count alone already changes rounding by about 3e-3 after 4 steps. That is ordinary bf16 noise, not a change of the run.
- **The CUDA path is written but not run here:** this container has no GPU.

**Options without cost:**

| option | GPU | limits (check the provider's current terms) | fit |
|---|---|---|---|
| Kaggle Notebooks | T4 ×2 or P100 | weekly GPU quota (about 30 h), sessions up to 12 h, background runs ("Save & Run All") | best: long unattended sessions |
| Google Colab (free) | usually T4 | interactive, sessions end when idle, quota not published | short benchmarks |
| Others (SageMaker Studio Lab, Lightning AI free credits) | T4-class | sign-up approval or small monthly credits | possible, not set up |

- GitHub-hosted GPU runners are paid (larger runners), so they are excluded without the owner's approval.
- **Nothing was run on a GPU.** This session cannot reach kaggle.com or Colab and holds no account there.
- `notebooks/nextgen105_gpu_resume.ipynb` does the whole check in a free Kaggle or Colab notebook:
  1. clone, download the public corpus archive, verify its checksum;
  2. download the checkpoint (a read-only GitHub token as a notebook secret, or a release URL);
  3. benchmark with `hgai12.bench_pretrain --device cuda`;
  4. run a 300-step session from the real checkpoint;
  5. compute the remaining GPU-hours.

**Expectation, to be replaced by that benchmark** (an estimate, not a measurement):
- A T4 in fp16 trains a model of this size at roughly 10–25k tokens/s, about 15–30× the CPU runners.
- About 30 GPU-hours a week would then train 1–2.5B tokens a week.

**Rule for switching:** never run a GPU session and the CPU run from the same checkpoint at once, which would fork the run.
The switch would be:
1. let the current CPU session finish;
2. cancel the chained run between sessions;
3. train on the GPU from that session's checkpoint;
4. start a new CPU run with `resume` pointing at the GPU result.

This needs the owner's go-ahead because it stops the current run between sessions.

## 3. Corpus (corpus_audit.yml, run 52918907156; read-only)

**Overall** (220,814,530 tokens, 236,076 documents):
- **exact duplicate documents: 0**;
- repeated 64-token spans: 0.13%;
- near-duplicates (MinHash, Jaccard ≥ 0.8, sample of 59,985 documents): 0.02%;
- held-out leakage: 34 of 16,598 validation 64-token spans (0.2%) also occur in training.

| lang | tokens | share | repeated 64-token spans | short docs (<32 tokens) |
|---|---|---|---|---|
| ko | 48.2M | 21.8% | 0.12% | 2.9% |
| en | 44.0M | 19.9% | 0.03% | 0.3% |
| zh-Hans | 26.6M | 12.1% | 0.13% | 0 |
| ja | 22.2M | 10.0% | 0.36% | 0 |
| zh-Hant | 22.2M | 10.0% | 0.16% | 0 |
| ru | 22.1M | 10.0% | 0.05% | 0 |
| pt | 17.7M | 8.0% | 0.10% | 0 |
| es | 17.7M | 8.0% | 0.23% | 0 |

**Reading:**
- The corpus is already deduplicated and clean. More passes over it, not its quality, are the limit.
- 2B tokens would be about 9 passes, so the 4-pass guard stops at about 883M.
- The quality sample showed no replacement characters and almost no repeated lines.
- Documents with more than 30% letters of another script: ja 5.5%, zh-Hant 8.5%, zh-Hans 3.6%, ko 2.9%, ru 1.9%,
  0 in en, es and pt (run 52921565617). These are mostly Latin names and terms inside CJK text. Run 1 counted kanji
  as foreign in Japanese (77%); that was a bug in the audit script, fixed in run 2.

**Licensed expansion.** Every current source is in `data/sources/registry.json` with its checked license.

| step | source (license) | adds (estimate) |
|---|---|---|
| 1 | more of the same FineWeb-2 / FineWeb2-HQ shards for ko, ja, zh, ru, es, pt (ODC-By) | 300–500M tokens; the build used `scale` 0.5 |
| 2 | more FineWeb English (ODC-By; English is already 20%, so capped) | up to 100M |
| 3 | Wikipedia (CC BY-SA 4.0, attribution file kept) beyond `max_wiki_docs` 100,000 per language | 100–200M |
| 4 | Project Gutenberg public-domain books (already a source; more titles, 8 languages where available) | 20–50M |

- Each step goes through the same build (`build_v12_data.yml`): the same 32K tokenizer, the same EvalGuard protection
  of every evaluation set, deduplication and these audit numbers before it is used.
- About 700M unique tokens would keep 2B under 3 passes.
- Step 1 was fetched and measured (run 52933781695, 2026-12-31). Nothing was packed or trained.

**Step 1 measured** (FineWeb-2 / FineWeb2-HQ, FineWeb English; the 32K tokenizer):

| language | docs | tokens | share whose fingerprint is in the old corpus | new tokens |
|---|---|---|---|---|
| ko | 80,000 | 71.7M | 11.9% | 63.5M |
| ja | 160,000 | 131.8M | 18.0% | 108.9M |
| zh-Hans | 160,000 | 170.9M | 18.3% | 143.4M |
| zh-Hant | 102,065 | 108.1M | 21.3% | 85.7M |
| ru | 160,000 | 169.9M | 13.7% | 147.2M |
| es | 160,000 | 140.2M | 13.1% | 122.6M |
| pt | 160,000 | 119.7M | 15.0% | 102.1M |
| en | 120,000 | 107.3M | 41.1% | 63.4M |
| **total** | | **1,019.6M** | | **837M** |

- **About 837M new tokens.** That is more than the 700M needed to keep 2B tokens under 3 passes.
- **Korean is the smallest gain** (63.5M). Its FineWeb2-HQ config (`kor_Hang`) does not exist, so Korean came
  from FineWeb-2 only. Korean comes first in this model, so more Korean needs another source, such as more
  Wikipedia (step 3).
- **English overlaps the most** (41%). It stays capped as planned.
- **Next:** the data release (pack, EvalGuard, deduplicate against the old corpus) waits until the current
  session reaches its guard. The running pretraining is not changed.

**Packed: data v13** (corpus_pack.yml, run 52955853575, 2026-12-31; artifact `pi-ml-data-v13-pack`, 1.87 GB,
kept to 2027-03-31; not released, not trained).

**How it was built:**
- **Old corpus unchanged.** The old training tokens (220,814,530) are copied first, unchanged, and the new
  documents are appended after them.
- **Validation unchanged.** Validation (1,099,696 tokens) is the same file.
- **Same tokenizer.** The 32K tokenizer is checked by its hash.
- **Korean first.** Korean was packed first, so when near-duplicates compete, the Korean document is kept.

**Korean sources added for this pack:**
- Korean Wikipedia, Wikisource and Wikibooks (CC BY-SA 4.0), from the current dumps.wikimedia.org dumps.
  - The fetcher drops pages with the evaluation filter, the quality filter and the near-duplicate filter.
  - It masks personal data, as in every build.
- 240,000 more FineWeb-2 Korean documents (ODC-By 1.0, `scale` 6).
- Wikinews was left out: its license was not checked.

| lang | tokens | share | added |
|---|---|---|---|
| ko | 481,608,369 | 34.2% | 433,372,505 |
| en | 100,539,651 | 7.1% | 56,527,603 |
| ja | 129,495,148 | 9.2% | 107,287,738 |
| zh-Hans | 165,226,961 | 11.7% | 138,566,680 |
| zh-Hant | 105,914,145 | 7.5% | 83,717,823 |
| ru | 168,358,743 | 12.0% | 146,240,209 |
| es | 137,008,861 | 9.7% | 119,321,016 |
| pt | 119,172,550 | 8.5% | 101,476,324 |
| **total** | **1,407,324,428** | | **1,186,509,898** |

| source (license) | docs in | kept | tokens kept |
|---|---|---|---|
| Korean Wikipedia (CC BY-SA 4.0) | 278,753 | 238,586 | 201.6M |
| Korean Wikisource (CC BY-SA 4.0) | 6,281 | 5,857 | 22.6M |
| Korean Wikibooks (CC BY-SA 4.0) | 957 | 860 | 1.3M |
| FineWeb-2 Korean (ODC-By 1.0) | 320,000 | 223,932 | 207.8M |
| FineWeb-2 / FineWeb2-HQ, ja zh-Hans zh-Hant ru es pt (ODC-By 1.0) | 902,065 | 748,940 | 696.6M |
| FineWeb English (ODC-By 1.0) | 120,000 | 64,871 | 56.5M |
| **total** | **1,628,056** | **1,283,046** | **1,186.5M** |

**Dropped documents (345,010):**

| reason | docs | what it means |
|---|---|---|
| mostly_in_old_corpus | 245,281 | ≥ 50% of its 16-token fingerprints already in the old corpus |
| exact_duplicate | 68,771 | mostly the Korean FineWeb-2 rows fetched twice (step 1 and this fetch overlap) |
| near_duplicate_new | 9,122 | another new document already kept |
| overlaps_eval | 8,716 | text of an evaluation item |
| overlaps_validation | 8,196 | more than 2 fingerprints in the validation set |
| boilerplate, too_short, repetitive, date-heavy | 4,923 | quality filter |
| wrong_language | 1 | |

**Documents with more than 30% letters of another script** (kept):
- zh-Hant FineWeb2-HQ 11.8%;
- zh-Hans HQ 6.1%;
- ja and ko up to 4%;
- es, pt and en 0%.

As in the audit, these are mostly Latin names inside CJK text.

**Reading:**
- **Passes.** 1.41B tokens put 2B tokens at 1.4 passes, well under the 4-pass guard. Korean is now the largest
  language (34%).
- **What is next.** Using v13 means releasing it as a data release and pointing a later pretraining session at
  it. That is a separate step.
- **Training not changed.** The running 105M pretraining (run 52868673463) still reads the v12 corpus.
- **Attribution.** ATTRIBUTION.md and SHA256SUMS are in the artifact.

## 4. Milestones and the comparison with 26M

**Milestones:**
- A milestone is saved every 250M tokens (`hgai12_pretrain.tokens{N}M.pt`, model only, bf16), as a 90-day artifact
  (`nextgen105-milestones-k`).
- Before it expires, each milestone is copied to a permanent archive release, the same way the 26M checkpoints were
  (ARCHIVE_CHECKPOINTS.json).
- At about 750 tok/s, the first milestone comes after about 4 days.

**SFT and evaluation of milestones** is a separate experiment that starts at the first milestone:
- SFT with the same REL data as the 26M line and the same number of steps;
- the same scorers (core, rel10–rel15) in Raw;
- a side-by-side table against REL12A.

The SFT path for the 105M architecture (hgai12) still has to be written. It reuses hgai11's SFT data and chat format, which
the audit in reports/release/rel15/README.md checked.

**When to stop:** the 2B target stays the long-term goal. Pretraining can stop earlier if two milestones in a row add
nothing on those scores.
