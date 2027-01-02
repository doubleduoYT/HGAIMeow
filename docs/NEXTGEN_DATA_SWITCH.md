# 105M pretraining: switching from the V12 to the V13 corpus (2027-01-01)

**Approved by the owner on 2027-01-01.** Nothing here touches the 26.45M line, its releases or the Pi service. No
105M model is released or deployed.

## 1. The corpus

**V13** (corpus_pack.yml, run 52955853575):
- **Tokens:** 1,407,324,428 training tokens. The first 220,814,530 are the V12 corpus, byte for byte; 1,186,509,898
  were appended.
- **Validation:** unchanged (1,099,696 tokens, the same files as V12).
- **Tokenizer:** the same 32K SentencePiece model.

**Verification** (`scripts/verify_pack.py`, run by `corpus_release.yml`; any failure stops the release):

| check | what must hold |
|---|---|
| checksums | every file matches the pack's SHA256SUMS; the committed copy (`data/corpus/v13/SHA256SUMS`) is checked again at the start of every training session |
| tokenizer | same sha256 as the V12 corpus and as V13's meta.json |
| sizes | train.bin holds exactly 1,407,324,428 uint16 tokens; train.lang.bin one byte per token; meta.json agrees |
| token ids | every id below the vocabulary size (32,000) |
| base unchanged | the first 220,814,530 tokens and language codes are byte-identical to V12; every validation file is identical |
| document boundaries | the appended part ends with EOS; its EOS count equals the 1,283,046 kept documents; no empty document; the language code changes only right after an EOS |
| languages | only the 8 language codes; per-language counts equal meta.json |

Results (all ok, run 53118185074): `reports/nextgen105/V13_RELEASE.md`.

## 2. Licenses and where the data is kept

Full table: `data/corpus/v13/LICENSES.json`; `scripts/check_corpus_licenses.py` refuses a source missing from it.

| source | tokens in V13 | license | public redistribution |
|---|---|---|---|
| FineWeb-2, FineWeb2-HQ, FineWeb English | 961.0M added (and part of V12) | ODC-By 1.0 (the database) | **unclear**: the page text stays its authors'; CommonCrawl terms |
| Korean Wikipedia, Wikisource, Wikibooks | 225.5M added | CC BY-SA 4.0 | yes, with attribution, under CC BY-SA 4.0 |
| V12 base | 220.8M | mixed; contains FineWeb text | **unclear** |

**Packed tokens are the text.** Packed tokens decode back to the text with the public tokenizer, so publishing
them is publishing the text. V13 is therefore **not** a public GitHub release.

**Where the training copy lives:**
- **Main copy:** the Actions cache of the development branch (key `pi-ml-data-v13-52955853575`). Only this
  repository's workflows can read it.
- **Fallback:** the pack run's artifact.

**Exposure that exists today** (not changed by this switch; the owner decides):
- The V12 archive releases (`ckpt-archive-pi-ml-data-v12-49777148926` and the earlier `…-49260992753`) are
  public pre-releases and contain FineWeb text as tokens.
- The artifacts `pi-ml-data-v13-pack` (tokens) and `corpus-pack-korean` (raw FineWeb and Wikimedia text) of run
  52955853575 can be downloaded by any signed-in GitHub user, because the repository is public. They expire on
  2027-03-31.

**Cache limits:**
- The cache is evicted after 7 days without use, or when the repository's caches pass 10 GB.
- A session that misses it downloads the artifact, checks it and stores it again. That works until the artifact
  expires (2027-03-31).
- For durable private storage, a private repository (or other private storage) is needed; the owner decides.
- The Korean Wikimedia dumps are "latest", so a rebuild would not reproduce V13 byte for byte.

## 3. Switching without restarting the run

`hgai12/pretrain.py --data-version v13` on a V12 checkpoint
(`apply_data`; tests in `test_nextgen_data_switch.py`).

**Carried over unchanged:**
- model weights and AdamW state;
- step and cumulative tokens;
- the plan: learning rate, warmup, `total_steps` (cosine schedule to 2B tokens), batch and block;
- both RNG states (numpy and torch);
- tokens trained per language.

**Refused:**
- a corpus that does not extend the checkpoint's: meta.json `expansion.base_train_tokens` must equal the old
  size;
- a changed corpus without a new `--data-version`;
- a second expansion: it needs `apply_data` extended first.

**Recorded in the plan:**
- `data_history`: V12 with the step and token count where it ended.
- `data`: V13 with:
  - the switch step and tokens;
  - the spans and their weights;
  - the tokens per language at the switch.

### Sampler and RNG state when the data length changes

**Why there is nothing to reposition.** The sampler keeps no position, epoch or permutation state. Every window
start is drawn from the numpy generator (`rng.integers`), and the checkpoint stores that generator's state.

**What the restored generator does.** It draws over the longer file: a different window sequence than V12
would have given, but the same sequence on every resume. A split resume after the switch gives bit-identical
weights to one uninterrupted session (tested).

**What does not apply.** No epoch counter or shuffled index has to be rebuilt, so the length change cannot skip
or repeat a planned part of an epoch.

**Epoch guard.** `--max-epochs 4` now counts against 1.407B unique tokens (cap 5.6B tokens), above the 2B target.

### Balanced sampling of old and new data

**Why not uniform.** Uniform sampling over V13 would give the V12 part 15.7% of the draws. But V12 was already
trained on for the first ~80M tokens, so at 2B it would have had more passes than the new data.

**The weights.** The switch fixes two span weights so both reach the same expected passes at the target:

    P = target / (old + new)          (2B / 1.407B = 1.421 passes)
    w_old = (P × old − trained_so_far) / (target − trained_so_far),   w_new = 1 − w_old

- **Estimate.** With ~79M tokens trained at the switch, w_old ≈ 0.122 and w_new ≈ 0.878. Both parts reach 1.421
  passes.
- **Stored.** The weights are stored in the plan and reused by every later session.
- **No mixing at the boundary.** A window never crosses the old/new boundary.

**Expected share of the remaining ~1.92B tokens by language** (estimate; the log records the real counts):

| ko | en | ja | zh-Hans | zh-Hant | ru | es | pt |
|---|---|---|---|---|---|---|---|
| 34.7% | 6.6% | 9.2% | 11.7% | 7.4% | 12.0% | 9.8% | 8.5% |

Korean stays the largest language, as planned.

## 4. What is recorded

**Tokens** (every evaluation line of `pretrain.log.jsonl` and `status.json`):
- `tokens_by_lang`: cumulative, V12 part included;
- `tokens_by_lang_since_switch`;
- `tokens_by_span`: V12 part vs appended part, since the switch.

**Per-language evaluation** (`milestones.jsonl`, also inside each milestone file):
- **When:** once at the switch, before any V13 step, then at every 250M cumulative tokens.
- **What:** held-out loss per language, on the fixed V12/V13 validation files (`val.<lang>.bin`). The windows are
  the same every time (seed 1234).
- **Milestone models:** bf16, kept 90 days as `nextgen105-milestones-N`.

**Target:** 2B cumulative tokens, unchanged.

## 5. Rollback

**What is kept:**
- **V12 corpus:** the archive release, not changed.
- **V12 checkpoint the new run starts from:** re-uploaded by the new run as `nextgen105-start-checkpoint` (90
  days). The old run's session artifacts are kept 30 days.

**To roll back:** set `data.version` to `v12` in NEXTGEN_PRETRAIN.json and resume from that artifact. A V13
checkpoint is refused on V12, by design.

## 6. How the switch was made

**The constraint.** The running run (52868673463) chains its sessions inside one workflow run, fixed at its start
commit, so its next session would read V12 again.

**The procedure:**
1. Wait until its session 8 finishes and uploads its checkpoint.
2. Cancel the run while session 9 is still setting up, before any training step. Nothing trained is lost.
3. The new run (NEXTGEN_PRETRAIN.json: `data.version` v13, `resume` = run 52868673463, artifact `latest`)
   resumes from session 8.

**Done on 2027-01-01:**
- Session 8 ended at 13:57 UTC with the checkpoint `nextgen105-session-8`.
- Run 52868673463 was cancelled at 13:58:49, while session 9 was still installing torch.
- The new run **53148518042** started at 13:59. Its config resolved `latest` to `nextgen105-session-8`.

### 6.1 The first V13 session (run 53148518042, s1: 14:00–18:45 UTC)

| check | result |
|---|---|
| corpus source | the public artifact `pi-ml-data-v13-pack`. The stored token cannot reach the private repository (404; TRAINING_DATA_STORAGE §3). All 14 files matched `data/corpus/v13/SHA256SUMS`. |
| resume | from step 22,904, 93,814,784 tokens: exactly where V12 session 8 ended |
| learning rate | 0.0003983 at step 23,000, against 0.0003986 at 21,000 in session 8: the same cosine schedule, continuing |
| weights at the switch | V12 part 0.1154, appended part 0.8846, as planned (about 0.12 / 0.88) |
| sampled since the switch | 7,200,768 tokens: V12 part 11.6%, appended part 88.4% |
| session end | step 24,662, 101,015,552 cumulative tokens; stopped on time (280 minutes); s2 started at 18:45 |

**Tokens by language since the switch** (sampled, against the plan in §3):

| language | tokens | share | planned |
|---|---|---|---|
| ko | 2,554,427 | 35.5% | 34.7% |
| en | 508,312 | 7.1% | 6.6% |
| ja | 617,940 | 8.6% | 9.2% |
| zh-Hans | 836,078 | 11.6% | 11.7% |
| zh-Hant | 536,043 | 7.4% | 7.4% |
| ru | 835,880 | 11.6% | 12.0% |
| es | 716,851 | 10.0% | 9.8% |
| pt | 595,237 | 8.3% | 8.5% |

**Validation (the same V12 validation set):**

| when | val loss | val bpb |
|---|---|---|
| V12, session 8, step 21,000 | 4.5532 | |
| V13, step 23,000 | 4.5443 | 1.7152 |
| V13, step 24,000 | 4.5562 | 1.7197 |

- **Validation held steady.** Training loss rose (4.48 → 4.76 over the session) because the new text is new to the
  model; validation stayed within ±0.01.
- **Per language, at the switch step** (the V12 model): ko 4.736, en 3.790, ja 4.402, zh-Hans 5.143, zh-Hant 5.042,
  ru 4.249, es 4.213, pt 4.315. This is the baseline for the 250M-token milestones.

**Speed: to watch.**
- This session ran at 436 tokens/s (1,758 steps). V12 sessions ran at 765–1,010 tokens/s (s4 784, s7 1,010, s8 765).
- Same torch (2.16.0), threads (2) and batch. The machine was an AMD EPYC 9V74 with 4 logical CPUs; the V12 sessions
  did not record their CPU model, so a slower machine cannot be ruled out.
- The sampling code only adds a span choice per window, and the per-language evaluation adds 64 forward batches
  every 1,000 steps. Neither explains a 1.75× slowdown.
- **Session 2 settled it: the machine.** Session 2 (18:45–23:28 UTC) ran on an Intel Xeon 6975P-C with 4 logical
  CPUs, at 1,214 tokens/s and 4,955 steps. That is faster than any V12 session, on the same V13 data and code. The
  data path is not the cause. The hosted runner pool mixes machines, and session 1 got the slower one.

**Session 2** (step 24,662 → 29,617; 121,311,232 cumulative tokens):

| step | learning rate | train loss | val loss | val bpb |
|---|---|---|---|---|
| 25,000 | 0.000398 | 4.613 | 4.5629 | 1.7223 |
| 26,000 | 0.0003978 | 4.327 | 4.5636 | 1.7225 |
| 27,000 | 0.0003977 | 4.758 | 4.5685 | 1.7244 |
| 28,000 | 0.0003975 | 4.525 | 4.5410 | 1.7140 |
| 29,000 | 0.0003973 | 4.131 | 4.5426 | 1.7146 |

Validation reached a new best (4.541 at step 28,000).

**Session 3** (23:28–04:13 UTC) ran on an AMD EPYC 7763, which has no native bf16, so it trained in fp32 as designed.
It reached 234 tokens/s and 956 steps (step 30,573; 125,227,008 cumulative tokens), with val loss 4.5286 at step
30,000, a new best.

**The machine decides the pace** (same code, data, torch and threads):

| CPU | tokens/s | tokens in one 280-minute session |
|---|---|---|
| Intel Xeon 6975P-C (AMX bf16) | 1,214 | about 20M |
| AMD EPYC 9V74 (AVX-512 bf16) | 436 | about 7M |
| AMD EPYC 7763 (fp32) | 234 | about 4M |

- **Projection.** At the three V13 sessions' average (about 10M tokens a session), the remaining 1.87B tokens to
  2B would take about 180 sessions. That is more than this run's 120, so a further run would resume with
  `latest`.
- **Options, none taken** (the run is fixed at its commit, so any change applies to the next run):
  - Skip the slowest machine: end a session at once on a CPU without native bf16 and let the next job draw
    another machine. It costs a few minutes a draw, and the gain depends on the pool's mix, which three sessions
    do not show.
  - A larger or paid runner. That needs the owner's approval.
  - A smaller goal per stage: the 250M milestones (at 250M, 500M, ...) are recorded either way. The corpus again came from the public artifact, with every
checksum matching; the token still cannot reach the private repository.

## 7. English technical and programming knowledge (review; not in V13)

**The gap.** English is 7.1% of V13 and about 6.6% of the remaining draws. English FineWeb is general web text,
so technical and programming coverage is thin.

**Candidates for a later V14:**

| source | license | public redistribution | note |
|---|---|---|---|
| English Wikipedia, computing / science / mathematics | CC BY-SA 4.0 | yes, with attribution | the same dump pipeline as the Korean wikis |
| Python documentation (beyond the tutorial already in) | PSF 2.0 | yes, with the notice | |
| The Rust Programming Language book | MIT / Apache-2.0 | yes | |
| MDN Web Docs | prose CC BY-SA 2.5, code CC0 | yes, with attribution | |
| FineWeb-Edu (English, educational filter) | ODC-By 1.0 | unclear (as FineWeb) | training only; no public release |
| The Stack v2 / permissive code | per-file licenses; gated terms | unclear in packed form | needs the per-file notices; not recommended yet |

**Proposal.**
- **Amount:** 60–100M English technical tokens from the first four sources. That lifts English to about 10% and
  keeps Korean above 30%.
- **Cost:** it needs a new pack and a second switch (`apply_data` extended for a second expansion).
- **Status (2027-01-01):** the candidate is built and reviewed below. It is not packed into any corpus.

### 7.1 The candidate (private release `en-tech-candidate-53131235356`)

**How it was built:**
- Built by `scripts/fetch_en_tech.py` at commit ab12590, in the private data repository's `build_en_tech.yml`.
- It uses the corpus tokenizer, with its sha256 checked.
- It is stored only there, in the private repository.

| source | license (checked in the fetched files) | docs kept | tokens |
|---|---|---|---|
| Python 3.13 docs (text archive from docs.python.org) | PSF License v2, examples 0BSD | 456 / 512 | 5,076,154 |
| The Rust Programming Language (rust-lang/book, commit 0dc9b6b) | MIT or Apache-2.0 | 107 / 112 | 454,152 |
| MDN Web Docs (mdn/content, commit 7dedd04) | prose CC BY-SA 2.5, code samples CC0 | 13,908 / 14,826 | 19,098,521 |
| Kubernetes docs (kubernetes/website, commit 03dcb4c) | CC BY 4.0 | 1,073 / 1,792 | 4,595,889 |
| English Wikipedia, technical articles (wikimedia/wikipedia 20231101.en, 8 shards) | CC BY-SA 4.0 / GFDL | 6,790 / 6,798 | 12,542,774 |
| **total** | | 22,334 | **41,767,490** |

**License check.**
- Each source's license file is read from what was fetched, and the build stops if the expected text is missing.
- For Wikipedia, the dataset card is what states the license.
- All four licenses allow redistribution with attribution; the two CC BY-SA sources (MDN prose, Wikipedia) also
  require that copies stay under the same license.
- `ATTRIBUTION.md` in the release lists each source and its commit.
- This candidate is the first English data whose public release terms are clear, unlike FineWeb.

**Quality review.** A sample of every source was read, and two problems were fixed (commit ab12590):
- MDN's HTML examples had lost their tags. The HTML cleaner had run inside code blocks; code blocks are now kept as
  written.
- 76 of the Rust book's 107 chapters had `{{#rustdoc_include ...}}` lines where their code listings belong. The
  listings are now included.
- Still in the text: the Python docs' ASCII tables and some fence labels, such as MDN's `live-sample___...`. Both are
  harmless.
- Filters: short pages, link-list pages and near duplicates were dropped (counts in `report.json`).

**Overlap with V13.**
- 0.05% of the candidate's 16-token fingerprints are already in V13's English part (12.6M fingerprints).
- No document is mostly old, so 41.75M tokens are new.
- The check ran against the English part only (`expansion_overlap.py --old-lang en`), because the whole-corpus set
  does not fit the private runner's 7 GB.

**Effect if it were added** (not decided):
- English would go from 100.5M to about 142M training tokens, that is from 7.1% to about 9.8% of about 1.45B.
- Korean would stay above 33%.
- 60–100M tokens, as proposed, would take more Wikipedia shards (8 of 41 were read, about 1.6M tokens each).

**Not done without a decision:** packing it (a V14), a second switch, and any public release.
