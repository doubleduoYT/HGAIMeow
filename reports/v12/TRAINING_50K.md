# V12 milestone 1 — 25k → 50k continuation

Status on 2026-12-16: **running** (nothing below is a result yet, except the data build).

## Data build (completed)

- Run 49777148926 (commit 8a28b7c), job 153350617026, success, 10:39–14:53 UTC.
- Artifact `ml-training-data` id 17013058263 (320.5 MB, expires 2027-01-15).
- Same 32K SentencePiece tokenizer as the 25k model.
- Pretraining corpus: 237,235 documents, 220,814,530 tokens (unique corpus tokens, not processed tokens).
  Share is limited by zh-Hant (all available zh-Hant documents are used).

| lang | token share | target |
|---|---|---|
| ko | 0.2184 | 0.22 |
| en | 0.1993 | 0.20 |
| ja | 0.1006 | 0.10 |
| zh-Hans | 0.1207 | 0.12 |
| zh-Hant | 0.1005 | 0.10 |
| ru | 0.1002 | 0.10 |
| es | 0.0801 | 0.08 |
| pt | 0.0801 | 0.08 |

- 25k → 50k processes 25,000 × 8 × 512 ≈ 102.4M tokens, about 0.46 passes over this corpus.
- SFT: default 49,999 train / 2,364 val; control 34,377 train / 1,632 val; 330 eval-overlapping rows removed in the build.
- Leak audits in the build: SFT 0 (exact, span, near-duplicate, answer); corpus sample (every 20th, 11,862 docs) 0 hits.
- The personality set (3,324 train rows) is merged into the default variant only, just before SFT,
  so it is about 6% of the default training set; the merged set is leak-audited again and SFT stops on any leak.

## Continuation run

- Started by commit 5205a95 (CONTINUE_PI_ML.json), run 49825746619.
- From run 49477336808, artifact `ml-continue-pretrain-4` (25k), to step 50,000; lr 3e-4, warmup 500.
- SFT 5,000 steps per variant (default, control), best validation loss kept, capped at 220 minutes.
- Evaluation: Raw, Guarded and Hybrid for default, control and the 25k model, including the personality benchmark.
- Candidates are unapproved. Nothing is released or deployed by this run.

## Progress (checked 2026-12-16 23:31 UTC)

- Session 1 (job 153520170844, 14:55–19:42 UTC): steps 25,000 → 30,007 in 285 minutes, about 17.6 steps/min.
  The runner (Xeon Platinum 8573C, 4 CPUs) has no native bf16, so it trains in fp32; the 25k run's sessions were about twice as fast.
- Validation loss on the new V12 corpus: 4.5526 at step 25,250, then 4.63–4.70, 4.6445 at step 30,007.
  It is measured on the rebalanced corpus, so it is not comparable with the 25k run's validation loss.
- Session 2 (job 153739634804) started 19:42 UTC.
- At this speed the four sessions end near step 45,000, not 50,000. SFT and evaluation still run from the last pretraining checkpoint.
  Reaching 50,000 would need a further continuation after this run finishes (no second run is started while this one is active).

## Progress (checked 2026-12-17 04:24 UTC)

- Session 2 (job 153739634804, 19:42–00:28 UTC): steps 30,007 → 35,023, same fp32 runner type.
  Validation loss 4.5974 (31k) → 4.5629 (32k) → 4.5478 (34k) → 4.5353 (35k); best 4.5273.
- Artifacts: `ml-continue-pretrain-1` id 17041327968, `ml-continue-pretrain-2` id 17065590450.
- Session 3 (job 153930796820) started 00:28 UTC.

## Progress (checked 2026-12-17 07:56 UTC)

- Session 3 (job 153930796820, 00:28–05:14): fp32 runner. Session 4 (job 154065181007, 05:14–07:48): a bf16 runner
  (avx512_bf16, autocast on), so it reached the target: **step 50,000**, validation loss 4.2876 (best 4.2863),
  204.8M tokens processed since the start of training (not unique tokens).
- Pretraining artifacts: `ml-continue-pretrain-3` id 17082074034, `ml-continue-pretrain-4` id 17091464263 (step 50,000).
- **evaluate (control) failed** (job 154136864819) after one minute: `work/build/sft_control/train.jsonl` did not exist.
  Cause: build_v12_data.yml built the control set but did not upload it (its upload list had only `work/build/sft/`).
  The SFT step would have failed the same way; the merge step only failed first. No SFT ran for control.
- evaluate (default) (job 154136864846) is running: merge + leak audit, then SFT.
- Fix (commit 37c30b4): the data build now uploads the control set; build_v12_sft.yml rebuilds both SFT sets
  (run 50005116011) and requires the default set to be byte-identical to data run 49777148926;
  continue_pi_ml.yml gained mode `sft-only`, which trains the control SFT from `ml-continue-pretrain-4` of this run
  without repeating pretraining. That control run is started only after the SFT build passes.

## Control SFT set rebuilt (2026-12-17)

- Run 50005116011 (current code): default set did not match (48,048 vs 49,999 train rows); nothing uploaded.
- Run 50010274852 (data code pinned to 8a28b7c, the data build's): default set byte-identical to data run 49777148926
  (train sha256 5f07b8db…0c0e3, val 807fdc10…0be). Control train sha256 6c7c40bf…9b19. Artifact `ml-sft-data` id 17097737116.
  Leak audit with the build's protection: 0. With the current protection (personality held-out set etc.): 55 rows,
  which the merge step removes before SFT; the audit after the merge is fatal.
- The control-only run (mode `sft-only`, CONTINUE_PI_ML.json) is queued behind run 49825746619 (same concurrency group).

## Progress (checked 2026-12-17 11:05 UTC)

- evaluate (default) job 154136864846: merge + leak audit passed (07:49–08:00); SFT running since 08:00
  (cap 220 minutes, so it ends by about 11:40); diagnostics and the answer-level evaluation follow.
  The candidate artifact upload runs even if a later step fails.
- Control-only run 50016620742 is queued behind this run.

## Default candidate result (run 49825746619, job 154136864846; x86 CI, not Pi)

Artifact `ml-continue-candidate-unapproved` id 17114409443 (unapproved). Reports read through show_reports run 50053907657.

- Personality merge: +3,172 train / +152 val personality rows (5.97% of train); 4 overlapping rows dropped;
  leak audit after the merge 0 (train 53,143, val 2,516).
- SFT: stopped by the 220-minute cap at step 4,752 of 5,000. Peak LR 2e-4 (the `run_hgai11.py sft` default; an earlier version of this report said 6e-4, which was wrong: the log shows lr 1.998e-4 at step 200), 4 validation batches.
  Validation loss: 3.6733 at step 200 (lowest), 3.89–3.97 at 400–1,600, 3.74 at 4,000.
  **The kept checkpoint (lowest validation loss) is therefore the step-200 one**: about 70k SFT tokens of 1.65M.
  The step-4,752 checkpoint (`hgai11_sft.last.pt`) is in the same artifact and has not been evaluated.
- INT8 vs fp32 top-1 agreement 0.9924.

Answer-level evaluation, same runner, 635 items (strict / partial):

| mode | 25k | 50k default | note |
|---|---|---|---|
| Raw | 0.028 / 0.172 | 0.031 / 0.107 | website 30: strict 1→0, partial 7→2 |
| Guarded | 0.061 / 0.143 | 0.057 / 0.133 | robustness 0.5→0.81 |
| Hybrid | 0.179 / 0.308 | 0.184 / 0.326 | answers_78 unchanged 0.537 |

Personality benchmark (153 held-out items):

| | Raw 25k | Raw 50k | Guarded 25k | Guarded 50k | Hybrid 25k | Hybrid 50k |
|---|---|---|---|---|---|---|
| strict | 0.078 | 0.118 | 0.098 | 0.092 | 0.092 | 0.105 |
| warm: any expression | 0.113 | 0.096 | 0.609 | 0.600 | 0.843 | 0.870 |
| warm: fits the feeling | 0 | 0.009 | 0.026 | 0.026 | 0.043 | 0.052 |
| none-style compliance | 0.917 | 0.917 | 0.583 | 0.083 | 0 | 0 |
| identity | 0.333 | 0.333 | 0.333 | 0 | 0.667 | 0.667 |
| ko ends in 다냥 | 0.395 | 0.031 | 0.209 | 0.008 | 0.705 | 0.674 |

Verdict: **not an improvement**; Raw website answers got worse. Not a release candidate. The personality set was
barely trained (step-200 checkpoint), so this run does not measure its effect yet.

Next (planned): after the queued control run (50016620742, same settings, for a like-for-like comparison) has
started — a new CONTINUE_PI_ML.json commit while it is still pending would cancel it — run `sft-only` for both
variants with a lower SFT peak LR and more validation batches (now configurable: `sft_lr`, `sft_eval_batches`).


## Control candidate (no personality set) — run 50016620742, completed

- Mode sft-only from ml-continue-pretrain-4 of run 49825746619 (step 50,000); SFT data control set from run 50010274852 (34,377 train rows); evaluate job 154305162890, success.
- Artifact `ml-continue-candidate-unapproved-control` id 17140091730 (unapproved; not released or deployed). Reports printed by show_reports run 50104505385.
- SFT: all 5,000 steps in 205 min, peak LR 2e-4, 4 validation batches. Validation loss fell almost steadily (3.078 at step 200, 2.8632 at 3,000, best 2.7643 at 5,000), so the kept checkpoint is the final one. INT8 top-1 agreement 0.9674.
- The default variant, same LR and pretrain checkpoint, had its best validation loss at step 200 (3.6733) and stayed at 3.72–3.97 after it. The two validation sets differ (default adds 152 personality rows to a different SFT build), so the losses are not directly comparable; the point is the shape of the curve. The cause is not yet established; candidates are the personality merge and the noisy 4-batch validation. Run 50054285322 (both variants, 32 validation batches) tests the second.

Answer-level evaluation, strict / partial (25k → 50k control; default 50k for reference):

| mode | all | answers_78 | web_regression_30 | web_robustness | heldout_skills | heldout_persona |
|---|---|---|---|---|---|---|
| Raw | .028/.172 → .051/.193 | .056/.074 → .019/.111 | .033/.233 → .133/.167 | .000/.062 → .062/.125 | .003/.115 → .025/.140 | .078/.340 → .105/.359 |
| Guarded | .061/.143 → .061/.152 | .037/.037 → .019/.019 | .067/.100 → .133/.233 | .500/.500 → .125/.125 | .028/.123 → .042/.146 | .098/.196 → .098/.203 |
| Hybrid | .179/.308 → .172/.311 | .537/.556 → .537/.556 | .233/.367 → .267/.433 | .750/.812 → .438/.500 | .132/.258 → .126/.258 | .092/.275 → .105/.307 |

Default 50k (all items): Raw .031/.107, Guarded .057/.133, Hybrid .184/.326.

Personality benchmark (153 held-out items), 25k → control:

| mode | warm expression | suits feeling | none-compliance | identity |
|---|---|---|---|---|
| Raw | .113 → .174 | .000 → .017 | .917 → 1.000 | .333 → .333 |
| Guarded | .609 → .530 | .026 → .026 | .583 → .500 | .333 → .333 |
| Hybrid | .843 → .852 | .043 → .043 | .000 → .000 | .667 → .667 |

Reading:
- Control is better than 25k in Raw (all strict .028 → .051, skills, website regression strict 1 → 4 of 30) and better than the default 50k candidate in Raw; it is mixed elsewhere: answers_78 and web_robustness fell in Raw/Guarded/Hybrid (robustness has only 16 items).
- Without personality data the personality numbers barely move, as expected; feeling fit stays near zero.
- Not a release candidate: Hybrid is flat overall and robustness regressed. No approval record is written.

## SFT retry with 32 validation batches — run 50054285322, completed

- Mode sft-only, both variants from ml-continue-pretrain-4 of run 49825746619 (step 50,000), same data as before; peak LR 2e-4 (unchanged, see the correction above), only `--eval-batches` 4 → 32. The run's CONTINUE_PI_ML.json note still says the first run used 6e-4; that note is wrong and was left untouched so as not to start a new run.
- Jobs: evaluate (default) 154483448917, evaluate (control) 154483448939, both success. Artifacts (unapproved, not released, not deployed): `ml-continue-candidate-unapproved` id 17157509988, `ml-continue-candidate-unapproved-control` id 17163296984. Reports printed by show_reports run 50156186613.
- Default SFT: validation loss 3.5496 (step 200) → 3.4938 (2,000) → 3.3860 (3,200) → 3.3022 (5,000, best, kept). All 5,000 steps ran. So the step-200 checkpoint of the first run came from noisy 4-batch validation, not from the personality merge. INT8 top-1 agreement 0.9696.

Answer-level evaluation, all 635 items, strict / partial:

| mode | 25k | 50k default (1st, step 200) | 50k control (1st) | 50k control (retry) | **50k default (retry)** |
|---|---|---|---|---|---|
| Raw | .028/.172 | .031/.107 | .051/.193 | .054/.189 | **.093/.302** |
| Guarded | .061/.143 | .057/.133 | .061/.152 | .062/.144 | **.097/.180** |
| Hybrid | .179/.308 | .184/.326 | .172/.311 | .175/.315 | **.192/.325** |

Default retry by set, 25k → 50k (strict/partial):

| set | Raw | Guarded | Hybrid |
|---|---|---|---|
| answers_78 | .056/.074 → .093/.185 | .037/.037 → .074/.074 | .537/.556 → .537/.556 |
| web_regression_30 | .033/.233 → .167/.233 | .067/.100 → .133/.167 | .233/.367 → .267/.433 |
| web_robustness (16) | .000/.062 → .750/.812 | .500/.500 → .750/.750 | .750/.812 → .750/.812 |
| heldout_skills | .003/.115 → .042/.224 | .028/.123 → .053/.140 | .132/.258 → .137/.263 |
| heldout_persona | .078/.340 → .131/.484 | .098/.196 → .131/.255 | .092/.275 → .124/.314 |

Raw by language (strict/partial), 25k → default retry: ko .032/.264 → .240/.432; en .026/.171 → .039/.171; ja .014/.145 → .072/.362; zh-Hans .014/.145 → .043/.275; zh-Hant .045/.194 → .090/.328; ru .043/.087 → .087/.188; es .015/.162 → .015/.265; pt .030/.134 → .045/.299. Guarded es strict/partial fell (.029/.132 → .015/.103); Hybrid ja partial fell slightly (.217 → .203); no other language fell in any mode.

Personality benchmark (153 held-out items), 25k → default retry:

| mode | warm expression | suits feeling | none-compliance | identity |
|---|---|---|---|---|
| Raw | .113 → .348 | .000 → .035 | .917 → .500 | .333 → 1.000 |
| Guarded | .609 → .626 | .026 → .026 | .583 → .250 | .333 → .667 |
| Hybrid | .843 → .870 | .043 → .052 | .000 → .000 | .667 → .667 |

Raw expressions used: 14 distinct (25k: 8); repeated-expression rate .007, excessive rate .007.

Reading:
- The default retry is the best 50k candidate and better than 25k in every mode overall, with the largest gains in Raw (Korean in particular) and on the website regression and robustness sets.
- Personality: warmer and identity right more often in Raw, little repetition; but expressions still rarely suit the feeling (3.5%) and "no expression wanted" cases are obeyed only half the time in Raw and a quarter in Guarded. That is the next thing to improve.
- Control retry ≈ control first run, so the gain over control comes from the personality/v12 data in the default set, not from the validation change alone.
- Absolute quality is still low (Raw strict 9.3%). Quality gate: `automated_screen_passed` false (`raw_skill_keyword_screen` failed); `human_approved` false; `deploy_allowed` false. Not released, not deployed, no approval record. Not validated on a Raspberry Pi.
- This default retry checkpoint is the starting point proposed for the next SFT round and for comparison at the 100k pretraining milestone.

## Next: 50k → 100k (V12 milestone 2) — started

- Run 50157104882 (commit f34eaab), mode pretrain+sft, target step 100,000 from ml-continue-pretrain-4 of run 49825746619 (step 50,000), pretrain LR 3e-4, warmup 500, same V12 data (run 49777148926). continue_pi_ml now has up to 8 pretraining sessions (285 min each); sessions after the target is reached only pass the checkpoint on.
- Then SFT of the default set (personality included) with LR 2e-4 and 32 validation batches, and Raw/Guarded/Hybrid evaluation against 25k. Unapproved; nothing is published or deployed.
- Archived before the artifacts expire (run 50157104916, new prereleases only; no existing release touched): ckpt-archive-pi-ml-pretrain-50k-49825746619 (release 487025076), ckpt-archive-pi-ml-50k-sft-retry-50054285322 (487025778), ckpt-archive-pi-ml-data-v12-49777148926 (487026348), ckpt-archive-pi-ml-sft-data-v12-50010274852 (487026869).

### 100k run 50157104882 — session 1 (job 154669969274, success)

- Runner: Intel Xeon 6975P-C (avx512_bf16 + amx_bf16), bf16 autocast. 285 minutes.
- Steps 50,000 → 61,899 (11,899 steps, 41.7 steps/min; 4,096 tokens/step → 48.7M processed tokens this session). Cumulative processed tokens 253,538,304 (not unique; the corpus has 220.8M unique tokens, so the 100k run passes over it about 1.9 times in total since step 0).
- LR: new cosine segment from 50k, warmup 500 to 3e-4, 2.66e-4 at step 61,899.
- Validation loss (4 batches): 4.353 at 50,250, ~4.57–4.60 while the LR was near its peak, 4.5074 at 61,899; best 4.2863 is still the step-50,000 checkpoint (end of the previous cosine at low LR). The same rise-then-fall happened in 25k → 50k (session 1 4.6445, session 4 4.2876); the comparison that counts is at the end of the segment.
- Remaining 38,101 steps: ~3–4 more sessions on bf16/AMX runners, up to 8 on fp32 runners (17.6 steps/min). If all remaining sessions landed on fp32 runners the 8-session cap would end near ~97k; the quality gate records `pretraining_target_reached` either way.
- Session 2 (job 154833688066) started 01:50 UTC.
