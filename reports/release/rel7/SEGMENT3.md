# REL-7 segment 3 (run 50850031379): the 12,000-step plan is complete for all three variants

Research only. Nothing here is released, approved or deployed by this report. The deployed 100K C model is unchanged.

## Training state: plan finished

Segment 3 resumed C and RS from run 50751981313 and both reached the end of the plan. RSA already carried a `complete` marker from segment 2, so its SFT step was skipped and it was not trained again — the run produced no `ablation-RSA-unapproved` artifact, and the RSA numbers below are the same weights as segment 2.

| variant | last step | best step | best val loss | complete | trained in this run |
|---|---|---|---|---|---|
| C | 12,000 | 12,000 | 3.1176 | **yes** | yes (9,364 → 12,000) |
| RS | 12,000 | 12,000 | 2.6319 | **yes** | yes (9,230 → 12,000) |
| RSA | 12,000 | 12,000 | 2.7878 | **yes** | no (skipped, segment 2 checkpoint) |

Best = Last for every variant: validation loss was still falling at step 12,000, so the plan ends on its lowest value rather than on an early-stopping point.

Validation loss per variant across the whole of REL-7:

| variant | seg 1 (≈5.8k–8.4k) | seg 2 (≈9.2k–9.4k) | seg 3 (12,000) | total fall |
|---|---|---|---|---|
| C | 3.271 | 3.1596 | 3.1176 | −0.153 |
| RS | 2.910 | 2.7142 | 2.6319 | −0.278 |
| RSA | 2.916 | 2.7878 | 2.7878 | −0.128 |

Validation loss is computed on each variant's own SFT validation split, so it is not comparable across variants.

The LR floor was reached: the last logged value is 2.0000e-05, the schedule minimum. The final 2.6k steps of C bought 0.042 validation loss.

## In-run evaluation (strict, full suite, 1,645 items × 3 modes)

| variant | Raw | Guarded | Hybrid | Raw greeting | Raw arithmetic | Raw unknown | Raw lang_ok | Raw severe rep. | persona daily |
|---|---|---|---|---|---|---|---|---|---|
| C best = last (12,000) | 0.211 | 0.263 | 0.360 | 0.500 | 0.015 | 0.372 | 0.633 | 0.064 | 0.123 |
| RS best = last (12,000) | 0.211 | 0.262 | **0.365** | 0.609 | 0.015 | 0.344 | 0.641 | 0.057 | 0.130 |
| RSA best = last (12,000) | **0.212** | **0.271** | 0.364 | **0.652** | 0.005 | 0.359 | 0.628 | **0.055** | **0.143** |
| 25K deployed (reference) | 0.067 | 0.138 | 0.307 | 0.261 | 0.005 | 0.047 | 0.674 | 0.150 | 0.078 |

Compared with segment 2 (best checkpoints at ≈9.2k–9.4k), the last 2.6k steps changed nothing that matters:

| variant | Raw seg 2 → seg 3 | Raw greeting seg 2 → seg 3 |
|---|---|---|
| C | 0.214 → 0.211 | 0.652 → 0.500 |
| RS | 0.225 → 0.211 | 0.739 → 0.609 |

RS lost 0.014 Raw and 0.130 greeting accuracy between step 9,200 and step 12,000 while its validation loss fell by 0.082. Validation loss and strict answer quality have decoupled at this scale: the model keeps fitting the SFT distribution without getting better at answering.

Context and repetition checks: 12 turns per mode, **0 context defects** for every variant and mode. Identical-to-previous replies: at most 2 per mode (Raw), 0 in Guarded and Hybrid.

## Release gate: every candidate fails, by the same margin as at 5,000 steps

`release_eligible` is `false` for all six checkpoint/selection pairs. Best values across all variants:

| criterion | threshold | best value | gap |
|---|---|---|---|
| raw_core_strict | ≥ 0.80 | 0.212 | −0.588 |
| raw_greetings_strict | ≥ 0.95 | 0.638 | −0.312 |
| raw_arithmetic_strict | ≥ 0.90 | 0.025 | −0.875 |
| raw_unknown_input_strict | ≥ 0.90 | 0.372 | −0.528 |
| raw_language_ok | ≥ 0.98 | 0.707 | −0.273 |
| raw_severe_repetition_rate | < 0.01 | 0.0545 | 5.5× over |
| hybrid_core_strict | ≥ 0.95 | 0.365 | −0.585 |
| hybrid_arithmetic_strict | ≥ 0.99 | 0.671 | −0.319 |
| persona_identity | ≥ 1.0 | 1.0 (RS only) | pass for RS |
| persona_daily_strict | ≥ 0.90 | 0.143 | −0.757 |
| exact_output_no_cat_style | ≥ 1.0 | 0.973 | −0.027 |

`raw_empty_replies == 0` passes everywhere. `training_leaks`, `int8_top1_agreement` and `independent_ai_review_min` stay `not_measured`: they are only measured for a candidate that clears the measured criteria first, and none does. The criteria themselves are unchanged from `RELEASE_CRITERIA.md`.

## Arithmetic generalization at the end of the plan (run 51268574353, read-only)

Final checkpoints, 635 items in five buckets, 8 languages. `final` is final-answer accuracy, `final+process` also requires the shown working to compute the asked operands, `working` is how often any working is shown at all.

| bucket | n | C final / working | RS final / working | RSA final / working |
|---|---|---|---|---|
| seen (from the RSA working source) | 96 | 0.000 / 0.000 | 0.000 / 0.000 | 0.021 / 0.021 |
| unseen, same range | 192 | 0.000 / 0.005 | 0.000 / 0.000 | 0.000 / 0.083 |
| longer operands | 48 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.167 |
| new phrasing | 48 | 0.000 / 0.021 | 0.000 / 0.042 | 0.000 / 0.146 |
| source-screened | 251 | 0.000 / 0.008 | 0.000 / 0.008 | 0.000 / 0.124 |

`final_and_process` is 0.000 everywhere except RSA's `seen` bucket (0.010, the single item). `steps_ok_when_working` is **0.0 in every bucket for every variant**: across the whole of REL-7, not one shown arithmetic step is correct.

Two things are worth recording:
- At 12,000 steps C and RS score 0.000 even on the 96 `seen` items, which they scored 0.000–0.010 on at step 5,801. The handful of earlier hits were recall or chance and did not survive; nothing was learned in their place.
- RSA's `working` share did not grow with training either: 8.3% unseen and 16.7% longer at 12,000 steps, against the 7–17% range at step 8,402. It learned the format early and never improved on it.

## Answers to the two REL-7 questions

**1. Does a longer SFT plan improve Raw?** No, not meaningfully. 12,000 steps instead of 5,000 moved Raw from 0.185 (deployed 100K C, rt1 runtime) to 0.211–0.212 — about +0.026 for 2.4× the tokens. The curve is flat from step ~9,000 onward and RS actually regressed. The remaining gap to Raw ≥ 0.80 is 0.588. No step budget at this LR floor closes it.

**2. Does arithmetic with the working shown make Raw arithmetic learnable?** No. RSA finished the full plan and scored 0 of 192 unseen same-range items, 0 of 48 longer, 0 of 48 new phrasing, and 0 of 251 source-screened items. Across all 635 items exactly 1 has both a correct final answer and correct working. `steps_ok_when_working` is 0.0 in every bucket: RSA learned the *format* of showing work, never the arithmetic. Typical output remains `806 + 720 = 158이야.` RSA's Raw arithmetic (0.005) is in fact *lower* than C's and RS's (0.015), because dropping one-step answers removed the recall hits without adding computation.

RSA is nevertheless the best variant on the human-facing axes — Guarded 0.271, Raw greeting 0.652, persona daily 0.143, lowest severe repetition 0.055 — which is why it is the packaged experimental candidate. It is not a release candidate.

## Decision

REL-7 is closed. The conclusion is a property of the architecture, not of the training budget:

> A 26.45M-parameter dense model with a 32K vocabulary, pretrained on 102.4M tokens, does not reach the release criteria through more SFT. Further SFT steps, more data and restructured arithmetic data have all now been measured and each is insufficient.

This satisfies the condition in `NEXTGEN_PLAN.md` ("runs only if REL-7 at 12,000 steps still leaves pure-neural quality far below the release criteria"). The next-generation direction comparison is therefore started as a separate track by committing `NEXTGEN_COMPARE.json`.

What is preserved and not repeated:
- All REL-7 checkpoints stay in their run artifacts; `ARCHIVE_CHECKPOINTS.json` governs long-term archival.
- The RSA 12K checkpoint is already packaged as prerelease `v11-pi-ml-100k-rsa-experimental-50751981313-rt1`; it is not rebuilt.
- The deployed 26.45M/32K line continues as the ultra-light line. Its checkpoints, releases and tokenizer are not touched by the next-generation track.
- The release gate and the AI approval policy are unchanged. A next-generation winner still needs full pretraining, SFT and the same gate.
