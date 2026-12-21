# 150K / 200K pretraining: should it run? (analysis, 2026-12-21)

The data comes from the job logs of run 50157104882: 207 evaluation points between steps 50,000 and
100,000, saved in `pretrain_curve_50k_100k.txt` (step, train loss, validation loss). The model and corpus
facts come from the deployed npz and `reports/v12/TRAINING_50K.md`.

## Facts

- **Model.** 26,450,304 parameters: d_model 384, 8 layers, 6 heads, 32,000-token vocabulary, context 512.
  The embedding table alone is 32,000 × 384 = 12.29M parameters (46%). The transformer body is about
  14.2M parameters, shared by 8 languages.
- **Corpus.** 220.8M unique tokens.
- **Tokens processed.** 409.6M by step 100,000, about 1.9 passes over the corpus. Processed tokens are not
  unique tokens.

### Validation loss at the end of each cosine segment

These are comparable points: both have a low learning rate.

| step | processed tokens | val loss |
|---|---|---|
| 49,250 | ~202M | 4.286 |
| 99,500 | ~408M | 4.180 |

Doubling the processed tokens gave −0.106 nats, about 2.5%.

### Train–validation gap (means over 5,000-step windows)

| window from step | train loss | val loss | gap |
|---|---|---|---|
| 75,000 | 4.266 | 4.358 | +0.09 |
| 80,000 | 4.205 | 4.302 | +0.10 |
| 85,000 | 4.185 | 4.251 | +0.07 |
| 90,000 | 4.227 | 4.217 | −0.01 |
| 95,000 | 4.152 | 4.187 | +0.03 |

The gap is within the noise of 4-batch validation. **There is no sign of overfitting.** The model is
under-fitted and capacity-limited, not memorising.

### Answer quality did not follow the loss

SFT on the 50k checkpoint vs the 100k checkpoint, same SFT settings (`TRAINING_OPS.md` §7):

- **Raw strict:** 0.093 vs 0.087 — the same within noise.
- **Raw keyword "correct":** 0.138 vs 0.087 — fell.
- **SFT validation loss:** 3.302 vs 3.287 — barely moved.

Changing the SFT data moved quality more than doubling pretraining did. In the 100k ablation, Raw
all-strict ranged from 0.154 to 0.200 depending on the SFT mix.

## Estimate for 150K / 200K

The two comparable points suggest roughly −0.05 to −0.1 nats per further doubling. That puts 200K
(~820M tokens, ~3.7 passes over the same corpus) at about **4.08–4.13**.

A power-law fit to the 76k–100k tail predicts more: 3.75 at 200k. That fit is biased by the learning-rate
anneal at the end of the cosine segment, and its floor ran into the edge of the search grid, so it is
**not used**. Repeating the corpus a third and fourth time also gives diminishing returns.

Cost: about 50,000 steps per 26 runner-hours on BF16 runners, about 2–3 times that on FP32 runners. The
re-warmup at the start of a new segment costs about 0.3 nats temporarily, and the first ~25k steps of
that are spent recovering.

## Decision rule

The project spec says more training must not be the only lever.

1. **REL-4 decides first.** If the release SFT set (R / RS) clearly improves Raw over the C control on the
   same runners, the next step is more and better SFT data on the 100K checkpoint, not more pretraining.
2. **150K only if all of the following hold:**
   - SFT gains have flattened;
   - the remaining Raw failures are knowledge or fluency failures (wrong language model output), not
     behaviour failures (identity, context, style);
   - new or cleaner pretraining text is available, so the extra steps are not a third and fourth pass over
     the same corpus. Examples: more Korean and Japanese conversational text, deduplicated, with sources
     and licences recorded.

   Otherwise expect about −0.05 nats and no change in answer quality, as 50k → 100k showed.
3. **Capacity is the larger limit.** With 46% of the parameters in the embedding table, a 26M model
   spreading 14M body parameters over 8 languages will not reach Raw strict ≥ 0.80 on this benchmark by
   step count alone. Options, each needing measured Pi evidence before it replaces the main model:
   - **Narrower vocabulary or untied/factorised embeddings** at the same total size, moving parameters into
     the body. This needs a new tokenizer and retraining from scratch, so it is a separate track.
   - **The 100M track (hgai12, GQA, INT4).** It exists and is QEMU/ARM-tested, but it is not
     Pi-validated: RSS ≤ 150 MB recommended / ≤ 200 MB required, ≥ 8 tok/s target. It stays separate until a
     real Pi measurement exists.

No 150K or 200K run is started before the REL-4 comparison is read.
