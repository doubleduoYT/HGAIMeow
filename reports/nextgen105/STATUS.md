# 105M (E-gqa7-896x10) pretraining: status

**Run:** 52868673463 (nextgen_pretrain.yml), chained sessions of at most 280 minutes. There is one run and no
duplicate. It is a separate track from the 26M service, and nothing from it is released or deployed.

**Model and target:**
- 105,531,776 parameters, the 32K tokenizer, 8 languages.
- 2B-token target (488,282 steps × 4,096 tokens).
- Epoch guard at 4 passes: 215,639 steps, about 883M tokens.

**Session 1** (00:15–04:57 UTC, 2026-12-31): 949 steps, 3.89M tokens (0.018 passes), **231 tokens/s**.

| | tokens |
|---|---|
| ko | 0.82M |
| en | 0.79M |
| zh-Hans | 0.46M |
| ru | 0.40M |
| zh-Hant | 0.39M |
| ja | 0.39M |
| es | 0.32M |
| pt | 0.30M |

- No validation loss yet: evaluation runs every 1,000 steps, so it first runs in session 2.
- Session 2 started at 04:57 UTC from session 1's checkpoint (model, optimizer, data order and random state).

## Throughput: the 2B target does not fit on these runners

- Session 1 got a runner with no bf16 support and 2 torch threads, so it trained at 231 tokens/s.
- The pilot (run 50185062125) trained the same shape at 736 tokens/s on a runner with bf16.
- The earlier estimate of about 21 runner-days assumed the pilot's speed. It was wrong for this hardware.

| goal | tokens | sessions at 231 tok/s | days of back-to-back sessions |
|---|---|---|---|
| the workflow's 120 sessions | ~467M | 120 | ~23 |
| epoch guard (4 passes of the corpus) | ~883M | ~227 | ~44 |
| 2B target | 2,000M | ~514 | ~100 |

The parameter count, tokenizer, languages and 2B target are unchanged. To reach 2B tokens in useful time, one of
these is needed:
- a faster trainer (a GPU, or a CPU runner with bf16);
- a larger corpus (at 220.8M unique tokens, 2B would be about 9 passes in any case);
- a decision to stop earlier, at a token count where the 105M model already beats the 26M one on the same scorer.

Until then the chained sessions continue. Milestone checkpoints are kept every 250M tokens.

## Runtime on the Pi

Measured separately, with random weights: memory and speed only, not quality. See PI_BENCH.md. Quality numbers
for the 105M model will exist only after pretraining and SFT.
