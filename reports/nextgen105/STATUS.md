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

## Throughput (corrected 2026-12-31, ENVIRONMENT.md)

- Session 1 trained at 231 tokens/s, in fp32 with 2 threads, on a runner without native bf16.
- The runner benchmark (run 52918729995) measured the same model on four sampled runner CPUs. The best setting of each
  (`--amp auto`, 2 threads) gave 385 to 1,360 tokens/s; the mean is about 750.
- The earlier "about 100 days for 2B" assumed every session would be as slow as session 1. Recomputed:

| goal | tokens | at ~750 tok/s (mean) | at 385 tok/s (slowest sample) |
|---|---|---|---|
| the workflow's 120 sessions | — | ~1.5B tokens in ~23 days | ~0.78B |
| epoch guard (4 passes of the corpus) | ~883M | ~14 days | ~27 days |
| 2B target | 2,000M | ~31 days (needs a larger corpus, ENVIRONMENT.md §3) | ~60 days |

- A free GPU (ENVIRONMENT.md §2, notebook ready, not yet run) would be expected to be 15–30× faster. That is an estimate
  until the notebook's benchmark replaces it.
- The parameter count, tokenizer, languages and 2B target are unchanged. Milestone checkpoints are kept every 250M tokens.

## Runtime on the Pi

Measured separately, with random weights: memory and speed only, not quality. See PI_BENCH.md. Quality numbers
for the 105M model will exist only after pretraining and SFT.
