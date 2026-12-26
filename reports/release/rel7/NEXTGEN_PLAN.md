# Next-generation direction comparison: protocol (separate track)

This comparison runs only if REL-7 at 12,000 steps still leaves pure-neural quality far below the release criteria (`RELEASE_CRITERIA.md`). It is started by committing `NEXTGEN_COMPARE.json`; the workflow is `.github/workflows/nextgen_compare.yml`. The deployed 26.45M/32K model stays as the ultra-light line, and none of its checkpoints, releases or tokenizer are touched.

| option | candidate | params | tokenizer |
|---|---|---|---|
| 1. improve the current model | `v11-pi-26M` (d384 × 8, MHA) | 26.45M | production 32K |
| 2. 24K tokenizer + re-allocation | `ng-24k-384x10` (d384 × 10, MHA) | 26.92M (+1.8%) | new 24K, trained on the same sample |
| 3. 100M GQA | `E-gqa7-896x10` (best in pilot 1) | 105.5M | production 32K |

## Fairness

- **Same text.** One training sample is decoded from the V12 corpus, with the same characters per language, and packed with both tokenizers (`scripts/nextgen_data.py`). Held-out text is the raw validation documents; any of them found in the training sample is dropped and counted.
- **Same budget in bytes.** Each candidate's step count comes from the same UTF-8 byte budget, so the cosine schedule matches in byte terms. A 24K model takes more steps for the same text.
- **Tokenizer-independent metric.** Bits per byte = nats per token ÷ ln 2 ÷ bytes per token (`hgai12.pilot.bpb`). The final value is computed over the whole held-out split, in consecutive windows; the learning curves use 32 random windows.
- **Runtime** is measured with random weights: int8 numpy, 1 thread, on x86. **These are not Raspberry Pi measurements.** A 24K model needs more tokens for the same text, so decode speed must be compared in characters, not tokens.

## Limits

- These are from-scratch, small-budget proxies. Option 1's real path also has the head start of the 100k-step pretrained checkpoint, which this comparison does not capture.
- Runners differ in CPU and bf16 support. A candidate stopped by `max_minutes` is reported with the text it reached, and is compared at equal bytes only through its learning curve.
- A lower bpb ranks architectures; it does not prove release quality. Any winner still needs full pretraining, SFT and the unchanged release gate.

Planned config (committed only after the REL-7 decision):

```json
{"data_run": 49777148926, "chars_per_lang": 3000000, "val_chars_per_lang": 60000, "new_vocab": 24000,
 "train_bytes": 24000000,
 "candidates": [{"name": "v11-pi-26M", "data": "t32k"}, {"name": "ng-24k-384x10", "data": "t24k"},
                {"name": "E-gqa7-896x10", "data": "t32k"}],
 "train": {"batch": 8, "block": 512, "lr": 0.0006, "warmup": 100, "eval_every": 200, "eval_batches": 32, "max_minutes": 330}}
```
