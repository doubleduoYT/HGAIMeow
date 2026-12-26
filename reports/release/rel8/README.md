# REL-8: the persona data REL-7 never saw

> Ran as 51319466761 and stopped at about 3,500 of 12,000 steps. Results, and a sampling bug that affects how to read them: `../rel9/README.md`.

`SFT_REL8.json` in this directory is a complete SFT configuration. It is **not** at the path
that starts a workflow. `.github/workflows/sft_rel_next.yml` fires on a push that touches
`SFT_REL_NEXT.json` in the repository root, so REL-8 starts only when someone copies this file
over that one:

```bash
cp reports/release/rel8/SFT_REL8.json SFT_REL_NEXT.json
git commit -am "Start REL-8" && git push
```

It is staged rather than started for two reasons:

- the next-generation comparison (run 51272375216) and the ARM/quantization run (51272965472)
  are still in flight, and `sft_rel_next.yml` does not list `nextgen_compare.yml` among the
  workflows it refuses to overlap, so committing the trigger now would put two long trainings
  on the runners at once;
- the comparison may select a different architecture, and the SFT would then start from that
  model's pretraining checkpoint instead of `pretrain_run 50320693420` / step 100,000.

## What it asks

One variant, `RSAE`: the REL-7 RSA mix plus the two hand-written sets the project has built and
validated but never trained on.

| added set | rows | shapes | repeated to |
|---|---|---|---|
| `data/sft_rel/emotion_20261221.jsonl` | 103 | 4 turns: joy, comfort, surprise, curious, sleepy, playful, restraint, plain, switch, translate | 500 |
| `data/sft_rel/persona_multi_20261223.jsonl` | 40 | 6 turns: emo_switch, carry, unknown, switch_back | 400 |

Everything else — the step count (12,000), the peak LR (2e-4), the pretraining checkpoint, the
other `--add` files, `--math-share 0.15`, `--drop-foreign-identity`, `--drop-direct-arith` — is
byte-identical to the RSA variant of `SFT_REL_NEXT.json`. **REL-7 RSA at SFT step 12,000 (run
50751981313) is therefore the control, and no control has to be trained again.**

The repetition is new: `scripts/merge_extra_sft.py --add FILE:N` now repeats whole copies of a
file when `N` is larger than it, and reports the factor as `added_repeats`. Without it 143
dialogues would be about 0.5% of a mix of tens of thousands and would leave no trace. Groups are
repeated as wholes, so every copy of a dialogue stays on one side of the train/val split.

## What to read it against

From `reports/release/rel7/SEGMENT3.md`, the RSA control at SFT 12,000:

| metric | RSA @ 12,000 | gate |
|---|---|---|
| raw_core_strict | 0.212 | 0.80 |
| raw_greetings | 0.652 | 0.95 |
| persona_daily | 0.143 | 0.90 |
| raw_severe_repetition | 0.055 | < 0.01 |

REL-7's conclusion stands: a 26.45M dense model pretrained on 102.4M tokens does not reach the
release gate through more SFT, and REL-8 is not expected to change that. What it can show is
whether the persona and context failures move at all when the data that targets them is present
— which is what decides whether these sets are carried into the next architecture's SFT.
