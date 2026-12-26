# REL-9: the data each variant trains on

Run 51950598976 (training; it replaced 51944982029, stopped in its first session); read from run 51951406131, which builds the same sets without training. External sets are included.

| | RSAEVM (weights only) | RSAEVN (weights + 냥체) |
|---|---|---|
| training rows | 99527 | 99527 |
| external rows | 20129 | 20129 |
| external sampling weight | 20.1% | 20.1% |
| leaks (train + val) | 0 | 0 |
| eligible Korean replies with 냥 | 27.0% of 13731 | 98.8% of 13731 |
| exempt Korean replies with 냥 | 18.7% of 5427 | 18.7% of 5427 |
| replies with ~요냥 or ~입니다냥 | 107 | 0 |

Rows removed by the evaluation-overlap filter and the other filters are the same in both: train:direct_arith 2104, train:eval_overlap 121, train:foreign_identity 109, val:foreign_identity 2, val:direct_arith 71, val:eval_overlap 1, release_20261221.jsonl:direct_arith 490, inputs_20261218.jsonl:direct_arith 927, state_20261218.jsonl:direct_arith 424.

Language, share of the batches (same in both): ko 20.2%, en 16.7%, ja 11.5%, zh-Hans 10.8%, ru 10.6%, es 10.4%, pt 10.2%, zh-Hant 9.6%.

## Families (same in both)

| family | rows | row share | sampling weight | epochs at 12,000 steps |
|---|---|---|---|---|
| v12-inputs | 14250 | 14.32% | 8.07% | 0.54 |
| v12-halluc | 12483 | 12.54% | 5.05% | 0.39 |
| rel-arith-steps | 11400 | 11.45% | 4.04% | 0.34 |
| hgaim-gen | 10818 | 10.87% | 4.76% | 0.42 |
| v12-math | 6035 | 6.06% | 6.60% | 1.05 |
| v12-state | 5700 | 5.73% | 5.05% | 0.85 |
| v12-instruction | 4244 | 4.26% | 6.60% | 1.49 |
| rel-release | 4118 | 4.14% | 8.07% | 1.88 |
| external-en | 3655 | 3.67% | 1.98% | 0.52 |
| v12-persona | 3056 | 3.07% | 8.07% | 2.53 |
| external-ko | 3027 | 3.04% | 3.30% | 1.05 |
| external-translation | 2838 | 2.85% | 1.74% | 0.59 |
| external-lexicon | 1945 | 1.95% | 0.70% | 0.35 |
| legacy | 1886 | 1.89% | 1.98% | 1.01 |
| external-es | 1573 | 1.58% | 1.80% | 1.1 |
| v12-uncertainty | 1298 | 1.30% | 2.64% | 1.95 |
| external-zh-Hans | 1295 | 1.30% | 1.80% | 1.33 |
| external-science | 1193 | 1.20% | 0.70% | 0.56 |
| external-math | 1093 | 1.10% | 1.05% | 0.92 |
| external-pt | 1008 | 1.01% | 1.80% | 1.71 |
| external-ja | 960 | 0.96% | 1.80% | 1.8 |
| v12-multiturn | 664 | 0.67% | 2.64% | 3.82 |
| external-zh-Hant | 657 | 0.66% | 0.90% | 1.31 |
| v12-translation | 640 | 0.64% | 1.98% | 2.97 |
| external-ru | 600 | 0.60% | 1.80% | 2.88 |
| rel-emotion | 475 | 0.48% | 1.51% | 3.05 |
| v12-programming | 462 | 0.46% | 1.98% | 4.11 |
| rel-persona-multi | 380 | 0.38% | 1.51% | 3.81 |
| v12-knowledge | 354 | 0.36% | 1.98% | 5.37 |
| game | 296 | 0.30% | 1.65% | 5.35 |
| external-code | 285 | 0.29% | 0.70% | 2.36 |
| knowledge | 234 | 0.24% | 1.88% | 7.71 |
| concept | 219 | 0.22% | 0.83% | 3.64 |
| hgaim-ml | 129 | 0.13% | 1.04% | 7.74 |
| dialogue | 100 | 0.10% | 0.80% | 7.68 |
| v12-conversation | 89 | 0.09% | 0.66% | 7.12 |
| v12-identity | 68 | 0.07% | 0.55% | 7.76 |

Weights are before the per-family repeat cap (`--max-epochs 6`), which the trainer applies on top; the final weights are in the `sft mix:` line of the training log.

## The 냥 pass on external Korean text

Read in 60 sampled replies: "~입니다" replies now end in "~이다냥" with the rest in 한다체, and "key: value" lists are untouched.
Answers with bullet or numbered lists keep their formal tone without 냥 (they are exempt), so the model still sees some 합니다체.
