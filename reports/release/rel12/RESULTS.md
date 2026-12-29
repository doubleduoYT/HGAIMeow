# REL-12 results (2026-12-29)

Training run 52474148790: REL12A (1e-4) and REL12B (5e-5), both from REL11B, 6,000 SFT steps on the REL-12 mix
(cumulative SFT steps 26,000 → 32,000; the checkpoints' own counter 6,000). Both finished in one session.
Validation loss was lowest at the last evaluation for both (REL12A 1.6208, REL12B 1.6187), so **best and last are
the same step-6,000 checkpoint** for each variant, and the in-run Raw / Guarded / Hybrid evaluation gives identical
numbers for them. Both files are kept (artifacts `ablation-REL12A-unapproved`, `ablation-REL12B-unapproved`,
plus the session checkpoints). **Nothing is deployed.**

Comparison run 52555387718 (`EVAL_MODELS.json`): REL10A, REL11A, REL11B, REL12A and REL12B on the RT2 runtime
(head) and on RT1 (ee22bd8), Raw / Guarded / Hybrid; sets core, rel9, rel10, rel11 and the new rel12
(reports/release/rel12/README.md). Model effect = rows across models on the same runtime; runtime effect = rt1 vs
rt2 of the same model.

## Raw (model only; RT2): the model effect

| metric | REL10A | REL11A | REL11B | REL12A | REL12B |
|---|---|---|---|---|---|
| core strict | 0.236 | 0.235 | 0.248 | **0.264** | 0.256 |
| core strict ko | 0.357 | 0.391 | 0.372 | 0.430 | **0.442** |
| core strict zh-Hans | 0.202 | 0.202 | 0.171 | 0.238 | **0.244** |
| core strict ja | 0.283 | 0.267 | **0.293** | 0.251 | 0.225 |
| rel9 ko 냥 rate | **0.558** | 0.558 | 0.365 | 0.481 | 0.404 |
| rel9 plain request, no cat | 0.333 | 0.333 | 0.583 | **0.583** | 0.333 |
| rel9 calculation, no cat | **0.833** | 0.75 | 0.583 | 0.25 | 0.667 |
| rel9 context | 0.115 | **0.269** | 0.192 | 0.115 | 0.115 |
| rel9 code correct | 0.625 | 0.5 | **0.75** | 0.5 | 0.5 |
| rel10 ok | 0.236 | 0.241 | **0.245** | 0.216 | 0.223 |
| rel10 plain tone | 0.396 | 0.312 | 0.312 | 0.333 | **0.438** |
| rel10 formal tone | **0.812** | 0.75 | 0.792 | 0.646 | 0.771 |
| rel11 ok | 0.168 | 0.365 | 0.404 | **0.534** | 0.486 |
| rel11 ability | 0.0 | 0.25 | 0.125 | **0.5** | **0.5** |
| rel11 language requests | 0.5 | 0.844 | 0.844 | **0.938** | 0.906 |
| rel11 projects | 0.0 | 0.25 | 0.312 | **0.75** | 0.625 |
| rel11 stories | 0.219 | 0.25 | **0.438** | 0.25 | 0.312 |
| rel11 arithmetic | 0.031 | 0.031 | 0.062 | **0.219** | 0.062 |
| **rel12 ok (new set)** | 0.155 | 0.149 | 0.140 | **0.225** | 0.216 |
| rel12 tone ok | 0.706 | 0.673 | 0.729 | **0.794** | 0.762 |
| rel12 plain tone lasting | 0.25 | 0.125 | 0.281 | **0.406** | **0.406** |
| rel12 tone switches | 0.188 | 0.438 | **0.562** | 0.5 | 0.5 |
| rel12 formal | 0.75 | 0.625 | 0.562 | **0.875** | **0.875** |
| rel12 exact format | 0.062 | 0.021 | 0.0 | **0.167** | 0.104 |
| rel12 ability | 0.0 | 0.0 | 0.0 | **0.312** | **0.312** |
| rel12 stories | 0.188 | 0.312 | 0.375 | **0.562** | **0.562** |
| rel12 Korean cat chat (tone) | 0.5 | 0.75 | **0.875** | **0.875** | 0.75 |
| rel12 arithmetic, new numbers | 0.0 | 0.0 | 0.0 | 0.0 | 0.042 |
| rel12 code, run against tests | 0.062 | **0.094** | 0.062 | 0.0 | 0.0 |
| rel12 knowledge | **0.062** | 0.0 | 0.0 | 0.0 | 0.0 |
| rel12 language ok | 0.936 | 0.933 | 0.904 | **0.944** | 0.918 |
| rel12 loop | 0 | 0 | 0 | 0 | 0 |

Raw rel12 ok by language, REL11B → REL12A: en 0.065 → 0.261, es 0.143 → 0.214, ja 0.227 → 0.25, ko 0.208 → 0.271,
pt 0.119 → 0.214, ru 0.05 → 0.075, zh-Hans 0.1 → 0.2, zh-Hant 0.2 → 0.3.

What the REL-12 data did (REL12A vs REL11B, Raw):

- Gains: the REL-11 skills went up instead of being forgotten (rel11 0.404 → 0.534: ability, language requests,
  projects, word arithmetic of the REL-11 kind); on the new set, plain tone that lasts, formal register, exact
  formats, ability answers and stories; Korean 냥 rate partly back (0.365 → 0.481; REL10A 0.558); zh-Hans up in core
  and rel12. Repetition and loops stay at 0 / ~0.01.
- Not achieved: **arithmetic with new numbers stays at 0** (the model writes the working of the training data, but
  with wrong digits: "47 + 56 = 104", "3 × 5 = 108"); **code run against tests 0** (the code has the right shape,
  wrong names and bodies), knowledge 0. A 26.45M model learned the forms of these answers, not the skills.
- Regressions: Japanese core strict (0.293 → 0.251) despite its extra weight; rel10 ok (0.245 → 0.216) with its
  formal tone (0.792 → 0.646); rel9 context (0.192 → 0.115); "calculation, no cat" 0.583 → 0.25. The last is the
  calculator voice the owner keeps ("계산하면 42다냥 :3"), which REL-12 trained more often; the rel9 metric counts it
  against the model.

REL12A vs REL12B: the lower rate (B) forgot less of REL10A's rel10 tone (plain 0.438, formal 0.771) and kept the
Korean core, but learned less (rel11 0.486, rel12 0.216), lost Korean cat chat (0.875 → 0.75; Hybrid ko 냥 0.827)
and the rel9 plain-request rate (0.333). Neither is better everywhere; **REL12A** is the stronger model overall.

## Guarded and Hybrid (RT2)

| | REL10A | REL11A | REL11B | REL12A | REL12B |
|---|---|---|---|---|---|
| Guarded core strict | 0.283 | 0.273 | **0.290** | 0.285 | 0.283 |
| Guarded rel10 ok | 0.261 | 0.257 | **0.268** | 0.248 | 0.245 |
| Guarded rel11 ok | 0.240 | 0.399 | 0.433 | **0.572** | 0.524 |
| Guarded rel12 ok | 0.219 | 0.257 | 0.240 | **0.307** | 0.304 |
| Hybrid core strict | **0.428** | 0.406 | 0.415 | 0.414 | 0.403 |
| Hybrid rel10 ok | 0.250 | 0.254 | **0.268** | 0.248 | 0.248 |
| Hybrid rel11 ok | 0.562 | 0.673 | 0.688 | **0.702** | 0.688 |
| Hybrid rel12 ok | 0.363 | 0.383 | **0.389** | 0.386 | 0.386 |

Guarded follows the Raw gains (it keeps more neural replies: neural share 0.69 on rel12). Hybrid hardly moves
between models because most of its rel12 answers come from rules and fallbacks (neural share 0.54) and its
calculator, code and knowledge paths are the same for every model (rel12 Hybrid arithmetic 0.25, code 0 for all).

## Runtime effect (rt1 → rt2, same model)

| model | Guarded rel11 ok | Guarded rel12 ok | Hybrid rel11 ok | Hybrid rel12 ok | Raw rel12 ok |
|---|---|---|---|---|---|
| REL10A | 0.149 → 0.240 | 0.091 → 0.219 | 0.452 → 0.562 | 0.327 → 0.363 | 0.129 → 0.155 |
| REL11B | 0.221 → 0.433 | 0.111 → 0.240 | 0.457 → 0.688 | 0.339 → 0.389 | 0.143 → 0.140 |
| REL12A | 0.351 → 0.572 | 0.152 → 0.307 | 0.462 → 0.702 | 0.325 → 0.386 | 0.202 → 0.225 |

RT2 adds the same amount for every model; the model gains add on top of it. Cost of RT2 for every model: Korean
냥 rate in Guarded / Hybrid falls to what the model itself says (REL12A Guarded rel9 0.885 → 0.615), since fewer
answers are replaced by the runtime's own. Raw differs a little between rt1 and rt2 because the request tracking
(the language and tone asked for) is shared by all modes.

## Checks before scoring

- Judge: every reference reply of rel12 scores ok and the broken variants do not (`test_rel12.py`); judge bugs found
  this way are fixed (README). Raw replies scored 0 above were read: they are wrong answers, not scoring errors.
- Leaks: no rel12 evaluation turn equals or nearly equals a training turn of this repository; no evaluation number
  pair, number sequence or function name is in a training set here. In training, EvalGuard dropped training rows
  near any evaluation turn (the generators also drop their own: e.g. 7 exact and 35 span matches in one set's mixed-language rows). One rel12 question ("프랑스의 수도는 어디야?") was in the
  knowledge data in the same words; it was reworded (866500d) after the training data step, so this run's EvalGuard
  dropped the training rows with the old wording and this comparison uses the new one. External sets are guarded by
  EvalGuard only; their number pairs were not checked.
- Data hashes of this run (data step): rel12 `317ad00b…3770f4` (10,199 rows; the local file differs because the
  REL-10 set it skips duplicates against regenerates slightly differently since the RT2 check changes).

## Recommendation

REL12A is the best model so far on the release sets (Raw rel11 0.534, rel12 0.225, core 0.264), but it is not
"not worse" than REL11B everywhere (Japanese, rel10 formal tone, context, code correctness), and the new-number
arithmetic and runnable code it was meant to learn are still at 0. It is **not** deployed. Options:

1. Release REL12A as an experimental build if the gains matter more than the Japanese / rel10 regressions.
2. A REL-13 round that targets the remaining gaps: Japanese and rel10 formal replay at a larger share, context
   dialogues, and a smaller arithmetic / code goal (one-step sums, copying a given function name) that a model this
   size can reach.
