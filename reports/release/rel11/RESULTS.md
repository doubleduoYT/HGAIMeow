# REL-11 results (2026-12-28)

Training run 52250445708 (REL11A from REL10A, REL11B from REL10B, 6,000 SFT steps each, val 1.904 / see logs).
Comparison run 52337409124, judged again by 52351183245 after the rel11 `forbid` fix (same replies, nothing
regenerated). REL10A = the experimental release. Runtimes: `rel10rt` = c063a44 (before the REL-11 Hybrid fixes),
`head` = 38912d9+ (with them). 2 seeds, int8, same items for every model.

## Raw (model only; what the web chat shows)

| set | REL10A | REL11A | REL11B |
|---|---|---|---|
| **rel11 ok** (the web failures, 104 dialogues × 2 seeds) | 0.163 | 0.293 | **0.361** |
| rel11 tone_ok | 0.463 | 0.637 | **0.738** |
| rel11 lang_ok / salad | 0.851 / 0.115 | 0.904 / 0.067 | 0.923 / 0.072 |
| rel10 ok | 0.227 | 0.234 | **0.243** |
| core strict | 0.236 | 0.235 | **0.248** |
| rel9 identity_correct / confused | 0.75 / 0.029 | 0.779 / 0.015 | 0.735 / 0.000 |

rel11 per request (Raw ok): 

| kind | REL10A | REL11A | REL11B |
|---|---|---|---|
| language request (lang) | 0.50 | 0.84 | 0.84 |
| cat voice request (catreq) | 0.22 | 0.34 | **0.53** |
| HGSoft projects | 0.00 | 0.25 | 0.31 |
| story about HGAIM | 0.22 | 0.25 | **0.44** |
| Casualties: Unknown (game) | 0.00 | 0.06 | 0.19 |
| what can you do (ability) | 0.00 | **0.25** | 0.13 |
| code (vague / discord bot) | 0.09 | 0.16 | 0.16 |
| word arithmetic | 0.03 | 0.03 | 0.06 |

Raw regressions against REL10A (rel9 / rel10 / core):
- REL11B: plain-tone requests (rel10 plain 0.167 → 0.042), Korean 냥 rate 0.577 → 0.385, calc_no_cat 0.833 → 0.583,
  zh-Hans / ja correctness, web_robustness 0.50 → 0.31.
- REL11A: code (rel9 code_correct 0.625 → 0.5, code_no_cat 1.0 → 0.75), answers_78 0.185 → 0.148.
- The training run's compare_deployed (baseline REL10A) marks both "worse" on several metrics.

## Guarded

rel11 ok 0.149 / 0.221 / 0.221, rel10 ok 0.218 / 0.205 / 0.225, core 0.273 / 0.264 / 0.278 (REL10A / REL11A / REL11B).

## Hybrid (model + runtime)

| | REL10A @rel10rt | REL10A @head | REL11A @head | REL11B @head |
|---|---|---|---|---|
| rel11 ok | 0.322 | 0.452 | **0.462** | 0.457 |
| rel11 projects / ability | 0 / 0 | 1.0 / 0.69 | 1.0 / 0.69 | 1.0 / 0.69 |
| rel10 ok | 0.223 | 0.223 | 0.214 | 0.227 |
| core strict | — | 0.409 | 0.398 | 0.402 |

- Runtime gain (rel10rt → head, same model): +0.13 on rel11, all from the projects / ability answers; nothing else moves.
- Model gain on Hybrid is small (+0.01) because **the Hybrid checks reject the new answers**: Hybrid and Guarded
  score below Raw on language requests (0.50 vs 0.84) and stories (0.00 vs 0.44). Running `check_reply` on the
  REL-11 reference answers themselves: a reply in the requested language is `language_mismatch`; stories are
  `off_topic` / `unrelated_topic`; project and game facts are `unprompted_identity` / `invented_names_or_numbers`.
  The fallback then answers "Sorry, I couldn't do that properly" or a translation apology.

## Reading

- Raw improved where the web chat failed (rel11 0.16 → 0.36 for REL11B), without losing rel10 / core on average.
- Still weak in Raw: word arithmetic (≤ 0.06), code, the game, and plain tone on request (REL11B got worse).
- Hybrid needs its checks taught about language switches, stories and confirmed project facts before the model's
  gains can show there.
- Nothing was released or deployed.
