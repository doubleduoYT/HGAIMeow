# RT2: runtime-only update for the deployed 100K C weights

**Status: candidate, not released and not deployed.** The weights are unchanged: npz sha256 `6476d6ae…5ad768`, the owner-authorized experimental 100K C. Only the runtime code differs from rt1 (47c5c0e).

## Method

Both runtimes generate replies on the same hash-verified npz, with the same seed and the same items. Both sides are then scored by the current scorer, so any difference comes from the runtime, not the ruler.
- Tools: `scripts/runtime_ab.py`, run in CI by `.github/workflows/runtime_ab.yml`; per-set and flip report by `scripts/runtime_ab_report.py`.
- Sets used while the runtime was being developed: answers_78, web_regression_30, web_robustness, heldout_inputs, heldout_skills, heldout_persona.
- **Independent sets.** Neither was used to develop or tune a runtime:
  - `data/holdout/rt2_holdout_20261221.jsonl` (v1, 84 items, 8 languages) was written before either runtime saw it.
  - `rt2_holdout_v2_20261221.jsonl` (81 items) was written after v1 exposed a gap and before the fix for it.
  - Both were checked for no exact or near overlap with the evaluation sets and the training files.
  - Both live outside the `data/eval*/` glob, so adding them did not change any SFT file already in use.

## Round 1: rt1 vs 1657d5b (run 50775974932, 1,729 items × 3 modes)

| mode | strict rt1 → RT2 | flips (gained / lost) | U+FFFD | cat style on exact-output requests |
|---|---|---|---|---|
| raw | 0.185 → 0.187 | +4 / −0 | 15 → 0 | 3 → 3 of 153 |
| guarded | 0.241 → 0.259 | +35 / −4 | 9 → 0 | 100 → 1 of 153 |
| hybrid | 0.360 → 0.360 | +3 / −3 | 0 → 0 | 152 → 0 of 153 |

Per set (strict, rt1 → RT2):

| set | raw | guarded | hybrid |
|---|---|---|---|
| heldout_inputs (1009) | 0.249 → 0.253 | 0.345 → 0.368 | 0.465 → 0.463 |
| heldout_persona (154) | 0.117 → 0.117 | 0.123 → 0.156 | 0.130 → 0.123 |
| heldout_skills (357) | 0.056 → 0.056 | 0.045 → 0.050 | 0.137 → 0.137 |
| answers_78 (54 scored) | 0.074 → 0.074 | 0.093 → 0.074 | 0.537 → 0.537 |
| web_robustness (16) | 0.438 → 0.438 | 0.625 → 0.812 | 0.625 → 0.812 |
| **rt2_holdout v1 (84)** | **0.131 → 0.131** | **0.107 → 0.095** | **0.333 → 0.333** |

Guarded abstentions went from 639 to 670.

**Reading.** On the development sets the Guarded gain is real: +31 items. On the independent holdout it doesn't carry over (−1 item). Three of the four Guarded holdout and answers flips are scorer artefacts or intended:
- ko 얼음 "lost": a scorer false positive. The old abstention "…물어봐…" contains 물.
- es 'flantrovo' "gained": a generic retry message happens to count as a clarifying question.
- ja あなたを作ったのは誰 "lost": the old reply was garbled ("DoubDi(덥듀),が作ったDoubDb"), and RT2 now rejects it as intended.

**One real defect.** ja あなたを開発したのは誰 was not recognized as a question about itself. When the reply failed the checks, Guarded answered "there is no verified information about that", which is a false statement about itself. Across the holdout, only 7 of 16 identity phrasings were recognized: the identity patterns were fitted to the development phrasings.

## Fix (after round 1; measured on holdout v2)

1. `runtime_info.addresses_assistant`: a question addressed to the assistant (second person in any of the 8 languages) never gets the "no verified information" abstention. It gets the neutral "I could not answer well, please rephrase".
2. `identity.STRUCTURAL`: compositional identity intents, tried after the existing patterns.
   - who_made_you: second person + a question word + a maker or company word.
   - who_are_you: second person + a name word.
   - Two loose Japanese patterns were tightened: "(あなた)は何…" and "作った(人|の)" without any reference to the assistant.
   - A zh "你是谁" no longer captures "你是谁开发的".
3. Checks.
   - No change in intent for any of the 1,810 existing evaluation items, except two development items that are now correctly recognized: "너를 개발한 사람은 누구야?" and "너 이름 뭐니".
   - The adversarial negatives are not identity questions. Examples: "너 오늘 뭐 만들었어?", "Can you make me a sandwich?", "Te creo, gracias.", "你能做饭吗？", "このアプリはどこの会社が作ったの？".
   - Tests: `test_rel_outputmode.Rt2GuardFixes`. The full suite (337 tests) passes.
4. Caveat. The structural patterns were written after v2's prompts existed, so v2's recognition rate (24/24) is not a blind measurement. The end-to-end Guarded and Hybrid results on v2 come from the second A/B run below.

## Round 2

Pending (run in progress): rt1 vs the fixed runtime on all sets plus both holdouts.

## Release decision

Pending round 2. RT2 is released only if all of the following hold:
- Neither holdout gets worse in any mode, and no new defect class appears.
- The packaging workflow's regression, ARM-kernel and socket checks pass.
- The weights stay byte-identical (same npz hash, same owner authorization), and `production_approved` stays false.

The updater, model hash pin, health check and rollback are not changed.
