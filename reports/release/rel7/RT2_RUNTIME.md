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

## Rounds 2 and 3: rt1 vs the fixed runtime

Round 2 (run 50781119783) measured commit 66cede7. It exposed one more false defect: "DoubDu (Doubleduo)" was flagged as a stutter. Commit 88dd602 treats two spellings of one name as aliases, not repeats, and round 3 (run 50782802279) measured that commit. Both sides are scored by the same current scorer, so the alias fix changes the ruler for rt1 and RT2 alike.

Round 3, all sets (1,729 development items + 165 holdout items):

| mode | strict rt1 → RT2 | flips (gained / lost) |
|---|---|---|
| raw | 0.185 → 0.188 | +5 / −0 |
| guarded | 0.236 → 0.255 | +37 / −3 |
| hybrid | 0.362 → 0.371 | +19 / −3 |

Holdouts (not used during development; v2 was written before the fix):

| set | raw | guarded | hybrid |
|---|---|---|---|
| holdout v1 (84) | 0.131 → 0.131 | 0.107 → 0.107 | 0.333 → 0.381 |
| holdout v2 (81) | 0.185 → 0.198 | 0.123 → 0.148 | 0.370 → 0.506 |

Other changes:
- guarded: heldout_inputs 0.345 → 0.368, persona 0.123 → 0.156, robustness 0.625 → 0.812, answers_78 0.093 → 0.074 (one item lost).
- hybrid: persona 0.130 → 0.123, inputs 0.465 → 0.464.
- Replies containing U+FFFD: 9 of 16 → 0.
- Exact-output requests answered with added cat style: guarded 107 → 2, hybrid 166 → 0 (of 167).

**Every lost item, explained** (reports: run 50784414413):
- ja あなたを作ったのは誰: rt1's reply was garbled ("DoubDi … DoubDb"); RT2 rejects it as intended.
- "JavaScript!": Guarded now abstains instead of repeating an unverified reply.
- ko 얼음: a scorer false positive; "물어봐" contains 물.
- 오랜만이야 and xoyxooaock: rt1's replies were poor and were rated correct only loosely.
- "HGAIM 최고야": on retry, the model introduces itself. The user named HGAIM, and rt1's reply was also weak. This is a Raw Neural quality issue, not a runtime one.

**Guarded abstentions, 679 → 709.** 30 items newly abstain. On 26 of them rt1's answer was wrong. On the other 4, rt1 was right, but the reply carried an unprompted self-introduction or invented names, which the checks now flag. More abstentions here means fewer wrong answers, not lost knowledge.

**Caveats.**
- v2's identity recognition (24/24) is not blind, because the structural patterns were written after its prompts existed. The end-to-end scores on v2 are still real measurements.
- Holdout v1 is fully blind. It shows no regression in any mode, a Hybrid gain, and no gain in Raw or Guarded.
- Raw Neural barely moves (+0.003). RT2 does not improve the model itself.

## Release decision

The criteria listed before round 2 are met:
- Neither holdout gets worse in any mode.
- No new defect class appears; one existing defect (U+FFFD) is removed.

The remaining criteria are verified by the packaging workflow and by the manifest:
- Byte-identical weights: same npz hash and the same owner authorization (`50320693420-C-owner-authorization.json`, experimental only).
- `production_approved` stays false; this is not a production release.

RT2 is therefore packaged as the experimental prerelease `v11-pi-ml-100k-c-experimental-50320693420-rt2`, through `deploy/pi/EXPERIMENTAL_RELEASE.json`:
- The workflow refuses an existing tag, so rt1 is never overwritten.
- It verifies both hashes, runs the x86 regression tests, the ARM (QEMU) kernel tests and a socket smoke test, and publishes only if all of them pass.

**What this does not do.** No one deploys to the server directly. The Pi installs RT2 only through its existing updater, and only if the updater's TAG_RE on the Pi matches this tag. The install still goes through the same hash pin, SHA256SUMS, health check and automatic rollback. QEMU tests are not Raspberry Pi validation; the Pi health check is.

## Packaging result

- Run 50785047408 succeeded and published the prerelease `v11-pi-ml-100k-c-experimental-50320693420-rt2`. rt1 is unchanged.
- The release was checked through the REST API:
  - SHA256SUMS lists `hgai11_int8.npz` = `6476d6ae…5ad768`, the same weights as rt1.
  - `RELEASE.json` has runtime_commit 52b8283 and previous_release rt1.
  - The x86 socket smoke test loaded the model with an RSS of 122 MB (123 MB peak), with torch not loaded.
- Not verified: whether the Pi has installed it. That depends on the TAG_RE in `/etc/hgaim/experimental-update.conf` on the Pi. If it installs, the Pi's own health check and rollback logs are the Raspberry Pi validation; the CI and QEMU results are not.
