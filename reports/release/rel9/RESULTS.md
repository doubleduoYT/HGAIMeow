# REL-9 results (run 51950598976, finished 2026-12-27)

Both variants reached 12,000 of 12,000 steps in one run, resumed automatically from saved checkpoints. 0 leaks.
Best and last are the same checkpoint for RSAEVN. Final checkpoints: `ablation-RSAEVM-unapproved`, `ablation-RSAEVN-unapproved` (90 days).

**Verdict: neither candidate is released.** Both fall behind the deployed RSA rt2 model on several metrics and neither passes the release gate.

- 냥체 is learned: Raw Korean replies with 냥 26.9% → 57.7% (RSAEVN) against 15.4% (RSAEVM, weights only). The 냥 data did this, not the weights.
  The target of 80% is not reached.
- The cat voice leaks where it is not wanted: calculations without cat style 88.9% → 50.0%, plain-tone requests 66.7% → 22.2%.
  Weights alone do that too (44.4%, 27.8%), so the persona sets' larger share is the main suspect, not the 냥 pass.
- Raw overall accuracy 0.212 → 0.241 and Korean 0.283 → 0.407, for both variants. Severe repetition 5.0% → 2.2% (gate < 1%).
- Not better: calculation, translation, recall of an earlier turn, HGSoft / HGAI / HGAIM / DoubDu relations.
- Hybrid hardly changes: most Hybrid replies come from rules and fixed text, not from the model.

Reading the replies: comfort and congratulation fit more often ("와, 축하해! 정말 애썼어"), factual questions are still nonsense with a 냥 ending
("지구는 하루에 40 바 * 120 바 * (1200)이다냥."). 78 Korean voice samples (26 dialogues, 3 seeds) and 18 per tone or calculation figure: small differences are noise.

## Decoder defect found while reading

`no_repeat_ngram = 4` (`hgai11/engine.py`) bans every repeated 4-token sequence. "HGSoft" is several tokens, so a second mention comes out as
"HGSoj" or "HGSo Company", and a code block cannot be closed with a second ```. Deployed model, Raw, same 264 replies:

| no_repeat_ngram | broken names | closed code blocks | replies with a loop |
|---|---|---|---|
| 4 (now) | 12 of 87 | 1 of 8 | 0.0% |
| 12 | 0 of 88 | 7 of 8 | 5.7% |
| 0 | 1 of 102 | 7 of 8 | 15.2% |

Simply relaxing it brings loops back. Fixed on 2026-12-27 by counting project names and the ``` fence as one unit (`RepeatGuard`,
`KEEP_WHOLE`); see `RUNTIME_FIXES.md`. The figures on this page were measured before that fix.

## Raw (step 12,000)

| metric | rsart2-deployed | RSAEVM-last | RSAEVN-last |
|---|---|---|---|
| arithmetic_strict | 0.025 | 0.0344 | 0.0282 |
| broken_ending_rate | 0.013 | 0.0 | 0.0 |
| calc_correct | 0.056 | 0.0 | 0.0 |
| calc_no_cat | 0.889 | 0.444 | 0.5 |
| cat_voice_kept | 0.303 | 0.662 | 0.69 |
| code_correct | 0.25 | 0.333 | 0.083 |
| code_no_cat | 0.833 | 0.833 | 0.583 |
| context_correct | 0.026 | 0.051 | 0.051 |
| core_strict | 0.212 | 0.24 | 0.241 |
| empty_rate | 0.0 | 0.0 | 0.0 |
| excessive_rate | 0.0 | 0.011 | 0.042 |
| greetings_strict | 0.6381 | 0.7448 | 0.6597 |
| identity_confused | 0.275 | 0.137 | 0.206 |
| identity_correct | 0.294 | 0.186 | 0.206 |
| ko_natural_form | 0.397 | 0.679 | 0.526 |
| ko_nyang_and_natural | 0.167 | 0.103 | 0.359 |
| ko_nyang_rate | 0.269 | 0.154 | 0.577 |
| ko_yonyang_rate | 0.0 | 0.026 | 0.0 |
| language_ok | 0.7 | 0.718 | 0.716 |
| loop_rate | 0.0 | 0.0 | 0.0 |
| markers_on_exact_tasks | 0.048 | 0.096 | 0.068 |
| persona_daily_strict | 0.143 | 0.208 | 0.253 |
| persona_identity | 0.667 | 0.333 | 1.0 |
| plain_no_cat | 0.667 | 0.278 | 0.222 |
| plain_request_no_cat_style | 1.0 | 0.75 | 0.833 |
| salad_rate | 0.448 | 0.198 | 0.302 |
| severe_repetition_rate | 0.0496 | 0.0317 | 0.0218 |
| strict_en | 0.376 | 0.39 | 0.376 |
| strict_es | 0.093 | 0.104 | 0.119 |
| strict_ja | 0.272 | 0.23 | 0.262 |
| strict_ko | 0.283 | 0.411 | 0.407 |
| strict_pt | 0.067 | 0.093 | 0.093 |
| strict_ru | 0.298 | 0.34 | 0.304 |
| strict_zh-Hans | 0.187 | 0.197 | 0.218 |
| strict_zh-Hant | 0.079 | 0.079 | 0.084 |
| translate_correct | 0.0 | 0.0 | 0.0 |
| translate_no_cat | 0.933 | 0.867 | 0.733 |
| unknown_input_strict | 0.3591 | 0.3696 | 0.3863 |

## Hybrid (step 12,000)

| metric | rsart2-deployed | RSAEVM-last | RSAEVN-last |
|---|---|---|---|
| arithmetic_strict | 0.6708 | 0.6708 | 0.6708 |
| broken_ending_rate | 0.013 | 0.0 | 0.0 |
| calc_correct | 0.833 | 0.833 | 0.833 |
| calc_no_cat | 0.0 | 0.0 | 0.0 |
| cat_voice_kept | 0.937 | 0.951 | 0.951 |
| code_correct | 0.0 | 0.0 | 0.0 |
| code_no_cat | 0.25 | 0.25 | 0.25 |
| context_correct | 0.051 | 0.0 | 0.026 |
| core_strict | 0.364 | 0.352 | 0.349 |
| empty_rate | 0.0 | 0.0 | 0.0 |
| excessive_rate | 0.0 | 0.0 | 0.004 |
| greetings_strict | 0.7663 | 0.7663 | 0.7448 |
| identity_confused | 0.088 | 0.039 | 0.078 |
| identity_correct | 0.304 | 0.324 | 0.284 |
| ko_natural_form | 0.962 | 1.0 | 0.987 |
| ko_nyang_and_natural | 0.962 | 0.974 | 0.974 |
| ko_nyang_rate | 1.0 | 0.974 | 0.987 |
| ko_yonyang_rate | 0.0 | 0.0 | 0.0 |
| language_ok | 0.776 | 0.775 | 0.775 |
| loop_rate | 0.0 | 0.0 | 0.0 |
| markers_on_exact_tasks | 0.0 | 0.007 | 0.014 |
| persona_daily_strict | 0.11 | 0.123 | 0.117 |
| persona_identity | 0.667 | 0.667 | 0.667 |
| plain_no_cat | 0.0 | 0.0 | 0.0 |
| plain_request_no_cat_style | 0.25 | 0.167 | 0.25 |
| salad_rate | 0.021 | 0.0 | 0.0 |
| severe_repetition_rate | 0.0 | 0.0 | 0.0 |
| strict_en | 0.61 | 0.61 | 0.61 |
| strict_es | 0.207 | 0.207 | 0.207 |
| strict_ja | 0.398 | 0.346 | 0.325 |
| strict_ko | 0.403 | 0.403 | 0.399 |
| strict_pt | 0.218 | 0.218 | 0.218 |
| strict_ru | 0.492 | 0.471 | 0.44 |
| strict_zh-Hans | 0.326 | 0.301 | 0.316 |
| strict_zh-Hant | 0.225 | 0.22 | 0.236 |
| translate_correct | 0.0 | 0.0 | 0.0 |
| translate_no_cat | 1.0 | 0.867 | 0.933 |
| unknown_input_strict | 0.3718 | 0.3313 | 0.3333 |
