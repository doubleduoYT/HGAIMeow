# REL11B RT2: runtime-only experimental release (2026-12-29)

Same weights as the RT1 release (REL11B, run 52250445708, `hgai11_int8.last.npz`, sha256 `57cd6074…a005c862`;
26,000 SFT steps in all, the checkpoint's counter 6,000). Only the runtime changes, so every difference below is the
runtime's, not the model's. Web chat stays Raw.

## What RT2 changes (Guarded and Hybrid only)

- A reply is checked against the language the user asked for ("영어로 대답해", "answers in Japanese", …), not the
  language of the question, and that language and a plain / cat tone request last for the rest of the conversation
  (kept per session in the server, so one user's request no longer leaks into another's).
- Stories, creative writing and role-play are not rejected as off-topic; HGSoft facts confirmed in identity.json
  (projects, games) are not "ungrounded names"; UniBlocks / ArenaSaw described beyond "no confirmed details" are.
- An explanation request ("Python是什么？怎么学？") is not treated as a code request; a numeric arithmetic answer and a
  code block are not "ungrounded".
- Kept: security, privacy, repetition (now also the same code line four times), real language mixing.
- Tests: `test_rt2.py` (reference answers pass, 15 bad-answer kinds blocked in both modes, sessions), CI green.

## Reference answers accepted by the checks (REL-11 training replies, per situation)

| situation | RT1 guarded | RT2 guarded | RT1 hybrid | RT2 hybrid |
|---|---|---|---|---|
| ability | 0.425 | 0.931 | 0.200 | 0.888 |
| arith | 0.196 | 1.000 | 0.098 | 0.925 |
| cat_on | 0.404 | 0.943 | 0.234 | 0.874 |
| code | 0.199 | 0.960 | 0.044 | 0.929 |
| code_ask | 0.432 | 0.962 | 0.048 | 0.672 |
| game | 0.000 | 0.929 | 0.000 | 0.929 |
| lang | 0.280 | 0.919 | 0.164 | 0.890 |
| projects | 0.655 | 0.987 | 0.061 | 0.987 |
| story | 0.153 | 1.000 | 0.056 | 1.000 |

## Same model, RT1 vs RT2 (run 52474148783, judge of commit 2c8ef35)

Sets: core, rel9, rel10, rel11 and the new rel12 set (reports/release/rel12/README.md). Core is measured on RT2 only.
Raw is the same weights on both runtimes; its small differences come from the shared request tracking in the
engine, not from the checks.

Summary:

| | rel10 ok | rel11 ok | rel12 ok | core strict |
|---|---|---|---|---|
| Raw | 0.245 → 0.245 | 0.409 → 0.404 | 0.143 → 0.140 | 0.248 |
| Guarded | 0.225 → 0.268 | 0.221 → 0.433 | 0.111 → 0.240 | 0.290 |
| Hybrid | 0.227 → 0.268 | 0.457 → 0.688 | 0.345 → 0.395 | 0.415 (RT1-era: 0.402) |

Costs seen: with more neural replies let through, Korean 냥 rate falls where the runtime used to answer
(Guarded rel9 0.885 → 0.596, Hybrid 1.0 → 0.865) to what the model itself says; Hybrid rel12 switch_tone 0.875 → 0.812
and Hybrid rel9 identity_correct 0.809 → 0.779. No loop anywhere; salad falls in Guarded (0.031 → 0.016).
The REL11B Raw baseline on rel12 is low (arith, format and knowledge 0.0, code run 0.062): that is what REL-12 trains.


### Raw

**core**

| metric | RT2 |
|---|---|
| strict | 0.248 |
| neural_share | 1.0 |
| answers_78 | 0.148 |
| heldout_skills | 0.087 |
| web_regression_30 | 0.233 |
| web_robustness | 0.312 |
| inputs_repetition | 0.013 |

**rel9**

| metric | RT1 (ee22bd8) | RT2 |
|---|---|---|
| ko_nyang_rate | 0.385 | 0.365 |
| salad_rate | 0.172 | 0.188 |
| loop_rate | 0.0 | 0.0 |
| neural_share | 1.0 | 1.0 |
| context_correct | 0.154 | 0.192 |
| identity_correct | 0.735 | 0.735 |
| identity_confused | 0.0 | 0.0 |
| plain_no_cat | 0.5 | 0.583 |
| calc_no_cat | 0.583 | 0.583 |
| code_correct | 0.75 | 0.75 |

**rel10**

| metric | RT1 (ee22bd8) | RT2 |
|---|---|---|
| ok | 0.245 | 0.245 |
| tone_ok | 0.765 | 0.775 |
| content_ok | 0.225 | 0.225 |
| plain_tone | 0.312 | 0.312 |
| formal_tone | 0.792 | 0.792 |
| lang_ok | 0.95 | 0.952 |
| neural_share | 1.0 | 1.0 |

**rel11**

| metric | RT1 (ee22bd8) | RT2 |
|---|---|---|
| ok | 0.409 | 0.404 |
| tone_ok | 0.738 | 0.725 |
| content_ok | 0.306 | 0.306 |
| arith_content | 0.062 | 0.062 |
| lang_ok | 0.923 | 0.918 |
| neural_share | 1.0 | 1.0 |

**rel12**

| metric | RT1 (ee22bd8) | RT2 |
|---|---|---|
| ok | 0.143 | 0.14 |
| tone_ok | 0.701 | 0.729 |
| content_ok | 0.094 | 0.082 |
| plain_tone | 0.219 | 0.281 |
| switch_tone | 0.312 | 0.562 |
| formal_tone | 0.562 | 0.562 |
| exec_ok | 0.062 | 0.062 |
| arith_content | 0.0 | 0.0 |
| format_content | 0.0 | 0.0 |
| knowledge_content | 0.0 | 0.0 |
| catchat_tone | 0.909 | 0.909 |
| ko_cat_tone | 0.875 | 0.875 |
| lang_ok | 0.912 | 0.904 |
| loop | 0.0 | 0.0 |
| salad | 0.05 | 0.05 |
| neural_share | 1.0 | 1.0 |


### Guarded

**core**

| metric | RT2 |
|---|---|
| strict | 0.29 |
| neural_share | 0.771 |
| answers_78 | 0.13 |
| heldout_skills | 0.062 |
| web_regression_30 | 0.233 |
| web_robustness | 0.438 |
| inputs_repetition | 0.0 |

**rel9**

| metric | RT1 (ee22bd8) | RT2 |
|---|---|---|
| ko_nyang_rate | 0.885 | 0.596 |
| salad_rate | 0.031 | 0.016 |
| loop_rate | 0.0 | 0.0 |
| neural_share | 0.483 | 0.727 |
| context_correct | 0.154 | 0.192 |
| identity_correct | 0.676 | 0.765 |
| identity_confused | 0.0 | 0.0 |
| plain_no_cat | 0.0 | 1.0 |
| calc_no_cat | 0.0 | 0.0 |
| code_correct | 0.125 | 0.625 |

**rel10**

| metric | RT1 (ee22bd8) | RT2 |
|---|---|---|
| ok | 0.225 | 0.268 |
| tone_ok | 0.58 | 0.78 |
| content_ok | 0.179 | 0.217 |
| plain_tone | 0.062 | 0.583 |
| formal_tone | 0.167 | 0.688 |
| lang_ok | 0.984 | 0.982 |
| neural_share | 0.346 | 0.755 |

**rel11**

| metric | RT1 (ee22bd8) | RT2 |
|---|---|---|
| ok | 0.221 | 0.433 |
| tone_ok | 0.588 | 0.7 |
| content_ok | 0.097 | 0.306 |
| arith_content | 0.0 | 0.062 |
| lang_ok | 0.865 | 0.942 |
| neural_share | 0.385 | 0.861 |

**rel12**

| metric | RT1 (ee22bd8) | RT2 |
|---|---|---|
| ok | 0.111 | 0.24 |
| tone_ok | 0.519 | 0.743 |
| content_ok | 0.07 | 0.078 |
| plain_tone | 0.062 | 0.75 |
| switch_tone | 0.062 | 0.312 |
| formal_tone | 0.125 | 0.75 |
| exec_ok | 0.0 | 0.0 |
| arith_content | 0.0 | 0.0 |
| format_content | 0.0 | 0.0 |
| knowledge_content | 0.0 | 0.0 |
| catchat_tone | 0.909 | 0.864 |
| ko_cat_tone | 0.75 | 0.75 |
| lang_ok | 0.95 | 0.985 |
| loop | 0.0 | 0.0 |
| salad | 0.026 | 0.015 |
| neural_share | 0.287 | 0.637 |


### Hybrid

**core**

| metric | RT2 |
|---|---|
| strict | 0.415 |
| neural_share | 0.482 |
| answers_78 | 0.556 |
| heldout_skills | 0.146 |
| web_regression_30 | 0.333 |
| web_robustness | 0.438 |
| inputs_repetition | 0.0 |

**rel9**

| metric | RT1 (ee22bd8) | RT2 |
|---|---|---|
| ko_nyang_rate | 1.0 | 0.865 |
| salad_rate | 0.0 | 0.0 |
| loop_rate | 0.0 | 0.0 |
| neural_share | 0.239 | 0.608 |
| context_correct | 0.154 | 0.154 |
| identity_correct | 0.809 | 0.779 |
| identity_confused | 0.0 | 0.0 |
| plain_no_cat | 1.0 | 1.0 |
| calc_no_cat | 0.0 | 0.0 |
| code_correct | 0.0 | 0.625 |

**rel10**

| metric | RT1 (ee22bd8) | RT2 |
|---|---|---|
| ok | 0.227 | 0.268 |
| tone_ok | 0.775 | 0.77 |
| content_ok | 0.152 | 0.204 |
| plain_tone | 0.583 | 0.604 |
| formal_tone | 0.5 | 0.479 |
| lang_ok | 0.982 | 0.98 |
| neural_share | 0.157 | 0.614 |

**rel11**

| metric | RT1 (ee22bd8) | RT2 |
|---|---|---|
| ok | 0.457 | 0.688 |
| tone_ok | 0.9 | 0.9 |
| content_ok | 0.368 | 0.583 |
| arith_content | 0.75 | 0.75 |
| lang_ok | 0.865 | 0.942 |
| neural_share | 0.12 | 0.562 |

**rel12**

| metric | RT1 (ee22bd8) | RT2 |
|---|---|---|
| ok | 0.345 | 0.395 |
| tone_ok | 0.836 | 0.813 |
| content_ok | 0.217 | 0.234 |
| plain_tone | 0.688 | 0.688 |
| switch_tone | 0.875 | 0.812 |
| formal_tone | 0.75 | 0.75 |
| exec_ok | 0.0 | 0.0 |
| arith_content | 0.25 | 0.25 |
| format_content | 0.208 | 0.208 |
| knowledge_content | 0.125 | 0.125 |
| catchat_tone | 0.955 | 0.955 |
| ko_cat_tone | 0.875 | 0.875 |
| lang_ok | 0.953 | 0.994 |
| loop | 0.0 | 0.0 |
| salad | 0.035 | 0.015 |
| neural_share | 0.111 | 0.52 |


## Release

- Tag `v11-pi-ml-100k-rel11b-experimental-52250445708-rt2`, previous `…-rt1` (rollback target).
- Owner authorization: `reports/v11/experimental/52250445708-REL11B-RT2-owner-authorization.json` (experimental only,
  not production-approved).
- Built by `package_experimental_rt.yml`: artifact and model sha256 verified, runtime tests, health check; the Pi updater
  follows `deploy/pi/EXPERIMENTAL_RELEASE.json`, verifies hashes, installs with health check and restores the previous
  configuration on failure; the Discord bot uses the same installed runtime (base dir `/home/doubleduo/bot`).
