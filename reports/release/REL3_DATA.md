# REL-3 — release SFT set `data/sft_rel/release_20261221.jsonl`

Generator: `hgai11/gen/release.py` (`python -m hgai11.gen.release --write`). It is deterministic: the test
`test_rel_data.py` regenerates the set and compares it with the file. Statistics are in
`data/sft_rel/release_20261221.stats.json`.

## What it teaches

These are the failures diagnosed in `DIAGNOSIS.md`:

| kind | rows | what the conversation contains | what is checked on the later turns |
|---|---|---|---|
| id_then_other | 1166 | an identity question and answer, then an unrelated message (daily, unknown word, technical) | no self-introduction (`unprompted_identity`), no copy of the history |
| tech_then_short | 831 | code or a technical answer, then a short reaction (ack, thanks, laugh, slang, farewell) | no code and no numbers carried over |
| topic_switch | 1200 | two unrelated topics (fact, unknown, arithmetic, then daily, fact or arithmetic) | not about the first topic (`stale_subject`, `copied_history`) |
| plain_session | 633 | a request for a plain tone and its acknowledgement, 1–2 plain answers, sometimes a request to bring the cat back | no cat marker, 냥 ending or emoticon in the plain turns |
| warm_chain | 994 | 2–3 daily messages in a row (good news, sadness, greeting, petting, tiredness, …) | the same expression never twice in one conversation |

All rows: 4,824 conversations and 10,215 user turns, in 8 languages:

| ko | en | ja | zh-Hans | zh-Hant | ru | es | pt |
|---|---|---|---|---|---|---|---|
| 671 | 641 | 588 | 605 | 606 | 595 | 581 | 537 |

Tokens, counted with the deployed tokenizer (32K SentencePiece): 326,069 in total, 242,287 of them in
assistant turns.

By kind:

| id_then_other | tech_then_short | topic_switch | warm_chain | plain_session |
|---|---|---|---|---|
| 85,473 | 80,419 | 57,451 | 68,366 | 34,360 |

These are counted tokens, not unique tokens. Replies are reused from the source sets, at most 2–8 times
each.

Personality in the assistant turns (share of replies with at least one cat expression, and the number of
distinct expressions):

| ko | en | ja | zh-Hans | zh-Hant | ru | es | pt |
|---|---|---|---|---|---|---|---|
| 0.50 / 51 | 0.46 / 39 | 0.45 / 31 | 0.46 / 30 | 0.48 / 30 | 0.41 / 28 | 0.37 / 27 | 0.44 / 27 |

The plain, exact-output and technical turns are left without expressions on purpose.

## Sources and licence

Every reply comes from an already validated single conversation of the versioned sets:

- `persona_20261216`
- `inputs_20261218` (code compiled or executed, arithmetic computed)
- `halluc_20261218`

Each row lists its source groups in `parents`. The only new text is the plain-tone requests and
acknowledgements (`PLAIN`), which are hand-written in 8 languages. None of them repeats the probe's wording.

Licence: project-original, with no external dataset text.

The observed wrong replies of the deployed model are not used anywhere.

## Checks (a row failing any of them is dropped)

- **Form defects** (`checks.check_reply`). Code and arithmetic replies are exempt from the prose language
  check, because their generator already validated them.
- **Unprompted self-introduction** on every turn after the first.
- **`context_reasons`**: copied history and stale subject.
- **Technical turn followed by a short reaction**: no code and no new numbers.
- **Plain turns**: no marker, 냥 ending or emoticon. Replies whose cat style `decat` cannot remove (sounds,
  actions) are not used in plain sessions; they are never rewritten.
- **Warm chains**: no expression repeated.
- **Reply language.**
- **Evaluation overlap** (`EvalGuard`): every protected prompt and answer, including the release probe
  turns of 8 characters or more.
- **Duplicates.**

Rejected while generating, by reason:

| reason | rows |
|---|---|
| repeated expression | 315 |
| technical content carried over | 142 |
| repeated phrase | 103 |
| plain turn with a marker | 96 |
| reply language | 83 |
| repeated word | 63 |
| repeated characters | 34 |
| unprompted identity | 33 |
| stutter | 27 |
| copied history | 23 |
| stale subject | 17 |

## Use

`SFT_REL_100K.json` and `.github/workflows/sft_rel_v12.yml` define REL-4. Each variant starts SFT from
the step-100,000 checkpoint of the deployed C model, with the same settings:

- **C**: the deployed mix, retrained as the same-runner control;
- **R**: C plus this set;
- **RS**: R plus conversation state and short inputs, capped as in D.

The evaluation runs Raw, Guarded and Hybrid on all evaluation sets, plus the release probe. Nothing is
released or deployed from this run.
