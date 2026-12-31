# REL-14: failure analysis, data, and the two starting points

Status (2026-12-31): data built and tested; training started (SFT_REL14.json = SFT_REL_NEXT.json, run 52869082615).
Nothing from REL-14 is deployed before its results are read. The service stays on REL12A with RT2 (release
`v11-pi-ml-100k-rel12a-experimental-52474148790-rt2`), and its automatic update is unchanged.
REL13A and REL13T are not deployed.

Checkpoints kept for good (permanent releases, run 52867028790):
- `ckpt-archive-rel12a-sft-52474148790`
- `ckpt-archive-rel13a-sft-52694260415`
- `ckpt-archive-rel13t-sft-52694260415`

## 1. What Korean lost in REL-13, from the replies

Core set, Raw, REL12A vs REL13T (`scripts/core_failures.py`, print_replies.yml). REL12A passes and REL13T
fails 18 Korean items; the reverse happens 12 times. The losses have these kinds:

1. **Jamo or punctuation alone** ("ㅂㅈㄷㄱ", "?!?!"). The model answers with an acknowledgement from
   another situation, not a question back.
2. **Identity in new wording.** "널 만든 사람이 누구야?" gets "잘 모르겠어".
3. **Templates out of context.** A reply that fits a different scene is copied whole.
4. **`<calc>1+1</calc>` printed in Raw.** This is the REL13T tool format; Raw never executes it.
5. **Mixed script** when an unknown word is copied.

## 2. Korean data quality

Raising the Korean share alone would repeat these defects. Measured over the Korean assistant replies of
every set in the merge:

| set | replies repeated >5 times (share) | other defects |
|---|---|---|
| inputs_20261218 | 73.5% | 323 broken endings |
| state_20261218 | 64.7% | 69 broken endings |
| halluc_20261218 | 26% | 50 broken endings |
| release_20261221 | — | 61 "요냥", 35 broken endings |
| persona_20261216 | — | 56 "요냥" |
| rel10 | 28.7% | — |
| rel11 | 28.7% | — |
| rel12 | 22.9% | — |
| rel13 | 14.9% | — |

"Broken ending" is `_BROKEN` from scripts/eval_rel9.py: a cat word in the middle of a word or after a polite ending.

Two new merge filters act on the whole mix, not only on the new set (`scripts/merge_extra_sft.py`):

- `--ko-quality` drops a Korean row when an assistant reply (code aside) has:
  - a broken ending,
  - "요냥" (the polite-ending + cat word the user asked to replace with "다냥"), or
  - too much character (`excessive`).

  Dry run on the REL-14 merge: 284 rows dropped for broken endings, 6 for too much character.
  Sources: v12-inputs 138, v12-halluc 52, v12-state 43, rel-release 30, and a few others.
- `--reply-cap 12` keeps each final reply at most 12 times across train and val. Identity rows and replies
  under 6 characters are exempt. Dry run: 1,471 state rows and 764 inputs rows dropped, among others.

  A first version stripped digits before comparing replies, which would have merged "계산하면 42다냥" with
  "…56다냥" and dropped 9,500 arithmetic rows. Digits are now kept.

## 3. The REL-14 set (`hgai11/gen/rel14`, `data/sft_v12/rel14_20261231.jsonl`)

4,650 rows (seed 20261231; sha256 698745150a6f…, the same on CI and locally):

| family | rows | what it teaches |
|---|---|---|
| rel14-context | 1,700 | take a value from the conversation (below) |
| rel14-tone | 1,010 | Korean plain / formal over several turns, formal letters, Korean everyday cat voice |
| rel14-keep | 680 | replay of what REL-13 improved: Japanese, stories, abilities, projects |
| rel14-code | 520 | short named functions; reading what a program prints |
| rel14-input | 415 | jamo mash and punctuation answered with a question (Korean 160, Japanese weighted 1.5) |
| rel14-identity | 165 | who made HGAIM (DoubDu / 덥듀, HGSoft), HGAI vs HGAIM, in new wordings (Korean weighted 4) |
| rel14-arith | 160 | arithmetic facts kept as replay only |

By language: ko 1,165; ja 545; the other six 490 each.

Unique final replies: 80.5%. The six most common replies take 0.42% of rows. Korean cat-voice turns carry
"냥" in 68.7% of cases, with 52 distinct cat expressions; the ending is "다냥", never "요냥".

**Context with random values.**
- Every dialogue draws its own value:
  - a generated name (Korean syllables, katakana, Chinese characters with a Traditional form, Cyrillic or Latin syllables);
  - a 2–4 digit number;
  - a generated place ("추니호동", "Villa Meru");
  - a thing from a list.
- Korean particles follow the value (보리야 / 복실이야, 우산을).
- 0–3 unrelated turns stand between the fact and the question.
- In 25% of pet dialogues, two pets of different species must be told apart.
- In 20% of dialogues the fact is stated plainly with no question; this teaches the model not to invent questions.

A model can only answer these by copying the value from the conversation, not by recalling a sentence frame.

**Leak checks.**
- Rows that repeat a REL-10–13 dialogue are dropped.
- The 32 values drawn for the evaluation set are refused in every training dialogue (`held_eval_values`).
- The test `test_no_evaluation_value_in_training` checks this.

## 4. The REL-14 evaluation set (`data/eval_release/rel14_v1.jsonl`, 36 items, never trained on)

- **Context**, 3 per language: two pets to tell apart, a locker code, a trip destination. The values come
  from seed 14014; the wordings are used by no training bank; an unrelated turn stands in between. The other
  pet's name is forbidden in the answer.
- **Korean:**
  - 4 jamo/punctuation inputs (the reply must ask back);
  - 2 identity questions (덥듀/DoubDu, HGAIM vs HGAI; "모르" is forbidden);
  - 2 plain-tone conversations held for two turns;
  - 1 formal notice (습니다/십시오/바랍니다 and the time);
  - 3 everyday chats in the cat voice.

Held-out check: every evaluation turn was searched in every training file. Two first-draft items were
replaced before any evaluation ran:
- "HGAI랑 HGAIM은 뭐가 달라?" stood in release_20261221. The merge already dropped those 18 rows.
- "ㅂㅈㄷㄱㅅ" stood in the input sets.

The REL-14 training data contains none of the final items.

All comparisons use the same scorer as REL-13, with its fixes: a code block is not judged as prose, and the
stricter count_over test is kept. REL-14 is added to the release sets (rel10–rel14). Core, arithmetic and code
criteria are unchanged.

## 5. Mix and training plan

`REL14_MIX` (hgai11/sft_data.py):
- The REL-14 families get 0.165 of the batches.
- Template-heavy sets get less: v12-inputs 0.05 → 0.02, v12-state 0.025 → 0.015.
- rel13-context (fixed values) drops 0.035 → 0.02.
- rel13-tool is 0: REL-14 is scored in Raw first and the tool experiment is reported on its own.
- The base (pretraining-era SFT) families keep 0.255 against forgetting.
- REL-10–13 stay as replay.

Two starting points, identical data and merge flags:

| variant | starts from | cumulative SFT steps |
|---|---|---|
| REL14A | REL12A (the service's weights) | 32,000 → up to 36,000 |
| REL14K | REL13T (its Japanese, context and code gains; Korean to recover) | 38,000 → up to 42,000 |

- At most 4,000 steps at 1e-4, with snapshots every 1,000. Each snapshot is evaluated in Raw on rel10–rel14.
- The stopping point is chosen from the per-skill replies (Korean, Japanese, tone, context, arithmetic, code),
  not from validation loss, and no steps are added past 4,000.
