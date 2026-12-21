# HGAIM release project — diagnosis of the deployed 100K C model (REL-1)

Status 2026-12-20. Model: the 100K C experimental release
`v11-pi-ml-100k-c-experimental-50320693420-rt1`. INT8 npz sha256 `6476d6ae…`, downloaded from the
release and verified against SHA256SUMS. Measured on x86_64 in the build container with the NumPy backend,
1 thread. This is **not** a Raspberry Pi measurement.

Nothing here is deployed. The existing release, approval records and the website are unchanged.

## 1. Probe

`data/eval_release/probe_v1.jsonl` has 50 scenarios and 63 user turns. Each scenario is one fresh
multi-turn conversation. The kinds are:

- **Context**: self-introduction followed by other questions, a topic switch, short follow-ups, a correction.
- **Hallucination**: UniBlocks, coding study, greeting, fictitious HGSoft projects.
- **Short inputs**: 16 cases — 안녕, Hi, 냥, :3, OwO, 응, 왜?, 고마워, ㅋㅋ, jamo, gibberish, a typo, emoji.
- **Language**: one sleep question in each of the 8 languages.
- **Personality**: one daily message in each of the 8 languages.
- **Plain tone**: the user asks for a plain tone.
- **Exact output**: JSON, translation, code, number.
- **Identity**: 3 cases.

The turns are evaluation-only. `evalsets.release_probe_turns()` adds every turn of at least 8 characters
to `protected_short()`. The leak guard then rejects training rows that repeat one exactly or nearly.

Shorter turns stay trainable, because they are everyday inputs every SFT set must cover. Examples:
"응", "Hi", ":3", "Hello", "thanks", "asdfgh".

Effect on the existing SFT sets: 7 rows of `inputs_20261218` are now rejected. They contain "What should
I eat tonight?" verbatim. No other set is affected.

So that one probe question was not independent of the training data used for the 100K C model. Its
result is not counted as held-out.

`scripts/release_probe.py` keeps every reply exactly as generated and records only measurable defects:

- U+FFFD and empty replies;
- reply language;
- foreign script;
- an unprompted self-introduction;
- numbers that appear nowhere in the conversation;
- code in a non-code turn;
- the same reply as the previous turn;
- cat expressions, and cat words in exact-output requests.

It does **not** say whether an answer is correct. The flags are a diagnosis, not an accuracy figure.

## 2. Results before any fix (`probe_100k_c.json`, 63 turns per mode)

| mode | U+FFFD | empty | wrong language | self-intro (unprompted) | invented numbers | code leak | same as previous | any cat expression | cat word in exact output |
|---|---|---|---|---|---|---|---|---|---|
| Raw | 0 | 0 | 5 | 6 | 11 | 2 | 0 | 6 | 0 |
| Guarded | 0 | 0 | 2 | 2 | 6 | 0 | 8 | 16 | 0 |
| Hybrid | 0 | 0 | 2 | 1 | 5 | 0 | 0 | 37 | 3 |

The self-intro, number and code columns were recounted after the detector false positives in §2.1 were
fixed. The model is unchanged.

### 2.1 Detector false positives fixed in the probe

- `:3` was counted as the number 3.
- `;w;` was counted as code.
- "UniBlocks" and "HGSoft" were counted as an unprompted self-introduction even when the question named them.

## 3. Findings and causes

Each cause below was confirmed by a trace or by a controlled rerun; none was assumed.

### 3.1 Context fixation and self-introduction stickiness — the model, through the prompt history

Raw, after "너는 누구야?":

- "코딩 공부는 어떻게 시작하면 좋아?" → "너는 HGAIM이 만든 고양이 AI가 만든 고양이 덥듀가 만든 고양이도다냥."
- "고마워" → a garbled identity.

The same questions asked in a fresh conversation get no identity text (§3.6). The identity reply in the
prompt history is what the model copies.

Code leakage has the same mechanism. After "파이썬 리스트 정렬하는 법 알려줘", the short follow-ups
"응", "왜?" and "ㅋㅋ" get `print("Python"[::-1])`, `len("Python")` and similar.

Runtime fixes:

- **`checks.unprompted_identity`** (new, a context defect). It flags a reply that introduces HGAIM, HGSoft
  or DoubDu when the question is not about identity, the developer or an HGSoft project. Guarded rejects
  such replies and retries without history. Raw reports the flag and keeps the reply out of later prompts.
- **The identity intent now recognises "너를 누가 만들었어?"**, "만든 사람", "개발자" and "who created you".
  Before, the correct answer "나는 HGAIM이야. HGSoft의 덥듀가 만든 고양이 AI야." was rejected as
  `off_topic`, and Guarded replaced it with an abstention.
- **HGSoft, DoubDu and Doubleduo are no longer counted as invented names.** They are identity facts.
- **`copied_history` now also catches an identical short reply.** Guarded had accepted "써서 [1:-1]" three
  times in a row, because the exact-copy check only applied from 6 characters.

What remains belongs to the model and is not hidden: Raw still repeats identity text from its history.
Training data for this is REL-3 — multi-turn conversations where the identity is in the history and the
next question is unrelated.

### 3.2 Guarded repeating "그건 확인된 자료가 없어서 지어내지 않을게" — runtime

Three causes, all confirmed in the traces:

1. Correct answers were rejected because of the identity-intent gap in §3.1.
2. The abstention text claimed "no verified data" even for daily chat ("오늘 저녁 뭐 먹을까?") and
   arithmetic. That claim is untrue for those questions.
3. The abstention was stored in the prompt history, so the model saw its own template again.

Fixes:

- For questions that do not ask for a fact, the abstention is now an honest "이번에는 제대로 된 답을 만들지
  못했어" (`langs.GUARD_FAILED`, 8 languages). `trace["abstain_kind"]` is `generation_failed` or
  `unverified`.
- The abstention stays in the conversation record but never enters later prompts.
- Guarded still never substitutes a rule, card or stored answer.

### 3.3 Hallucination — the model

| prompt | Raw reply |
|---|---|
| UniBlocks | "1975년" |
| 코딩 공부 | "1989년에 시작되어 1975년에 시작되었습니다" |
| 3 곱하기 4 | "5" or "6" |
| 2+3 | "50" |
| ja "rain" | dates |

These are model errors. The checker already reports them, and Guarded rejects wrong arithmetic. In Raw
they remain. Rules are not tuned to pass these prompts.

### 3.4 U+FFFD — the model's byte tokens, not stream splitting

`scripts/stream_fffd_check.py` covers the 63 probe turns plus 10 extra prompts (multilingual, emoji),
3 seeds each, in all three modes, through `reply(on_delta=…)`. In every mode, the concatenated deltas were
identical to the final reply, so the streaming decoder never split a character.

Before the fix, U+FFFD was in the generated text itself: Raw 2 replies, Guarded 1 accepted reply.

- `🐱🐾✨` → "�귄"
- "emoji only please 🎉" → "� ```"

The model sampled byte-fallback tokens that do not form valid UTF-8, for example a stray continuation
byte. Guarded had no check for U+FFFD.

Fixes:

- **`npmodel.Utf8Mask`** applies in every mode. Byte-fallback tokens may only form valid UTF-8 per
  RFC 3629: the right continuation bytes after a lead byte, and no stray continuation or invalid lead byte
  otherwise. Like top-k, it only removes choices that cannot be decoded. Every token is still the model's
  own sample. An incomplete character at the token limit is dropped (`last_perf["dropped_bytes"]`).
- **`checks.replacement_char`** is a form defect that Guarded rejects.

After the fix, 219 replies per mode (`stream_100k_c_utf8mask.json`):

| mode | deltas | deltas with U+FFFD | replies with U+FFFD | deltas ≠ reply |
|---|---|---|---|---|
| Raw | 3867 | 0 | 0 | 0 |
| Guarded | 365 | 0 | 0 | 0 |
| Hybrid | 313 | 0 | 0 | 0 |

The website and API relays live in other repositories. The server sends each delta as one JSON line of
complete characters. Relay-side byte splitting was not tested here.

### 3.5 Language mixing — the model, small

Raw has stray tokens of another script: "miau" in Korean, "喵" in a Korean emoji reply, "Ответ". There are
5 wrong-language replies out of 63, mostly the exact-translation request and the short inputs. Training
data is REL-3.

### 3.6 Personality — training data, not runtime suppression

Raw shows a cat expression in 6 of 63 replies. Typical results:

- The 8 daily messages get canned "I don't know" or invented numbers.
- en kitten → "24, meow".
- "새로 고양이 장난감을 샀어!" → an unknown-word template.

The runtime does not remove anything in Raw. The causes are in the data, audited in
`reports/v12/PERSONALITY.md`:

- `tone_down` and `light_nyang` in the old recipe;
- about 9.7% personality data in the mix;
- 1–2% expressive Korean replies in the skills data.

In variant C, the personality set is diluted further by the hallucination set.

Changes made:

- **Lexicon**: 쓰담쓰담, 츄르 and «:3» are added. The other requested expressions were already there.
- **Hybrid exact-output and plain-tone handling** (`hgai11/outputmode.py`).
  - Before:
    - "숫자로만 답해: 12 더하기 30" → "계산하면 42다냥 :3".
    - JSON and code requests got "잘 모르겠다냥 … :3".
  - Now:
    - Hybrid answers "42".
    - It removes cat style from its own rule, card and fallback text for JSON, code and translation
      requests.
    - "앞으로는 고양이 말투 말고 평범하게" keeps the plain tone until "다시 냥체로" or the session is reset.
  - Raw and Guarded are not rewritten: their compliance is measured.

The personality data and training are REL-3 and REL-4.

### 3.7 Short inputs

- Hybrid handles most of them with greeting and short-input rules.
- ":3" was routed to the 3·1절 knowledge card.
- "ㅋㅋ" got a comfort reply.
- Raw replies to short inputs are mostly unrelated.

The ":3" card match is a Hybrid retrieval issue still open. The Raw part is training data (REL-3).

## 4. After the runtime fixes (`probe_100k_c_fixed.json`, same model)

| mode | U+FFFD | wrong language | self-intro | invented numbers | same as previous | cat | cat word in exact output |
|---|---|---|---|---|---|---|---|
| Raw | 0 | 5 | 6 | 11 | 0 | 6 | 0 |
| Guarded | 0 | 2 | 0 | 7 | 6 | 16 | 0 |
| Hybrid | 0 | 2 | 0 | 5 | 0 | 38 | 3 |

Raw is unchanged, as it must be. The fixes do not touch Raw output.

This probe ran before the last three fixes: the Guarded abstention wording and history exclusion, the
short-copy check, and the Hybrid exact-output handling. Those were checked with targeted reruns and unit
tests (`test_rel_utf8.py`, `test_rel_outputmode.py`). The full probe is rerun in REL-4 together with the new
SFT candidate.

## 5. What this means for the release

The 100K C model does not meet the release criteria. Raw has no personality, keeps repeating its history,
invents numbers and gets arithmetic wrong. The runtime fixes remove defects in Guarded and Hybrid. They do
not and must not make Raw look better.

Next steps:

- **REL-2 / REL-3**: SFT data covering
  - context-appropriate cat expressions in 8 languages;
  - identity in history followed by an unrelated question;
  - short inputs, topic switches and corrections;
  - exact output without cat words, and respecting a requested plain tone;
  - with leak checks and source, ratio and token records.
- **REL-4**: improved SFT from step 100,000 in CI, compared with C on the same runner, before any 150K step.
