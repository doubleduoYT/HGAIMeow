# REL-15: copying values from the conversation, tone with a task, Korean first (2026-12-31)

**Status:**
- Data, evaluation and training config are ready. Training runs as `SFT_REL15.json` (= `SFT_REL_NEXT.json`).
- Nothing is released or deployed. The REL12A RT2.1 release (`rt3`) keeps running.

## 1. Data path audit (before any training): `scripts/audit_copy_pipeline.py`

The audit used the real 32K tokenizer on REL-14's training rows and evaluation items.

| check | REL-14 train | REL-14 eval | REL-15 train |
|---|---|---|---|
| value survives encode → decode (NFKC, byte fallback) | 1.000 | 1.000 | 1.000 |
| value needs byte-fallback tokens | 0 | 0 | 0 |
| loss on tokens outside assistant replies (user, system, padding) | 0 | 0 | 0 |
| value inside the loss targets of the final reply | 1.000 | 1.000 | 0.930¹ |
| runtime prompt = training serialization (same tokens, same order) | 1.000 | 1.000 | 1.000 |
| value still in the prompt in training (block 512) | 1.000 | 1.000 | 1.000 |
| **value still in the prompt when the Pi serves (192 tokens)** | **0.413** | **0.708**² | **0.797** |
| value spelled with the same token ids in the reply as in the user turn | 0.891 | 1.000 | 0.861 |

¹ "Keyring" at the start of a sentence: the case differs, not the value.

² With a short stand-in for the earlier replies. With the model's own (longer) replies it is lower: see §3.

**What the audit rules out:**
- tokenizer damage to the values;
- loss on the wrong tokens;
- a serialization mismatch between training and serving.

**What it finds: prompt truncation at serving.** The Pi runs with `--max-prompt-tokens 192`.

| | ko | en | ja | zh-Hans | zh-Hant | ru | es | pt |
|---|---|---|---|---|---|---|---|---|
| system prompt + markers (tokens) | 110 | 115 | 114 | 105 | 105 | 152 | 127 | 125 |
| left for the conversation (tokens) | 82 | 77 | 78 | 87 | 87 | **40** | 65 | 67 |

- Older turns are dropped first, so a value said two or three turns earlier is usually gone before the model sees the question.
- In REL-14's context rows, the value survived for:
  - 91% one turn back;
  - 40% two turns back;
  - 7% three turns back;
  - 0% four turns back.
- Training (block 512) always showed the value. So the model never saw the case where the value is missing, and guesses instead.

**Second finding: token ids differ between turns.** 14% of the values are spelled with different token ids in the reply
than in the user turn. Examples:
- "▁VP-353" vs "VP-353이라고";
- a Korean name followed by a particle.

The model has to map one spelling to the other, which is a real difficulty but not a defect.

## 2. REL-15 data (`hgai11/gen/rel15`, 3,098 rows, sha256 `2f5c8a9d6b7e…`; CI regenerates it byte for byte)

**Copy curriculum (2,184 rows).** Every value is new: generated names, places, numbers, and codes such as "K7Q-24" or "mz83t".

| stage | what | rows | value in the 192-token prompt (real tokenizer) |
|---|---|---|---|
| s0 | value and question in one message | 425 | 1.000 |
| s1 | value in the turn right before | 630 | 1.000 |
| s2 | one turn in between | 172 | 1.000 |
| s3 | a second value to tell apart (another kind, or two pets) | 533 | 0.495 |
| s4 | two turns in between and a same-kind distractor | 424 | 0.014 |

- s0–s2 rows are kept only within their language's serving budget (1,237 longer drafts were dropped).
- Each stage is filled to its share. A stage that almost never fits a language's budget is given up for that language:

  | stage | languages that keep it |
  |---|---|
  | s2 | Korean only |
  | s1 | every language except Russian |

  Russian has 40 tokens left after its system prompt, so even "statement, reply, question" does not fit.
- s3 and s4 teach longer copies for a larger window. At 192 tokens the Pi cannot show them.
- s3 and s4 teach longer copies for a larger window. At 192 tokens the Pi cannot show them.

**Other new rows:**
- **notsaid (249):** a question about something never said gets "아직 들은 적이 없는 것 같아. 알려 주면 기억해 둘게." So a value that is
  missing from the prompt is not invented.
- **tonetask (665):** a tone change and a real task in one message, e.g. "고양이 말투 빼고 평범하게 말해 줘. 램은 무슨 역할을 해?".
  - The reply does the task in the new tone, with no acknowledgement first.
  - The next one or two turns keep the tone without being asked again.
  - Tones: plain 317, formal 169 (Korean formal answers end in -습니다 or -십시오), cat 179.

**Korean first:**
- Korean has 552 rows; every other language has 360–386.
- The mix (`REL15_MIX`) raises REL-14's Korean everyday cat chat (`rel14-tone`) from 0.04 to 0.05.
- It keeps REL-14's code, Japanese, clarification and identity rows as replay.
- REL-14's context rows drop from 0.045 to 0.02; the curriculum (`rel15-copy` 0.06, `rel15-tone` 0.04) replaces them.

**Filters:** the same as REL-14 (`--ko-quality`, `--reply-cap 12`, tone policy, EvalGuard). The rel15 evaluation values are never in training.

## 3. Evaluation set `rel15_v1` (157 items)

| kind | contents |
|---|---|
| copy (128) | 8 languages × 4 value kinds (name, place, number, code) × 4 stages; exact value; distractor forbidden |
| notsaid (8) | a question about something never said |
| tonetask (11) | tone change and a task in one message; checked answer |
| tonemulti (6) | the tone must hold for 2–3 turns, each with its own checked task |
| catchat (4) | Korean everyday cat voice |

- The eval script records whether the asked value was still in the model's prompt. Copying is reported separately for
  visible and cut values.
- Every snapshot is evaluated at 192 tokens (the Pi) and again at 320 tokens.

**Baseline: REL12A, the deployed model, Raw (local x86, 1 seed).**

| | 192 tokens | 320 tokens |
|---|---|---|
| value still in the prompt | 0.281 (ru 0.00, ko 0.56) | 0.547 |
| exact copy, all | 0.047 | 0.070 |
| exact copy when the value was in the prompt | 0.167 | 0.129 |
| exact copy when it had been cut | 0.000 | 0.000 |
| by stage s1 / s2 / s3 / s4 | 0.125 / 0 / 0.031 / 0.031 | 0.125 / 0.031 / 0.031 / 0.094 |
| notsaid (says it was not told) | 0.000 | 0.000 |
| tone + task: tone kept / task answered | 0.818 / 0.273 | same |
| multi-turn tone kept | 0.333 | same |
| Korean cat chat in cat voice | 0.750 | same |

With the model's own replies, which are longer than the audit's stand-in, only 28% of the values are still in the prompt at 192 tokens.

## 4. Runtime finding (recorded, not changed)

**No model can copy a value the prompt no longer holds.** Context recall on the Pi is limited by `--max-prompt-tokens 192`
at least as much as by the model.

**Where the limit comes from:**
- The prompt limit is `min(512 − max_new_tokens, max_prompt_tokens)`.
- With the Pi's `--max-new-tokens 256`, the most it could be is 256.
- 320 would need `--max-new-tokens 192`.

**Cost:** the prefix cache keeps the system prompt (111 of 112 prompt tokens were cached in the health check), so a longer
window mostly costs the prefill of the earlier turns.

**Not done:** this is a serving change. It was not part of the approved RT2.1 update and is not deployed. To weigh it,
measure prefill time on the Pi with 256 and 320 first.

## 5. Training (SFT_REL15.json)

| variant | starts from | steps | snapshots |
|---|---|---|---|
| REL15A | REL14A (keeps REL-14's code, Japanese, clarification, identity) | ≤ 3,000 | 1,000 / 2,000 / 3,000 |
| REL15R | REL12A (the deployed experimental model, stronger Korean) | ≤ 3,000 | 1,000 / 2,000 / 3,000 |

- Each snapshot is evaluated in Raw on core and rel10–rel15, plus rel15 at 320 tokens.
- The final checkpoints get the usual Raw / Guarded / Hybrid evaluation.
- The steps are fewer than REL-14's 4,000.
- There is no deployment before these results are read.
