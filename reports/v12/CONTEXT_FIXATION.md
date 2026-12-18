# Context fixation, session state and identity regression (2026-12-18)

The owner reported this on the public website: after the unfamiliar input "Afgwv",
HGAIM answered "Afgwv is a AI made by DoubDu (덥듀) at HGSoft." and then repeated it for
every later message, in English and Korean, including greetings and questions about its
name. In the same report, UniBlocks was described as "SQLBlocks", with made-up features.

The transcript itself was not provided. The conversation below is reconstructed from the
report. It is kept as held-out evaluation data
(`data/eval_v12/context_regression_20261218.jsonl`): its prompts are excluded from
training by exact match.

## What was tested, and where

| Layer | Tested here | How |
|---|---|---|
| Public website (frontend) | **no** | its code is not in any repository this session can read. `doubleduoYT/HGAI` is a sound-effect video workspace, not the website |
| Website backend / public API | **no** | same; nothing was sent to the live service (no direct server access, by instruction) |
| Unix socket server (`HGAIServer.handle_text`, session store) | yes | `scripts/repro_session_v12.py` |
| Inference engine (`HGAIEngineV11`) | yes | Raw / Guarded / Hybrid |
| INT8 numpy runtime | yes | deployed release asset |
| FP32 reference | yes | exported from `hgai11_fp16.pt` of the same release |
| Prefix KV cache | yes | cached vs uncached greedy decoding, same prompts |

- Checkpoint: release `v11-pi-ml-25k-experimental-49477336808-rt4`, asset `hgai11_int8.npz`, sha256 `2480e1b9…`. The tokenizer is from the same release (sha256 `1692a103…`).
- Generation settings: the serving ones. Temperature 0.7, top-k 40, top-p 0.9, repetition penalty 1.1, 4-gram no-repeat, max 256 new tokens, 192 prompt tokens, 1 thread, numpy backend.
- Machine: x86 container. **Not a Raspberry Pi.**

## Root cause

1. **Model weights.** The 25k model copies text from its own earlier replies when they are in the prompt.
   - Reconstructed conversation, Raw, 2 seeds: the same prompts each sent in a new session repeated the previous reply 0 times. Inside one conversation, phrases carried over from turn to turn ("text of symbolic text", "st렌더 / st렌fore").
   - Guarded seed 1: "hello" was answered with the previous reply word for word ("Afgwv is a snack of the reference on the AI."), and the Guarded checks accepted it.
   - The pattern "<X> is a AI made by DoubDu (덥듀) at HGSoft" also appears in the earlier 25k evaluation (`reports/v12/eval_answers_25k.json`: "HGSoft is a AI made by DoubDu (덥듀) at HGSower."). The model fills its identity sentence with whatever name the conversation contains.
2. **Runtime.** Every reply, broken or not, was put back into the next prompt, which feeds that copying behaviour.
   - Raw and Guarded kept the last four exchanges as they were.
   - Guarded had no check for a reply copied from history. Hybrid had an exact-copy check only.
   - Once one broken reply was in the context window, the model kept copying it.
3. **Ruled out:**
   - **Prefix KV cache:** greedy replies with and without it were identical on all 7 turns.
   - **INT8 vs FP32:** greedy replies were identical on all 7 turns.
   - **Session isolation:** user B, interleaved with user A, never saw A's turns.
   - **Prompt construction:** every prompt ends with the latest user message and `<|assistant|>`.

   All of this is in `reports/v12/context_repro_before.json`.
4. **UniBlocks / "SQLBlocks"**
   - The repository had no information on any HGSoft project except HGAIM, HGAI and HGSoft.
   - The neural model makes up a description from the name. Hybrid answered "not sure" here; the website reply probably came from Raw or Guarded.

Whether the website frontend or backend adds anything of its own (for example, resending the whole transcript as one message, or sharing one session key across users) **could not be checked**. Its code is not available to this session.

## Fixes (runtime; no retraining)

### Conversation-state check: `hgai11/checks.py` `context_reasons(q, reply, history)`

- **`copied_history`:** the reply repeats an earlier assistant reply, or at least a third of its word 3-grams (two or more) come from one.
  - Not flagged when the user repeats the same question.
  - Not flagged for an attempt that was generated without history.
- **`stale_subject`:** the reply is about a word the user typed alone in an earlier turn ("Afgwv") that this question does not mention.
- **`identity_misattribution`:** the reply calls something other than HGAIM an AI made by DoubDu / HGSoft.

These are in `CONTEXT_DEFECTS` and `GUARD_REJECT`.

### Engine: `hgai11/engine.py`

- **Context hygiene.**
  - `prompt_history()` leaves out assistant replies listed in `context_excluded`. These are replies with a defect the Guarded checks would reject, or with a conversation-state defect.
  - The history itself, what the user saw, and **the Raw reply are not changed**.
  - Raw: the reply is returned exactly as generated; it is only kept out of later prompts. `raw_context_hygiene=False` restores the old behaviour for pure model evaluation.
- **Guarded:** context defects are rejected. The retry runs **without the earlier turns** (`attempts[i].context_reset`), then the reply falls back to the honest abstention.
- **Hybrid:** the same check and the same reset retry in `_neural`.
- **Diagnostics:** each conversation-state defect is recorded in `engine.diagnostics` (bounded to 32, no user text, only lengths and reasons) and shown in `info()["context_diagnostics"]`.

### Sessions: `hgai11/server.py`

`context_excluded` is stored and restored per session, so one session's exclusions never reach another. Reset clears them.

### Identity and projects: `hgai11/identity.py`, `data/identity/identity.json`

- "what model are you?" / "무슨 모델이야?" now go to the identity answer.
- New project answers in all 8 languages:

  | Project | Answer | Source |
  |---|---|---|
  | HigraOSe / HigraOS | Entry-based OS simulator; first stage of HGSoft's open-source HigraOS project; a simulation, not a bootable OS | its README |
  | CUNeural | PPO reinforcement-learning research project for Casualties: Unknown; tested only in a mock environment so far | its README |
  | UniBlocks, ArenaSaw | named as HGSoft projects by DoubDu, plus "no verified documentation, so I won't guess" | owner's list; no documentation available, ArenaSaw repository is empty |

- "SQLBlocks" is unknown and is not matched to UniBlocks.

### Evaluation leakage

- Short input-understanding and context prompts ("ㅠㅠ", "hi", "hello", "what is your name?") are protected by exact match and, from 8 characters, by near-duplicate (`evalsets.protected_short`). They are never protected by containment, which would reject most ordinary text.
- The persona SFT file was regenerated without the rows that matched them.

## After (same checkpoint, same settings, 3 seeds: `reports/v12/context_repro_after.json`)

Counts are replies with a conversation-state defect (any `context_reasons`), out of 7 turns per seed:

| Mode | Before (2 seeds) | After (3 seeds) |
|---|---|---|
| Raw | 6 / 14 | 3 / 21 |
| Guarded | 4 / 14 | 2 / 21 |
| Hybrid | 4 / 14 | 6 / 21 (see note) |

Identical reply to the previous, different prompt:

| Mode | Before | After |
|---|---|---|
| Raw | 2 / 12 transitions | 0 / 18 |
| Guarded | 1 / 12 | 0 / 18 |

Notes:

- **Hybrid:** all 6 "after" defects are the same honest fallback, "Hmm, I'm not sure about that yet…", given to two different questions. Hybrid never returned a copied model reply.
  - With the identity and project routes, "what model are you?" and "What is UniBlocks?" now get the identity / project answer. The rerun above was made before those routes were added.
- **Raw quality is still poor.** The model's replies are mostly nonsense ("I'm a snake, meow."). The fix stops one broken reply from fixing all later ones; it does not make the 25k model answer well. That needs SFT on conversation-state data (below) and a better checkpoint.

Example, Raw seed 0, before → after:

```
Afgwv              -> "The symbolic symploy is the symonth of the snack …"  (both)
hello              -> "Hello is a text of symbolic text, meow."             (both)
안녕               -> before: "안녕이다냥! 나는 고양이가 만든 고양이로 …"   after: "안녕이다냥. 다시 말해보면 된다냥."
what is your name? -> before: "I'm not a text of symbolic text."           after: "I'm a snack on the snake. It is not one of the name, meow."
너 이름이 뭐야?    -> before: "text of symbolic text is a text."            after: "너는 내가 가진 자료로는 확인이 안 된다냥."
what model are you?-> before: "text of symbolic text is a text."            after: "I'm a snake, meow."
```

## Regression tests: `test_v12_context.py`, 14 tests, in the CI list

- The latest user message ends every prompt.
- Raw keeps its reply verbatim and keeps it out of later prompts. Without hygiene, the fixation is reproduced.
- Guarded retries without history and records a diagnostic. Hybrid never returns the copied reply. Reset clears the exclusions.
- Context-reason cases: a repeated question and a fresh retry are not flagged; correct identity replies are not flagged.
- Sessions:
  - never share turns;
  - a request without a session key is stateless;
  - four simultaneous users never mix turns in a prompt;
  - reset clears only that session.
- The reply language follows the latest message (en → ko → en → zh).
- Prefix cache: conversation-shaped prompts give identical greedy tokens with and without the cache. An unrelated prompt reuses at most the shared system prefix.
- Project answers are sourced, "SQLBlocks" is not matched, and "what model are you?" goes to identity.

## Not done / open

- **Website:**
  - The memory notice, API documentation notice, account vs anonymous history, and the session key the website sends all live in the website code, which this session cannot read.
  - To check: does the backend send a per-conversation session key, and does it send only the new message (not the transcript) to the socket?
- **Deployment:** none. The runtime change ships with the next runtime release after review. No deployment script was run against the server.
- **Raspberry Pi:** not measured. The change adds string comparisons over at most 8 turns per reply and a list of at most 16 strings per session. It adds no model memory.
- **Training:** the conversation-state SFT set (topic switches, random strings followed by greetings, identity vs user, resets) is the next step. It goes into the A/B/C/D SFT ablation on the 50k checkpoint, not into the running 100k pretraining (not interrupted).
