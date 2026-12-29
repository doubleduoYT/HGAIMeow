# REL-12 (2026-12-29): plan, data and why

Training config: `SFT_REL12.json` (started as `SFT_REL_NEXT.json`). Research only: nothing is released,
approved or deployed automatically; the results are read before any decision.

## Starting point (reports/release/rel11/RESULTS.md)

| | kept from REL11B | to bring back |
|---|---|---|
| Raw | language requests 0.84, stories 0.44, cat voice on request 0.53, projects 0.31 | plain tone on request (REL10A 0.167, REL11B 0.042), Korean 냥 rate (0.58 → 0.39), zh-Hans and Japanese, calculator without cat voice |
| from REL11A | | "what can you do" (Raw 0.25 vs 0.13) |

## Training plan and reasons

- **Start from REL11B** (`hgai11_sft.last.pt` of run 52250445708; best and last are the same step). It holds the
  REL-11 gains; REL11A's only clear advantage (ability answers) is a data question, handled below.
- **Two variants, same data and steps, different learning rate**:
  - `REL12A`: 6,000 steps at 1e-4, the REL-11 rate. REL-11 moved Raw rel11 from 0.16 to 0.36 in 6,000 steps
    at this rate, so the new sets can take hold.
  - `REL12B`: 6,000 steps at 5e-5. REL11B lost plain tone and Korean cat voice while learning REL-11;
    half the step size limits forgetting. The pair separates "more learning" from "less forgetting".
- **6,000 more steps**: as in REL-11; at batch 8, about 1.5 passes over the REL-12 set's share of the batches
  (0.16 × 48,000 rows seen ≈ 7,700 of 10,199 rows), with the base families still seen.
- **Steps**:

  | checkpoint | cumulative SFT steps | step counter in the checkpoint |
  |---|---|---|
  | REL10B | 20,000 | 20,000 |
  | REL11B | 26,000 | 6,000 |
  | REL12A / REL12B | 32,000 | 6,000 |

  The step counter in a continued checkpoint (`meta["step"]`, `sft_progress.json`) counts only that round's steps.
- **Best and last**: both are kept (`hgai11_int8.npz` = best validation, `hgai11_int8.last.npz` = last step) and evaluated
  separately.

## Data (hgai11/gen/rel12, data/sft_v12/rel12_20261229.jsonl)

10,199 dialogues, sha256 `77e7de41…c007de` (generated locally; like the REL-10 and REL-11 sets it is not committed: the training run regenerates it and records the hash
in `work/reports/sha256.txt`).

| source | rows | what |
|---|---|---|
| rel12-tone | 5,853 | REL-10 replay (chat, plain / formal requests and their switches), cat voice and language requests (REL-11 replay), `plain_long` (a plain request lasting three turns), `cycle` (cat → plain/formal → cat), `format` (only the number / yes-no / one word / JSON) |
| rel12-task | 1,434 | context, translation, formal letters, polite rewrites (REL-10 replay) |
| rel12-identity | 870 | ability (more wordings), projects, stories (identity.json facts only) |
| rel12-code | 998 | `code`: 16 functions, each solution run against its tests while the set is built; `explain_code`: learning to program, variables, functions, in words; vague code requests |
| rel12-arith | 1,044 | 8-language word arithmetic: two-digit numbers, three numbers with precedence, exact division, word problems. Easy steps keep the calculator's sentence; a carry, a borrow or a multi-digit product gets the working of data/sft_rel/arith_steps (the merge's --drop-direct-arith removes one-step answers to those) |

- Per language: ko 1,269, ja 1,565, zh-Hans 1,565, others 1,160 (Korean everyday talk ×1.6, zh-Hans and Japanese ×1.35).
- Turn tones: cat 9,356, none 11,172, light 1,019, calculator 1,044.
- Replay uses a new seed: other combinations of the same reviewed texts. A dialogue already in the REL-10 or REL-11
  set is left out (no row twice).
- Fixed from REL-11: "중국어로 말해 줘" (Chinese without a script) is answered in Simplified Chinese; Traditional only
  when the user writes Traditional Chinese.
- HGSoft facts: only `data/identity/identity.json` / `hgai11/identity.py`. UniBlocks and ArenaSaw stay "no confirmed
  details".

## Mix (preset `rel12`, `hgai11/sft_data.py`)

The REL-12 families get 0.16 of the batches (tone 0.06, task / identity / code / arith 0.025 each). The REL-10 and
REL-11 sets stay, slightly smaller (rel10-tone 0.15 → 0.12, rel10-task 0.09 → 0.07, rel11-tone 0.05 → 0.04, …).
Added sets 0.70 in all; the base families (dialogue, knowledge, external languages, tasks) keep 0.30 (REL-11: 0.35)
against forgetting general knowledge and the other languages.

## Evaluation

- Existing sets: core (answers, web, skills, persona, inputs), rel9, rel10, rel11.
- New set `data/eval_release/rel12_v1.jsonl` (171 dialogues, written before the data): plain tone that lasts, formal,
  tone switches inside one conversation, Korean cat chat, exact formats, **arithmetic with new numbers** (two-digit pairs
  and three-number sequences no training set here contains), **code run against tests** (16 functions none of the
  training sets has), learning to program in words, translation, context, knowledge, ability, projects, stories, a
  language that lasts.
- "Only the number" items use sums without a carry: with a carry the training data shows the working, so the format
  items measure the format and the arithmetic items the arithmetic.
- Before scoring any model:
  - the judge scores every reference reply ok and broken replies (wrong number, cat voice after a plain request, code
    that fails its tests, extra words around a format, wrong language, an unknown answer) not ok (`test_rel12.py`);
  - leaks: no training turn of this repository equals or is a near-duplicate of an evaluation turn; no evaluation number
    pair, number sequence or function name is in a training set here (`test_rel12.py`). External sets live only in the
    training run, where EvalGuard drops any row near one of these turns; their number pairs were not checked.
- Judge errors found and fixed by this check: `need` patterns for a number rejected "The answer is 2." (the period after
  the number); this also affected the REL-11 arithmetic items (fixed there, `scripts/gen_rel11_eval.py`); code blocks
  were counted as loops; a reply in another script than the user's was a form defect for translations.
- Raw, Guarded and Hybrid are reported apart. The model's effect is REL12 vs REL11B on the same runtime; the runtime's
  effect is the same model on RT1 vs RT2 (reports/release/rel12/RT2.md).

## Note

The REL-10 set regenerates with a few different rows since the RT2 check changes (a stutter rule no longer rejects
"conviene confirmar"); the training run uses its own regenerated files and records their hashes.
