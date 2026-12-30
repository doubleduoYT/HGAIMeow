# REL-13: what REL12A got wrong, the data built for it, and the training plan

Status (2026-12-30): data built and tested, training started from REL12A (SFT_REL13.json = SFT_REL_NEXT.json).
Nothing from REL-13 is deployed before its results are read. REL12A is the experimental release
(reports/release/rel12/RELEASE_REL12A.md).

## 1. What failed, from the replies (not only the scores)

Core set, Raw, RT2 runtime, re-judged from the replies of comparison run 52555387718 (run 52691583994, the
"Core replies, read" step of eval_models.yml; scripts/core_failures.py). Strict pass rate per language:

| lang | REL10A | REL11A | REL11B | REL12A | REL12B |
|---|---|---|---|---|---|
| ko | 0.357 | 0.391 | 0.372 | **0.430** | 0.442 |
| en | 0.367 | 0.348 | 0.395 | **0.405** | 0.386 |
| ja | 0.283 | 0.267 | 0.293 | **0.251** | 0.225 |
| zh-Hans | 0.202 | 0.202 | 0.171 | **0.238** | 0.244 |
| zh-Hant | 0.079 | 0.099 | 0.110 | **0.115** | — |
| ru | 0.288 | 0.262 | 0.340 | **0.298** | 0.314 |
| es | 0.135 | 0.150 | 0.114 | **0.161** | 0.124 |
| pt | 0.130 | 0.098 | 0.135 | **0.140** | 0.140 |

The scorer was checked on the replies. Its verdicts on the Japanese items were right. Japanese lost 22 items
against REL11B and won 14.

- **15 of the 22 were gibberish** ("ほゆぬふ", "わうなえぬに"). REL11B answered "やあ!元気ですか?", which is
  weak but harmless. REL12A answers "おやすみ!スマホは遠くに置いて…" or "猫の話し方に戻ったよ". These are
  acknowledgements from other situations.
- **Cause:** the input set that teaches asking back fell from 0.08 of the batches (REL-9) to 0.04 (REL-10)
  and then 0.03 (REL-12), while the acknowledgement-heavy tone sets grew. Its Japanese clarifications are three
  polite sentences repeated about 40 times each.
- **Canned acknowledgements:** 78 assistant replies of the REL-12 set stand more than 12 times (3,537 of
  22,564 replies, 16%). "わかりました。猫の表現は使いません。" stands 97 times. REL12A says it to a compliment.
- **Other losses:**
  - "君は誰？" was answered "はい、シンプルに話します。"
  - A fictional-place question got a study tip.
  - "1に10をかけるといくつ？" got "10 - 10 = 20".

**Release sets: context and formal tone.**
- REL-10's context bank has eight fact kinds (pet, job, food, city, hobby, color, plan, birthday), each with
  one answer template. Items with a new kind (a hamster, pottery, tofu) fail: the model learned eight patterns,
  not how to carry a fact.
- REL-10 formal fell from 0.792 to 0.646. The formal letters were few, fixed texts.

## 2. Why the pure model fails at arithmetic and code

**Arithmetic.**
- The replies have the right *form* (the working of arith_steps) with wrong one-digit facts: "7+6=14".
- The tokenizer splits digits (split_digits=True), so this is not tokenization.
- One-digit facts were rare as standalone items. The merge's `--drop-direct-arith` also dropped every
  one-step answer that "needs a carry", 7 + 6 included. A one-digit fact therefore had to be learned from
  inside long workings.
- New-number arithmetic stays 0 for every model.

**Code.**
- REL12A writes a memorised bank function (often `reverse(text)`) under the wrong name. Code exec fell from
  0.062 to 0.
- The REL-12 code bank has a few fixed functions. The model learned their text, not how to fit a name and a
  purpose to a body.

**What stays the same.** The criteria do not change: code is still run against the item's tests, and an
answer is still the exact number.

## 3. The REL-13 data

Generator: `python -m hgai11.gen.rel13 --write`, which writes `data/sft_v12/rel13_20261230.jsonl`
(6,810 dialogues, sha256 7d507d79…). Every row carries its generator, license and check.

| recipe | rows | what |
|---|---|---|
| clarify | 630 | gibberish and pseudo-words (keyboard rows, kana, Hangul jamo) answered with a question back, also after an ordinary turn; Japanese ×2; casual Japanese clarifications added |
| who | 200 | HGAIM / HGAI / HGSoft / DoubDu questions (REL-10 bank, identity.json facts) |
| context2 | 1,092 | eight new fact kinds (dog, friend, instrument, sport, season, plant, drink, teacher), 1–3 intervening turns, sometimes two facts, sometimes plain tone |
| formal2 | 588 | letters and notices with day / time slots: absence, document request, resident notice, moving a meeting, late reply, thanks after an event |
| ko_cat | 260 | Korean everyday talk with the cat voice (REL-10 scenes, new seed; endings and markers vary) |
| plain_chat / formal_chat | 317 / 43 | a plain or formal request that lasts several turns |
| arith_fact | 880 | every one-digit + and × fact, and the matching subtractions, in 8 languages, in the calculator's voice ("계산하면 13다냥 :3"); with "only the number" or "no cat talk" in the message, the instruction wins ("13", "7 + 6 = 13입니다.") |
| arith2 | 560 | two-digit calculations, mostly without a carry (calculator's voice), with a carry in the working |
| code_fn | 720 | eight function families with generated names and numbers (add_seven, times_four, is_over_nine, repeat_three, first_five, count_q, starts_with_k, sum_over_six); every solution run against its tests while the set is built |
| code_read | 480 | "what does this print?", the output found by running the program |
| code_err | 360 | "why does this raise an error?" (ZeroDivisionError, NameError, TypeError, IndexError, KeyError), the exception found by running the program |
| lang / projects / story / ability | 200 / 120 / 200 / 160 | REL-11/12 strengths kept (replay recipes) |

**Repetition.** No assistant reply stands more than 12 times (REPLY_CAP).
- Top-6 reply share: REL-12 2.6%, REL-13 0.54%.
- Unique replies: REL-12 0.55, REL-13 0.69.

**Merge change.** `scripts/merge_extra_sft.py`: a one-digit fact (7 + 6, 8 × 7, 13 − 8) is no longer
"hard". A one-step answer to it is kept: the working of a fact is the fact itself.

**Held out.** The REL-13 evaluation is never in training.
- The last value of every context kind.
- Notices at 17:00.
- The whole `count_over_*` family.
- Numbers past ten in function names (`add_twelve`).
- The two-digit operand pairs of the evaluation.
- The REL-12 evaluation's pairs and functions, as before.
- Every training row also passes EvalGuard: no evaluation prompt, span or near-duplicate.

## 4. Batch mix (preset `rel13`, hgai11/sft_data.py)

| family | REL-12 | REL-13 |
|---|---|---|
| v12-inputs (asking back) | 0.03 | **0.05** |
| rel10-tone / rel10-task / rel10-identity | 0.12 / 0.07 / 0.03 | 0.08 / 0.05 / 0.025 |
| rel11-tone | 0.04 | 0.03 |
| rel12-tone / task / identity / code / arith | 0.06 / 0.025 / 0.025 / 0.025 / 0.025 | 0.03 / 0.015 / 0.02 / 0.015 / 0.015 |
| rel13-input / context / tone / arith / code / keep | — | 0.03 / 0.035 / 0.035 / 0.04 / 0.03 / 0.015 |
| base families (pretraining-era SFT data, replay against forgetting) | 0.32 | 0.27 |

The REL-10..12 sets stay in the mix, so what REL12A learned is replayed rather than replaced. The run records
the real mix (mix.json) and the leak audit (merge report).

## 5. Variants and the stopping point

| variant | init | data | lr | steps |
|---|---|---|---|---|
| REL13A | REL12A last (32,000 cumulative SFT steps) | REL-13 mix | 1e-4 | up to 6,000 |
| REL13T | the same | REL-13 mix, with the tool-intent set in place of rel13-arith (`--drop-source rel13-arith`) | 1e-4 | up to 6,000 |

**Snapshots.** `keep_every: 1500` keeps the weights at steps 1,500, 3,000, 4,500 and 6,000 (cumulative
33,500 … 38,000; the checkpoint's own counter counts this round).
- Each snapshot is evaluated in Raw: release sets rel10–rel13, plus the core set (job `snapshots`, table
  `snapshot-table`).
- The stopping point is chosen from those results, not from validation loss alone, and not by adding steps.
- If an earlier snapshot is better, it is the candidate.

**Rationale.** REL12A and REL12B, 1e-4 and 5e-5, ended within noise of each other. One learning rate is
enough, and the second runner goes to the tool experiment.

## 6. Tool intent (REL13T)

- **Data:** `python -m hgai11.gen.rel13 --write --tool` writes `data/sft_v12/rel13t_20261230.jsonl` (1,520
  rows). Arithmetic is answered with `<calc>53+19</calc>`, and the user's instruction still wins: "only the
  number" gives the bare number.
- **Runtime:** `hgai11/tools.py` evaluates the expression with an AST walk (integers, + − × ÷, parentheses;
  no `eval`, no powers, bounded size).
  - **Hybrid:** `_neural` runs the call and gives the calculator's sentence ("계산하면 72다냥 :3"), the bare
    number when the user asked for it, or "53+19 = 72" in a plain tone.
  - **Raw and Guarded:** the call is never executed.
- **Scoring:** recorded separately (scripts/eval_rel10.py judge10).
  - `content` / `ok`: the reply as given. In Raw an unexecuted call is no answer.
  - `tool_call`: the model wrote a call.
  - `tool_intent`: the call's expression has the right value (model-only skill: choosing the calculation).
  - `tool_ran`: Hybrid executed a call (the trace's `tool_calls`).

## 7. Evaluation

The same runtime and conditions are used for every model: REL10A, REL11A, REL11B, REL12A, REL13A and REL13T,
in Raw, Guarded and Hybrid separately (eval_models.yml after training).
- **Existing sets:** core (answers, web, skills, persona, inputs), rel10, rel11, rel12.
- **New, unseen set:** `data/eval_release/rel13_v1.jsonl` (104 items, `python -m hgai11.gen.rel13.evalset`):

  | kind | per language |
  |---|---|
  | context (held-out values, new wording, an intervening turn) | 2 |
  | formal notice on a new topic | 1 |
  | one-digit facts in new wording | 2 |
  | two-digit sums with held-out operands | 2 |
  | "only the number" | 1 |
  | code: a held-out family and a held-out number | 2 |
  | program reading | 1 |
  | gibberish | 2 |

- **Scorer check:** test_rel13.EvalSet.test_scorer passes right replies and fails wrong ones for each kind,
  including the failures seen in REL12A ("おやすみ!…" to gibberish, `reverse(text)` for a named function,
  "7+6=14").

## 8. Next-generation 105M model (status checked 2026-12-30; no training duplicated)

E-gqa7-896x10: 105,531,776 parameters, 32K tokenizer, 8 languages (reports/release/rel7/NEXTGEN_DECISION.md,
run 51272375216).

**Pilot results** (equal 24 MB text, about 6.3M tokens from scratch):
- Held-out bpb 2.3421 vs 2.3758 for the 26M model.
- INT8 file 101.1 MB; peak RSS 162.7 MB on x86, 167.4 MB for a comparable 100M on ARMv7 under qemu.
- Decode 90.6 vs 320.6 bytes/s.

**Status:**
- No full pretraining of E-gqa7 exists, and no run of it is active: only the pilot and proxy runs
  (50185062125, 50185733629).
- The 2B-token target is about 16–21 runner-days on CPU runners.
- There is no int4 runtime (reports/v12/UPGRADE_ROADMAP.md, Track B).
- Pi 3B memory and speed have not been measured on a real Pi; deploy/pi/pi_bench_100m.sh is ready for it.

**Until both are measured on the Pi, the deployed 26M model is not replaced.**
