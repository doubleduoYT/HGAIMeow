# REL-13 results (run 52694260415, 2026-12-30)

Status: **no release candidate.** Neither variant beats REL12A on core Raw or Hybrid. REL12A stays the
experimental release, and nothing is deployed.

## How it was measured

- **Training:** REL13A and REL13T trained from REL12A for 6,000 steps each (32,000 → 38,000 cumulative SFT
  steps).
- **Snapshots:** steps 1,500 / 3,000 / 4,500 / 6,000 were evaluated in Raw on the release sets and the core set
  (`snapshot-table`).
- **Final checkpoints:** best and last were evaluated in Raw, Guarded and Hybrid, against REL12A in the same run
  and on the same runtime.
- **Rescoring:** rel12 and rel13 replies were re-judged after two scorer fixes (`print_replies.yml`, run
  52795512990):
  1. A code block is no longer checked as prose. A correct Korean `add_twelve` had been failed as an "echo".
  2. The count_over test now fails a function that counts even numbers. Before, such a function passed.

## Core (held-out answers, web, skills, persona, inputs): strict

| | REL12A | REL13A last | REL13T last |
|---|---|---|---|
| Raw | **0.264** | 0.246 | 0.257 |
| Guarded | 0.285 | **0.288** | 0.278 |
| Hybrid | **0.414** | 0.412 | 0.405 |

**Raw by language:**

| language | REL12A | REL13A | REL13T |
|---|---|---|---|
| ja | 0.251 | 0.272 | **0.293** (back to REL11B) |
| ko | **0.430** | 0.364 | 0.407 |
| en | 0.405 | 0.419 | **0.443** |
| es | **0.161** | 0.135 | 0.150 |
| pt | **0.140** | 0.098 | 0.114 |
| zh-Hans | **0.238** | 0.218 | 0.202 |

**Raw, other metrics** (REL12A → REL13A / REL13T):
- Context: 0.103 → 0.256 / 0.282
- Word salad: 0.146 → 0.094 / 0.104
- Korean 냥 that is also natural: 0.333 → 0.218 / 0.321
- Korean 냥 rate: 0.50 → 0.42 / 0.49

## Snapshots, Raw (re-judged)

| | @1500 | @3000 | @4500 | @6000 |
|---|---|---|---|---|
| REL13A core strict | 0.225 | 0.245 | 0.243 | 0.246 |
| REL13A rel13 ok | 0.202 | 0.183 | 0.221 | **0.240** |
| REL13A rel13 exec | 0.44 | 0.50 | 0.50 | **0.81** |
| REL13T core strict | 0.241 | 0.254 | 0.255 | 0.257 |
| REL13T rel13 ok | 0.221 | 0.212 | 0.125 | **0.250** |
| REL13T rel13 exec | 0.75 | 0.44 | 0.19 | 0.75 |

On the same rel13 set, REL12A scores ok 0.077 and exec 0 in Raw, and ok 0.144 in Hybrid.

**Stopping point:**
- Core rises up to 3,000 steps and is flat after that.
- The REL-13 skills (code, formal, the rel10 and rel11 sets) are best at 6,000.
- The snapshots do not show a later or an earlier step that is better overall.
- 6,000 is the stopping point of this round. More steps on this data are not indicated: core has stopped
  moving.

## What the replies show

**Still failing for every model, REL12A included:**
- **One-digit facts.** "7+6" gets 12, 14 or 10; "8×7" gets 24, 36 or 30. The REL-13 set has 880 fact
  dialogues in 8 languages, and 6,000 steps did not teach them. The working format is learned; the facts are
  not.
- **Context in new wordings.** The puppy's name and the morning drink are never recalled. REL13T repeats the
  training reply ("呼びやすい名前だね") without the name. The model learned templates, not how to carry a value.
- **Two-digit sums.** These fail, though one Japanese 43 + 25 was worked out right ("3+5=8, 4+2=6 … 68").

**Improved:**
- **Gibberish.** It is now answered with a question back ("키보드가 잘못 눌린 것 같아…",
  "それはどういう意味?…"): rel13 clarify 0.375 → 0.50–0.56.
- **Short named functions.** `add_twelve` and the held-out `count_over_seven` family are mostly right. Code
  exec on rel13 went from 0 to 0.75–0.81. REL-12 code exec (the older, longer tasks) stays 0.

**Tool intent (REL13T):**
- 12–29% of rel12 arithmetic items, and 5–20% of rel13 items, are answered with a `<calc>` call.
- 50–100% of those calls are the right expression.
- **What this means:** the model chooses the right calculation more often than it computes the right answer.
  That supports routing arithmetic to the verified calculator in Hybrid.
- **Raw:** an unexecuted call is no answer, and is scored as none.
- **Hybrid:** run with the fixed scorer, but only on REL12A. REL12A never writes a call (`tool_ran` 0 there),
  so how often Hybrid actually runs REL13T's calls is not measured yet.

**Hybrid gap (runtime, not the model):** the calculator rules do not parse "7하고 6 합치면" or "8개씩 7줄", so
these go to the model. REL12A Hybrid's "계산하면 3다냥" came from the model.

## Conclusion and next steps

- **Kept:**
  - The input/clarification share (Japanese recovered).
  - Short named code.
  - The reply cap.
- **Not solved by data at 26M:**
  - One-digit arithmetic facts.
  - Carrying a fact across turns.
  - Korean 냥 naturalness (it went down).
- **Next:**
  - REL13T Hybrid evaluation, to separate tool use from model-only performance.
  - Wider calculator word parsing in Hybrid for these wordings, measured as a runtime change.
  - A Korean replay rebalance.
  - These limits are the case for the 105M model (README §8) once it is measured on a Pi.
