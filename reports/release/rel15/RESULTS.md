# REL-15 results: REL15A and REL15R against REL12A (2026-12-31)

**Run:** 52921565582, success.
- Variants: REL15A (continued from REL14A) and REL15R (continued from REL12A), 3,000 steps each on the REL-15 mix.
- Snapshots at 1,000, 2,000 and 3,000 steps, scored in **Raw**.

**Nothing is released, approved or deployed.** REL12A (RT2.1) keeps serving.

## Sources and how comparable they are

| what | source | evaluation code |
|---|---|---|
| REL-15 snapshots (rel10–rel15, 192 and 320 tokens) | CI job "snapshot_table" | `@head` |
| core sets, Raw / Guarded / Hybrid, gate | CI job "summary" | same run |
| **REL12A on rel10–rel15** | local x86 run, same checkpoint as deployed (`hgai11_int8`) | same code |

**REL12A was scored locally.** It used the same command as the CI snapshots (`eval_rel10.py generate --mode raw
--seeds 1`, plus `HGAI_EVAL_MAX_PROMPT=320` for w320).

**Sample sizes are small** (rel14 36 items, rel15 157). Differences under ~0.05 are within the noise of one seed.

Raw data: `raw/snapshot_table.json`, `raw/rel12a_baseline_local.json`, `raw/ablation_summary.md`.

## Main result: copying a value from the context (the REL-15 target)

rel15 set, Raw:

| metric | REL12A | REL15A@3000 | REL15R@2000 |
|---|---|---|---|
| ok (192-token window, the Pi) | 0.089 | **0.229** | 0.172 |
| ok (320-token window) | 0.108 | **0.318** | 0.248 |
| exact copy, all (192) | 0.047 | **0.227** | 0.180 |
| exact copy, all (320) | 0.070 | **0.336** | 0.273 |
| copy when the value is still in the prompt (192) | 0.167 | **0.453** | 0.377 |
| copy when it had been cut | 0.000 | 0.000 | 0.000 |
| copied a **wrong** value (192) | 0.047 | 0.172 | 0.156 |
| copy by stage s1 / s2 / s3 / s4 (320) | .125/.031/.031/.094 | .500/.344/.219/.281 | .406/.281/.219/.188 |
| says it was not told (notsaid) | 0.000 | 0.000 | 0.000 |

**What this shows:**
- **REL15A learned to copy.** Exact copy is 4–5× REL12A's.
- **The prompt window matters.** At 320 tokens the value is in the prompt 81% of the time, against 50% at 192.
  Nothing can copy a value that was cut.
- **Wrong values went up too** (0.047 → 0.172). The model now copies more often, and sometimes the wrong slot.
- **"You didn't tell me" did not take** (notsaid 0 for both variants).

## General skills (Raw; REL12A → REL15A@3000 / REL15R@3000)

| set | REL12A | REL15A@3000 | REL15R@3000 | note |
|---|---|---|---|---|
| rel10 ok | 0.229 | 0.246 | 0.239 | **code 0.188 → 0.0** in both |
| rel11 ok | **0.558** | 0.500 | 0.538 | arithmetic 0.25 → 0.0 (A); catreq 0.625 → 0.5 / 0.438 |
| rel12 ok | 0.222 | 0.251 | 0.228 | story 0.5 → 0.875 (A) |
| rel13 ok | 0.077 | 0.221 | 0.269 | code_exec 0 → 0.5 / 0.625, clarify 0.375 → 0.625 |
| rel14 ok | 0.111 | 0.250 | 0.222 | clarify, identity better |
| rel15 tone + task | 0.273 | 0.273 | 0.182 | no gain |
| rel15 multi-turn tone | 0.333 | 0.333 | 0.167 | no gain |
| lang_ok (rel10) | 0.957 | 0.971 | 0.971 | |

**Core sets and the release gate** (CI, REL12A deployed vs REL15, best = last for both):

| metric | REL12A | REL15A | REL15R |
|---|---|---|---|
| Raw core strict | **0.264** | 0.242 | 0.243 |
| Raw greetings | **0.739** | 0.609 | 0.609 |
| Raw unknown input | 0.399 | 0.368 | 0.367 |
| Raw language ok | 0.644 | 0.655 | 0.649 |
| Raw severe repetition | 0.014 | 0.008 | 0.006 |
| Raw word salad | 0.146 | 0.031 | 0.031 |
| Raw context correct | 0.103 | 0.308 | 0.385 |
| Raw Korean "냥" rate | **0.500** | 0.423 | 0.436 |
| Raw plain request without cat style | **1.0** | 0.75 | 1.0 |
| Hybrid core strict | **0.419** | 0.406 | 0.405 |
| Hybrid greetings | **0.826** | 0.717 | 0.717 |
| Hybrid arithmetic | 0.875 | 0.875 | 0.875 |

**Release gate:** all three models fail the absolute thresholds (core ≥ 0.8, greetings ≥ 0.95, …), as every
26M release so far has.

## Assessment

- **REL15A@3000 is the stronger REL-15 variant.**
  - Better: copy, context and clarification. rel12–rel14 went up, and word salad fell from 0.146 to 0.031.
  - Worse: greetings (0.739 → 0.609), code in rel10 (0.188 → 0), rel11 (0.558 → 0.500), the Korean cat voice
    (0.50 → 0.42) and plain requests without cat style (1.0 → 0.75).
- **REL15R (continued from REL12A)** keeps plain requests and rel11 better, but copies less (0.156 vs 0.227).
- **Neither replaces REL12A for deployment yet.** Greetings are the most visible part of the web chat, and both
  lost 0.13 there.
- **Possible next step (not started):** REL15A@3000 plus a short replay of REL12A's greeting and code rows.
  - It could keep the copy gain and win back greetings.
  - It would run after the HGSoft knowledge experiment (`reports/release/kbsft/PLAN.md`); the SFT workflow runs
    one experiment at a time.
