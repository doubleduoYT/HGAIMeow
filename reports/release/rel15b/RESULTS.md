# REL15B results: REL15A plus REL12A's mix as replay, against REL12A and REL15A/R (2027-01-01)

**Run:** 53119654702 (sft_rel_next.yml, SFT_REL_NEXT.json), success.
- Started from REL15A@3000 and trained 1,500 more steps at lr 1e-4 on the rel15b preset: the REL-12 mix at 0.95,
  rel15-copy 0.03, rel15-tone 0.02.
- Snapshots were taken at 500, 1,000 and 1,500 steps. The last is also the best by the run's own choice.

**Nothing is released, approved or deployed.** REL12A (RT2.1) keeps serving.

**Sources:**
- The CI jobs "snapshot_table" (rel10–rel15, Raw) and "summary" (core sets, Raw / Guarded / Hybrid, against the
  deployed REL12A), read from the job logs: `raw/snapshot_table_from_log.json` and `raw/ablation_summary.md`.
- REL12A on rel10–rel15 is the same local baseline as in `reports/release/rel15/RESULTS.md`.
- REL15A and REL15R come from that report's CI table.

**Sample sizes are small** (rel10 code 16 items, rel14 36, rel15 157), so differences under about 0.05 are within one
seed's noise.

## rel10–rel15 (Raw, 192-token window)

| set | metric | REL12A | REL15A@3000 | REL15R@3000 | REL15B@500 | REL15B@1000 | REL15B@1500 |
|---|---|---|---|---|---|---|---|
| rel10 | ok | 0.229 | 0.246 | 0.239 | 0.225 | 0.275 | 0.275 |
| rel10 | by_kind_ok.code | 0.188 | 0.0 | 0.0 | 0.125 | 0.062 | 0.062 |
| rel10 | code_content | 0.188 | 0.0 | 0.0 | 0.125 | 0.062 | 0.062 |
| rel10 | lang_ok | 0.957 | 0.971 | 0.971 | 0.957 | 0.971 | 0.968 |
| rel10 | salad | 0.071 | 0.061 | 0.061 | 0.064 | 0.043 | 0.032 |
| rel11 | ok | 0.558 | 0.5 | 0.538 | 0.462 | 0.596 | 0.567 |
| rel11 | by_kind_ok.arith | 0.250 | 0.0 | 0.188 | 0.000 | 0.062 | 0.062 |
| rel11 | by_kind_ok.catreq | 0.625 | 0.5 | 0.438 | 0.500 | 0.500 | 0.500 |
| rel11 | catchat_tone | – | None | None | – | – | – |
| rel12 | ok | 0.222 | 0.251 | 0.228 | 0.211 | 0.216 | 0.257 |
| rel13 | ok | 0.077 | 0.221 | 0.269 | 0.240 | 0.154 | 0.154 |
| rel13 | by_kind_ok.code_exec | 0.000 | 0.5 | 0.625 | 0.375 | 0.250 | 0.250 |
| rel13 | by_kind_ok.clarify | 0.375 | 0.625 | 0.562 | 0.625 | 0.625 | 0.562 |
| rel14 | ok | 0.111 | 0.25 | 0.222 | 0.250 | 0.167 | 0.278 |
| rel15 | ok | 0.089 | 0.229 | 0.153 | 0.172 | 0.134 | 0.166 |
| rel15 | copy_content | 0.047 | 0.227 | 0.156 | 0.180 | 0.125 | 0.156 |
| rel15 | copy_when_visible | 0.167 | 0.453 | 0.317 | 0.365 | 0.296 | 0.357 |
| rel15 | copy_confused | 0.047 | 0.172 | 0.188 | 0.156 | 0.219 | 0.172 |
| rel15 | notsaid_content | 0.000 | 0.0 | 0.0 | 0.000 | 0.000 | 0.000 |
| rel15 | tone_ok | 0.667 | 0.714 | 0.524 | 0.524 | 0.619 | 0.714 |

At 320 tokens, REL15B's copy rate is 0.273 / 0.312 / 0.281 (@500 / @1000 / @1500). REL12A's is 0.070 and
REL15A@3000's is 0.336.

## Core sets (Raw; REL12A deployed against REL15B@1500)

| metric | REL12A | REL15B | change |
|---|---|---|---|
| core strict | 0.264 | 0.268 | +0.004 |
| greetings | 0.739 | **0.783** | +0.044 (REL15A: 0.609) |
| unknown input | 0.399 | 0.424 | +0.025 |
| language ok | 0.644 | 0.652 | +0.008 |
| severe repetition | 0.014 | 0.007 | better |
| word salad | 0.146 | 0.073 | better |
| context correct | 0.103 | **0.410** | +0.307 |
| identity correct | 0.765 | 0.804 | +0.039 |
| Korean "냥" rate | 0.500 | 0.500 | same (REL15A: 0.423) |
| strict ko | 0.430 | 0.403 | −0.027 |
| plain request without cat style | 1.0 | 0.917 | −0.083 (REL15A: 0.75) |
| plain reply without cat words (plain_no_cat) | 0.611 | 0.444 | **−0.167** |
| persona identity | 1.0 | 0.667 | **−0.333** (3 items) |
| Hybrid core strict | 0.417 | 0.423 | +0.006 |
| Hybrid greetings | 0.826 | 0.826 | same |

## The plan's four conditions (reports/release/rel15b/PLAN.md)

| condition | REL15B@1500 | met |
|---|---|---|
| copy (192) ≥ 0.15 | 0.156 | yes, barely |
| greetings ≥ 0.70 | 0.783 | yes |
| rel10 code ≥ 0.15 | 0.062 (@500: 0.125) | **no** |
| no core set more than 0.03 below REL12A | the summary's core sets: all equal or better; but in the finer comparison, plain_no_cat (−0.167) and persona identity (−0.333, 3 items) fall further | **no** |

**REL15B is not a candidate.** Two of the four conditions fail, so it is not proposed for deployment.

## What it shows

- **The replay worked for what REL15A had lost in chat.**
  - Greetings went from 0.609 to 0.783, above REL12A.
  - The Korean cat voice is back at 0.50.
  - rel11 rose from 0.500 to 0.567–0.596.
  - Word salad stayed low.
- **Context and copying partly survived.**
  - Context correct is 0.41, about 4× REL12A's.
  - Copy at 192 tokens fell from 0.227 to 0.156. Copying a wrong value stayed high at 0.172.
- **Code did not come back.** rel10 code is 0.125 at 500 steps and 0.062 after.
  - The replay's code rows are a small share of the REL-12 mix, and 16 items is a small set.
- **rel13 code execution fell back** from 0.5 to 0.25.
- **"You didn't tell me" is still 0** in every model.

## Possible next steps (not started)

- **REL15B@500 as a middle point.**
  - It has the most code (0.125) and copies 0.180, but greetings were not scored per snapshot.
  - The summary's core sets are scored only on the best/last checkpoint, which is @1500.
- **A code-weighted replay:** rel12-code and v12-programming raised toward 0.1 of the mix, and a larger rel10 code set
  so that ±0.06 stops deciding.
- **Deployment stays REL12A** until a variant meets all four conditions.
