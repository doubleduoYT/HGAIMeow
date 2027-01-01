# REL15B: REL15A plus a replay of REL12A's mix (plan, 2027-01-01)

**Status:** started (SFT_REL_NEXT.json, workflow sft_rel_next.yml). Nothing is released, approved or deployed,
and the deployed REL12A service is not changed.

## Why

REL15A@3000 (`reports/release/rel15/RESULTS.md`) gained on copy and context but lost what REL12A had:

| Raw | REL12A | REL15A@3000 |
|---|---|---|
| copy (192-token prompt) | 0.047 | **0.227** |
| context correct | 0.103 | **0.308** |
| word salad | 0.146 | **0.031** |
| greetings | **0.739** | 0.609 |
| rel10 code | **0.188** | 0 |
| Korean "냥" rate | **0.500** | 0.423 |
| plain request without cat style | **1.0** | 0.75 |

## What

- **Start:** REL15A@3000 (`ablation-REL15A-unapproved` of run 52921565582; 39,000 cumulative SFT steps).
- **Steps:** up to 1,500 more at lr 1e-4, with snapshots at 500, 1,000 and 1,500.
- **Data:** the REL-12 mix that REL12A was trained on (the same files and flags) as replay, plus the REL-15 copy and
  tone rows at smaller shares. Preset `rel15b` in `hgai11/sft_data.py`:

  | family | share |
  |---|---|
  | REL-12 families (greetings and Korean cat chat in rel10/11/12-tone, code in rel12-code and v12-programming, …) | 0.95 in REL-12 proportions |
  | rel15-copy | 0.03 (REL15A: 0.06) |
  | rel15-tone | 0.02 (REL15A: 0.04) |

  A local merge gave exactly these weights.

## How it is judged

**Scoring:** Raw on rel10–rel15 and the core sets, against REL12A and REL15A@3000.

**REL15B is a candidate only if all four hold:**
- copy (192) ≥ 0.15;
- greetings ≥ 0.70;
- rel10 code ≥ 0.15;
- no core set more than 0.03 below REL12A.

**If it qualifies:** a deployment is still the owner's decision, after reading the results.
