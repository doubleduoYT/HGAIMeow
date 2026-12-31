# HGSoft knowledge SFT: results (run 52964378145, 2026-12-31)

**Setup:** REL12A plus 1,000 SFT steps on the REL-12 mix, in four variants:
- KB0: no knowledge rows (control);
- KB1, KB3, KB6: the verified HGSoft knowledge rows at 1%, 3% and 6% of the batches.

**Scoring:** Raw, at 500 and 1,000 steps. One seed, so differences under about 0.03 are noise (rel14 has 36
items, so one item is 0.028).

**Nothing is released or deployed.**

Raw data: `raw/snapshot_table.json`, `raw/ablation_summary.md`.

## Knowledge learned by the model (HGSoft set, 592 items, held-out phrasings, Raw)

| variant @1000 | ok | qa | compare | unknown → "not verified" | invented name → "unknown" |
|---|---|---|---|---|---|
| KB0 (control) | 0.019 | 0.023 | 0.000 | 0.036 | 0.000 |
| KB1 | 0.046 | 0.036 | 0.000 | 0.232 | 0.219 |
| KB3 | 0.044 | 0.031 | 0.031 | 0.161 | 0.156 |
| KB6 | **0.068** | 0.055 | 0.062 | 0.196 | 0.125 |

**For comparison:** the runtime knowledge base (Hybrid, same set) reaches 0.507. See `RUNTIME_KB.md`.

**What this shows:**
- **Few facts are learned.** In 1,000 steps the 26.45M model learns few facts as model knowledge (qa at most
  0.055).
- **"Not verified" is learned.** It learns more readily to say an unknown or invented HGSoft topic is not
  verified (0.0–0.04 → 0.13–0.23).

## General skills (Raw ok; @1000, with @500 in brackets)

| set | REL12A | KB0 | KB1 | KB3 | KB6 |
|---|---|---|---|---|---|
| core strict | 0.264 | 0.261 (0.266) | 0.260 (0.255) | 0.256 (0.240) | 0.261 (0.252) |
| rel10 | 0.229 | 0.193 (0.204) | 0.243 (0.204) | 0.225 (0.232) | 0.229 (0.236) |
| rel11 | 0.558 | 0.481 (0.442) | 0.500 (0.481) | 0.490 (0.442) | 0.500 (0.548) |
| rel12 | 0.222 | 0.187 (0.158) | 0.234 (0.164) | 0.187 (0.175) | 0.170 (0.181) |
| rel13 | 0.077 | 0.077 (0.115) | 0.106 (0.096) | 0.163 (0.106) | 0.096 (0.096) |
| rel14 | 0.111 | 0.111 (0.167) | 0.083 (0.139) | 0.222 (0.194) | 0.083 (0.111) |
| rel15 (192) | 0.089 | 0.038 (0.064) | 0.076 (0.070) | 0.083 (0.096) | 0.076 (0.070) |
| Raw greetings | 0.739 | 0.696 | 0.783 | 0.717 | 0.630 |

The REL12A column is the deployed model:
- core strict and greetings come from the same CI run;
- rel10–rel15 are local x86 runs, from `reports/release/rel15/raw`.

**What this shows:**
- **The extra steps cost more than the knowledge rows do.** KB0, with no knowledge rows, already falls below
  REL12A on rel10, rel11, rel12 and rel15.
- **No knowledge share is clearly worse than KB0.** The variants with knowledge rows match or beat it on most
  sets.
- **Greetings vary.** KB6 0.630 vs KB0 0.696; KB1 0.783.

## Decision (rule in `PLAN.md`)

**The rule:** a share qualifies if every set is within 0.02 of KB0 at the same step, with no more inventing than
KB0. Among those, the best Raw HGSoft score wins.

**Result:**

| variant @1000 | outcome |
|---|---|
| KB6 | best HGSoft score (0.068); fails on rel14 (−0.028, one item) and greetings (−0.066) |
| KB1 | fails on rel14 (−0.028) |
| **KB3** | **qualifies** |

**Outcome:** KB3 qualifies, but its gain on the HGSoft set (0.019 → 0.044) is too small to justify a new model.
- **Nothing is adopted.** HGSoft knowledge stays in the runtime knowledge base (Hybrid).
- **REL12A stays the served model.**

**Worth trying later:** the "not verified" behaviour could come from a smaller set of abstain rows. That would
teach the model to refuse to invent HGSoft facts in Raw, without asking it to memorize them.
