# Release criteria gate (REL-5)

`scripts/release_gate.py` turns the project spec's release criteria (section 12) into a per-candidate
table. It reads:

- the `eval_v12.py` reports (Raw, Guarded, Hybrid);
- the release probe;
- the INT8 top-1 agreement;
- the final leak audit;
- an independent AI review.

The SFT comparison workflow (`sft_ablation_v12.yml`, summary job) runs the gate for every candidate. The
gate files are kept in the `ablation-summary` artifact and printed in the job log.

| criterion | threshold | measured from |
|---|---|---|
| Raw core (all sets) | strict ≥ 0.80 | `all.strict` |
| Raw greetings | ≥ 0.95 | greeting items + greeting inputs, strict |
| Raw arithmetic | ≥ 0.90 | arith + arith_first items, plus the input suite's `arithmetic` category, strict (weighted) |
| Raw unknown-input handling | ≥ 0.90 | input-suite categories gibberish, unknown_word, fictional_place, fictional_person, single_letter, strict (weighted) |
| Raw language | ≥ 0.98 | `lang_ok` |
| Raw empty replies | 0 | `empty` |
| Raw severe repetition | < 1% | input defects |
| Hybrid core / greetings / arithmetic / language | ≥ 0.95 / 0.99 / 0.99 / 0.99 | same as Raw |
| Personality identity | 100% | held-out personality identity items, lowest mode |
| Personality daily (Raw) | ≥ 0.90 | held-out personality set, strict |
| Exact output without cat style | 100% | evaluation sets and the probe's exact-output turns, all modes |
| Training leaks | 0 | `leak_audit.py` |
| INT8 top-1 agreement | ≥ 0.95 | teacher-forced, `eval_v12.int8_agreement` |
| Independent AI review | every criterion ≥ 4/5 | review file |

Rules:

- **Strict scores only.** A score counts only when the answer is right, in the right language and
  without form defects. Keyword matches ("correct") are never reported as accuracy.
- **A missing input is `not_measured`.** Any criterion that fails or is not measured makes the candidate
  not release-eligible.
- **Eligibility is not approval.** Experimental and production approvals stay separate records. An AI
  review is recorded as such and is never presented as a human approval.
- **Pi measurements are separate.** Real Raspberry Pi measurements (RSS ≤ 150 MB recommended,
  ≤ 200 MB required, ≥ 8 tok/s target) are recorded apart from x86, Actions and QEMU numbers. They are not
  part of this gate's automatic inputs.

Definition note (2026-12-21): in the first version of `release_gate.py`, unknown-input handling was
scored over the whole held-out input suite, which also contains greetings and arithmetic. Arithmetic
used only the arith item sets. Both are now aligned with what they name and with `ablation_summary.py`,
as listed above. **The thresholds did not change.** No category was removed to make a score easier to
reach: greetings and arithmetic inputs keep their own criteria.

Status 2026-12-21: the deployed 100K C model is far below every Raw and Hybrid threshold. For example,
the 100K ablation gave Raw all-strict 0.197 and Hybrid 0.364 (`reports/v12/TRAINING_OPS.md`).
Candidates from the REL-4 comparison (`SFT_REL_100K.json`) will be gated when that run finishes.
