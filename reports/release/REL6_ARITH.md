# REL-6: Raw arithmetic — the model shows its working (SFT data)

## The failure

Deployed 100K C, Raw, with the UTF-8 constraint on (`eval_100k_c_raw_utf8on.json`):

- **Score.** 0.005 strict on the 200 held-out arithmetic inputs (25 per language). The release
  criterion is ≥ 0.90.
- **The form is right, the number is a guess.** The model writes the expected shape with a wrong
  number, e.g. `139-30는?` → `답은 24야.`, `191+164는?` → `답은 25야.`, `14×18는?` → `답은 8이야.`
- **Cause 1, method.** The v12 SFT sets teach the result in one step (`164 + 191 = 355`). A 26M
  model cannot carry in one step.
- **Cause 2, range.** Training covered + and − up to 99 and × up to 12. Users and the held-out
  set also use three-digit numbers and × up to 19.
- **Not a tokenizer problem.** The tokenizer splits every digit (`▁ 1 9 1 + 1 6 4`), so the model can
  read numbers column by column.

## The data (`data/sft_rel/arith_steps_20261221.jsonl`, `hgai11/gen/arith_steps.py`)

**Size.** 12,000 rows, 1,500 per language.

| operation | share |
|---|---|
| + | 35% |
| − | 30% |
| × | 25% |
| ÷ | 10% |

**What the reply shows:**

- **Column working from the ones place**, as plain arithmetic:
  - carries added explicitly: `9+3+1=13`;
  - borrows shown as the reduced digit: `152-38` → `12-8=4, 4-3=1, 1-0=1`.
- **Multiplication**: partial products, then their column sum.
- **Negative results**: computed as the larger minus the smaller, then the sign is given.
- **Exact division**: the reply shows the multiplication that checks it.
- **Single-digit facts** are answered directly.
- **The result is always the last number** of the reply. That is what the scorer reads.

The frame sentences are short and language-specific, with cat style on about 30% of the short
replies. Replies are kept under 110 characters, because held-out arithmetic replies over 120
characters do not count as clean.

**Coverage, not the benchmark.** Operands are spread over:

- + and −: 0–999;
- ×: any multiplicand up to 999 with a one-digit multiplier, or two-digit by 10–29;
- ÷: divisors 2–12.

Any operand pair that an evaluation item uses is skipped: 627 pairs, from all `data/eval*` files and
the generated held-out input suite. Every row also passes EvalGuard.

**Checks on every row:**

- every expression and chain in the reply is right;
- the last number is the result;
- no strict-score defect (form or context): rows tripping the repetition or language checks are
  dropped (1,101), not edited;
- the language is right.

**Determinism.** Generation regenerates byte for byte (`test_rel_arith.py`).

## Fixes and options that come with it

- **`hgai11/arith.py`, `arithmetic_reasons`.** It now evaluates the whole chain left of `=`.
  - Before, `1+1+1=3` was read as `1+1=3` and `1×8+3=11` as `8+3=11`, so both were called wrong.
  - A wrong chain (`1+1+1=4`) is still wrong.
  - The fix only removes false alarms. Every previously caught wrong two-operand statement is still
    caught (tests).
- **`merge_extra_sft.py --drop-direct-arith`.** It drops rows that answer, in one step, a calculation
  that needs a carry, a borrow or a multi-digit product. Those rows teach a guess. Easy one-step
  facts (`52 + 10`, `7 × 12`) stay.

  | set | rows dropped |
  |---|---|
  | release set | 490 |
  | inputs | 938 |
  | state | 424 |
  | persona | 0 |
  | halluc | 0 |
  | v12 base | counted in CI |

- **Rows are `category: arith_steps`**, so `--math-share` never samples them away.

## Open risks

- **The model may not learn it.** It may imitate the format and still get columns wrong. The
  evaluation reads only the final number, so the working cannot hide an error.
- **Repeated identical steps** (`1+6=7, 1+6=7`) trip the repetition check. Those training rows were
  dropped. A model reply with such steps would also be scored not clean; the criterion was not changed.
- **Guarded Neural** rejects some correct arithmetic as `off_topic`. That is a guard heuristic outside
  the strict score; it is noted for the Guarded analysis.
