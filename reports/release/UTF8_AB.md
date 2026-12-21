# UTF-8 generation constraint: Raw before/after (same model, same runtime)

## Setup

- **Model:** the deployed 100K C model (INT8 npz `6476d6ae…`).
- **Mode:** Raw only. The engine adds no rules, cards or fallbacks, so any difference is the decoder.
- **Sets:** held-out persona and input sets, 1,163 items, seeded.
- **Only difference between the two runs:** `HGAI_UTF8_CONSTRAINT=0` (`--utf8 off`) vs the default
  (`--utf8 on`). The constraint only masks byte-fallback tokens that cannot continue valid UTF-8.

## Raw results

| | utf8 off (before) | utf8 on (after) |
|---|---|---|
| strict | 0.234 | 0.240 |
| lang_ok | 0.672 | 0.673 |
| replies with U+FFFD | 15 | 0 |
| identical replies | 1,148 / 1,163 | |

- **Where the 15 differing replies are.** All 15 are Korean `unknown_word` items whose made-up word uses
  rare syllables, which the tokenizer can only spell as bytes. Without the constraint the model produced
  broken bytes in all 15, so 0 were strict. With the constraint, 7 of the 15 are strict.
- **The constraint does not make the model right.** It forces valid characters, nothing more. The model
  still often copies the unknown word wrongly, e.g. `'쑽谚핑'` for a different word. Some replies also
  break in other ways: in `inp-ko-unknown_word-114` the model invents a date.
- **Release probe (63 turns × 3 modes):** identical replies with the constraint on and off
  (`probe_100k_c_utf8off.json`, `probe_100k_c_utf8on.json`).
- **Stream test (`stream_fffd_check.py`):**
  - before: Raw 2 and Guarded 1 replies with U+FFFD out of 219 per mode;
  - after: 0.

## How REL-4 is compared

All REL-4 candidates (C, R, RS) and the 25k baseline are evaluated with the constraint **on**, the same
runtime for all of them. The deployed 100K C has both runs above, so the decoding change is reported
separately from any change in the model itself. The +0.006 strict is a decoding effect and is not
counted as neural improvement.

Raw files: `eval_100k_c_raw_utf8off.json`, `eval_100k_c_raw_utf8on.json`.
