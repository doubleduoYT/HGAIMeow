# INT4 vs INT8, float vs integer decode: answer quality of the deployed 25k model

Logit agreement (`QUANT_ARM.md`) says how close the numbers are; this page says whether the
**answers** change. Same 25k checkpoint (RT4), same held-out sets as every other evaluation
(answers 78, web regression 30, web robustness 17, skills 357, persona 153, input items 1,009:
1,644 items), Raw and Hybrid, x86 container, numpy runtime of commit 84ab063, temperature 0.7,
seed 0. `scripts/quant_quality.py` compares item by item against INT8 with float decode (the
deployed setting); full numbers: `quant_quality_25k.json`.

Raw is sampled, so two runs of the *same* model differ too. The first row is that noise floor:
the deployed INT8 with seed 1 instead of 0.

| Raw (1,644 items) | strict | partial | language ok | checks ok | severe repetition | identical replies | strict gained / lost (sign test p) |
|---|---|---|---|---|---|---|---|
| INT8 float decode, seed 0 (reference) | 0.066 | 0.191 | 0.752 | 0.113 | 243 | — | — |
| INT8 float decode, **seed 1** (noise) | 0.064 | 0.196 | 0.720 | 0.121 | 236 | 0.5 % | 54 / 57 (0.85) |
| INT8 integer decode | 0.065 | 0.192 | 0.748 | 0.118 | 242 | 44.7 % | 36 / 37 (1.0) |
| INT4 float decode | 0.072 | 0.202 | 0.732 | 0.110 | 268 | 6.3 % | 59 / 50 (0.44) |
| INT4 integer decode | 0.064 | 0.199 | 0.726 | 0.112 | **294** | 6.0 % | 48 / 51 (0.84) |

| Hybrid | strict | partial | language ok | severe repetition | identical replies | gained / lost (p) |
|---|---|---|---|---|---|---|
| INT8 float decode (reference) | 0.307 | 0.491 | 0.774 | 4 | — | — |
| INT8 integer decode | 0.306 | 0.490 | 0.774 | 4 | 92.8 % | 7 / 9 (0.80) |
| INT4 float decode | 0.310 | 0.497 | 0.774 | 6 | 88.1 % | 19 / 14 (0.49) |
| INT4 integer decode | 0.306 | 0.491 | 0.774 | 5 | 86.7 % | 17 / 20 (0.74) |

Severe repetition on the 1,009 input items alone: reference 152, seed 1 160, INT8 integer 152,
INT4 float 188, INT4 integer 204.

## Reading

- **INT8 integer decode = INT8 float decode** on every measure, well inside the seed noise; 45 % of
  Raw replies are even word-for-word identical (a sampled reply diverges as soon as one token differs).
  Quality is no reason against `HGAI_ACT_Q8=1`; the decision rests on speed on the Pi (`pi_bench.sh`).
- **INT4 does not change correctness measurably** (strict, partial, language: all within the
  seed-to-seed difference; no sign test below 0.4).
- **INT4 repeats itself more in Raw**: +25 severe-repetition replies with float decode, +51 with integer
  decode, against a seed-to-seed change of −7 (inputs: +36 / +52 against +8). One seed pair only, so
  the size is indicative, but the direction is the same in both INT4 runs and concentrated on short and
  unknown inputs, where the 25k model already loops. In Hybrid the checks catch it (4–6 cases).
- Lost answers are of the same kind as the reference's own failures (the model was already wrong or
  half-right; INT4 is wrong differently), e.g. "너를 만든 사람은 누구야?" was "…덥듀입니다" and became an
  off-topic sentence.

## Consequence for the Pi

INT4 saves 5 MB of file and ~5 MB of RSS on this 26M model (`pi_bench.sh` local: 75.6 → 70.0 MB peak)
and is not faster per token than INT8 with the same decode kernel on x86 or ARM64 (`QUANT_ARM.md`).
For the deployed 25k model, the small memory gain does not pay for more repetition in Raw:
**keep INT8**. INT4 is for the 100M candidates, where it is the difference between fitting in the
service's 320 MB limit comfortably or not; their quality must be measured the same way before use.
Nothing was changed on the service.
