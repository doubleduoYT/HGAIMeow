# REL-7 segment 1: intermediate checkpoints (not a release candidate)

This is the first SFT job of run 50737460942, which stopped at its 285-minute job budget. The analysis ran in run 50788920380, which is read-only: it trains, publishes and approves nothing. Continuation run 50751981313 resumed all three variants from these Last checkpoints; the resume check, which requires the same plan and a matching log, passed.

| variant | step reached (of 12,000) | best val | arith seen (96) | unseen same range (192) | longer (48) | new phrasing (48) | source-screened (251) | final + process correct |
|---|---|---|---|---|---|---|---|---|
| C | 5,801 | 3.271 | 0.010 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| RS | 5,803 | 2.910 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| RSA | 8,402 | 2.916 | 0.021 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

- Best = Last for every variant: validation loss was still falling when the job stopped.
- Validation loss is computed on each variant's own SFT validation split, so it is not comparable across variants.
- The first four arithmetic columns together form the 384-item generalization set. The 251 source-screened items exclude every operand pair found in any REL-7 SFT source.

Findings:
- **Arithmetic.** No variant computes, and none produces a correct working process. RSA, the variant trained on step-by-step arithmetic, shows working on 7–17% of items, but no step is ever correct: it imitates the format ("806 ÷ 720 = 90") with wrong operators and numbers. The few "seen" hits (1–2 items) are consistent with chance or recall.
- **Language.** Some replies switch language: a pt prompt gets a Korean reply ("823이야"), and an ru prompt gets Spanish working.
- These are half-trained checkpoints, so no conclusion about the 12,000-step result is drawn here. They are the baseline for judging whether the second half helps.
