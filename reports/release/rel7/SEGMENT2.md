# REL-7 segment 2 (run 50751981313): RSA final, C and RS intermediate

Research only. Nothing here is released, approved or deployed. The deployed 100K C model is unchanged.

## Training state

Segment 2 resumed all three variants from run 50737460942. Each variant used the same plan: 12,000 SFT steps, LR 2e-4, `--resume`, and the checkpoint and log were checked against each other.

| variant | last step | best step | best val loss | complete |
|---|---|---|---|---|
| C | 9,364 | 9,000 | 3.1596 | no (285-minute job budget) |
| RS | 9,230 | 9,200 | 2.7142 | no (285-minute job budget) |
| RSA | 12,000 | 12,000 | 2.7878 | **yes** |

Segment 3 (run 50850031379, commit b332db0) resumes C and RS from this run.
- RSA carries a `complete` marker, so its SFT step is skipped and it is not trained again.
- The guard checks that the source run completed successfully at head f26a0c9.
- The guard refuses to start while any other SFT or pi-ml training run is active.

## In-run evaluation (strict, full suite)

| variant | Raw | Guarded | Hybrid | Raw greeting | Raw arithmetic | Raw unknown | persona daily |
|---|---|---|---|---|---|---|---|
| C best (9,000) | 0.214 | 0.255 | 0.362 | 0.652 | 0.015 | 0.389 | 0.104 |
| C last (9,364) | 0.209 | 0.254 | 0.354 | 0.565 | 0.010 | 0.378 | 0.117 |
| RS best (9,200) | **0.225** | 0.262 | 0.362 | 0.739 | 0.015 | 0.365 | 0.162 |
| RS last (9,230) | 0.220 | 0.262 | 0.363 | 0.717 | 0.015 | 0.370 | 0.149 |
| RSA best = last (12,000) | 0.214 | 0.263 | 0.362 | 0.652 | 0.005 | 0.361 | 0.143 |
| 25K deployed (reference) | 0.067 | 0.138 | 0.307 | 0.261 | 0.005 | 0.047 | 0.078 |

For comparison, the deployed 100K C scored Raw 0.185 / Guarded 0.236 / Hybrid 0.362 on the rt1 runtime (RT2_RUNTIME.md).

Every release-gate criterion still fails for every checkpoint:

| criterion | threshold | best value |
|---|---|---|
| raw_core_strict | ≥ 0.80 | 0.225 |
| raw_greetings | ≥ 0.95 | 0.72 |
| raw_arithmetic | ≥ 0.90 | 0.019 |
| raw_unknown_input | ≥ 0.90 | 0.39 |
| hybrid_core | ≥ 0.95 | 0.363 |
| persona_daily | ≥ 0.90 | 0.162 |

The criteria are unchanged.

Two other checks:
- Context check: 12 turns per mode, 0 context defects.
- Identical-to-previous replies: up to 2 per mode.

## Arithmetic generalization (scripts/arith_generalization.py; run 50850369233)

| variant | seen 96 | unseen 192 | longer 48 | new phrasing 48 | source-screened 251 | final + correct working (all) |
|---|---|---|---|---|---|---|
| C best / last | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| RS best / last | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| RSA (12,000) | final 0.021, with correct working 0.010 (1 item) | 0 | 0 | 0 | 0 | 1 of 635 |

The columns show final-answer accuracy.

How often RSA shows its working, compared with segment 1:
- unseen 8.3%, longer 16.7%, new phrasing 14.6%, source-screened 12.4%.
- Segment 1 range was 7–17%, so the share has not grown.
- `steps_ok_when_working` is 0.0 in every bucket: no shown step is ever arithmetically correct.

Typical outputs:
- `806 + 720 = 158이야.`
- `1780 × 366 = 429. Dividimos entre 3: …`
- `39 + 107 = 54.`

The outputs also switch language and operator, for example a Japanese prompt answered in Korean, and a + prompt answered with ×.

## Conclusion so far

1. RSA finished the full 12,000-step plan. Showing the working in SFT did not make Raw arithmetic learnable at 26.45M parameters:
   - 0 of 192 unseen same-range items, 0 of 251 source-screened items;
   - 1 of 635 items has a correct final answer and correct working.
2. A longer plan helps C and RS only marginally.
   - Raw went from 0.185 (deployed C) to 0.209–0.225 at about 9.2k–9.4k steps.
   - Validation loss is still falling slowly: C best 3.160 at step 9,000, RS best 2.714 at step 9,200.
   - The gap to Raw ≥ 0.80 is about 0.58. A further 2.6k steps at an LR already near its floor (4e-5 → 2e-5) cannot plausibly close it.
3. The final C/RS numbers will be added after segment 3 completes. The next-generation comparison (NEXTGEN_PLAN.md) starts after that, as a separate track.
