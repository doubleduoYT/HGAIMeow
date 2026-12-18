# pi-ml extended training: progress log

Facts only. Nothing here is a quality approval; `deploy_allowed` stays false until a person approves.

## Run 49260992753 (`train_pi_ml_extended.yml`, commit 35914d6)

| Job | State (2026-12-14 ~12:10 UTC) |
|---|---|
| prepare | success, 10:04 to 11:35 (102 tests OK) |
| pretrain1 | success, 11:36 to 16:22: step 0 to **3,794** of 10,000 (15.54M tokens), time budget reached, checkpoint saved |
| pretrain2 | success, 16:22 to 21:09: step 3,794 to **6,356** (26.03M tokens), time budget reached; val_loss 5.25 → **4.77** |
| pretrain3 | success, 21:09 to 00:59: step 6,356 to **10,000** (40.96M tokens) in 228 min (16 steps/min); final val_loss **4.558**, best 4.558 |
| evaluate | success, 00:59 to 04:49. SFT stopped by its 215-minute budget at **2,369 / 3,000** steps (val 3.570); then diagnostics and eval ran |

pretrain2 ran only 2,562 steps in 285 minutes: 9.0 steps/min, about 610 tokens/s, against 13.3 in pretrain1. Hosted runners differ in CPU, so throughput is not constant. pretrain3 then got a faster runner and did reach 10,000. (The earlier projection was that, at pretrain2's speed, it would end near step 8,900.) In that case the evaluate job would have run SFT on an unfinished pretraining checkpoint, and the screen's `pretraining_target_reached` would have failed, as it should. `continue_pi_ml.yml` resumes an unfinished plan on its original LR schedule first (no LR jump), then extends it.

pretrain1 measured progress:

- Speed was 13.3 steps/min, about **908 tokens/s** on the 4-vCPU runner. That is about 1/3 of the ko/en run, because of the 32K head and the larger embedding.
- val_loss: 6.93 (step 250) → 6.04 (1,000) → 5.67 (2,000) → 5.44 (3,000) → **5.25 (3,794)**. It is still falling steadily, and the model is far from converged.
- Tokens seen by language at step 3,794: ko 6.88M · zh-Hans 1.86M · ja 1.60M · ru 1.40M · pt 1.23M · es 1.17M · zh-Hant 0.78M · en 0.62M.
- Projection: pretrain2 reaches about step 7,600. pretrain3 reaches 10,000 after about 3 hours. evaluate then starts; its SFT batches pad only to the longest sample, so they are much shorter than 512 tokens.

prepare job facts (from its log):

- SFT data: 23,902 train / 1,104 val examples. 11,040 come from hgaim-gen (2,505 dropped by the cap). 89 overlaps with the eval set were removed.
- SFT examples by language: ko 5,902 · en 6,083 · ja 2,260 · zh-Hans 2,197 · zh-Hant 1,618 · ru 1,627 · es 2,204 · pt 2,011.
- Corpus: 174,943 documents, 354.7M characters. The en share is 5.9% against a 15% target; ko is 38%.
- Tokenizer: 32,000 pieces; the audit verdict is "ok" for all 8 languages.
- Packed pretraining data: **166,601,776 train tokens**, 836,052 val tokens.
  - ko 73.7M · zh-Hans 19.8M · ja 17.1M · ru 15.2M · pt 13.2M · es 12.8M · zh-Hant 8.2M · en 6.6M.
- The 10,000-step target (40.96M tokens) is about 0.25 epoch of this data. One full epoch is about 40,700 steps at batch 8 × 512.

This run's evaluate job uses commit 35914d6 code. My fixes below are not in it, so its raw skills numbers measure the *old* generation behaviour.

## Run 49260992753 results (from the job log; artifact download is blocked in this session)

Automatic screen (`quality_gate.json`): **not passed**, so `deploy_allowed` is false. Nothing is published.

| check | result |
|---|---|
| pretraining_target_reached | ✅ 10,000 steps, 40.96M tokens |
| sft_target_reached | ❌ 2,369 / 3,000 (time budget) |
| raw_nonempty_all | ❌ (diagnostic `empty_raw_count` 1 of 48, and skills raw empties) |
| raw_skill_keyword_screen | ❌ below 70% |
| all_languages_final_match | ✅ lang_match 1.0 in all 8 languages |
| ko_en_not_degraded | ✅ bits/char ko 6.68 → **4.71** (−29.5%), en 3.85 → **2.50** (−35.0%) vs v11.0.0-github-run2 |
| quant_top1_agreement | ✅ 0.980; INT8 − FP32 bits/char ≤ +0.0016 in every language; files 101.6 → 26.2 MB |
| translation_nonzero | ✅ |
| human_approved | ❌ (needs a person) |

Empty-answer diagnosis, now measured:

- `first_stop_count` = **0** of 48. With 40.96M pretraining tokens and SFT, `<|end|>` is never the most likely first token any more.
- The earlier 48/48 empties came from an undertrained model, not from the template, label masking, special tokens or filtering.
- SFT labels are clean: 23,902 examples, 1,223,937 target tokens, 0 empty targets, 0 end-only targets, 0 assistant markers inside targets.
- One row is still empty after decoding: its output is whitespace only. `min_new_tokens=1` does not cover that case, which is why the next run prints every row.

Other measurements:

- Held-out bits/char by language: es 2.39 · pt 2.43 · en 2.50 · ru 3.00 · ko 4.71 · ja 5.59 · zh-Hans 7.61 · zh-Hant 8.07.
- eval: facts 144/230 (neural share 0.078), regression 16/18, abstain 5/5, free chat neural share 0.33, distinct-2 0.67.
- Final dialogue neural share: ja 0.83 · zh-Hans 0.67 · zh-Hant 0.60 · ru 0.33 · ko 0.32 · en/es/pt **0.0**. In en/es/pt every neural reply was rejected by the checks, so the answer came from fallback, knowledge or rules.

Follow-up: `CONTINUE_PI_ML.json` with mode `sft-resume`. It finishes the 631 remaining SFT steps from `hgai11_sft.last.pt`, then re-runs everything with the current code, including `min_new_tokens`. A full digest goes into the job log (`scripts/digest_pi_ml.py`).

## Continuation run 49466908923 (mode sft-resume, current code)

SFT was resumed from `hgai11_sft.last.pt` at step 2,369 and finished at **3,000** (best val 3.526 at step 2,800). Every evaluation was then re-run with the current code. The runner CPU was AMD EPYC 7763 with no native bf16, so `--cpu-amp auto` stayed fp32. The bf16 speed-up therefore does not apply to GitHub-hosted runners.

| check | result |
|---|---|
| pretraining_target_reached | ✅ |
| sft_target_reached | ✅ 3,000 / 3,000 |
| raw_nonempty_all | ✅ empty_raw 0, empty_forced 0, first_stop 0; mean first-token stop probability 0.0012 |
| raw_skill_keyword_screen | ❌ **5 / 48** (all in `context`) |
| all_languages_final_match | ✅ |
| ko_en_not_degraded | ✅ |
| quant_top1_agreement | ✅ 0.980 |
| translation_nonzero | ✅ mean chrF 2.09; es 7.7, pt 6.2, others below 1.1 |
| human_approved | ❌ |

Raw pure-neural answers are now never empty and are in the right language, but they are mostly wrong:

- Math answers are things like "137 ÷ 86 = 24".
- Coding answers print "aloud" instead of the answer 5.
- Knowledge answers are things like "The capital of fútbol…".
- 13 / 48 raw answers are repetitive.
- FLORES target-language rate is mostly 0.05 to 0.2: the model does not yet translate.

This is the expected level for 26M parameters after 41M tokens. More pretraining is the fix, not decoding tricks.

FP32 vs INT8 on the numpy runtime (x86 runner; Pi speed must be measured on the Pi):

| | file | weights | peak RSS | tokens/s | first token |
|---|---|---|---|---|---|
| fp32 | 101.6 MB | 100.9 MB | 158.7 MB | 156.8 | 0.030 s |
| int8 | 26.2 MB | 25.5 MB | **84.6 MB** | 133.3 | 0.035 s |

Bits/char change from INT8 is at most +0.0024 in any language.

Final answers depend on rules, knowledge and fallback: neural 10 · knowledge 9 · fallback 29 of 48. Two engine bugs were visible:

1. `137 더하기 86은?` → "계산하면 **45**다냥". v10's calculator only reads symbols, so a canned answer to another calculation was sent.
2. `Which city is the capital of Canada?` → "**Tokyo** is the capital of Japan". v10 retrieved a fact about something else.

Also, neural answers with wrong arithmetic ("137 ÷ 8 = 24") passed the checks, because numbers in free replies are treated as casual.

Fixed in this commit (`hgai11/arith.py`, tests in `test_v11_arith.py`):

- A word-arithmetic calculator for all 8 languages ("137 더하기 86", "137 plus 86", "137と86の和", "137加86", "137 плюс 86", "137 más 86", "137 mais 86"). It answers by rule before the model.
- A `wrong_arithmetic` check reason that rejects "a op b = c" when c is wrong.
- A number guard: a v10/retrieved/multilingual canned answer whose numbers are in neither the question nor the conversation is replaced by the honest "not sure" reply.
- A topic guard for English v10 answers: proper names in the question must appear in the answer.

## Next: continued pretraining

`CONTINUE_PI_ML.json` switches to mode `pretrain+sft`. It resumes from `ml-pretrain-3` of run 49260992753 (step 10,000, finished plan), so a new LR segment starts.

- Target: **step 25,000**, about 102M tokens in total.
- LR: peak 3e-4, warmup 300.
- Then a fresh SFT of 3,000 steps (now with a 300-minute budget), followed by the full evaluation.
- 4 sessions of 285 minutes at 9 to 16 steps/min give about 10,000 to 18,000 steps. If the target is not reached, chain another run from `ml-continue-pretrain-4`.

## Empty neural answers (48/48 in the earlier run)

Checked and found correct:

- The chat template is the same in training (`sft_data`) and inference (`engine.system_prompt` + `_generate`).
- SFT label masking: only assistant content plus its `<|end|>` is trained, and padding is -100.
- The special tokens are user-defined SentencePiece pieces, so they are never split.
- The local SFT build has 0 empty assistant turns; reply length p10/p50/p90 = 15/31/68 characters.
- `clean_text` only collapses whitespace, so filtering does not erase answers.

Most likely cause: an undertrained SFT model puts its highest probability on `<|end|>` as the first token, so generation stops before any text. The earlier run used too little pretraining and SFT. This will be confirmed by the `first_stop_count` / `first_top5` fields of `raw_diagnostic.json` from run 49260992753.

Fix (commit 63db609):

- `generate(..., min_new_tokens=)` was added to both the torch and the NumPy generator. It masks every stop id until at least one token has been produced.
- The engine uses 1.
- Logprob is still computed from the unmasked distribution. A forced token the model did not want therefore scores low, and the existing `min_logprob` check still rejects it. The engine then falls back instead of printing noise.
- `diagnose_pi_ml.py` now also records `first_stop_prob`, the forced output, and `whitespace_only`.
- Tests: `test_v11_generation.py`.

This fixes the empty-string symptom, not the model's quality. Quality needs more training (below).

## Continuing training (same tokenizer, same packed data)

- `hgai11/train.py`: extending a *finished* plan with `--resume --steps N` used to jump back into the middle of the old cosine. It now starts a new LR segment: re-warmup, then cosine over the new N steps only. The segment start is stored in the checkpoint as `lr_seg_start`. Test: `test_lr_continuation_segment`.
- `.github/workflows/continue_pi_ml.yml` with `pi_ml_pretrain_session.yml`:
  - It starts only when `CONTINUE_PI_ML.json` is committed (or by hand).
  - It runs 4 sequential pretraining sessions toward `target_step`, then a fresh SFT and the full evaluation with the current code.
  - mode `eval-only` re-evaluates the `ml-candidate-unapproved` checkpoint of a finished run with the current code.
  - It never publishes or deploys.

Example, to start only after run 49260992753 has finished:

```json
{"mode": "pretrain+sft", "source_run_id": 49260992753, "pretrain_artifact": "ml-pretrain-3",
 "target_step": 25000, "lr": 0.0004, "warmup": 200, "sft_steps": 3000}
```

Throughput: measured at about 908 tokens/s in fp32, so one 285-minute session gives about 3,800 steps (15.5M tokens). One continuation run (4 sessions) gives about 15,000 steps, so set `target_step` to about 25,000 for the first one.

- Chain later runs with `pretrain_run_id` = the previous continuation run and `pretrain_artifact` = `ml-continue-pretrain-4`. Each 4-session run adds about 62M tokens in fp32.
- `--cpu-amp auto` (new; **no effect on GitHub-hosted AMD EPYC 7763 runners**, which lack native bf16) runs bf16 matmuls with fp32 weights and optimizer, but only on CPUs with native bf16 (AMX / AVX512-BF16). Otherwise it stays fp32.
- Local A/B test: pi preset, 150 steps, same data and seed.
  - val_loss: fp32 3.4675 vs bf16 3.4708 (+0.1%).
  - Time: 2.74 vs 1.45 minutes (1.9× faster).
- The continuation workflow logs the runner's CPU flags, so the real speed of each session is recorded.

## Next

1. Wait for run 49260992753, then download `ml-candidate-unapproved` and read `raw_diagnostic.json`, `skills.json`, `eval_ml_report.json` and `quality_gate.json`.
2. Commit `CONTINUE_PI_ML.json` with `eval-only` (current code), then `pretrain+sft` continuation.
3. Release only if the automatic screen passes **and** a person approves. Never modify the existing releases; never deploy to the server.
