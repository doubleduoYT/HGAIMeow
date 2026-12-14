# pi-ml extended training: progress log

Facts only. Nothing here is a quality approval; `deploy_allowed` stays false until a person approves.

## Run 49260992753 (`train_pi_ml_extended.yml`, commit 35914d6)

| Job | State (2026-12-14 ~12:10 UTC) |
|---|---|
| prepare | success, 10:04 to 11:35 (102 tests OK) |
| pretrain1 | running since 11:36 (max 285 min of training) |
| pretrain2 / pretrain3 / evaluate | waiting |

prepare job facts (from its log):

- SFT data: 23,902 train / 1,104 val examples. 11,040 come from hgaim-gen (2,505 dropped by the cap). 89 overlaps with the eval set were removed.
- SFT examples by language: ko 5,902 · en 6,083 · ja 2,260 · zh-Hans 2,197 · zh-Hant 1,618 · ru 1,627 · es 2,204 · pt 2,011.
- Corpus: 174,943 documents, 354.7M characters. The en share is 5.9% against a 15% target; ko is 38%.
- Tokenizer: 32,000 pieces; the audit verdict is "ok" for all 8 languages.
- Packed pretraining data: **166,601,776 train tokens**, 836,052 val tokens.
  - ko 73.7M · zh-Hans 19.8M · ja 17.1M · ru 15.2M · pt 13.2M · es 12.8M · zh-Hant 8.2M · en 6.6M.
- The 10,000-step target (40.96M tokens) is about 0.25 epoch of this data. One full epoch is about 40,700 steps at batch 8 × 512.

This run's evaluate job uses commit 35914d6 code. My fixes below are not in it, so its raw skills numbers measure the *old* generation behaviour.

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
 "target_step": 40000, "lr": 0.0004, "warmup": 200, "sft_steps": 3000}
```

Throughput reference: the ko/en pi run did 11,126 steps in 288 minutes, about 2,600 tokens/s on a 4-vCPU runner. 40,000 steps (about 164M tokens, one epoch) is roughly 4 sessions, if the 32K head is not much slower. A chained second continuation (`pretrain_run_id` = the previous continuation run, `pretrain_artifact` = `ml-continue-pretrain-4`) moves toward several hundred million tokens.

## Next

1. Wait for run 49260992753, then download `ml-candidate-unapproved` and read `raw_diagnostic.json`, `skills.json`, `eval_ml_report.json` and `quality_gate.json`.
2. Commit `CONTINUE_PI_ML.json` with `eval-only` (current code), then `pretrain+sft` continuation.
3. Release only if the automatic screen passes **and** a person approves. Never modify the existing releases; never deploy to the server.
