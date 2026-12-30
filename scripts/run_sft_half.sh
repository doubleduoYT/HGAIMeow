#!/usr/bin/env bash
# One half session of SFT (sft_ablation_session.yml): starts the plan or resumes hgai11_sft.last.pt.
set -euo pipefail
INIT=work/checkpoints/hgai11_pretrain.pt
if [ "$INIT_FROM" = last ]; then INIT=work/checkpoints/hgai11_pretrain.last.pt; fi
if [ -n "${INIT_PATH:-}" ]; then INIT=$INIT_PATH; fi   # a variant that continues an earlier SFT checkpoint
exec python run_hgai11.py sft --profile pi-ml --data work/build/sft --init "$INIT" --out work/checkpoints/hgai11_sft.pt \
  --log work/reports/sft_log.jsonl --resume --steps "$STEPS" --lr "$LR" --batch-size 8 --threads 4 --warmup 100 \
  --eval-every 200 --eval-batches "$EVAL_BATCHES" --max-epochs 6 --max-minutes "${HALF_MINUTES:-140}" \
  --save-every-minutes 5 --keep-every "${KEEP_EVERY:-3000}" --cpu-amp "$CPU_AMP"
