#!/usr/bin/env bash
# Full HGAI v11 pipeline. Configure with environment variables:
#   WIKI=path/to/kowiki-latest-pages-articles.xml.bz2  (optional; strongly recommended)
#   MAX_DOCS=200000 PRESET=pi VOCAB=16000 PRE_STEPS=20000 SFT_STEPS=4000
#   BATCH=16 ACCUM=4 THREADS=0 OUT=data/build CK=checkpoints
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-data/build}; CK=${CK:-checkpoints}; PRESET=${PRESET:-pi}; VOCAB=${VOCAB:-16000}
PRE_STEPS=${PRE_STEPS:-20000}; SFT_STEPS=${SFT_STEPS:-4000}; BATCH=${BATCH:-16}; ACCUM=${ACCUM:-4}
THREADS=${THREADS:-0}; MAX_DOCS=${MAX_DOCS:-}; BLOCK=${BLOCK:-}; VAL_EVERY=${VAL_EVERY:-200}
mkdir -p "$OUT" "$CK"
EXTRA=(); [ -n "$BLOCK" ] && EXTRA+=(--block-size "$BLOCK")

python run_hgai11.py sft-data --out "$OUT/sft"
CORPUS_ARGS=(--out "$OUT/corpus.jsonl")
[ -n "${WIKI:-}" ] && CORPUS_ARGS+=(--wiki "$WIKI")
[ -n "$MAX_DOCS" ] && CORPUS_ARGS+=(--max-docs "$MAX_DOCS")
python run_hgai11.py corpus "${CORPUS_ARGS[@]}"
python run_hgai11.py tokenizer --corpus "$OUT/corpus.jsonl" --sft-dir "$OUT/sft" --vocab-size "$VOCAB" --out "$OUT/hgai11_spm"
python run_hgai11.py pack --corpus "$OUT/corpus.jsonl" --tokenizer "$OUT/hgai11_spm.model" --out "$OUT/pretrain" --val-every "$VAL_EVERY"
python run_hgai11.py pretrain --data "$OUT/pretrain" --tokenizer "$OUT/hgai11_spm.model" --preset "$PRESET" \
  --steps "$PRE_STEPS" --batch-size "$BATCH" --grad-accum "$ACCUM" --threads "$THREADS" \
  --eval-every 250 --out "$CK/hgai11_pretrain.pt" --log "$CK/pretrain_log.jsonl" "${EXTRA[@]}"
python run_hgai11.py sft --data "$OUT/sft" --init "$CK/hgai11_pretrain.pt" --steps "$SFT_STEPS" \
  --batch-size "$BATCH" --grad-accum 1 --threads "$THREADS" --eval-every 200 \
  --out "$CK/hgai11_sft.pt" --log "$CK/sft_log.jsonl"
python run_hgai11.py export --checkpoint "$CK/hgai11_sft.pt" --out "$CK/hgai11_fp16.pt"
python run_hgai11.py eval --checkpoint "$CK/hgai11_sft.pt" --sft-dir "$OUT/sft" --out reports/v11
python run_hgai11.py bench --checkpoint "$CK/hgai11_sft.pt" --int8 --threads "${THREADS:-0}" | tee reports/v11/bench.json
