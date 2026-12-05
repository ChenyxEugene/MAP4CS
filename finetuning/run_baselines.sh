#!/usr/bin/env bash
set -euo pipefail

# Fine-tune a retriever on MAP4CS (fixed deterministic order, --no-shuffle) and all paper baselines.
# Usage:
#   bash finetuning/run_baselines.sh <MODEL_KEY> <SUBSETS_DIR> <OUT_DIR> [DEVICE=cuda]
# Model keys: unixcoder_base (bs=16), gte_base (bs=8), qwen3_embedding_06b (bs=8)

if [[ $# -lt 3 || ${1:-} == --help || ${1:-} == -h ]]; then
  echo "Usage: bash finetuning/run_baselines.sh {unixcoder_base|gte_base|qwen3_embedding_06b} SUBSETS_DIR OUT_DIR [DEVICE=cuda]"
  exit 0
fi

MODEL=$1
SUBSETS_DIR=$2
OUT_DIR=$3
DEVICE=${4:-cuda}
SEEDS=(42 43 44 45 46)

case "$MODEL" in
  unixcoder_base) BATCH_SIZE=16 ;;
  gte_base|qwen3_embedding_06b) BATCH_SIZE=8 ;;
  *) echo "Unsupported model key: $MODEL" >&2; exit 2 ;;
esac

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

# 1. MAP4CS: single deterministic run preserving selection order (--no-shuffle)
bash "$root/finetuning/train.sh" \
  --input "$SUBSETS_DIR/map4cs.jsonl" \
  --selection-manifest "$SUBSETS_DIR/map4cs.manifest.json" \
  --output-dir "$OUT_DIR/map4cs/model" \
  --metadata-output "$OUT_DIR/map4cs/train_meta.json" \
  --model "$MODEL" --protocol equal_epoch --epochs 6 \
  --batch-size "$BATCH_SIZE" --learning-rate 2e-5 --warmup-ratio 0.1 \
  --temperature 0.05 --seed 42 --no-shuffle --device "$DEVICE"

# 2. Full Data (100% reference)
bash "$root/finetuning/train.sh" \
  --input "$SUBSETS_DIR/full.jsonl" \
  --selection-manifest "$SUBSETS_DIR/full.manifest.json" \
  --output-dir "$OUT_DIR/full/model" \
  --metadata-output "$OUT_DIR/full/train_meta.json" \
  --model "$MODEL" --protocol equal_epoch --epochs 6 \
  --batch-size "$BATCH_SIZE" --learning-rate 2e-5 --warmup-ratio 0.1 \
  --temperature 0.05 --seed 42 --shuffle --device "$DEVICE"

# 3. Four 5% subset baselines across 5 seeds (42..46) with random shuffling
for seed in "${SEEDS[@]}"; do
  # DSIR-style fixes the subset and varies training seed
  bash "$root/finetuning/train.sh" \
    --input "$SUBSETS_DIR/dsir.jsonl" \
    --selection-manifest "$SUBSETS_DIR/dsir.manifest.json" \
    --output-dir "$OUT_DIR/dsir_s${seed}/model" \
    --metadata-output "$OUT_DIR/dsir_s${seed}/train_meta.json" \
    --model "$MODEL" --protocol equal_epoch --epochs 6 \
    --batch-size "$BATCH_SIZE" --learning-rate 2e-5 --warmup-ratio 0.1 \
    --temperature 0.05 --seed "$seed" --shuffle --device "$DEVICE"

  # Random, K-center, and SemDeDup-Random vary both subset selection and training seed
  for method in random kcenter semdedup_random; do
    bash "$root/finetuning/train.sh" \
      --input "$SUBSETS_DIR/${method}_s${seed}.jsonl" \
      --selection-manifest "$SUBSETS_DIR/${method}_s${seed}.manifest.json" \
      --output-dir "$OUT_DIR/${method}_s${seed}/model" \
      --metadata-output "$OUT_DIR/${method}_s${seed}/train_meta.json" \
      --model "$MODEL" --protocol equal_epoch --epochs 6 \
      --batch-size "$BATCH_SIZE" --learning-rate 2e-5 --warmup-ratio 0.1 \
      --temperature 0.05 --seed "$seed" --shuffle --device "$DEVICE"
  done
done

echo "Completed fine-tuning for $MODEL -> $OUT_DIR"
