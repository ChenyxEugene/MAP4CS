#!/usr/bin/env bash
set -euo pipefail

# Evaluate Zero-Shot, MAP4CS, Full Data, and all 5-seed baselines on the 3 paper benchmarks via COIR.
# Usage:
#   bash evaluation/run_baselines.sh <MODEL_KEY> <BASE_MODEL_PATH> <RUNS_DIR> <COIR_DATASET_DIR> <OUT_DIR> [DEVICE=cuda]

if [[ $# -lt 5 || ${1:-} == --help || ${1:-} == -h ]]; then
  echo "Usage: bash evaluation/run_baselines.sh {unixcoder_base|gte_base|qwen3_embedding_06b} BASE_MODEL_PATH RUNS_DIR COIR_DATASET_DIR OUT_DIR [DEVICE=cuda]"
  exit 0
fi

MODEL=$1
BASE_MODEL_PATH=$2
RUNS_DIR=$3
COIR_DATASET_DIR=$4
OUT_DIR=$5
DEVICE=${6:-cuda}
SEEDS=(42 43 44 45 46)

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

eval_ckpt() {
  local name=$1
  local ckpt=$2
  if [[ ! -d "$ckpt" ]]; then
    echo "Skipping $name (checkpoint not found: $ckpt)"
    return 0
  fi
  bash "$root/evaluation/test.sh" paper \
    --model-path "$ckpt" --model-key "$MODEL" \
    --dataset-path "$COIR_DATASET_DIR" \
    --output-dir "$OUT_DIR/$name" \
    --batch-size 32 --max-length 512 --device "$DEVICE"
}

# 1. Zero-Shot pretrained reference
eval_ckpt "zero_shot" "$BASE_MODEL_PATH"

# 2. MAP4CS (single deterministic run) & Full Data
eval_ckpt "map4cs" "$RUNS_DIR/map4cs/model"
eval_ckpt "full" "$RUNS_DIR/full/model"

# 3. Four 5% subset baselines across seeds 42..46
for seed in "${SEEDS[@]}"; do
  for method in random kcenter dsir semdedup_random; do
    eval_ckpt "${method}_s${seed}" "$RUNS_DIR/${method}_s${seed}/model"
  done
done

echo "Completed evaluation for $MODEL -> $OUT_DIR"
