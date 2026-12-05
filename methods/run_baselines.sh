#!/usr/bin/env bash
set -euo pipefail

# Run MAP4CS (deterministic) and all paper baselines on a prepared dataset.
# Usage:
#   bash methods/run_baselines.sh <DATASET_NAME> <TRAIN_JSONL> <CACHE_DIR> <DSIR_TARGET_JSONL> <OUT_DIR>
# Example:
#   bash methods/run_baselines.sh csn_java workspace/canonical/csn_java/train.jsonl \
#     workspace/cache/csn_java workspace/canonical/csn_java/valid.jsonl workspace/subsets/csn_java

if [[ $# -lt 5 || ${1:-} == --help || ${1:-} == -h ]]; then
  echo "Usage: bash methods/run_baselines.sh DATASET TRAIN_JSONL CACHE_DIR DSIR_TARGET_JSONL OUT_DIR [RATIO=0.05]"
  exit 0
fi

DATASET=$1
TRAIN_JSONL=$2
CACHE_DIR=$3
DSIR_TARGET=$4
OUT_DIR=$5
RATIO=${6:-0.05}
SEEDS=(42 43 44 45 46)

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$OUT_DIR"

# 1. MAP4CS (deterministic selection, no random seed variance)
bash "$root/methods/select.sh" map4cs \
  --input "$TRAIN_JSONL" \
  --code-embeddings "$CACHE_DIR/code.npy" --code-ids "$CACHE_DIR/code.ids.jsonl" \
  --query-embeddings "$CACHE_DIR/query.npy" --query-ids "$CACHE_DIR/query.ids.jsonl" \
  --structure-features "$CACHE_DIR/ast.npy" --structure-ids "$CACHE_DIR/ast.ids.jsonl" \
  --labels "$CACHE_DIR/labels.npy" --ratio "$RATIO" \
  --output "$OUT_DIR/map4cs.jsonl" \
  --selection-manifest "$OUT_DIR/map4cs.manifest.json" \
  --scores-output "$OUT_DIR/map4cs.scores.npy"

# 2. Full Data (100% reference)
bash "$root/methods/select.sh" full \
  --input "$TRAIN_JSONL" --ratio 1.0 --seed 42 \
  --output "$OUT_DIR/full.jsonl" \
  --selection-manifest "$OUT_DIR/full.manifest.json"

# 3. DSIR-style (deterministic top-k subset with seeded tie-breaking; shared across training seeds)
bash "$root/methods/select.sh" dsir \
  --input "$TRAIN_JSONL" --target "$DSIR_TARGET" --ratio "$RATIO" --seed 42 \
  --output "$OUT_DIR/dsir.jsonl" \
  --selection-manifest "$OUT_DIR/dsir.manifest.json"

# 4. Stochastic subset baselines across 5 seeds (42..46): Random, K-center, SemDeDup-Random
for seed in "${SEEDS[@]}"; do
  bash "$root/methods/select.sh" random \
    --input "$TRAIN_JSONL" --ratio "$RATIO" --seed "$seed" \
    --output "$OUT_DIR/random_s${seed}.jsonl" \
    --selection-manifest "$OUT_DIR/random_s${seed}.manifest.json"

  bash "$root/methods/select.sh" kcenter \
    --input "$TRAIN_JSONL" --ratio "$RATIO" --seed "$seed" \
    --embeddings "$CACHE_DIR/code.npy" --embedding-ids "$CACHE_DIR/code.ids.jsonl" \
    --labels "$CACHE_DIR/labels.npy" \
    --output "$OUT_DIR/kcenter_s${seed}.jsonl" \
    --selection-manifest "$OUT_DIR/kcenter_s${seed}.manifest.json"

  bash "$root/methods/select.sh" semdedup_random \
    --input "$TRAIN_JSONL" --ratio "$RATIO" --seed "$seed" \
    --embeddings "$CACHE_DIR/code.npy" --embedding-ids "$CACHE_DIR/code.ids.jsonl" \
    --labels "$CACHE_DIR/labels.npy" \
    --output "$OUT_DIR/semdedup_random_s${seed}.jsonl" \
    --selection-manifest "$OUT_DIR/semdedup_random_s${seed}.manifest.json"
done

echo "Completed selection for $DATASET -> $OUT_DIR"
