#!/usr/bin/env bash
set -euo pipefail
if [[ $# -eq 0 || $1 == --help || $1 == -h ]]; then
  echo "Usage: bash evaluation/test.sh {paper|bm25|retrieval} [options]"
  echo "  paper      Evaluate on the three paper benchmarks (CodeSearchNet, APPS, Synthetic Text2SQL) via COIR"
  echo "  bm25       Evaluate lexical BM25 on a canonical paired JSONL file"
  echo "  retrieval  Evaluate a dense retriever on a canonical paired JSONL file"
  exit 0
fi
scope=$1
shift
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
case "$scope" in
  paper)
    exec python3 "$root/evaluation/run_coir_eval.py" \
      --models-config "$root/finetuning/configs/retrievers.yaml" \
      --tasks-list "codesearchnet,apps,synthetic-text2sql" "$@" ;;
  bm25|retrieval)
    exec python3 "$root/evaluation/cli.py" "$scope" "$@" ;;
  *) echo "Unknown evaluation scope: $scope" >&2; exit 2 ;;
esac
