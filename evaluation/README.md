# Evaluation (`evaluation/`)

This directory evaluates zero-shot retrievers, MAP4CS, all fine-tuned baselines, and lexical BM25 on the three paper benchmarks:

- **In-Domain**: CodeSearchNet (macro-averaged across 6 languages)
- **Out-of-Distribution (OOD)**: APPS and Synthetic Text2SQL

## Evaluate Zero-Shot, MAP4CS, and All Baselines (Paper Setting)

```bash
bash evaluation/run_baselines.sh unixcoder_base \
  /path/to/unixcoder-base \
  workspace/runs/csn_java/unixcoder_base \
  /path/to/COIR_dataset \
  workspace/eval/csn_java/unixcoder_base cuda
```

## Single-Checkpoint Evaluation

```bash
bash evaluation/test.sh paper \
  --model-path workspace/runs/csn_java/unixcoder_base/map4cs/model \
  --model-key unixcoder_base \
  --dataset-path /path/to/COIR_dataset \
  --output-dir workspace/eval/csn_java/unixcoder_base/map4cs \
  --batch-size 32 --max-length 512 --device cuda
```

## Paired Evaluation (BM25 / Dense)

```bash
bash evaluation/test.sh bm25 --help
bash evaluation/test.sh retrieval --help
```
