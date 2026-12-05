# Retriever Fine-tuning (`finetuning/`)

This directory fine-tunes shared-weight dual encoders with Multiple Negatives Ranking Loss (MNRL, temperature `0.05`), AdamW (`lr=2e-5`, 10% linear warmup, linear decay), max sequence length `512`, and `6` epochs.

## Supported Retrievers (`finetuning/configs/retrievers.yaml`)

| Model Key | Backbone | Pooling | Padding | Paper Batch Size |
| :--- | :--- | :--- | :--- | :---: |
| `unixcoder_base` | UniXcoder | Mean | Right | 16 |
| `gte_base` | GTE-base-en-v1.5 | CLS | Right | 8 |
| `qwen3_embedding_06b` | Qwen3-Embedding-0.6B | Last-token | Left (+ query instruction) | 8 |

## Deterministic Order vs. Seeded Shuffling (Paper Setting)

- **MAP4CS**: Preserves its deterministic selection order without random shuffling during fine-tuning (`--no-shuffle`, single deterministic run).
- **Baselines (`full`, `random`, `kcenter`, `dsir`, `semdedup_random`)**: Shuffle training pairs each epoch (`--shuffle`), evaluated across seeds `42–46` for the four 5% subset baselines.
- When `--shuffle` / `--no-shuffle` is omitted, `finetuning/cli.py` automatically defaults to `--no-shuffle` for MAP4CS manifests and `--shuffle` for all other methods.

## Run MAP4CS and All Baselines

```bash
bash finetuning/run_baselines.sh unixcoder_base \
  workspace/subsets/csn_java workspace/runs/csn_java/unixcoder_base cuda
```

## Single-Run Usage

```bash
bash finetuning/train.sh \
  --input workspace/subsets/csn_java/map4cs.jsonl \
  --selection-manifest workspace/subsets/csn_java/map4cs.manifest.json \
  --output-dir workspace/runs/csn_java/unixcoder_base/map4cs/model \
  --metadata-output workspace/runs/csn_java/unixcoder_base/map4cs/train_meta.json \
  --model unixcoder_base --protocol equal_epoch \
  --epochs 6 --batch-size 16 --seed 42 --no-shuffle --device cuda
```
