# Data Preparation & Pruning (`methods/`)

This directory implements MAP4CS and all subset selection baselines evaluated in the paper:

- **MAP4CS**: Single-pass semantic clustering + multi-dimensional scoring ($S_{syn}, S_{sem}, S_{den}, S_{div}$) + deterministic global top-$k$ selection.
- **Baselines**: `full` (100%), `random`, `kcenter`, `dsir` (DSIR-style, deterministic top-$k$ with `--seed 42` tie-breaking), and `semdedup_random`.

## 1. Prepare Features (One-Time Offline Cost)

Configure local dataset/model paths in `methods/configs/paths.local.yaml` (copied from `methods/configs/paths.example.yaml`), then run:

```bash
# 1) Canonicalize raw dataset split (csn_java or query4code)
bash methods/select.sh canonicalize --dataset csn_java --split train \
  --output workspace/canonical/csn_java/train.jsonl

# 2) Extract code & query embeddings with frozen UniXcoder
bash methods/select.sh embed --input workspace/canonical/csn_java/train.jsonl \
  --model unixcoder_base --view code \
  --output workspace/cache/csn_java/code.npy --ids-output workspace/cache/csn_java/code.ids.jsonl \
  --metadata-output workspace/cache/csn_java/code.meta.json

bash methods/select.sh embed --input workspace/canonical/csn_java/train.jsonl \
  --model unixcoder_base --view query \
  --output workspace/cache/csn_java/query.npy --ids-output workspace/cache/csn_java/query.ids.jsonl \
  --metadata-output workspace/cache/csn_java/query.meta.json

# 3) Extract Tree-sitter AST structure features
bash methods/select.sh structure --input workspace/canonical/csn_java/train.jsonl \
  --language java --output workspace/cache/csn_java/ast.npy \
  --ids-output workspace/cache/csn_java/ast.ids.jsonl --metadata-output workspace/cache/csn_java/ast.meta.json

# 4) Run single-pass semantic clustering (threshold = 0.55)
bash methods/select.sh cluster --embeddings workspace/cache/csn_java/code.npy \
  --ids workspace/cache/csn_java/code.ids.jsonl --threshold 0.55 --order source \
  --labels-output workspace/cache/csn_java/labels.npy --metadata-output workspace/cache/csn_java/cluster.json
```

## 2. Run MAP4CS and All Baselines (Paper Setting)

Run MAP4CS (deterministic) together with `full`, `dsir` (fixed subset using CSN-Java validation as target), and 5-seed (`42–46`) `random`, `kcenter`, `semdedup_random`:

```bash
bash methods/run_baselines.sh csn_java \
  workspace/canonical/csn_java/train.jsonl \
  workspace/cache/csn_java \
  workspace/canonical/csn_java/valid.jsonl \
  workspace/subsets/csn_java 0.05
```

Or run any single method individually via `methods/select.sh`:

```bash
bash methods/select.sh map4cs --help
bash methods/select.sh dsir --help
```

For ablation studies (RQ2), pass `--disable-component {semantic,density,diversity,structure}` to `map4cs`.
