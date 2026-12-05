# MAP4CS

[![arXiv](https://img.shields.io/badge/arXiv-2610.11727-b31b1b.svg)](https://arxiv.org/abs/2610.11727)

Official implementation of **"MAP4CS: A Multi-dimensional Data Pruning Framework for Efficient Code Retriever Fine-tuning"** ([arXiv:2610.11727](https://arxiv.org/abs/2610.11727)).

MAP4CS selects a compact, high-quality subset of query–code pairs (e.g., 5% of the training corpus) for code retriever fine-tuning by combining stream-based semantic clustering, multi-dimensional sample scoring (syntactic AST diversity, semantic alignment, representative density, and coverage diversity), and cascade filtering.

## Repository Structure

The repository is organized around the three core stages of the paper:

```text
MAP4CS/
├── methods/       # Data preparation, feature extraction, clustering, MAP4CS & baseline pruning
├── finetuning/    # Dual-encoder retriever fine-tuning (UniXcoder, GTE-base, Qwen3-Embedding)
├── evaluation/    # Downstream evaluation on CodeSearchNet, APPS, and Synthetic Text2SQL (COIR + BM25)
├── requirements.txt
└── LICENSE
```

## Quick Start

Use Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy the path configuration template and fill in your local dataset, model, and Tree-sitter library paths:

```bash
cp methods/configs/paths.example.yaml methods/configs/paths.local.yaml
```

For downstream COIR benchmark evaluation, install the [COIR framework](https://github.com/CoIR-team/coir) separately.

## Workflow Overview

1. **Data Pruning (`methods/`)** — Canonicalize corpora, extract embeddings & AST features, run single-pass clustering, and prune training data with MAP4CS (deterministic) or baselines (`full`, `random`, `kcenter`, `dsir`, `semdedup_random`). See [methods/README.md](methods/README.md).
2. **Retriever Fine-tuning (`finetuning/`)** — Fine-tune `UniXcoder`, `GTE-base`, or `Qwen3-Embedding-0.6B` with MNRL (MAP4CS preserves its deterministic selection order via `--no-shuffle`; subset baselines use `--shuffle` across seeds `42–46`). See [finetuning/README.md](finetuning/README.md).
3. **Evaluation (`evaluation/`)** — Evaluate zero-shot, BM25, MAP4CS, and all fine-tuned baselines on the three paper benchmarks (CodeSearchNet, APPS, and Synthetic Text2SQL). See [evaluation/README.md](evaluation/README.md).

## Datasets & Upstream Projects

- **Training Corpora**: [CodeSearchNet (CSN-Java)](https://github.com/github/CodeSearchNet), [Query4Code](https://aclanthology.org/2024.emnlp-main.123/)
- **Evaluation Benchmarks**: [COIR Framework](https://github.com/CoIR-team/coir) & [COIR Datasets](https://huggingface.co/CoIR-Retrieval) (CodeSearchNet, APPS, Synthetic Text2SQL)

## Citation

If you find this repository helpful in your research, please cite our paper:

```bibtex
@article{chen2026map4cs,
  title   = {MAP4CS: A Multi-dimensional Data Pruning Framework for Efficient Code Retriever Fine-tuning},
  author  = {Chen, Yuxuan and Liu, Mingwei and Ou, Guangsheng and Zhang, Zekai and Li, Zike and Wang, Yanlin and Zheng, Peilin},
  journal = {arXiv preprint arXiv:2610.11727},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.11727}
}
```

## License

This project is released under the [MIT License](LICENSE).
