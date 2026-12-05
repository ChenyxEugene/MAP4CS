#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import yaml
from coir.data_loader import get_tasks
from coir.evaluation import COIR
from transformers import AutoModel, AutoTokenizer


def load_model_config(path: Path, model_key: str) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = payload.get("models", {})
    if model_key not in models:
        raise KeyError(f"Unknown model key {model_key!r} in {path}")
    return models[model_key]


def apply_template(text: str, template: str) -> str:
    if "{text}" not in template:
        raise ValueError("Model text template must contain {text}.")
    return template.replace("{text}", text)


def pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor, strategy: str) -> torch.Tensor:
    if strategy == "mean":
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    if strategy == "cls":
        return last_hidden_state[:, 0]
    if strategy == "last_token":
        if bool((attention_mask[:, -1] == 1).all()):
            return last_hidden_state[:, -1]
        positions = attention_mask.sum(dim=1) - 1
        rows = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
        return last_hidden_state[rows, positions]
    raise ValueError(f"Unsupported pooling strategy: {strategy}")


class ConfiguredDEModel:
    def __init__(self, model_path: Path, config: dict[str, Any], device: str, max_length: int):
        self.device = torch.device(device)
        self.max_length = max_length
        self.pooling = config["pooling"]
        self.query_template = config.get("query_template", "{text}")
        self.code_template = config.get("code_template", "{text}")
        trust_remote_code = bool(config.get("trust_remote_code", False))
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=trust_remote_code
        )
        self.tokenizer.padding_side = config.get("padding_side", "right")
        self.model = AutoModel.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=trust_remote_code
        ).to(self.device)
        self.model.eval()

    def _encode(self, texts: list[str], template: str, batch_size: int, max_length: int) -> np.ndarray:
        outputs = []
        effective_max_length = min(max_length, self.max_length)
        for start in range(0, len(texts), batch_size):
            batch = [apply_template(text, template) for text in texts[start:start + batch_size]]
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=effective_max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                hidden = self.model(**tokens).last_hidden_state
                embeddings = torch.nn.functional.normalize(
                    pool(hidden, tokens["attention_mask"], self.pooling), p=2, dim=1
                )
            outputs.append(embeddings.float().cpu())
        return torch.cat(outputs, dim=0).numpy()

    def encode_queries(
        self, queries: list[str], batch_size: int = 32, max_length: int = 512, **_: Any
    ) -> np.ndarray:
        return self._encode(queries, self.query_template, batch_size, max_length)

    def encode_corpus(
        self, corpus: list[dict[str, str]], batch_size: int = 32,
        max_length: int = 512, **_: Any,
    ) -> np.ndarray:
        texts = [document.get("text", "") for document in corpus]
        return self._encode(texts, self.code_template, batch_size, max_length)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run COIR with the training-time template and pooling contract.")
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--models-config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dataset-path", required=True, type=Path)
    parser.add_argument("--tasks-list", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.batch_size <= 0 or args.max_length <= 0:
        raise ValueError("batch size and max length must be positive")
    config = load_model_config(args.models_config, args.model_key)
    configured_max_length = int(config.get("max_sequence_length", args.max_length))
    model = ConfiguredDEModel(args.model_path, config, args.device, configured_max_length)
    tasks = get_tasks(
        [task.strip() for task in args.tasks_list.split(",") if task.strip()],
        str(args.dataset_path),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    evaluator = COIR(tasks=tasks, batch_size=args.batch_size)
    results = evaluator.run(model, output_folder=str(args.output_dir))
    print(results)


if __name__ == "__main__":
    main()
    # Some COIR/BEIR dependency versions leave non-daemon worker threads alive
    # after all result files have been flushed. A clean forced exit prevents a
    # completed 10-task evaluation from hanging until the outer 12h timeout.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
