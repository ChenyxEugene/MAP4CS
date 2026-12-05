from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from finetuning.encoding import apply_text_template, pool_hidden_state
from methods.selection.io import iter_canonical_jsonl, sha256_file


def compute_metrics_from_ranks(ranks) -> dict[str, float]:
    import numpy as np

    values = np.asarray(ranks, dtype=np.int64)
    if len(values) == 0 or np.any(values < 1):
        raise ValueError("Ranks must be a non-empty sequence of positive integers.")
    return {
        "mrr": float(np.mean(1.0 / values)),
        "recall_at_1": float(np.mean(values <= 1)),
        "recall_at_5": float(np.mean(values <= 5)),
        "recall_at_10": float(np.mean(values <= 10)),
        "ndcg_at_10": float(np.mean([1.0 / math.log2(rank + 1) if rank <= 10 else 0.0 for rank in values])),
    }


def _encode(
    model, tokenizer, texts: list[str], batch_size: int, max_length: int,
    device: str, pooling: str,
):
    import torch

    outputs = []
    model.eval()
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start:start + batch_size], padding=True, truncation=True,
            max_length=max_length, return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
            pooled = pool_hidden_state(hidden, encoded["attention_mask"], pooling)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        outputs.append(pooled.float().cpu())
    return torch.cat(outputs)


def evaluate_retriever(
    input_path: Path,
    model_path: Path,
    output_path: Path,
    per_query_path: Path,
    model_name: str,
    batch_size: int,
    score_chunk_size: int,
    max_length: int,
    device: str,
    trust_remote_code: bool,
    pooling: str = "mean",
    query_template: str = "{text}",
    code_template: str = "{text}",
    padding_side: str = "right",
    limit: int | None = None,
) -> dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    records = []
    for index, record in enumerate(iter_canonical_jsonl(input_path)):
        if limit is not None and index >= limit:
            break
        if record["task_type"] != "natural_language_to_code":
            raise ValueError(f"Unsupported evaluation task: {record['task_type']}")
        records.append(record)
    if not records:
        raise ValueError("No evaluation records.")
    if padding_side not in {"left", "right"}:
        raise ValueError("padding_side must be left or right.")
    query_texts = [apply_text_template(record["query"], query_template) for record in records]
    code_texts = [apply_text_template(record["code"], code_template) for record in records]
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=trust_remote_code)
    tokenizer.padding_side = padding_side
    torch_device = torch.device(device)
    model = AutoModel.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=trust_remote_code
    ).to(torch_device)
    if torch_device.type == "cuda":
        torch.cuda.set_device(
            torch_device.index if torch_device.index is not None else torch.cuda.current_device()
        )
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    query_embeddings = _encode(model, tokenizer, query_texts, batch_size, max_length, device, pooling)
    code_embeddings = _encode(model, tokenizer, code_texts, batch_size, max_length, device, pooling)
    ranks = np.empty(len(records), dtype=np.int64)
    code_indices = torch.arange(len(records))
    for start in range(0, len(records), score_chunk_size):
        stop = min(start + score_chunk_size, len(records))
        scores = query_embeddings[start:stop] @ code_embeddings.T
        positives = scores[torch.arange(stop - start), torch.arange(start, stop)]
        greater = (scores > positives[:, None]).sum(dim=1)
        ties_before = ((scores == positives[:, None]) & (code_indices[None, :] < torch.arange(start, stop)[:, None])).sum(dim=1)
        ranks[start:stop] = (1 + greater + ties_before).numpy()
    metrics = compute_metrics_from_ranks(ranks)
    elapsed = perf_counter() - started
    per_query_path.parent.mkdir(parents=True, exist_ok=True)
    with per_query_path.open("w", encoding="utf-8") as handle:
        for record, rank in zip(records, ranks):
            handle.write(json.dumps({
                "sample_id": record["sample_id"], "rank": int(rank),
                "reciprocal_rank": 1.0 / int(rank),
                "recall_at_1": int(rank <= 1), "recall_at_5": int(rank <= 5),
                "recall_at_10": int(rank <= 10),
                "ndcg_at_10": 1.0 / math.log2(int(rank) + 1) if rank <= 10 else 0.0,
            }, ensure_ascii=False) + "\n")
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "model_path": str(model_path.resolve()),
        "task_type": "natural_language_to_code",
        "pooling": pooling,
        "query_template": query_template,
        "code_template": code_template,
        "padding_side": padding_side,
        "similarity": "cosine",
        "candidate_scope": "all_codes_in_evaluated_split",
        "record_count": len(records),
        "smoke_limit": limit,
        "batch_size": batch_size,
        "score_chunk_size": score_chunk_size,
        "max_length": max_length,
        "device": device,
        "metrics": metrics,
        "elapsed_seconds": round(elapsed, 3),
        "peak_cuda_memory_bytes": (
            int(torch.cuda.max_memory_allocated())
            if torch_device.type == "cuda" else None
        ),
        "input_path": str(input_path.resolve()),
        "input_sha256": sha256_file(input_path),
        "model_config_sha256": sha256_file(model_path / "config.json"),
        "per_query_path": str(per_query_path.resolve()),
        "per_query_sha256": sha256_file(per_query_path),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
