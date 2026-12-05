from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from evaluation.retrieval import compute_metrics_from_ranks
from methods.selection.io import iter_canonical_jsonl, sha256_file


TOKEN_PATTERN = re.compile(r"[A-Za-z]+|\d+|[^\w\s]", re.UNICODE)
CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def lexical_tokens(text: str) -> list[str]:
    expanded = CAMEL_BOUNDARY.sub(" ", text.replace("_", " "))
    return [token.lower() for token in TOKEN_PATTERN.findall(expanded)]


def evaluate_bm25(
    input_path: Path,
    output_path: Path,
    per_query_path: Path,
    k1: float = 1.5,
    b: float = 0.75,
    limit: int | None = None,
) -> dict[str, Any]:
    import numpy as np

    if k1 <= 0 or not 0 <= b <= 1:
        raise ValueError("BM25 requires k1 > 0 and b in [0, 1].")
    records = []
    for index, record in enumerate(iter_canonical_jsonl(input_path)):
        if limit is not None and index >= limit:
            break
        if record["task_type"] != "natural_language_to_code":
            raise ValueError(f"Unsupported BM25 task: {record['task_type']}")
        records.append(record)
    if not records:
        raise ValueError("No records for BM25 evaluation.")

    started = perf_counter()
    document_tokens = [lexical_tokens(record["code"]) for record in records]
    document_lengths = np.asarray([len(tokens) for tokens in document_tokens], dtype=np.float32)
    average_length = float(document_lengths.mean())
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for document_index, tokens in enumerate(document_tokens):
        for term, frequency in Counter(tokens).items():
            postings[term].append((document_index, frequency))
    document_count = len(records)
    idf = {
        term: math.log(1.0 + (document_count - len(items) + 0.5) / (len(items) + 0.5))
        for term, items in postings.items()
    }

    ranks = np.empty(document_count, dtype=np.int64)
    all_indices = np.arange(document_count)
    for query_index, record in enumerate(records):
        scores = np.zeros(document_count, dtype=np.float32)
        for term in set(lexical_tokens(record["query"])):
            for document_index, frequency in postings.get(term, []):
                denominator = frequency + k1 * (
                    1.0 - b + b * float(document_lengths[document_index]) / max(average_length, 1e-12)
                )
                scores[document_index] += idf[term] * frequency * (k1 + 1.0) / denominator
        positive_score = scores[query_index]
        ranks[query_index] = 1 + int(np.sum(scores > positive_score)) + int(
            np.sum((scores == positive_score) & (all_indices < query_index))
        )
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
        "method": "bm25",
        "tokenization": "underscore_and_camelcase_split_then_lowercase_regex_tokens",
        "k1": k1,
        "b": b,
        "record_count": document_count,
        "smoke_limit": limit,
        "candidate_scope": "all_codes_in_evaluated_split",
        "average_document_tokens": average_length,
        "vocabulary_size": len(postings),
        "metrics": metrics,
        "elapsed_seconds": round(elapsed, 3),
        "input_path": str(input_path.resolve()),
        "input_sha256": sha256_file(input_path),
        "per_query_path": str(per_query_path.resolve()),
        "per_query_sha256": sha256_file(per_query_path),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
