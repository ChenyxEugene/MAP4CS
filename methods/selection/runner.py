from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .io import iter_canonical_jsonl, sha256_file, write_jsonl
from .methods import budget_size, make_selector


def run_selection(
    input_path: Path,
    output_path: Path,
    manifest_path: Path,
    method: str,
    ratio: float | None,
    size: int | None,
    seed: int,
    invalid_policy: str,
    dedup_mode: str = "pair",
    labels_path: Path | None = None,
    embedding_ids_path: Path | None = None,
    embeddings_path: Path | None = None,
    semantic_threshold: float = 0.95,
    selector_device: str = "cpu",
    minhash_threshold: float = 0.8,
    minhash_num_perm: int = 64,
    minhash_bands: int = 16,
    minhash_shingle_size: int = 5,
    target_path: Path | None = None,
    dsir_view: str = "pair",
    dsir_alpha: float = 0.1,
) -> dict[str, Any]:
    import numpy as np

    if invalid_policy not in {"error", "drop"}:
        raise ValueError("invalid_policy must be 'error' or 'drop'.")
    source_records = list(iter_canonical_jsonl(input_path))
    invalid = [record for record in source_records if not record["query"].strip() or not record["code"].strip()]
    if invalid and invalid_policy == "error":
        raise ValueError(
            f"Found {len(invalid)} records with empty query/code. Re-run with --invalid-policy drop only if predeclared."
        )
    records = [record for record in source_records if record not in invalid]
    budget = budget_size(len(records), ratio, size)
    labels = None
    alignment_metadata: dict[str, Any] = {}
    if labels_path is not None or embedding_ids_path is not None:
        if labels_path is None or embedding_ids_path is None:
            raise ValueError("Both labels_path and embedding_ids_path are required together.")
        labels = np.load(labels_path, mmap_mode="r")
        embedding_ids = [json.loads(line)["sample_id"] for line in embedding_ids_path.open("r", encoding="utf-8")]
        record_ids = [record["sample_id"] for record in records]
        if embedding_ids != record_ids:
            raise ValueError("Embedding IDs are not exactly aligned with eligible canonical records.")
        if len(labels) != len(record_ids):
            raise ValueError(f"Label count {len(labels)} does not match eligible record count {len(record_ids)}.")
        alignment_metadata = {
            "labels_path": str(labels_path.resolve()),
            "labels_sha256": sha256_file(labels_path),
            "embedding_ids_path": str(embedding_ids_path.resolve()),
            "embedding_ids_sha256": sha256_file(embedding_ids_path),
            "alignment_verified": True,
        }
    embeddings = None
    if embeddings_path is not None:
        if not alignment_metadata:
            raise ValueError("An embeddings file requires labels and embedding IDs for alignment verification.")
        embeddings = np.load(embeddings_path, mmap_mode="r")
        if len(embeddings) != len(records):
            raise ValueError(f"Embedding count {len(embeddings)} does not match eligible records {len(records)}.")
        alignment_metadata.update(
            {"embeddings_path": str(embeddings_path.resolve()), "embeddings_sha256": sha256_file(embeddings_path)}
        )
    target_records = None
    target_metadata: dict[str, Any] = {}
    if target_path is not None:
        target_records = list(iter_canonical_jsonl(target_path))
        if not target_records:
            raise ValueError("Target file contains no records.")
        target_metadata = {
            "target_path": str(target_path.resolve()),
            "target_sha256": sha256_file(target_path),
            "target_record_count": len(target_records),
        }
    selector = make_selector(
        method,
        dedup_mode,
        labels=labels,
        embeddings=embeddings,
        semantic_threshold=semantic_threshold,
        selector_device=selector_device,
        minhash_threshold=minhash_threshold,
        minhash_num_perm=minhash_num_perm,
        minhash_bands=minhash_bands,
        minhash_shingle_size=minhash_shingle_size,
        target_records=target_records,
        dsir_view=dsir_view,
        dsir_alpha=dsir_alpha,
    )
    selected_indices, method_metadata = selector.select(records, budget, seed)
    if len(selected_indices) != budget:
        raise RuntimeError(f"Selector returned {len(selected_indices)} indices for budget {budget}.")
    if len(set(selected_indices)) != len(selected_indices):
        raise RuntimeError("Selector returned duplicate indices.")
    selected_records = [records[index] for index in selected_indices]
    write_jsonl(selected_records, output_path)
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": method,
        "method_metadata": method_metadata,
        "alignment": alignment_metadata,
        "target": target_metadata,
        "seed": seed,
        "requested_ratio": ratio,
        "requested_size": size,
        "budget": budget,
        "invalid_policy": invalid_policy,
        "source_record_count": len(source_records),
        "invalid_record_count": len(invalid),
        "eligible_record_count": len(records),
        "selected_record_count": len(selected_records),
        "input_path": str(input_path.resolve()),
        "input_sha256": sha256_file(input_path),
        "output_path": str(output_path.resolve()),
        "output_sha256": sha256_file(output_path),
        "dataset": selected_records[0]["dataset"] if selected_records else None,
        "split": selected_records[0]["split"] if selected_records else None,
        "task_type": selected_records[0]["task_type"] if selected_records else None,
        "selected_sample_ids": [record["sample_id"] for record in selected_records],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def register_preselected(
    full_input_path: Path,
    selected_input_path: Path,
    output_path: Path,
    manifest_path: Path,
    method: str,
    method_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    full_records = list(iter_canonical_jsonl(full_input_path))
    selected_records = list(iter_canonical_jsonl(selected_input_path))
    full_by_id = {record["sample_id"]: record for record in full_records}
    if len(full_by_id) != len(full_records):
        raise ValueError("Full input has duplicate sample IDs and cannot validate a preselected subset.")
    validated: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in selected_records:
        sample_id = record["sample_id"]
        if sample_id in seen:
            raise ValueError(f"Preselected subset contains duplicate sample ID: {sample_id}")
        candidate = full_by_id.get(sample_id)
        if candidate is None:
            raise ValueError(f"Preselected sample is absent from the full dataset: {sample_id}")
        if candidate["query"] != record["query"] or candidate["code"] != record["code"]:
            raise ValueError(f"Preselected sample content differs from the full dataset: {sample_id}")
        validated.append(candidate)
        seen.add(sample_id)
    write_jsonl(validated, output_path)
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": method,
        "method_metadata": method_metadata or {},
        "budget": len(validated),
        "source_record_count": len(full_records),
        "eligible_record_count": len(full_records),
        "selected_record_count": len(validated),
        "full_input_path": str(full_input_path.resolve()),
        "full_input_sha256": sha256_file(full_input_path),
        "preselected_input_path": str(selected_input_path.resolve()),
        "preselected_input_sha256": sha256_file(selected_input_path),
        "output_path": str(output_path.resolve()),
        "output_sha256": sha256_file(output_path),
        "dataset": validated[0]["dataset"] if validated else None,
        "split": validated[0]["split"] if validated else None,
        "task_type": validated[0]["task_type"] if validated else None,
        "validation": {
            "all_ids_in_full": True,
            "all_query_code_pairs_identical": True,
            "duplicate_selected_ids": 0,
        },
        "selected_sample_ids": [record["sample_id"] for record in validated],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
