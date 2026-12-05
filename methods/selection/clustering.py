from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_ids(path: Path, limit: int | None = None) -> list[str]:
    ids = []
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if limit is not None and index >= limit:
                break
            ids.append(str(json.loads(line)["sample_id"]))
    return ids


def single_pass_cosine(
    embeddings: np.ndarray,
    threshold: float,
    order: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass clustering equivalent to cosine matching against running means."""
    if not -1 <= threshold <= 1:
        raise ValueError("Cosine threshold must be in [-1, 1].")
    count, dimension = embeddings.shape
    visit_order = np.arange(count) if order is None else np.asarray(order)
    if len(visit_order) != count or len(np.unique(visit_order)) != count:
        raise ValueError("order must be a permutation of all embedding rows.")

    sums = np.empty((count, dimension), dtype=np.float32)
    normalized_centroids = np.empty((count, dimension), dtype=np.float32)
    cluster_counts = np.zeros(count, dtype=np.int64)
    labels = np.empty(count, dtype=np.int64)
    cluster_count = 0

    for source_index in visit_order:
        vector = np.asarray(embeddings[source_index], dtype=np.float32)
        vector_norm = float(np.linalg.norm(vector))
        if vector_norm == 0:
            normalized_vector = vector
        else:
            normalized_vector = vector / vector_norm
        if cluster_count:
            similarities = normalized_centroids[:cluster_count] @ normalized_vector
            best = int(np.argmax(similarities))
            if float(similarities[best]) >= threshold:
                labels[source_index] = best
                sums[best] += vector
                cluster_counts[best] += 1
                centroid_norm = float(np.linalg.norm(sums[best]))
                normalized_centroids[best] = sums[best] / max(centroid_norm, 1e-12)
                continue
        label = cluster_count
        labels[source_index] = label
        sums[label] = vector
        normalized_centroids[label] = normalized_vector
        cluster_counts[label] = 1
        cluster_count += 1

    return labels, normalized_centroids[:cluster_count].copy(), cluster_counts[:cluster_count].copy()


def run_clustering(
    embeddings_path: Path,
    ids_path: Path,
    labels_path: Path,
    metadata_path: Path,
    threshold: float,
    order_mode: str,
    seed: int,
    limit: int | None = None,
) -> dict[str, Any]:
    embeddings = np.load(embeddings_path, mmap_mode="r")
    usable_count = min(len(embeddings), limit) if limit is not None else len(embeddings)
    matrix = embeddings[:usable_count]
    ids = load_ids(ids_path, limit=usable_count)
    if len(ids) != usable_count:
        raise ValueError(f"Embedding/ID mismatch: {usable_count} rows vs {len(ids)} IDs.")
    if order_mode == "source":
        order = np.arange(usable_count)
    elif order_mode == "shuffled":
        order = np.random.default_rng(seed).permutation(usable_count)
    else:
        raise ValueError("order_mode must be source or shuffled.")

    started = perf_counter()
    labels, centroids, counts = single_pass_cosine(matrix, threshold, order)
    elapsed = perf_counter() - started
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(labels_path, labels)
    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": "single_pass_running_mean_cosine",
        "threshold": threshold,
        "order_mode": order_mode,
        "seed": seed,
        "record_count": usable_count,
        "embedding_dimension": int(matrix.shape[1]),
        "cluster_count": int(len(counts)),
        "singleton_cluster_count": int(np.sum(counts == 1)),
        "min_cluster_size": int(counts.min()),
        "median_cluster_size": float(np.median(counts)),
        "max_cluster_size": int(counts.max()),
        "elapsed_seconds": round(elapsed, 3),
        "embeddings_path": str(embeddings_path.resolve()),
        "embeddings_sha256": sha256_file(embeddings_path),
        "ids_path": str(ids_path.resolve()),
        "ids_sha256": sha256_file(ids_path),
        "labels_path": str(labels_path.resolve()),
        "labels_sha256": sha256_file(labels_path),
        "first_sample_id": ids[0],
        "last_sample_id": ids[-1],
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata

