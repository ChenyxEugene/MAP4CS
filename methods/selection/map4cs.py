from __future__ import annotations

import json
import resource
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from .io import iter_canonical_jsonl, sha256_file, write_jsonl
from .methods import budget_size


DEFAULT_WEIGHTS = {
    "semantic": 1.0 / 3.0,
    "density": 1.0 / 6.0,
    "diversity": 1.0 / 6.0,
    "structure": 1.0 / 3.0,
}


def _read_ids(path: Path) -> list[str]:
    return [json.loads(line)["sample_id"] for line in path.open("r", encoding="utf-8") if line.strip()]


def _normalize_rows(matrix):
    import numpy as np

    values = np.asarray(matrix, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def _minmax(values):
    import numpy as np

    values = np.asarray(values, dtype=np.float32)
    minimum = float(values.min())
    maximum = float(values.max())
    if maximum - minimum <= 1e-12:
        return np.zeros_like(values), minimum, maximum
    return (values - minimum) / (maximum - minimum), minimum, maximum


def _percentile(values, valid=None):
    """Tie-aware percentile ranks in [0, 1]; invalid rows are returned as zero."""
    import numpy as np

    values = np.asarray(values, dtype=np.float32)
    mask = np.isfinite(values) if valid is None else (np.asarray(valid, dtype=bool) & np.isfinite(values))
    output = np.zeros(len(values), dtype=np.float32)
    indices = np.flatnonzero(mask)
    if not len(indices):
        raise ValueError("Cannot percentile-normalize a component with no valid values.")
    if len(indices) == 1:
        output[indices] = 0.5
        return output
    ordered = indices[np.argsort(values[indices], kind="mergesort")]
    start = 0
    while start < len(ordered):
        stop = start + 1
        while stop < len(ordered) and values[ordered[stop]] == values[ordered[start]]:
            stop += 1
        average_rank = 0.5 * (start + stop - 1)
        output[ordered[start:stop]] = average_rank / (len(ordered) - 1)
        start = stop
    return output


def _normalize_component(values, method: str, valid):
    import numpy as np

    values = np.asarray(values, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(values)
    if not valid.any():
        raise ValueError("MAP4CS component has no valid rows.")
    normalized = np.zeros(len(values), dtype=np.float32)
    if method == "minmax":
        minimum = float(values[valid].min())
        maximum = float(values[valid].max())
        if maximum - minimum > 1e-12:
            normalized[valid] = (values[valid] - minimum) / (maximum - minimum)
    elif method == "percentile":
        minimum = float(values[valid].min())
        maximum = float(values[valid].max())
        normalized = _percentile(values, valid)
    else:
        raise ValueError("normalization must be minmax or percentile.")
    return normalized, {
        "raw_min": minimum,
        "raw_max": maximum,
        "raw_mean": float(values[valid].mean()),
        "raw_std": float(values[valid].std()),
        "normalized_mean": float(normalized[valid].mean()),
        "normalized_std": float(normalized[valid].std()),
        "valid_count": int(valid.sum()),
        "missing_count": int((~valid).sum()),
    }


def compute_map4cs_components(
    code_embeddings,
    query_embeddings,
    structure_features,
    labels,
    *,
    semantic_mode: str = "paired_cosine",
    margin_target_quantile: float = 0.6,
    confidence_floor_quantile: float = 0.1,
    singleton_policy: str = "legacy_zero",
    structure_permutation_seed: int | None = None,
    return_diagnostics: bool = False,
):
    """Compute corrected MAP4CS components; all returned scores are higher-is-better."""
    import numpy as np

    labels = np.asarray(labels)
    count = len(labels)
    if any(len(values) != count for values in (code_embeddings, query_embeddings, structure_features)):
        raise ValueError("MAP4CS feature arrays and cluster labels must have identical row counts.")

    if semantic_mode not in {"paired_cosine", "cluster_margin_band"}:
        raise ValueError("semantic_mode must be paired_cosine or cluster_margin_band.")
    if singleton_policy not in {"legacy_zero", "missing_reweight"}:
        raise ValueError("singleton_policy must be legacy_zero or missing_reweight.")
    if not 0 <= margin_target_quantile <= 1 or not 0 <= confidence_floor_quantile < 1:
        raise ValueError("MAP4CS semantic quantiles must be in [0, 1], with confidence floor < 1.")

    paired_cosine = np.empty(count, dtype=np.float32)
    chunk_size = 8192
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        code = _normalize_rows(code_embeddings[start:stop])
        query = _normalize_rows(query_embeddings[start:stop])
        paired_cosine[start:stop] = np.einsum("ij,ij->i", code, query)

    density = np.empty(count, dtype=np.float32)
    diversity = np.zeros(count, dtype=np.float32)
    structure = np.empty(count, dtype=np.float32)
    cluster_margin = paired_cosine.copy()
    availability = {
        "semantic": np.ones(count, dtype=bool),
        "density": np.ones(count, dtype=bool),
        "diversity": np.ones(count, dtype=bool),
        "structure": np.ones(count, dtype=bool),
    }
    if structure_permutation_seed is not None:
        permutation = np.random.default_rng(structure_permutation_seed).permutation(count)
        structure_features = np.asarray(structure_features)[permutation]
    cluster_sizes: list[int] = []
    for cluster in np.unique(labels):
        members = np.flatnonzero(labels == cluster)
        cluster_sizes.append(len(members))
        code = _normalize_rows(code_embeddings[members])
        centroid = code.mean(axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
        density[members] = code @ centroid

        if len(members) > 1:
            nearest = np.full(len(members), -np.inf, dtype=np.float32)
            if semantic_mode == "cluster_margin_band":
                nearest_negative = np.full(len(members), -np.inf, dtype=np.float32)
                query = _normalize_rows(query_embeddings[members])
            for start in range(0, len(members), 1024):
                stop = min(start + 1024, len(members))
                similarities = code[start:stop] @ code.T
                row_indices = np.arange(stop - start)
                similarities[row_indices, np.arange(start, stop)] = -np.inf
                nearest[start:stop] = similarities.max(axis=1)
                if semantic_mode == "cluster_margin_band":
                    query_code = query[start:stop] @ code.T
                    query_code[row_indices, np.arange(start, stop)] = -np.inf
                    nearest_negative[start:stop] = query_code.max(axis=1)
            diversity[members] = 1.0 - nearest
            if semantic_mode == "cluster_margin_band":
                cluster_margin[members] = paired_cosine[members] - nearest_negative
        elif singleton_policy == "missing_reweight":
            for name in ("density", "diversity", "structure"):
                availability[name][members] = False

        ast = _normalize_rows(structure_features[members])
        ast_centroid = ast.mean(axis=0)
        ast_centroid /= max(float(np.linalg.norm(ast_centroid)), 1e-12)
        structure[members] = 1.0 - (ast @ ast_centroid)

    if singleton_policy == "missing_reweight":
        for name, values in (("density", density), ("diversity", diversity), ("structure", structure)):
            values[~availability[name]] = np.nan

    semantic = paired_cosine.copy()
    confident = np.ones(count, dtype=bool)
    if semantic_mode == "cluster_margin_band":
        confidence_rank = _percentile(paired_cosine)
        confident = confidence_rank >= confidence_floor_quantile
        margin_rank = _percentile(cluster_margin)
        scale = max(margin_target_quantile, 1.0 - margin_target_quantile, 1e-12)
        semantic = 1.0 - np.abs(margin_rank - margin_target_quantile) / scale
        semantic = np.clip(semantic, 0.0, 1.0).astype(np.float32)
        semantic[~confident] = 0.0

    components = {
        "semantic": semantic,
        "density": density,
        "diversity": diversity,
        "structure": structure,
    }
    if not return_diagnostics:
        return components, cluster_sizes
    diagnostics = {
        "paired_cosine": paired_cosine,
        "cluster_margin": cluster_margin,
        "semantic_confident": confident,
        "availability": availability,
    }
    return components, cluster_sizes, diagnostics


def _cluster_quota_selection(weighted, labels, budget: int, seed: int, quota_power: float, fallback_ratio: float):
    """Select one best member per sampled cluster, then add an optional uniform fallback."""
    import numpy as np

    if quota_power < 0:
        raise ValueError("quota_power must be non-negative.")
    if not 0 <= fallback_ratio < 1:
        raise ValueError("random_fallback_ratio must be in [0, 1).")
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    cluster_ids, counts = np.unique(labels, return_counts=True)
    fallback_budget = min(budget, int(round(budget * fallback_ratio)))
    core_budget = budget - fallback_budget
    selected: list[int] = []

    first_pass = min(core_budget, len(cluster_ids))
    if first_pass:
        probabilities = counts.astype(np.float64) ** quota_power
        probabilities /= probabilities.sum()
        chosen = rng.choice(cluster_ids, size=first_pass, replace=False, p=probabilities)
        for cluster in chosen:
            members = np.flatnonzero(labels == cluster)
            order = np.lexsort((members, -weighted[members]))
            selected.append(int(members[order[0]]))

    if core_budget > len(selected):
        selected_set = set(selected)
        candidates = np.asarray([index for index in range(len(labels)) if index not in selected_set])
        order = np.lexsort((candidates, -weighted[candidates]))
        selected.extend(int(index) for index in candidates[order[: core_budget - len(selected)]])

    selected_set = set(selected)
    if fallback_budget:
        candidates = np.asarray([index for index in range(len(labels)) if index not in selected_set])
        selected.extend(int(index) for index in rng.choice(candidates, size=fallback_budget, replace=False))
    return np.asarray(selected, dtype=np.int64)


def run_map4cs_selection(
    input_path: Path,
    output_path: Path,
    manifest_path: Path,
    scores_path: Path,
    labels_path: Path,
    code_embeddings_path: Path,
    query_embeddings_path: Path,
    structure_features_path: Path,
    code_ids_path: Path,
    query_ids_path: Path,
    structure_ids_path: Path,
    ratio: float | None,
    size: int | None,
    disabled_components: set[str] | None = None,
    weights: dict[str, float] | None = None,
    normalization: str = "minmax",
    singleton_policy: str = "legacy_zero",
    semantic_mode: str = "paired_cosine",
    margin_target_quantile: float = 0.6,
    confidence_floor_quantile: float = 0.1,
    selection_strategy: str = "global_topk",
    selection_seed: int = 42,
    quota_power: float = 0.5,
    random_fallback_ratio: float = 0.0,
    structure_permutation_seed: int | None = None,
) -> dict[str, Any]:
    import numpy as np

    started = perf_counter()
    records = list(iter_canonical_jsonl(input_path))
    if not records:
        raise ValueError("No canonical records available for MAP4CS selection.")
    if any(not record["query"].strip() or not record["code"].strip() for record in records):
        raise ValueError("MAP4CS input contains empty query/code records.")
    record_ids = [record["sample_id"] for record in records]
    id_paths = {
        "code": code_ids_path,
        "query": query_ids_path,
        "structure": structure_ids_path,
    }
    for name, path in id_paths.items():
        if _read_ids(path) != record_ids:
            raise ValueError(f"{name} feature IDs are not exactly aligned with canonical input.")

    labels = np.load(labels_path, mmap_mode="r")
    code_embeddings = np.load(code_embeddings_path, mmap_mode="r")
    query_embeddings = np.load(query_embeddings_path, mmap_mode="r")
    structure_features = np.load(structure_features_path, mmap_mode="r")
    if any(len(values) != len(records) for values in (labels, code_embeddings, query_embeddings, structure_features)):
        raise ValueError("MAP4CS feature row count does not match canonical input.")

    components, cluster_sizes, diagnostics = compute_map4cs_components(
        code_embeddings, query_embeddings, structure_features, labels,
        semantic_mode=semantic_mode,
        margin_target_quantile=margin_target_quantile,
        confidence_floor_quantile=confidence_floor_quantile,
        singleton_policy=singleton_policy,
        structure_permutation_seed=structure_permutation_seed,
        return_diagnostics=True,
    )
    normalized: dict[str, Any] = {}
    component_stats: dict[str, Any] = {}
    for name, values in components.items():
        normalized[name], component_stats[name] = _normalize_component(
            values, normalization, diagnostics["availability"][name]
        )

    disabled = disabled_components or set()
    unknown = disabled - DEFAULT_WEIGHTS.keys()
    if unknown:
        raise ValueError(f"Unknown disabled MAP4CS components: {sorted(unknown)}")
    requested_weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
    if set(requested_weights) != set(DEFAULT_WEIGHTS) or any(value < 0 for value in requested_weights.values()):
        raise ValueError("MAP4CS weights must contain four non-negative component weights.")
    active_total = sum(value for name, value in requested_weights.items() if name not in disabled)
    if active_total <= 0:
        raise ValueError("At least one positive-weight MAP4CS component must remain active.")
    effective_weights = {
        name: (0.0 if name in disabled else value / active_total)
        for name, value in requested_weights.items()
    }
    weighted_numerator = np.zeros(len(records), dtype=np.float32)
    weighted_denominator = np.zeros(len(records), dtype=np.float32)
    for name, weight in effective_weights.items():
        available = diagnostics["availability"][name]
        weighted_numerator += normalized[name] * weight * available
        weighted_denominator += weight * available
    weighted = np.divide(
        weighted_numerator,
        weighted_denominator,
        out=np.full(len(records), -np.inf, dtype=np.float32),
        where=weighted_denominator > 0,
    )

    budget = budget_size(len(records), ratio, size)
    source_indices = np.arange(len(records))
    ranked = np.lexsort((source_indices, -weighted))
    if selection_strategy == "global_topk":
        if random_fallback_ratio:
            raise ValueError("random_fallback_ratio is only supported with cluster_quota.")
        selected_ranked = ranked[:budget]
    elif selection_strategy == "cluster_quota":
        selected_ranked = _cluster_quota_selection(
            weighted, labels, budget, selection_seed, quota_power, random_fallback_ratio
        )
    else:
        raise ValueError("selection_strategy must be global_topk or cluster_quota.")
    selected_source_order = np.sort(selected_ranked)
    write_jsonl([records[int(index)] for index in selected_source_order], output_path)

    score_dtype = [("source_index", "<i8"), ("cluster_label", "<i8")]
    score_dtype += [("paired_cosine", "<f4"), ("cluster_margin", "<f4"), ("semantic_confident", "?")]
    score_dtype += [(name, "<f4") for name in components]
    score_dtype += [(f"normalized_{name}", "<f4") for name in components]
    score_dtype += [("weighted_score", "<f4"), ("selected", "?")]
    score_table = np.empty(len(records), dtype=score_dtype)
    score_table["source_index"] = source_indices
    score_table["cluster_label"] = labels
    score_table["paired_cosine"] = diagnostics["paired_cosine"]
    score_table["cluster_margin"] = diagnostics["cluster_margin"]
    score_table["semantic_confident"] = diagnostics["semantic_confident"]
    for name in components:
        score_table[name] = components[name]
        score_table[f"normalized_{name}"] = normalized[name]
    score_table["weighted_score"] = weighted
    score_table["selected"] = False
    score_table["selected"][selected_ranked] = True
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(scores_path, score_table)

    file_paths = {
        "input": input_path,
        "labels": labels_path,
        "code_embeddings": code_embeddings_path,
        "query_embeddings": query_embeddings_path,
        "structure_features": structure_features_path,
        "code_ids": code_ids_path,
        "query_ids": query_ids_path,
        "structure_ids": structure_ids_path,
        "output": output_path,
        "scores": scores_path,
    }
    legacy_profile = (
        normalization == "minmax"
        and singleton_policy == "legacy_zero"
        and semantic_mode == "paired_cosine"
        and selection_strategy == "global_topk"
        and random_fallback_ratio == 0
        and structure_permutation_seed is None
    )
    unique_labels, unique_counts = np.unique(labels, return_counts=True)
    singleton_labels = unique_labels[unique_counts == 1]
    manifest = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": "map4cs_corrected" if legacy_profile else "map4cs_v2",
        "configuration_profile": "legacy_compatible" if legacy_profile else "v2_explicit",
        "method_definition": {
            "semantic": semantic_mode,
            "hard_negative_scope": "same_code_embedding_cluster_only",
            "density": "cosine(code_embedding, cluster_centroid)",
            "diversity": "one_minus_max_cosine_to_another_code_in_cluster",
            "structure": "one_minus_cosine(ast_feature, cluster_ast_centroid)",
            "normalization": normalization,
            "singleton_policy": singleton_policy,
            "ranking": selection_strategy,
        },
        "requested_weights": requested_weights,
        "disabled_components": sorted(disabled),
        "effective_weights": effective_weights,
        "selection_seed": selection_seed,
        "selection_strategy": selection_strategy,
        "quota_power": quota_power,
        "random_fallback_ratio": random_fallback_ratio,
        "margin_target_quantile": margin_target_quantile,
        "confidence_floor_quantile": confidence_floor_quantile,
        "structure_permutation_seed": structure_permutation_seed,
        "component_statistics": component_stats,
        "cluster_statistics": {
            "count": len(cluster_sizes),
            "singleton_count": sum(size == 1 for size in cluster_sizes),
            "min_size": min(cluster_sizes),
            "max_size": max(cluster_sizes),
            "selected_cluster_count": int(len(np.unique(labels[selected_ranked]))),
            "selected_singleton_count": int(np.isin(labels[selected_ranked], singleton_labels).sum()),
        },
        "requested_ratio": ratio,
        "requested_size": size,
        "budget": budget,
        "source_record_count": len(records),
        "selected_record_count": budget,
        "alignment_verified": True,
        "artifacts": {
            name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for name, path in file_paths.items()
        },
        "selected_sample_ids_ranked": [records[int(index)]["sample_id"] for index in selected_ranked],
        "elapsed_seconds": round(perf_counter() - started, 3),
        "records_per_second": round(len(records) / max(perf_counter() - started, 1e-12), 3),
        "peak_cpu_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
