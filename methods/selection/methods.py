from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from abc import ABC, abstractmethod
from typing import Any


def budget_size(total: int, ratio: float | None, size: int | None) -> int:
    if (ratio is None) == (size is None):
        raise ValueError("Specify exactly one of ratio or size.")
    if ratio is not None:
        if not 0 < ratio <= 1:
            raise ValueError("ratio must be in (0, 1].")
        return total if ratio == 1 else max(1, int(total * ratio))
    assert size is not None
    if not 0 < size <= total:
        raise ValueError(f"size must be in [1, {total}].")
    return size


class Selector(ABC):
    name: str

    @abstractmethod
    def select(self, records: list[dict[str, Any]], budget: int, seed: int) -> tuple[list[int], dict[str, Any]]:
        """Return selected source indices and method-specific metadata."""


class FullSelector(Selector):
    name = "full"

    def select(self, records: list[dict[str, Any]], budget: int, seed: int) -> tuple[list[int], dict[str, Any]]:
        if budget != len(records):
            raise ValueError("full selection requires ratio=1 or size equal to the eligible dataset size.")
        return list(range(len(records))), {}


class RandomSelector(Selector):
    name = "random"

    def select(self, records: list[dict[str, Any]], budget: int, seed: int) -> tuple[list[int], dict[str, Any]]:
        if budget == len(records):
            return list(range(len(records))), {"identity_at_full_budget": True}
        selected = sorted(random.Random(seed).sample(range(len(records)), budget))
        return selected, {"identity_at_full_budget": False}


def normalized_exact_text(value: str) -> str:
    return " ".join(value.split())


def normalized_code_text(value: str) -> str:
    without_comments = re.sub(r"//.*?$|/\*.*?\*/|#.*?$", " ", value, flags=re.MULTILINE | re.DOTALL)
    return " ".join(without_comments.split())


class ExactDedupSelector(Selector):
    name = "exact_dedup"

    def __init__(self, mode: str = "pair"):
        if mode not in {"pair", "query", "code", "normalized_code"}:
            raise ValueError(f"Unsupported exact dedup mode: {mode}")
        self.mode = mode

    def fingerprint(self, record: dict[str, Any]) -> str:
        if self.mode == "pair":
            value = normalized_exact_text(record["query"]) + "\0" + normalized_exact_text(record["code"])
        elif self.mode == "query":
            value = normalized_exact_text(record["query"])
        elif self.mode == "normalized_code":
            value = normalized_code_text(record["code"])
        else:
            value = normalized_exact_text(record["code"])
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def select(self, records: list[dict[str, Any]], budget: int, seed: int) -> tuple[list[int], dict[str, Any]]:
        unique_indices: list[int] = []
        seen: set[str] = set()
        for index, record in enumerate(records):
            fingerprint = self.fingerprint(record)
            if fingerprint not in seen:
                unique_indices.append(index)
                seen.add(fingerprint)
        if budget > len(unique_indices):
            raise ValueError(
                f"Requested {budget} records but only {len(unique_indices)} remain after {self.mode} deduplication."
            )
        return unique_indices[:budget], {
            "mode": self.mode,
            "unique_count": len(unique_indices),
            "removed_count": len(records) - len(unique_indices),
            "ranking": "stable_source_order",
        }


class DedupRandomSelector(ExactDedupSelector):
    name = "dedup_random"

    def select(self, records: list[dict[str, Any]], budget: int, seed: int) -> tuple[list[int], dict[str, Any]]:
        seen: set[str] = set()
        unique_indices = []
        for index, record in enumerate(records):
            fingerprint = self.fingerprint(record)
            if fingerprint not in seen:
                unique_indices.append(index)
                seen.add(fingerprint)
        if budget > len(unique_indices):
            raise ValueError(f"Requested {budget} records but only {len(unique_indices)} remain after deduplication.")
        selected = sorted(random.Random(seed).sample(unique_indices, budget))
        metadata = {
            "mode": self.mode,
            "unique_count": len(unique_indices),
            "removed_count": len(records) - len(unique_indices),
            "ranking": "seeded_uniform_random_after_stable_dedup",
        }
        return selected, metadata


class ClusterStratifiedRandomSelector(Selector):
    name = "cluster_random"

    def __init__(self, labels):
        import numpy as np

        self.labels = np.asarray(labels)

    def select(self, records: list[dict[str, Any]], budget: int, seed: int) -> tuple[list[int], dict[str, Any]]:
        import numpy as np

        if len(self.labels) != len(records):
            raise ValueError(f"Cluster label mismatch: {len(self.labels)} labels vs {len(records)} records.")
        rng = np.random.default_rng(seed)
        cluster_ids, counts = np.unique(self.labels, return_counts=True)
        members = {int(cluster): np.flatnonzero(self.labels == cluster) for cluster in cluster_ids}
        selected: list[int] = []
        if budget < len(cluster_ids):
            probabilities = counts.astype(np.float64) / counts.sum()
            chosen_clusters = rng.choice(cluster_ids, size=budget, replace=False, p=probabilities)
            for cluster in chosen_clusters:
                selected.append(int(rng.choice(members[int(cluster)])))
            coverage_policy = "size_weighted_clusters_without_replacement"
        else:
            for cluster in cluster_ids:
                selected.append(int(rng.choice(members[int(cluster)])))
            selected_set = set(selected)
            remaining_pool = np.asarray([index for index in range(len(records)) if index not in selected_set])
            remaining_budget = budget - len(selected)
            if remaining_budget:
                selected.extend(int(index) for index in rng.choice(remaining_pool, size=remaining_budget, replace=False))
            coverage_policy = "one_per_cluster_then_uniform_remaining_records"
        return sorted(selected), {
            "cluster_count": int(len(cluster_ids)),
            "covered_cluster_count": int(len(np.unique(self.labels[selected]))),
            "coverage_policy": coverage_policy,
            "min_cluster_size": int(counts.min()),
            "max_cluster_size": int(counts.max()),
        }


class SemDedupRandomSelector(Selector):
    name = "semdedup_random"

    def __init__(self, labels, embeddings, similarity_threshold: float):
        import numpy as np

        if not -1 <= similarity_threshold <= 1:
            raise ValueError("semantic similarity threshold must be in [-1, 1].")
        self.labels = np.asarray(labels)
        self.embeddings = embeddings
        self.similarity_threshold = similarity_threshold

    def select(self, records: list[dict[str, Any]], budget: int, seed: int) -> tuple[list[int], dict[str, Any]]:
        import numpy as np

        if len(self.labels) != len(records) or len(self.embeddings) != len(records):
            raise ValueError("SemDeDup labels/embeddings are not aligned with records.")
        retained: list[int] = []
        removed = 0
        for cluster in np.unique(self.labels):
            members = np.flatnonzero(self.labels == cluster)
            matrix = np.asarray(self.embeddings[members], dtype=np.float32)
            matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
            similarities = matrix @ matrix.T
            retained_positions: list[int] = []
            for position, index in enumerate(members):
                if retained_positions:
                    if float(np.max(similarities[position, retained_positions])) >= self.similarity_threshold:
                        removed += 1
                        continue
                retained_positions.append(position)
                retained.append(int(index))
        if budget > len(retained):
            raise ValueError(
                f"Requested {budget} records but only {len(retained)} remain after semantic deduplication."
            )
        selected = sorted(random.Random(seed).sample(retained, budget))
        return selected, {
            "semantic_similarity_threshold": self.similarity_threshold,
            "retained_after_semantic_dedup": len(retained),
            "removed_as_semantic_duplicates": removed,
            "ranking": "seeded_uniform_random_after_cluster_local_semantic_dedup",
        }


class KCenterGreedySelector(Selector):
    name = "kcenter"

    def __init__(self, embeddings, device: str = "cpu"):
        self.embeddings = embeddings
        self.device = device

    def select(self, records: list[dict[str, Any]], budget: int, seed: int) -> tuple[list[int], dict[str, Any]]:
        import numpy as np
        import torch

        if len(self.embeddings) != len(records):
            raise ValueError("k-Center embeddings are not aligned with records.")
        matrix = torch.as_tensor(np.asarray(self.embeddings, dtype=np.float32).copy(), device=self.device)
        matrix = torch.nn.functional.normalize(matrix, p=2, dim=1)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        current = int(torch.randint(len(records), (1,), generator=generator).item())
        initial_index = current
        nearest_similarity = torch.full((len(records),), -float("inf"), device=self.device)
        selected: list[int] = []
        for _ in range(budget):
            selected.append(current)
            similarities = matrix @ matrix[current]
            nearest_similarity = torch.maximum(nearest_similarity, similarities)
            nearest_similarity[selected] = 1.0
            if len(selected) < budget:
                current = int(torch.argmin(nearest_similarity).item())
        covering_radius = float((1.0 - nearest_similarity).clamp(min=0).max().item())
        del matrix, nearest_similarity
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
        return sorted(selected), {
            "metric": "cosine_distance",
            "initialization": "seeded_uniform_single_center",
            "initial_index": initial_index,
            "covering_radius": covering_radius,
            "device": self.device,
        }


TEXT_TOKEN_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")


def dsir_tokens(record: dict[str, Any], view: str) -> list[str]:
    if view == "query":
        text = record["query"]
    elif view == "code":
        text = record["code"]
    elif view == "pair":
        text = record["query"] + "\n" + record["code"]
    else:
        raise ValueError("DSIR view must be one of: pair, query, code.")
    return [token.lower() for token in TEXT_TOKEN_PATTERN.findall(text)]


class DSIRSelector(Selector):
    name = "dsir"

    def __init__(self, target_records: list[dict[str, Any]], view: str = "pair", alpha: float = 0.1):
        if not target_records:
            raise ValueError("DSIR requires at least one target record.")
        if view not in {"pair", "query", "code"}:
            raise ValueError("DSIR view must be one of: pair, query, code.")
        if alpha <= 0:
            raise ValueError("DSIR alpha must be positive.")
        self.target_records = target_records
        self.view = view
        self.alpha = alpha

    def _distribution(self, records: list[dict[str, Any]]) -> tuple[Counter[str], int]:
        counts: Counter[str] = Counter()
        for record in records:
            counts.update(dsir_tokens(record, self.view))
        return counts, sum(counts.values())

    def select(self, records: list[dict[str, Any]], budget: int, seed: int) -> tuple[list[int], dict[str, Any]]:
        source_counts, source_total = self._distribution(records)
        target_counts, target_total = self._distribution(self.target_records)
        vocabulary = set(source_counts) | set(target_counts)
        vocab_size = len(vocabulary) or 1
        if source_total == 0 or target_total == 0:
            raise ValueError("DSIR cannot score empty-token source or target records.")

        scores: list[tuple[float, int]] = []
        for index, record in enumerate(records):
            tokens = dsir_tokens(record, self.view)
            if not tokens:
                score = -float("inf")
            else:
                total = 0.0
                for token in tokens:
                    p_target = (target_counts[token] + self.alpha) / (target_total + self.alpha * vocab_size)
                    p_source = (source_counts[token] + self.alpha) / (source_total + self.alpha * vocab_size)
                    total += math.log(p_target / p_source)
                score = total / len(tokens)
            scores.append((score, index))

        rng = random.Random(seed)
        scores.sort(key=lambda item: (-item[0], rng.random(), item[1]))
        selected = sorted(index for _, index in scores[:budget])
        finite_scores = [score for score, _ in scores if math.isfinite(score)]
        return selected, {
            "view": self.view,
            "alpha": self.alpha,
            "target_record_count": len(self.target_records),
            "source_token_count": source_total,
            "target_token_count": target_total,
            "vocabulary_size": vocab_size,
            "ranking": "descending_average_token_log_importance_ratio",
            "score_min": min(finite_scores) if finite_scores else None,
            "score_max": max(finite_scores) if finite_scores else None,
        }


CODE_TOKEN_PATTERN = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*|\d+(?:\.\d+)?|==|!=|<=|>=|&&|\|\||::|->|[^\s]")


def one_permutation_minhash(text: str, num_bins: int, shingle_size: int):
    import numpy as np

    tokens = CODE_TOKEN_PATTERN.findall(text)
    if len(tokens) < shingle_size:
        shingles = ["\x1f".join(tokens)] if tokens else [""]
    else:
        shingles = ["\x1f".join(tokens[index : index + shingle_size]) for index in range(len(tokens) - shingle_size + 1)]
    maximum = np.iinfo(np.uint64).max
    signature = np.full(num_bins, maximum, dtype=np.uint64)
    for shingle in set(shingles):
        value = int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "little")
        bin_index = value % num_bins
        reduced = value // num_bins
        if reduced < signature[bin_index]:
            signature[bin_index] = reduced
    nonempty = np.flatnonzero(signature != maximum)
    if len(nonempty) == 0:
        signature.fill(0)
    else:
        for empty in np.flatnonzero(signature == maximum):
            distances = (nonempty - empty) % num_bins
            source = int(nonempty[int(np.argmin(distances))])
            signature[empty] = signature[source] ^ np.uint64((source - empty) % num_bins)
    return signature


class MinHashDedupRandomSelector(Selector):
    name = "minhash_dedup_random"

    def __init__(self, similarity_threshold: float, num_perm: int, bands: int, shingle_size: int):
        if not 0 < similarity_threshold <= 1:
            raise ValueError("MinHash similarity threshold must be in (0, 1].")
        if num_perm <= 0 or bands <= 0 or num_perm % bands:
            raise ValueError("num_perm must be positive and divisible by bands.")
        if shingle_size <= 0:
            raise ValueError("shingle_size must be positive.")
        self.similarity_threshold = similarity_threshold
        self.num_perm = num_perm
        self.bands = bands
        self.shingle_size = shingle_size

    def select(self, records: list[dict[str, Any]], budget: int, seed: int) -> tuple[list[int], dict[str, Any]]:
        import numpy as np

        rows_per_band = self.num_perm // self.bands
        buckets: list[dict[bytes, list[int]]] = [dict() for _ in range(self.bands)]
        signatures: list[np.ndarray] = []
        retained: list[int] = []
        removed = 0
        candidate_comparisons = 0
        for index, record in enumerate(records):
            signature = one_permutation_minhash(record["code"], self.num_perm, self.shingle_size)
            candidates: set[int] = set()
            band_keys: list[bytes] = []
            for band in range(self.bands):
                start = band * rows_per_band
                key = signature[start : start + rows_per_band].tobytes()
                band_keys.append(key)
                candidates.update(buckets[band].get(key, []))
            duplicate = False
            for candidate in candidates:
                candidate_comparisons += 1
                estimated_similarity = float(np.mean(signature == signatures[candidate]))
                if estimated_similarity >= self.similarity_threshold:
                    duplicate = True
                    removed += 1
                    break
            signatures.append(signature)
            if duplicate:
                continue
            retained.append(index)
            for band, key in enumerate(band_keys):
                buckets[band].setdefault(key, []).append(index)
        if budget > len(retained):
            raise ValueError(f"Requested {budget} records but only {len(retained)} remain after MinHash deduplication.")
        selected = sorted(random.Random(seed).sample(retained, budget))
        return selected, {
            "sketch": "one_permutation_minhash_with_densification",
            "similarity_threshold": self.similarity_threshold,
            "num_perm": self.num_perm,
            "bands": self.bands,
            "rows_per_band": rows_per_band,
            "shingle_size": self.shingle_size,
            "retained_after_minhash": len(retained),
            "removed_as_near_duplicates": removed,
            "candidate_comparisons": candidate_comparisons,
            "ranking": "seeded_uniform_random_after_minhash_dedup",
        }


def make_selector(
    method: str,
    dedup_mode: str = "pair",
    labels=None,
    embeddings=None,
    semantic_threshold: float = 0.95,
    selector_device: str = "cpu",
    minhash_threshold: float = 0.8,
    minhash_num_perm: int = 64,
    minhash_bands: int = 16,
    minhash_shingle_size: int = 5,
    target_records: list[dict[str, Any]] | None = None,
    dsir_view: str = "pair",
    dsir_alpha: float = 0.1,
) -> Selector:
    if method == "full":
        return FullSelector()
    if method == "random":
        return RandomSelector()
    if method == "exact_dedup":
        return ExactDedupSelector(dedup_mode)
    if method == "dedup_random":
        return DedupRandomSelector(dedup_mode)
    if method == "cluster_random":
        if labels is None:
            raise ValueError("cluster_random requires a labels file.")
        return ClusterStratifiedRandomSelector(labels)
    if method == "semdedup_random":
        if labels is None or embeddings is None:
            raise ValueError("semdedup_random requires labels and embeddings files.")
        return SemDedupRandomSelector(labels, embeddings, semantic_threshold)
    if method == "kcenter":
        if embeddings is None:
            raise ValueError("kcenter requires an embeddings file.")
        return KCenterGreedySelector(embeddings, selector_device)
    if method == "dsir":
        if target_records is None:
            raise ValueError("dsir requires a target file.")
        return DSIRSelector(target_records, dsir_view, dsir_alpha)
    if method == "minhash_dedup_random":
        return MinHashDedupRandomSelector(
            minhash_threshold,
            minhash_num_perm,
            minhash_bands,
            minhash_shingle_size,
        )
    raise ValueError(f"Unknown selection method: {method}")
