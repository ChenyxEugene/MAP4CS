from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any


def node_type_bin(node_type: str, dimensions: int) -> int:
    value = int.from_bytes(hashlib.blake2b(node_type.encode("utf-8"), digest_size=8).digest(), "little")
    return value % dimensions


def hashed_node_type_features(root_node, dimensions: int):
    import numpy as np

    vector = np.zeros(dimensions, dtype=np.float32)
    stack = [root_node]
    while stack:
        node = stack.pop()
        vector[node_type_bin(node.type, dimensions)] += 1.0
        stack.extend(node.children)
    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm
    return vector


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def extract_structure_features(
    input_path: Path,
    output_path: Path,
    ids_path: Path,
    metadata_path: Path,
    language_library: Path,
    language: str,
    dimensions: int,
    limit: int | None = None,
) -> dict[str, Any]:
    import numpy as np
    from tree_sitter import Language, Parser

    from methods.selection.io import iter_canonical_jsonl

    if dimensions <= 0:
        raise ValueError("dimensions must be positive.")
    records = []
    for index, record in enumerate(iter_canonical_jsonl(input_path)):
        if limit is not None and index >= limit:
            break
        records.append(record)
    if not records:
        raise ValueError("No canonical records for structure extraction.")

    tree_language = Language(str(language_library), language)
    parser = Parser()
    parser.set_language(tree_language)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ids_path.parent.mkdir(parents=True, exist_ok=True)
    features = np.lib.format.open_memmap(
        output_path, mode="w+", dtype=np.float32, shape=(len(records), dimensions)
    )
    parse_status: Counter[str] = Counter()
    started = perf_counter()
    with ids_path.open("w", encoding="utf-8") as ids_handle:
        for index, record in enumerate(records):
            tree = parser.parse(record["code"].encode("utf-8"))
            root = tree.root_node
            features[index] = hashed_node_type_features(root, dimensions)
            parse_status["has_error" if root.has_error else "ok"] += 1
            ids_handle.write(json.dumps({"sample_id": record["sample_id"]}, ensure_ascii=False) + "\n")
    features.flush()
    elapsed = perf_counter() - started
    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "representation": "l2_normalized_hashed_ast_node_type_counts",
        "language": language,
        "dimensions": dimensions,
        "record_count": len(records),
        "parse_status": dict(parse_status),
        "input_path": str(input_path.resolve()),
        "input_sha256": _sha256(input_path),
        "language_library": str(language_library.resolve()),
        "language_library_sha256": _sha256(language_library),
        "output_path": str(output_path.resolve()),
        "output_sha256": _sha256(output_path),
        "ids_path": str(ids_path.resolve()),
        "ids_sha256": _sha256(ids_path),
        "elapsed_seconds": round(elapsed, 3),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata

