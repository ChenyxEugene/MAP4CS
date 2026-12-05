from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from finetuning.encoding import apply_text_template, pool_hidden_state


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _text_for_view(
    record: dict[str, Any],
    view: str,
    separator: str,
    query_template: str = "{text}",
    code_template: str = "{text}",
) -> str:
    if view == "query":
        return apply_text_template(record["query"], query_template)
    if view == "code":
        return apply_text_template(record["code"], code_template)
    if view == "pair":
        return (
            apply_text_template(record["query"], query_template)
            + separator
            + apply_text_template(record["code"], code_template)
        )
    raise ValueError(f"Unknown embedding view: {view}")


def encode_canonical(
    input_path: Path,
    output_path: Path,
    ids_path: Path,
    metadata_path: Path,
    model_path: Path,
    model_name: str,
    view: str,
    pooling: str,
    batch_size: int,
    max_length: int,
    device: str,
    normalize: bool,
    trust_remote_code: bool,
    query_template: str = "{text}",
    code_template: str = "{text}",
    padding_side: str = "right",
    limit: int | None = None,
    separator: str = "\n<CODE>\n",
) -> dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    from methods.selection.io import iter_canonical_jsonl

    if batch_size <= 0 or max_length <= 0:
        raise ValueError("batch_size and max_length must be positive.")
    if padding_side not in {"left", "right"}:
        raise ValueError("padding_side must be left or right.")
    records = []
    for index, record in enumerate(iter_canonical_jsonl(input_path)):
        if limit is not None and index >= limit:
            break
        if not record["query"].strip() or not record["code"].strip():
            raise ValueError(f"Invalid empty query/code for sample {record['sample_id']}; clean before embedding.")
        records.append(record)
    if not records:
        raise ValueError("No records to encode.")

    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=trust_remote_code
    )
    tokenizer.padding_side = padding_side
    model = AutoModel.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=trust_remote_code
    ).to(device)
    model.eval()
    hidden_size = int(getattr(model.config, "hidden_size"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ids_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(records), hidden_size),
    )

    with ids_path.open("w", encoding="utf-8") as ids_handle:
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            texts = [
                _text_for_view(record, view, separator, query_template, code_template)
                for record in batch
            ]
            encoded = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            with torch.inference_mode():
                output = model(**encoded)
                embeddings = pool_hidden_state(output.last_hidden_state, encoded["attention_mask"], pooling)
                if normalize:
                    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            matrix[start : start + len(batch)] = embeddings.float().cpu().numpy()
            for record in batch:
                ids_handle.write(json.dumps({"sample_id": record["sample_id"]}, ensure_ascii=False) + "\n")
    matrix.flush()

    elapsed = perf_counter() - started
    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path.resolve()),
        "input_sha256": _sha256(input_path),
        "model_name": model_name,
        "model_path": str(model_path.resolve()),
        "view": view,
        "separator": separator if view == "pair" else None,
        "pooling": pooling,
        "query_template": query_template,
        "code_template": code_template,
        "padding_side": padding_side,
        "normalize": normalize,
        "batch_size": batch_size,
        "max_length": max_length,
        "device": device,
        "record_count": len(records),
        "embedding_dimension": hidden_size,
        "dtype": "float32",
        "output_path": str(output_path.resolve()),
        "output_sha256": _sha256(output_path),
        "ids_path": str(ids_path.resolve()),
        "ids_sha256": _sha256(ids_path),
        "elapsed_seconds": round(elapsed, 3),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata
