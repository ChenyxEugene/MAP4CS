from __future__ import annotations

import json
import math
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from finetuning.encoding import apply_text_template, pool_hidden_state
from methods.selection.io import iter_canonical_jsonl, sha256_file


def amp_step_was_skipped(amp_enabled: bool, scale_before: float, scale_after: float) -> bool:
    """GradScaler lowers its scale when inf/NaN gradients make it skip optimizer.step()."""
    return bool(amp_enabled and scale_after < scale_before)


def compute_training_steps(record_count: int, batch_size: int, protocol: str, epochs: int, max_steps: int | None) -> int:
    if record_count < 2 or batch_size < 2 or batch_size > record_count:
        raise ValueError(
            "Training requires at least two records and 2 <= batch_size <= record_count for in-batch negatives."
        )
    if protocol == "equal_epoch":
        if epochs <= 0:
            raise ValueError("epochs must be positive for equal_epoch.")
        return (record_count // batch_size) * epochs
    if protocol == "equal_steps":
        if max_steps is None or max_steps <= 0:
            raise ValueError("max_steps must be positive for equal_steps.")
        return max_steps
    raise ValueError("protocol must be equal_epoch or equal_steps.")


def _validate_selection(input_path: Path, selection_manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(selection_manifest_path.read_text(encoding="utf-8"))
    expected_hash = manifest.get("output_sha256") or manifest.get("artifacts", {}).get("output", {}).get("sha256")
    if not expected_hash:
        raise ValueError("Selection manifest does not contain an output SHA-256.")
    actual_hash = sha256_file(input_path)
    if actual_hash != expected_hash:
        raise ValueError("Training input SHA-256 does not match the selection manifest output.")
    return manifest


def train_retriever(
    input_path: Path,
    selection_manifest_path: Path,
    output_dir: Path,
    metadata_path: Path,
    model_path: Path,
    model_name: str,
    protocol: str,
    epochs: int,
    max_steps: int | None,
    batch_size: int,
    max_length: int,
    learning_rate: float,
    warmup_ratio: float,
    temperature: float,
    seed: int,
    device: str,
    trust_remote_code: bool,
    pooling: str = "mean",
    query_template: str = "{text}",
    code_template: str = "{text}",
    padding_side: str = "right",
    limit: int | None = None,
    use_amp: bool = True,
    shuffle: bool = True,
) -> dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    if not 0 <= warmup_ratio < 1 or temperature <= 0 or learning_rate <= 0 or max_length <= 0:
        raise ValueError("Invalid optimizer, warmup, temperature, or sequence-length setting.")
    selection_manifest = _validate_selection(input_path, selection_manifest_path)
    records = []
    for index, record in enumerate(iter_canonical_jsonl(input_path)):
        if limit is not None and index >= limit:
            break
        if record["task_type"] != "natural_language_to_code":
            raise ValueError(f"Unsupported training task type: {record['task_type']}")
        if not record["query"].strip() or not record["code"].strip():
            raise ValueError(f"Empty query/code in training sample {record['sample_id']}.")
        records.append(record)
    total_steps = compute_training_steps(len(records), batch_size, protocol, epochs, max_steps)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch_device = torch.device(device)
    if torch_device.type == "cuda":
        torch.cuda.set_device(
            torch_device.index if torch_device.index is not None else torch.cuda.current_device()
        )
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    if padding_side not in {"left", "right"}:
        raise ValueError("padding_side must be left or right.")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=trust_remote_code
    )
    tokenizer.padding_side = padding_side
    model = AutoModel.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=trust_remote_code
    ).to(torch_device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    amp_enabled = bool(use_amp and torch_device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    rng = np.random.default_rng(seed)
    checkpoint_dir = output_dir.parent / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "latest.pt"
    progress_path = output_dir.parent / "training_progress.json"
    contract = {
        "input_sha256": sha256_file(input_path), "model_name": model_name,
        "base_model_path": str(model_path.resolve()), "protocol": protocol,
        "epochs": epochs, "max_steps": max_steps, "batch_size": batch_size,
        "max_length": max_length, "learning_rate": learning_rate,
        "warmup_ratio": warmup_ratio, "temperature": temperature, "seed": seed,
        "pooling": pooling, "padding_side": padding_side,
        "query_template": query_template, "code_template": code_template,
        "limit": limit, "use_amp": use_amp, "shuffle": shuffle,
        "training_source_sha256": sha256_file(Path(__file__)),
    }
    epoch = 0
    updates = 0
    attempted_batches = 0
    amp_skipped_steps = 0
    processed_pairs = 0
    processed_tokens = 0
    losses: list[float] = []
    next_start = 0
    indices = None
    elapsed_before_resume = 0.0
    resumed = False
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if saved["contract"] != contract:
            raise ValueError("Checkpoint contract differs from the frozen training configuration.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        rng.bit_generator.state = saved["rng"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if torch_device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        epoch, next_start = saved["epoch"], saved["next_start"]
        indices = saved["indices"]
        updates, attempted_batches = saved["updates"], saved["attempted_batches"]
        amp_skipped_steps = saved["amp_skipped_steps"]
        processed_pairs, processed_tokens = saved["processed_pairs"], saved["processed_tokens"]
        losses = saved["losses"]
        elapsed_before_resume = saved["elapsed_seconds"]
        resumed = True
        del saved
    started = perf_counter()
    last_checkpoint = started
    last_progress = 0.0

    def elapsed_total():
        return elapsed_before_resume + perf_counter() - started

    def save_progress():
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "protocol": protocol, "epochs_requested": epochs, "epochs_completed": epoch,
            "current_epoch": epoch + 1 if epoch < epochs else None,
            "next_batch_start": next_start, "attempted_batches": attempted_batches,
            "planned_batches": total_steps, "optimizer_updates": updates,
            "amp_skipped_steps": amp_skipped_steps, "elapsed_seconds": elapsed_total(),
            "last_successful_loss": losses[-1] if losses else None,
            "resumed": resumed, "checkpoint": str(checkpoint_path),
        }
        temporary = progress_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        temporary.replace(progress_path)
        print(json.dumps(payload), flush=True)

    def save_checkpoint():
        temporary = checkpoint_path.with_suffix(".tmp")
        saved = {
            "schema_version": 1, "contract": contract, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "rng": rng.bit_generator.state,
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch_device.type == "cuda" else None,
            "epoch": epoch, "next_start": next_start, "indices": indices,
            "updates": updates, "attempted_batches": attempted_batches,
            "amp_skipped_steps": amp_skipped_steps, "processed_pairs": processed_pairs,
            "processed_tokens": processed_tokens, "losses": losses,
            "elapsed_seconds": elapsed_total(),
        }
        with temporary.open("wb") as handle:
            torch.save(saved, handle)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(checkpoint_path)

    save_progress()
    # equal_epoch bounds DATA traversals, independently of GradScaler skip decisions.
    while (epoch < epochs if protocol == "equal_epoch" else updates < total_steps):
        if indices is None:
            indices = rng.permutation(len(records)) if shuffle else np.arange(len(records))
        for start in range(next_start, len(records) - batch_size + 1, batch_size):
            if protocol == "equal_steps" and updates >= total_steps:
                break
            batch = [records[int(index)] for index in indices[start:start + batch_size]]
            queries = tokenizer(
                [apply_text_template(record["query"], query_template) for record in batch],
                padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            ).to(device)
            codes = tokenizer(
                [apply_text_template(record["code"], code_template) for record in batch],
                padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            ).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                query_embeddings = torch.nn.functional.normalize(
                    pool_hidden_state(model(**queries).last_hidden_state, queries["attention_mask"], pooling),
                    p=2, dim=1
                )
                code_embeddings = torch.nn.functional.normalize(
                    pool_hidden_state(model(**codes).last_hidden_state, codes["attention_mask"], pooling),
                    p=2, dim=1
                )
                logits = (query_embeddings @ code_embeddings.T) / temperature
                labels = torch.arange(batch_size, device=device)
                loss = torch.nn.functional.cross_entropy(logits, labels)
            scaler.scale(loss).backward()
            scale_before = float(scaler.get_scale())
            scaler.step(optimizer)
            scaler.update()
            attempted_batches += 1
            next_start = start + batch_size
            if amp_step_was_skipped(amp_enabled, scale_before, float(scaler.get_scale())):
                amp_skipped_steps += 1
            else:
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Non-finite training loss.")
                scheduler.step()
                updates += 1
                processed_pairs += batch_size
                processed_tokens += int(queries["attention_mask"].sum() + codes["attention_mask"].sum())
                losses.append(float(loss.detach().cpu()))
            if attempted_batches == 1 or perf_counter() - last_progress >= 30:
                save_progress()
                last_progress = perf_counter()
            if perf_counter() - last_checkpoint >= 1800:
                save_checkpoint()
                last_checkpoint = perf_counter()
        epoch += 1
        next_start = 0
        indices = None
        save_checkpoint()
        last_checkpoint = perf_counter()
        save_progress()

    if not updates:
        raise RuntimeError("No optimizer updates succeeded; refuse to mark training complete.")
    if protocol == "equal_epoch":
        assert epoch == epochs and attempted_batches == total_steps
    elapsed = elapsed_total()
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": "shared_dual_encoder_mnrl",
        "model_name": model_name,
        "base_model_path": str(model_path.resolve()),
        "pooling": pooling,
        "query_template": query_template,
        "code_template": code_template,
        "padding_side": padding_side,
        "normalize_embeddings": True,
        "loss": "multiple_negatives_ranking_cross_entropy",
        "temperature": temperature,
        "protocol": protocol,
        "epochs_requested": epochs,
        "epochs_traversed": epoch,
        "epoch_semantics": "data_passes_drop_last; AMP-skipped batches do not add epochs",
        "training_contract": contract,
        "resumed_from_checkpoint": resumed,
        "latest_checkpoint": str(checkpoint_path),
        "drop_last": True,
        "planned_batches": total_steps,
        "attempted_pairs": attempted_batches * batch_size,
        "max_steps_requested": max_steps,
        "optimizer_updates": updates,
        "attempted_batches": attempted_batches,
        "amp_skipped_steps": amp_skipped_steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "warmup_ratio": warmup_ratio,
        "warmup_steps": warmup_steps,
        "max_length": max_length,
        "seed": seed,
        "shuffle": shuffle,
        "device": device,
        "amp": amp_enabled,
        "source_record_count": int(selection_manifest.get("selected_record_count", len(records))),
        "training_record_count": len(records),
        "smoke_limit": limit,
        "processed_pairs": processed_pairs,
        "processed_tokens": processed_tokens,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_mean": sum(losses) / len(losses),
        "elapsed_seconds": round(elapsed, 3),
        "updates_per_second": round(updates / elapsed, 4),
        "peak_cuda_memory_bytes": (
            int(torch.cuda.max_memory_allocated())
            if torch_device.type == "cuda" else None
        ),
        "input_path": str(input_path.resolve()),
        "input_sha256": sha256_file(input_path),
        "selection_manifest_path": str(selection_manifest_path.resolve()),
        "selection_manifest_sha256": sha256_file(selection_manifest_path),
        "selection_method": selection_manifest.get("method"),
        "output_dir": str(output_dir.resolve()),
        "model_config_sha256": sha256_file(output_dir / "config.json"),
        "model_weights_sha256": sha256_file(output_dir / "model.safetensors"),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_metadata = metadata_path.with_suffix(".tmp")
    temporary_metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary_metadata.replace(metadata_path)
    return metadata
