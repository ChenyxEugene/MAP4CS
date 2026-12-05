#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from finetuning.train import train_retriever
from methods.config import load_yaml, require_section, resolve_path

DEFAULT_PATHS = REPO_ROOT / "methods" / "configs" / "paths.local.yaml"
DEFAULT_MODELS_CONFIG = REPO_ROOT / "finetuning" / "configs" / "retrievers.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="finetuning", description="Fine-tune a code retriever with MNRL")
    parser.add_argument("--paths", default=str(DEFAULT_PATHS))
    parser.add_argument("--models-config", default=str(DEFAULT_MODELS_CONFIG))
    parser.add_argument("--input", required=True)
    parser.add_argument("--selection-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--metadata-output", required=True)
    parser.add_argument("--model", required=True, choices=["unixcoder_base", "gte_base", "qwen3_embedding_06b"])
    parser.add_argument("--protocol", choices=["equal_epoch", "equal_steps"], default="equal_epoch")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--shuffle",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Shuffle training order each epoch (default: disabled for MAP4CS to preserve deterministic order, enabled for baselines)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths_config = load_yaml(args.paths)
    model_paths = require_section(paths_config, "models")
    model_specs = require_section(load_yaml(args.models_config), "models")
    spec = model_specs[args.model]
    if args.shuffle is None:
        manifest = json.loads(Path(args.selection_manifest).read_text(encoding="utf-8"))
        selection_method = str(manifest.get("method", ""))
        shuffle = not selection_method.startswith("map4cs")
    else:
        shuffle = bool(args.shuffle)
    report = train_retriever(
        input_path=Path(args.input),
        selection_manifest_path=Path(args.selection_manifest),
        output_dir=Path(args.output_dir),
        metadata_path=Path(args.metadata_output),
        model_path=resolve_path(str(model_paths[spec["path_key"]])),
        model_name=args.model,
        protocol=args.protocol,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        max_length=args.max_length or int(spec["max_sequence_length"]),
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        temperature=args.temperature,
        seed=args.seed,
        device=args.device,
        trust_remote_code=bool(spec.get("trust_remote_code", False)),
        pooling=str(spec["pooling"]),
        query_template=str(spec.get("query_template", "{text}")),
        code_template=str(spec.get("code_template", "{text}")),
        padding_side=str(spec.get("padding_side", "right")),
        limit=args.limit,
        use_amp=args.amp,
        shuffle=shuffle,
    )
    print(
        f"trained: model={args.model} protocol={report['protocol']} "
        f"updates={report['optimizer_updates']} -> {Path(args.output_dir).resolve()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
