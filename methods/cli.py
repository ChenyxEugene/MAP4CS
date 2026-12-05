#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from methods.config import load_yaml, require_section, resolve_path
from methods.data.adapter import DatasetAdapter
from methods.embeddings import encode_canonical
from methods.selection.clustering import run_clustering
from methods.selection.map4cs import run_map4cs_selection
from methods.selection.runner import run_selection
from methods.structure import extract_structure_features

DEFAULT_METHODS_CONFIG_DIR = REPO_ROOT / "methods" / "configs"
DEFAULT_MODELS_CONFIG = REPO_ROOT / "finetuning" / "configs" / "retrievers.yaml"


def _dataset_config_path(config_dir: Path, dataset: str) -> Path:
    path = config_dir / f"{dataset}.yaml"
    if not path.is_file():
        choices = sorted(
            item.stem for item in config_dir.glob("*.yaml")
            if not item.stem.startswith("paths")
        )
        raise ValueError(f"Unknown dataset {dataset!r}; available: {', '.join(choices)}")
    return path


def command_canonicalize(args: argparse.Namespace) -> int:
    adapter = DatasetAdapter.from_files(
        _dataset_config_path(Path(args.config_dir), args.dataset),
        args.paths,
    )
    paths = load_yaml(args.paths)
    canonical_root = resolve_path(require_section(paths, "storage")["canonical_root"])
    output = Path(args.output) if args.output else canonical_root / adapter.name / f"{args.split}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for record in adapter.iter_canonical(args.split, args.limit):
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    print(f"canonicalized: {count} records -> {output.resolve()}")
    return 0


def command_embed(args: argparse.Namespace) -> int:
    paths_config = load_yaml(args.paths)
    model_paths = require_section(paths_config, "models")
    model_specs = require_section(load_yaml(args.models_config), "models")
    if args.model not in model_specs:
        raise ValueError(f"Unknown model {args.model!r}; available: {', '.join(sorted(model_specs))}")
    spec = model_specs[args.model]
    model_path = resolve_path(str(model_paths[spec["path_key"]]))
    metadata = encode_canonical(
        input_path=Path(args.input),
        output_path=Path(args.output),
        ids_path=Path(args.ids_output),
        metadata_path=Path(args.metadata_output),
        model_path=model_path,
        model_name=args.model,
        view=args.view,
        pooling=args.pooling or spec["pooling"],
        batch_size=args.batch_size,
        max_length=args.max_length or int(spec["max_sequence_length"]),
        device=args.device,
        normalize=not args.no_normalize,
        trust_remote_code=bool(spec.get("trust_remote_code", False)),
        query_template=(
            args.query_template if args.query_template is not None
            else str(spec.get("query_template", "{text}"))
        ),
        code_template=(
            args.code_template if args.code_template is not None
            else str(spec.get("code_template", "{text}"))
        ),
        padding_side=args.padding_side or str(spec.get("padding_side", "right")),
        limit=args.limit,
    )
    print(
        f"embedded: {metadata['record_count']} x {metadata['embedding_dimension']} "
        f"in {metadata['elapsed_seconds']}s -> {Path(args.output).resolve()}"
    )
    return 0


def command_structure(args: argparse.Namespace) -> int:
    paths = load_yaml(args.paths)
    tools = paths.get("tools") or paths.get("legacy") or {}
    if "tree_sitter_library" not in tools:
        raise KeyError("Missing 'tools.tree_sitter_library' in paths config.")
    library = resolve_path(str(tools["tree_sitter_library"]))
    metadata = extract_structure_features(
        input_path=Path(args.input),
        output_path=Path(args.output),
        ids_path=Path(args.ids_output),
        metadata_path=Path(args.metadata_output),
        language_library=library,
        language=args.language,
        dimensions=args.dimensions,
        limit=args.limit,
    )
    print(
        f"structured: {metadata['record_count']} x {metadata['dimensions']} "
        f"errors={metadata['parse_status'].get('has_error', 0)} -> {Path(args.output).resolve()}"
    )
    return 0


def command_cluster(args: argparse.Namespace) -> int:
    metadata = run_clustering(
        embeddings_path=Path(args.embeddings),
        ids_path=Path(args.ids),
        labels_path=Path(args.labels_output),
        metadata_path=Path(args.metadata_output),
        threshold=args.threshold,
        order_mode=args.order,
        seed=args.seed,
        limit=args.limit,
    )
    print(
        f"clustered: records={metadata['record_count']} clusters={metadata['cluster_count']} "
        f"elapsed={metadata['elapsed_seconds']}s -> {Path(args.labels_output).resolve()}"
    )
    return 0


def command_select(args: argparse.Namespace) -> int:
    report = run_selection(
        input_path=Path(args.input),
        output_path=Path(args.output),
        manifest_path=Path(args.selection_manifest),
        method=args.method,
        ratio=args.ratio,
        size=args.size,
        seed=args.seed,
        invalid_policy=args.invalid_policy,
        dedup_mode=args.dedup_mode,
        labels_path=Path(args.labels) if args.labels else None,
        embedding_ids_path=Path(args.embedding_ids) if args.embedding_ids else None,
        embeddings_path=Path(args.embeddings) if args.embeddings else None,
        semantic_threshold=args.semantic_threshold,
        selector_device=args.selector_device,
        target_path=Path(args.target) if args.target else None,
        dsir_view=args.dsir_view,
        dsir_alpha=args.dsir_alpha,
    )
    print(
        f"selected: method={report['method']} eligible={report['eligible_record_count']} "
        f"budget={report['budget']} -> {Path(args.output).resolve()}"
    )
    return 0


def command_map4cs_select(args: argparse.Namespace) -> int:
    weights = {
        "semantic": args.weight_semantic,
        "density": args.weight_density,
        "diversity": args.weight_diversity,
        "structure": args.weight_structure,
    }
    report = run_map4cs_selection(
        input_path=Path(args.input),
        output_path=Path(args.output),
        manifest_path=Path(args.selection_manifest),
        scores_path=Path(args.scores_output),
        labels_path=Path(args.labels),
        code_embeddings_path=Path(args.code_embeddings),
        query_embeddings_path=Path(args.query_embeddings),
        structure_features_path=Path(args.structure_features),
        code_ids_path=Path(args.code_ids),
        query_ids_path=Path(args.query_ids),
        structure_ids_path=Path(args.structure_ids),
        ratio=args.ratio,
        size=args.size,
        disabled_components=set(args.disable_component),
        weights=weights,
        normalization=args.normalization,
        singleton_policy=args.singleton_policy,
        semantic_mode=args.semantic_mode,
        margin_target_quantile=args.margin_target_quantile,
        confidence_floor_quantile=args.confidence_floor_quantile,
        selection_strategy=args.selection_strategy,
        selection_seed=args.selection_seed,
        quota_power=args.quota_power,
        random_fallback_ratio=args.random_fallback_ratio,
        structure_permutation_seed=args.structure_permutation_seed,
    )
    print(
        f"selected: method={report['method']} budget={report['budget']} "
        f"elapsed={report['elapsed_seconds']}s -> {Path(args.output).resolve()}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="methods", description="MAP4CS data preparation and pruning CLI")
    parser.add_argument("--paths", default=str(DEFAULT_METHODS_CONFIG_DIR / "paths.local.yaml"))
    parser.add_argument("--config-dir", default=str(DEFAULT_METHODS_CONFIG_DIR))
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_canon = subparsers.add_parser("canonicalize", help="Convert a raw dataset split to canonical JSONL")
    p_canon.add_argument("--dataset", required=True)
    p_canon.add_argument("--split", default="train")
    p_canon.add_argument("--limit", type=int)
    p_canon.add_argument("--output")
    p_canon.set_defaults(func=command_canonicalize)

    p_embed = subparsers.add_parser("embed", help="Encode canonical JSONL into NPY embeddings")
    p_embed.add_argument("--input", required=True)
    p_embed.add_argument("--output", required=True)
    p_embed.add_argument("--ids-output", required=True)
    p_embed.add_argument("--metadata-output", required=True)
    p_embed.add_argument("--models-config", default=str(DEFAULT_MODELS_CONFIG))
    p_embed.add_argument("--model", required=True)
    p_embed.add_argument("--view", choices=["query", "code", "pair"], required=True)
    p_embed.add_argument("--pooling", choices=["mean", "cls", "last_token"])
    p_embed.add_argument("--query-template")
    p_embed.add_argument("--code-template")
    p_embed.add_argument("--padding-side", choices=["left", "right"])
    p_embed.add_argument("--batch-size", type=int, default=32)
    p_embed.add_argument("--max-length", type=int)
    p_embed.add_argument("--device", default="cuda")
    p_embed.add_argument("--limit", type=int)
    p_embed.add_argument("--no-normalize", action="store_true")
    p_embed.set_defaults(func=command_embed)

    p_struct = subparsers.add_parser("structure", help="Extract Tree-sitter AST structure features")
    p_struct.add_argument("--input", required=True)
    p_struct.add_argument("--output", required=True)
    p_struct.add_argument("--ids-output", required=True)
    p_struct.add_argument("--metadata-output", required=True)
    p_struct.add_argument("--language", default="java")
    p_struct.add_argument("--dimensions", type=int, default=256)
    p_struct.add_argument("--limit", type=int)
    p_struct.set_defaults(func=command_structure)

    p_cluster = subparsers.add_parser("cluster", help="Single-pass cosine clustering over cached embeddings")
    p_cluster.add_argument("--embeddings", required=True)
    p_cluster.add_argument("--ids", required=True)
    p_cluster.add_argument("--labels-output", required=True)
    p_cluster.add_argument("--metadata-output", required=True)
    p_cluster.add_argument("--threshold", type=float, default=0.55)
    p_cluster.add_argument("--order", choices=["source", "shuffled"], default="source")
    p_cluster.add_argument("--seed", type=int, default=42)
    p_cluster.add_argument("--limit", type=int)
    p_cluster.set_defaults(func=command_cluster)

    p_sel = subparsers.add_parser("select", help="Run baseline data selection methods")
    p_sel.add_argument("--input", required=True)
    p_sel.add_argument("--output", required=True)
    p_sel.add_argument("--selection-manifest", required=True)
    p_sel.add_argument(
        "--method",
        choices=["full", "random", "kcenter", "dsir", "semdedup_random"],
        required=True,
    )
    b_sel = p_sel.add_mutually_exclusive_group(required=True)
    b_sel.add_argument("--ratio", type=float)
    b_sel.add_argument("--size", type=int)
    p_sel.add_argument("--seed", type=int, default=42)
    p_sel.add_argument("--invalid-policy", choices=["error", "drop"], default="error")
    p_sel.add_argument("--dedup-mode", choices=["pair", "query", "code", "normalized_code"], default="pair")
    p_sel.add_argument("--labels")
    p_sel.add_argument("--embedding-ids")
    p_sel.add_argument("--embeddings")
    p_sel.add_argument("--semantic-threshold", type=float, default=0.95)
    p_sel.add_argument("--selector-device", default="cpu")
    p_sel.add_argument("--target")
    p_sel.add_argument("--dsir-view", choices=["pair", "query", "code"], default="pair")
    p_sel.add_argument("--dsir-alpha", type=float, default=0.1)
    p_sel.set_defaults(func=command_select)

    p_map = subparsers.add_parser("map4cs-select", help="Run MAP4CS multi-dimensional data pruning")
    p_map.add_argument("--input", required=True)
    p_map.add_argument("--output", required=True)
    p_map.add_argument("--selection-manifest", required=True)
    p_map.add_argument("--scores-output", required=True)
    p_map.add_argument("--labels", required=True)
    p_map.add_argument("--code-embeddings", required=True)
    p_map.add_argument("--query-embeddings", required=True)
    p_map.add_argument("--structure-features", required=True)
    p_map.add_argument("--code-ids", required=True)
    p_map.add_argument("--query-ids", required=True)
    p_map.add_argument("--structure-ids", required=True)
    b_map = p_map.add_mutually_exclusive_group(required=True)
    b_map.add_argument("--ratio", type=float)
    b_map.add_argument("--size", type=int)
    p_map.add_argument(
        "--disable-component", action="append", default=[],
        choices=["semantic", "density", "diversity", "structure"],
    )
    p_map.add_argument("--weight-semantic", type=float, default=1.0 / 3.0)
    p_map.add_argument("--weight-density", type=float, default=1.0 / 6.0)
    p_map.add_argument("--weight-diversity", type=float, default=1.0 / 6.0)
    p_map.add_argument("--weight-structure", type=float, default=1.0 / 3.0)
    p_map.add_argument("--normalization", choices=["minmax", "percentile"], default="minmax")
    p_map.add_argument("--singleton-policy", choices=["legacy_zero", "missing_reweight"], default="legacy_zero")
    p_map.add_argument("--semantic-mode", choices=["paired_cosine", "cluster_margin_band"], default="paired_cosine")
    p_map.add_argument("--margin-target-quantile", type=float, default=0.6)
    p_map.add_argument("--confidence-floor-quantile", type=float, default=0.1)
    p_map.add_argument("--selection-strategy", choices=["global_topk", "cluster_quota"], default="global_topk")
    p_map.add_argument("--selection-seed", type=int, default=42)
    p_map.add_argument("--quota-power", type=float, default=0.5)
    p_map.add_argument("--random-fallback-ratio", type=float, default=0.0)
    p_map.add_argument("--structure-permutation-seed", type=int)
    p_map.set_defaults(func=command_map4cs_select)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
