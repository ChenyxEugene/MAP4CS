#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.bm25 import evaluate_bm25
from evaluation.retrieval import evaluate_retriever
from methods.config import load_yaml, require_section, resolve_path

DEFAULT_PATHS = REPO_ROOT / "methods" / "configs" / "paths.local.yaml"
DEFAULT_MODELS_CONFIG = REPO_ROOT / "finetuning" / "configs" / "retrievers.yaml"


def command_bm25(args: argparse.Namespace) -> int:
    report = evaluate_bm25(
        input_path=Path(args.input),
        output_path=Path(args.output),
        per_query_path=Path(args.per_query_output),
        k1=args.k1,
        b=args.b,
        limit=args.limit,
    )
    print(
        f"evaluated: method=bm25 records={report['record_count']} "
        f"mrr={report['metrics']['mrr']:.6f} r@10={report['metrics']['recall_at_10']:.6f}"
    )
    return 0


def command_retrieval(args: argparse.Namespace) -> int:
    if args.model:
        paths_config = load_yaml(args.paths)
        model_paths = require_section(paths_config, "models")
        model_specs = require_section(load_yaml(args.models_config), "models")
        spec = model_specs[args.model]
        model_path = Path(args.model_path) if args.model_path else resolve_path(str(model_paths[spec["path_key"]]))
        model_name = args.model_name or args.model
        pooling = args.pooling or str(spec["pooling"])
        query_template = args.query_template if args.query_template is not None else str(spec.get("query_template", "{text}"))
        code_template = args.code_template if args.code_template is not None else str(spec.get("code_template", "{text}"))
        padding_side = args.padding_side or str(spec.get("padding_side", "right"))
        trust_remote_code = args.trust_remote_code or bool(spec.get("trust_remote_code", False))
        max_length = args.max_length or int(spec["max_sequence_length"])
    else:
        if not args.model_path or not args.model_name:
            raise ValueError("Provide --model, or both --model-path and --model-name.")
        model_path = Path(args.model_path)
        model_name = args.model_name
        pooling = args.pooling or "mean"
        query_template = args.query_template or "{text}"
        code_template = args.code_template or "{text}"
        padding_side = args.padding_side or "right"
        trust_remote_code = args.trust_remote_code
        max_length = args.max_length or 512

    report = evaluate_retriever(
        input_path=Path(args.input),
        model_path=model_path,
        output_path=Path(args.output),
        per_query_path=Path(args.per_query_output),
        model_name=model_name,
        batch_size=args.batch_size,
        score_chunk_size=args.score_chunk_size,
        max_length=max_length,
        device=args.device,
        trust_remote_code=trust_remote_code,
        pooling=pooling,
        query_template=query_template,
        code_template=code_template,
        padding_side=padding_side,
        limit=args.limit,
    )
    print(
        f"evaluated: records={report['record_count']} mrr={report['metrics']['mrr']:.6f} "
        f"r@10={report['metrics']['recall_at_10']:.6f} -> {Path(args.output).resolve()}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evaluation", description="Evaluate code retrievers and BM25")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_bm25 = subparsers.add_parser("bm25", help="Evaluate lexical BM25 on paired NL-to-code JSONL")
    p_bm25.add_argument("--input", required=True)
    p_bm25.add_argument("--output", required=True)
    p_bm25.add_argument("--per-query-output", required=True)
    p_bm25.add_argument("--k1", type=float, default=1.5)
    p_bm25.add_argument("--b", type=float, default=0.75)
    p_bm25.add_argument("--limit", type=int)
    p_bm25.set_defaults(func=command_bm25)

    p_ret = subparsers.add_parser("retrieval", help="Evaluate dense retriever on paired NL-to-code JSONL")
    p_ret.add_argument("--paths", default=str(DEFAULT_PATHS))
    p_ret.add_argument("--models-config", default=str(DEFAULT_MODELS_CONFIG))
    p_ret.add_argument("--input", required=True)
    p_ret.add_argument("--model", choices=["unixcoder_base", "gte_base", "qwen3_embedding_06b"])
    p_ret.add_argument("--model-path")
    p_ret.add_argument("--model-name")
    p_ret.add_argument("--output", required=True)
    p_ret.add_argument("--per-query-output", required=True)
    p_ret.add_argument("--batch-size", type=int, default=32)
    p_ret.add_argument("--score-chunk-size", type=int, default=1024)
    p_ret.add_argument("--max-length", type=int)
    p_ret.add_argument("--device", default="cuda")
    p_ret.add_argument("--trust-remote-code", action="store_true")
    p_ret.add_argument("--pooling", choices=["mean", "cls", "last_token"])
    p_ret.add_argument("--query-template")
    p_ret.add_argument("--code-template")
    p_ret.add_argument("--padding-side", choices=["left", "right"])
    p_ret.add_argument("--limit", type=int)
    p_ret.set_defaults(func=command_retrieval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
