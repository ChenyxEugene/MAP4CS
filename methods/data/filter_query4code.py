#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Drop invalid empty-query/code rows from canonical Query4Code JSONL."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    total = 0
    kept = 0
    dropped: list[dict[str, object]] = []

    with args.input.open("r", encoding="utf-8") as source, temporary.open(
        "w", encoding="utf-8"
    ) as destination:
        for line_number, line in enumerate(source, start=1):
            total += 1
            record = json.loads(line)
            query = record.get("query")
            code = record.get("code")
            reasons = []
            if not isinstance(query, str) or not query.strip():
                reasons.append("empty_query")
            if not isinstance(code, str) or not code.strip():
                reasons.append("empty_code")
            if reasons:
                dropped.append(
                    {
                        "line_number": line_number,
                        "sample_id": record.get("sample_id"),
                        "reasons": reasons,
                    }
                )
                continue
            destination.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            kept += 1

    temporary.replace(args.output)
    report = {
        "input": str(args.input.resolve()),
        "input_sha256": sha256(args.input),
        "output": str(args.output.resolve()),
        "output_sha256": sha256(args.output),
        "total": total,
        "kept": kept,
        "dropped_count": len(dropped),
        "dropped": dropped,
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: report[key] for key in ("total", "kept", "dropped_count")}))


if __name__ == "__main__":
    main()
