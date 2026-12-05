from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            yield value


def iter_json_array(path: Path, chunk_size: int = 1024 * 1024) -> Iterator[dict[str, Any]]:
    """Stream a top-level JSON array without loading the complete dataset."""
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as handle:
        buffer = ""
        position = 0
        started = False
        finished = False
        eof = False

        while not finished:
            if position >= len(buffer) and not eof:
                buffer = handle.read(chunk_size)
                position = 0
                eof = not buffer
            if eof and position >= len(buffer):
                break

            while True:
                while position < len(buffer) and buffer[position].isspace():
                    position += 1
                if position < len(buffer):
                    break
                if eof:
                    break
                buffer = handle.read(chunk_size)
                position = 0
                eof = not buffer

            if not started:
                if position >= len(buffer) or buffer[position] != "[":
                    raise ValueError(f"Expected top-level JSON array: {path}")
                started = True
                position += 1
                continue

            while True:
                while position < len(buffer) and (buffer[position].isspace() or buffer[position] == ","):
                    position += 1
                if position < len(buffer):
                    break
                if eof:
                    break
                buffer = buffer[position:] + handle.read(chunk_size)
                position = 0
                eof = handle.tell() == path.stat().st_size

            if position < len(buffer) and buffer[position] == "]":
                finished = True
                continue

            while True:
                try:
                    value, end = decoder.raw_decode(buffer, position)
                    position = end
                    if not isinstance(value, dict):
                        raise ValueError(f"Expected objects in top-level array: {path}")
                    yield value
                    if position > chunk_size:
                        buffer = buffer[position:]
                        position = 0
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise
                    buffer = buffer[position:] + handle.read(chunk_size)
                    position = 0
                    eof = handle.tell() == path.stat().st_size

        if not finished:
            raise ValueError(f"Unterminated JSON array: {path}")


def iter_records(path: Path, file_format: str) -> Iterator[dict[str, Any]]:
    if file_format == "jsonl":
        yield from iter_jsonl(path)
    elif file_format == "json_array":
        yield from iter_json_array(path)
    else:
        raise ValueError(f"Unsupported dataset format: {file_format}")

