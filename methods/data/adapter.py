from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

from methods.config import ConfigError, load_yaml, require_section, resolve_path

from .readers import iter_records


@dataclass(frozen=True)
class CanonicalRecord:
    sample_id: str
    query: str
    code: str
    dataset: str
    split: str
    language: str
    task_type: str
    query_id: str | None
    code_id: str | None
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalized_text(value: Any) -> str:
    return str(value or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def content_id(dataset: str, query: str, code: str) -> str:
    digest = hashlib.sha256(f"{dataset}\0{query}\0{code}".encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


class DatasetAdapter:
    def __init__(self, dataset_config: dict[str, Any], paths_config: dict[str, Any]):
        self.config = dataset_config
        self.paths = require_section(paths_config, "datasets")
        self.name = str(dataset_config["name"])
        self.task_type = str(dataset_config["task_type"])
        self.language = str(dataset_config.get("language", "unknown"))
        self.file_format = str(dataset_config["format"])
        self.splits = require_section(dataset_config, "splits")
        self.field_map = require_section(dataset_config, "field_map")
        self.metadata_fields = list(dataset_config.get("metadata_fields", []))

    @classmethod
    def from_files(cls, dataset_config_path: str | Path, paths_config_path: str | Path) -> "DatasetAdapter":
        return cls(load_yaml(dataset_config_path), load_yaml(paths_config_path))

    def source_path(self, split: str) -> Path:
        if split not in self.splits:
            raise ConfigError(f"Dataset {self.name} has no split {split!r}")
        path_key = self.splits[split]
        if path_key not in self.paths:
            raise ConfigError(f"Path key {path_key!r} is not registered")
        return resolve_path(str(self.paths[path_key]))

    def iter_source(self, split: str) -> Iterator[dict[str, Any]]:
        path = self.source_path(split)
        if not path.is_file():
            raise FileNotFoundError(path)
        yield from iter_records(path, self.file_format)

    def canonicalize(self, source: dict[str, Any], split: str) -> CanonicalRecord:
        query = normalized_text(source.get(self.field_map["query"]))
        code = normalized_text(source.get(self.field_map["code"]))
        raw_sample_id = source.get(self.field_map.get("sample_id", ""))
        sample_id = normalized_text(raw_sample_id) if raw_sample_id is not None else ""
        if not sample_id:
            sample_id = content_id(self.name, query, code)
        query_id = source.get(self.field_map.get("query_id", ""))
        code_id = source.get(self.field_map.get("code_id", ""))
        metadata = {key: source.get(key) for key in self.metadata_fields if key in source}
        return CanonicalRecord(
            sample_id=sample_id,
            query=query,
            code=code,
            dataset=self.name,
            split=split,
            language=self.language,
            task_type=self.task_type,
            query_id=normalized_text(query_id) or None,
            code_id=normalized_text(code_id) or None,
            metadata=metadata,
        )

    def iter_canonical(self, split: str, limit: int | None = None) -> Iterator[CanonicalRecord]:
        for index, source in enumerate(self.iter_source(split)):
            if limit is not None and index >= limit:
                break
            yield self.canonicalize(source, split)

