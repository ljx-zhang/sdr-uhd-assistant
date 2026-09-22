"""Small, serializable domain models used across the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    title: str
    url: str
    relative_path: str
    sha256: str


@dataclass(frozen=True)
class Section:
    source_id: str
    source_title: str
    source_url: str
    source_path: str
    source_sha256: str
    section_id: str
    section_path: tuple[str, ...]
    level: int
    header_line: int
    body_start_line: int
    body_end_line: int
    body_lines: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_id: str
    source_title: str
    source_url: str
    source_path: str
    source_sha256: str
    commit: str
    section_id: str
    section_path: tuple[str, ...]
    ordinal: int
    start_line: int
    end_line: int
    text: str
    retrieval_text: str
    device_tags: tuple[str, ...] = ()
    conflict_ids: tuple[str, ...] = ()
    inherited_context: tuple[str, ...] = ()
    context_sources: tuple[str, ...] = ()
    rule_version: str = "doxygen-v1"

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["section_path"] = list(self.section_path)
        value["device_tags"] = list(self.device_tags)
        value["conflict_ids"] = list(self.conflict_ids)
        value["inherited_context"] = list(self.inherited_context)
        value["context_sources"] = list(self.context_sources)
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Chunk:
        data = dict(value)
        data["section_path"] = tuple(data.get("section_path", ()))
        data["device_tags"] = tuple(data.get("device_tags", ()))
        data["conflict_ids"] = tuple(data.get("conflict_ids", ()))
        data["inherited_context"] = tuple(data.get("inherited_context", ()))
        data["context_sources"] = tuple(data.get("context_sources", ()))
        return cls(**data)


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
    rank: int
    retriever: str
    component_ranks: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": self.score,
            "retriever": self.retriever,
            "component_ranks": self.component_ranks,
            "chunk": self.chunk.to_dict(),
        }
