"""Corpus construction, integrity checks, and JSONL persistence."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .doxygen import chunk_section, parse_sections
from .models import Chunk, SourceSpec


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def verify_snapshot(data_root: Path, manifest_path: Path) -> list[str]:
    """Return human-readable validation failures; an empty list means success."""
    manifest = load_json(manifest_path)
    failures: list[str] = []
    for record in manifest["files"]:
        path = data_root / "snapshot" / record["path"]
        if not path.is_file():
            failures.append(f"missing: {path}")
            continue
        payload = path.read_bytes()
        if len(payload) != record["bytes"]:
            failures.append(
                f"size mismatch: {record['path']} expected={record['bytes']} actual={len(payload)}"
            )
        actual_hash = hashlib.sha256(payload).hexdigest()
        if actual_hash != record["sha256"]:
            failures.append(
                f"hash mismatch: {record['path']} expected={record['sha256']} actual={actual_hash}"
            )
    return failures


def _manifest_hashes(manifest: dict[str, Any]) -> dict[str, str]:
    return {record["path"].replace("\\", "/"): record["sha256"] for record in manifest["files"]}


def _source_specs(question_data: dict[str, Any], manifest: dict[str, Any]) -> list[SourceSpec]:
    hashes = _manifest_hashes(manifest)
    specs: list[SourceSpec] = []
    for source in question_data["sources"]:
        relative_path = source["file"].replace("\\", "/")
        manifest_key = relative_path.removeprefix("snapshot/")
        if manifest_key not in hashes:
            raise ValueError(f"No SHA256 entry for source file: {relative_path}")
        specs.append(
            SourceSpec(
                source_id=source["id"],
                title=source["title"],
                url=source["url"],
                relative_path=relative_path,
                sha256=hashes[manifest_key],
            )
        )
    return specs


def build_corpus(
    *,
    data_root: Path,
    question_path: Path,
    manifest_path: Path,
    rules_path: Path,
) -> list[Chunk]:
    questions = load_json(question_path)
    manifest = load_json(manifest_path)
    rules = load_json(rules_path)
    failures = verify_snapshot(data_root, manifest_path)
    if failures:
        raise ValueError("Snapshot verification failed:\n" + "\n".join(failures))

    chunking = rules["chunking"]
    device_tags_by_file = rules.get("device_tags", {})
    conflict_ids_by_section: dict[str, list[str]] = {}
    for conflict in rules.get("conflicts", []):
        for section_id in conflict["sections"]:
            conflict_ids_by_section.setdefault(section_id, []).append(conflict["id"])

    inheritance_rules = rules.get("inheritance_rules", [])

    chunks: list[Chunk] = []
    for source in _source_specs(questions, manifest):
        filename = Path(source.relative_path).name
        device_tags = tuple(device_tags_by_file.get(filename, ()))
        for section in parse_sections(source, data_root):
            conflict_ids = tuple(conflict_ids_by_section.get(section.section_id, ()))
            matching_context = [
                rule
                for rule in inheritance_rules
                if rule["source_path"] == source.relative_path
                and section.section_id.startswith(rule["section_prefix"])
            ]
            chunks.extend(
                chunk_section(
                    section,
                    commit=questions["commit"],
                    rule_version=chunking["rule_version"],
                    max_words=int(chunking["max_words"]),
                    max_chars=int(chunking["max_chars"]),
                    overlap_words=int(chunking["overlap_words"]),
                    device_tags=device_tags,
                    conflict_ids=conflict_ids,
                    inherited_context=tuple(rule["text"] for rule in matching_context),
                    context_sources=tuple(rule["origin"] for rule in matching_context),
                )
            )
    return chunks


def write_chunks(path: Path, chunks: Iterable[Chunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")


def read_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                chunks.append(Chunk.from_dict(json.loads(line)))
            except (TypeError, json.JSONDecodeError) as error:
                raise ValueError(f"Invalid chunk JSON at {path}:{line_number}") from error
    return chunks


def corpus_fingerprint(chunks: Iterable[Chunk]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.chunk_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(chunk.retrieval_text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()
