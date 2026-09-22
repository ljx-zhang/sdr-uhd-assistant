"""Parse the small Doxygen source corpus while preserving line provenance."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .models import Chunk, Section, SourceSpec

HEADING_RE = re.compile(
    r"^\s*(?:/\*!\s*)?\\(?P<kind>page|section|subsection|subsubsection)\s+"
    r"(?P<identifier>\S+)\s+(?P<title>.+?)\s*$"
)
HTML_TAG_RE = re.compile(r"<[^>]+>")
INLINE_COMMAND_RE = re.compile(r"\\(?:c|p|a|e|em|b)\s+([^\s,.;:()]+)")
REF_RE = re.compile(r"\\ref\s+([^\s,.;:()]+)(?:\s+\"([^\"]+)\")?")
LINK_RE = re.compile(r"\\(?:link|endlink)\b(?:\s+\S+)?")

LEVELS = {"page": 0, "section": 1, "subsection": 2, "subsubsection": 3}


@dataclass(frozen=True)
class TextUnit:
    start_line: int
    end_line: int
    text: str


def _clean_title(title: str) -> str:
    return " ".join(HTML_TAG_RE.sub("", title).replace("*/", "").split())


def _clean_line(line: str) -> str:
    """Remove presentation-only Doxygen markup, retaining technical identifiers."""
    value = line.strip()
    if value in {"/*!", "*/", "\\tableofcontents"}:
        return ""
    value = value.replace("/*!", "").replace("*/", "")
    value = re.sub(r"^\\note\s*", "NOTE: ", value)
    value = re.sub(r"^\\warning\s*", "WARNING: ", value)
    value = re.sub(r"^\\todo\s*", "TODO: ", value)
    value = REF_RE.sub(lambda match: match.group(2) or match.group(1), value)
    value = INLINE_COMMAND_RE.sub(r"\1", value)
    value = LINK_RE.sub("", value)
    value = HTML_TAG_RE.sub("", value)
    return value.strip()


def parse_sections(source: SourceSpec, corpus_root: Path) -> list[Section]:
    path = corpus_root / source.relative_path
    lines = path.read_text(encoding="utf-8").splitlines()
    headings: list[tuple[int, int, str, str]] = []

    for line_number, line in enumerate(lines, start=1):
        match = HEADING_RE.match(line)
        if match:
            headings.append(
                (
                    line_number,
                    LEVELS[match.group("kind")],
                    match.group("identifier"),
                    _clean_title(match.group("title")),
                )
            )

    sections: list[Section] = []
    title_stack: dict[int, str] = {}
    for index, (header_line, level, section_id, title) in enumerate(headings):
        for old_level in tuple(title_stack):
            if old_level >= level:
                del title_stack[old_level]
        title_stack[level] = title
        path_titles = tuple(title_stack[item] for item in sorted(title_stack))
        next_header = headings[index + 1][0] if index + 1 < len(headings) else len(lines) + 1
        body_start = header_line + 1
        body_end = next_header - 1
        body_lines = tuple(
            (line_number, lines[line_number - 1])
            for line_number in range(body_start, body_end + 1)
        )
        sections.append(
            Section(
                source_id=source.source_id,
                source_title=source.title,
                source_url=source.url,
                source_path=source.relative_path,
                source_sha256=source.sha256,
                section_id=section_id,
                section_path=path_titles,
                level=level,
                header_line=header_line,
                body_start_line=body_start,
                body_end_line=body_end,
                body_lines=body_lines,
            )
        )
    return sections


def _to_units(section: Section) -> list[TextUnit]:
    """Group source lines into paragraphs without losing the source span."""
    units: list[TextUnit] = []
    current: list[tuple[int, str]] = []
    in_code = False

    def flush() -> None:
        if not current:
            return
        cleaned = [_clean_line(text) for _, text in current]
        text = "\n".join(item for item in cleaned if item).strip()
        if text:
            units.append(TextUnit(current[0][0], current[-1][0], text))
        current.clear()

    for line_number, raw_line in section.body_lines:
        stripped = raw_line.strip()
        if stripped.startswith("~~~"):
            current.append((line_number, raw_line))
            in_code = not in_code
            if not in_code:
                flush()
            continue
        if not stripped and not in_code:
            flush()
            continue
        current.append((line_number, raw_line))
    flush()
    return units


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text))


def _split_long_unit(unit: TextUnit, max_words: int, max_chars: int) -> list[TextUnit]:
    if _word_count(unit.text) <= max_words and len(unit.text) <= max_chars:
        return [unit]
    source_lines = unit.text.splitlines()
    if len(source_lines) == 1:
        # This is a defensive fallback for rare long prose lines.
        parts = re.split(r"(?<=[.!?;])\s+", unit.text)
    else:
        parts = source_lines

    output: list[TextUnit] = []
    buffer: list[str] = []
    for part in parts:
        candidate = "\n".join([*buffer, part])
        if buffer and (_word_count(candidate) > max_words or len(candidate) > max_chars):
            output.append(TextUnit(unit.start_line, unit.end_line, "\n".join(buffer)))
            buffer = [part]
        else:
            buffer.append(part)
    if buffer:
        output.append(TextUnit(unit.start_line, unit.end_line, "\n".join(buffer)))
    return output


def chunk_section(
    section: Section,
    *,
    commit: str,
    rule_version: str,
    max_words: int,
    max_chars: int,
    overlap_words: int,
    device_tags: tuple[str, ...] = (),
    conflict_ids: tuple[str, ...] = (),
    inherited_context: tuple[str, ...] = (),
    context_sources: tuple[str, ...] = (),
) -> list[Chunk]:
    expanded_units: list[TextUnit] = []
    for unit in _to_units(section):
        expanded_units.extend(_split_long_unit(unit, max_words, max_chars))
    if not expanded_units:
        return []

    groups: list[list[TextUnit]] = []
    current: list[TextUnit] = []
    for unit in expanded_units:
        candidate_text = "\n\n".join([*(item.text for item in current), unit.text])
        if current and (
            _word_count(candidate_text) > max_words or len(candidate_text) > max_chars
        ):
            groups.append(current)
            overlap: list[TextUnit] = []
            overlap_count = 0
            for old_unit in reversed(current):
                count = _word_count(old_unit.text)
                if overlap and overlap_count + count > overlap_words:
                    break
                if count > overlap_words:
                    break
                overlap.insert(0, old_unit)
                overlap_count += count
            current = [*overlap, unit]
            overlapped_text = "\n\n".join(item.text for item in current)
            if overlap and (
                _word_count(overlapped_text) > max_words or len(overlapped_text) > max_chars
            ):
                # Overlap is optional. Never let it violate the hard chunk budget.
                current = [unit]
        else:
            current.append(unit)
    if current:
        groups.append(current)

    chunks: list[Chunk] = []
    title = " > ".join(section.section_path)
    context_text = "\n".join(f"Inherited condition: {item}" for item in inherited_context)
    for ordinal, group in enumerate(groups):
        text = "\n\n".join(item.text for item in group).strip()
        digest_input = (
            f"{commit}|{section.source_path}|{section.section_id}|{ordinal}|{rule_version}"
        )
        chunk_id = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:16]
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                source_id=section.source_id,
                source_title=section.source_title,
                source_url=section.source_url,
                source_path=section.source_path,
                source_sha256=section.source_sha256,
                commit=commit,
                section_id=section.section_id,
                section_path=section.section_path,
                ordinal=ordinal,
                start_line=min(item.start_line for item in group),
                end_line=max(item.end_line for item in group),
                text=text,
                retrieval_text="\n".join(item for item in (title, context_text, text) if item),
                device_tags=device_tags,
                conflict_ids=conflict_ids,
                inherited_context=inherited_context,
                context_sources=context_sources,
                rule_version=rule_version,
            )
        )
    return chunks
