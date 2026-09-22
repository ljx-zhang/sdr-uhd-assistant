"""Deterministic Chinese-to-English terminology expansion."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Expansion:
    original: str
    matched_triggers: tuple[str, ...]
    added_terms: tuple[str, ...]

    @property
    def expanded_query(self) -> str:
        if not self.added_terms:
            return self.original
        return f"{self.original} {' '.join(self.added_terms)}"


class TerminologyExpander:
    def __init__(self, entries: list[dict[str, list[str]]]):
        self._entries = entries

    @classmethod
    def from_file(cls, path: Path) -> TerminologyExpander:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return cls(data["entries"])

    def expand(self, query: str) -> Expansion:
        matched: list[str] = []
        terms: list[str] = []
        seen_terms: set[str] = set()
        for entry in self._entries:
            hit = [trigger for trigger in entry["triggers"] if trigger.lower() in query.lower()]
            if not hit:
                continue
            matched.extend(hit)
            for term in entry["terms"]:
                normalized = term.casefold()
                if normalized not in seen_terms and normalized not in query.casefold():
                    seen_terms.add(normalized)
                    terms.append(term)
        return Expansion(query, tuple(matched), tuple(terms))
