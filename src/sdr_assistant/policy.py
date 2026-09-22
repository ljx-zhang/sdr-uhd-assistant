"""Pre-generation policy checks for questions that require live user context."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .corpus import load_json


@dataclass(frozen=True)
class PolicyDecision:
    behavior: str
    rule_id: str | None = None
    response: str | None = None
    background_sections: tuple[str, ...] = ()


class AnswerPolicy:
    def __init__(self, default_behavior: str, rules: list[dict[str, object]]):
        self.default_behavior = default_behavior
        self.rules = rules

    @classmethod
    def from_file(cls, path: Path) -> AnswerPolicy:
        data = load_json(path)
        return cls(str(data["default_behavior"]), list(data["rules"]))

    def decide(self, question: str) -> PolicyDecision:
        folded = question.casefold()
        for rule in self.rules:
            all_terms = [str(term).casefold() for term in rule.get("all_terms", [])]
            any_terms = [str(term).casefold() for term in rule.get("any_terms", [])]
            if not all(term in folded for term in all_terms):
                continue
            if any_terms and not any(term in folded for term in any_terms):
                continue
            return PolicyDecision(
                behavior=str(rule["behavior"]),
                rule_id=str(rule["id"]),
                response=str(rule["response"]),
                background_sections=tuple(
                    str(item) for item in rule.get("background_sections", [])
                ),
            )
        return PolicyDecision(behavior=self.default_behavior)
