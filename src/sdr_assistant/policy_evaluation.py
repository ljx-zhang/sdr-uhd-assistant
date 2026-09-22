"""Evaluate the deterministic pre-generation behavior gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .policy import AnswerPolicy


def evaluate_policy(question_path: Path, policy: AnswerPolicy) -> dict[str, Any]:
    data = json.loads(question_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for question in data["questions"]:
        decision = policy.decide(question["question"])
        records.append(
            {
                "id": question["id"],
                "question": question["question"],
                "expected": question["expected_behavior"],
                "predicted": decision.behavior,
                "rule_id": decision.rule_id,
                "correct": decision.behavior == question["expected_behavior"],
            }
        )
    clarifications = [
        record for record in records if record["expected"] == "clarify_missing_context"
    ]
    answerable = [record for record in records if record["expected"] == "answer_with_evidence"]
    return {
        "dataset_status": data["status"],
        "split": "dev",
        "question_count": len(records),
        "metrics": {
            "behavior_accuracy": sum(record["correct"] for record in records) / len(records),
            "clarification_recall": sum(record["correct"] for record in clarifications)
            / len(clarifications),
            "false_clarification_rate": sum(
                record["predicted"] == "clarify_missing_context" for record in answerable
            )
            / len(answerable),
        },
        "records": records,
    }
