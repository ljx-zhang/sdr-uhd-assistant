"""Batch evaluation for answer behavior, evidence presence, and citation integrity."""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .answering import AnswerPipeline
from .models import SearchHit

SearchFunction = Callable[[str, int], list[SearchHit]]


def evaluate_answers(
    question_path: Path,
    search: SearchFunction,
    pipeline: AnswerPipeline,
    *,
    top_k: int = 8,
) -> dict[str, Any]:
    data = json.loads(question_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for question in data["questions"]:
        started = time.perf_counter()
        hits = search(question["question"], top_k)
        result = pipeline.answer(question["question"], hits)
        latency_ms = (time.perf_counter() - started) * 1000.0
        expected_behavior = question["expected_behavior"]
        comparable_behavior = (
            "answer_with_evidence" if result.behavior == "report_conflict" else result.behavior
        )
        expected_evidence = {
            (item["source_id"], item["section_id"])
            for item in question.get("evidence", [])
        }
        selected_evidence = {
            (item.hit.chunk.source_id, item.hit.chunk.section_id) for item in result.evidence
        }
        coverage = (
            len(expected_evidence.intersection(selected_evidence)) / len(expected_evidence)
            if expected_evidence
            else 0.0
        )
        records.append(
            {
                "id": question["id"],
                "question": question["question"],
                "expected_behavior": expected_behavior,
                "actual_behavior": result.behavior,
                "behavior_match": comparable_behavior == expected_behavior,
                "expected_evidence_coverage": coverage,
                "citation_valid": result.valid,
                "citation_errors": list(result.citation_errors),
                "generator": result.generator,
                "latency_ms": latency_ms,
                "answer": result.answer,
                "evidence": [item.to_dict() for item in result.evidence],
            }
        )

    answerable = [
        record for record in records if record["expected_behavior"] == "answer_with_evidence"
    ]
    clarifications = [
        record
        for record in records
        if record["expected_behavior"] == "clarify_missing_context"
    ]
    latencies = [record["latency_ms"] for record in records]
    return {
        "dataset_status": data["status"],
        "split": "dev",
        "semantic_correctness_reviewed": False,
        "question_count": len(records),
        "metrics": {
            "behavior_accuracy": statistics.fmean(record["behavior_match"] for record in records),
            "answerable_evidence_coverage": statistics.fmean(
                record["expected_evidence_coverage"] for record in answerable
            ),
            "clarification_evidence_coverage": statistics.fmean(
                record["expected_evidence_coverage"] for record in clarifications
            ),
            "citation_valid_rate": statistics.fmean(
                record["citation_valid"] for record in records
            ),
            "latency_ms_mean": statistics.fmean(latencies),
            "latency_ms_median": statistics.median(latencies),
        },
        "records": records,
    }

