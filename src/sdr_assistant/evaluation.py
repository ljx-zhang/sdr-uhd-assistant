"""Transparent retrieval evaluation over the provisional development set."""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .models import SearchHit

SearchFunction = Callable[[str, int], list[SearchHit]]


def evaluate_retrieval(
    question_path: Path,
    search: SearchFunction,
    *,
    hit_k: int = 5,
    reciprocal_rank_k: int = 10,
) -> dict[str, Any]:
    with question_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    questions = [question for question in data["questions"] if question["retrieval_scored"]]
    records: list[dict[str, Any]] = []

    for question in questions:
        started = time.perf_counter()
        hits = search(question["question"], reciprocal_rank_k)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        evidence = [
            (item["source_id"], item["section_id"])
            for item in question.get("evidence", [])
            if item.get("role") == "answer_support"
        ]
        top_pairs = [(hit.chunk.source_id, hit.chunk.section_id) for hit in hits]
        first_rank = next(
            (rank for rank, pair in enumerate(top_pairs, start=1) if pair in evidence), None
        )
        top_hit_pairs = set(top_pairs[:hit_k])
        covered = sum(1 for pair in evidence if pair in top_hit_pairs)
        records.append(
            {
                "id": question["id"],
                "question": question["question"],
                "expected_sections": [f"{source}/{section}" for source, section in evidence],
                "retrieved": [
                    {
                        "rank": hit.rank,
                        "chunk_id": hit.chunk.chunk_id,
                        "source_id": hit.chunk.source_id,
                        "section_id": hit.chunk.section_id,
                        "score": hit.score,
                    }
                    for hit in hits
                ],
                f"hit@{hit_k}": first_rank is not None and first_rank <= hit_k,
                f"evidence_coverage@{hit_k}": covered / len(evidence) if evidence else 0.0,
                f"reciprocal_rank@{reciprocal_rank_k}": (
                    1.0 / first_rank
                    if first_rank is not None and first_rank <= reciprocal_rank_k
                    else 0.0
                ),
                "latency_ms": elapsed_ms,
            }
        )

    latencies = [record["latency_ms"] for record in records]
    return {
        "dataset_status": data["status"],
        "split": "dev",
        "question_count": len(records),
        "metrics": {
            f"hit@{hit_k}": sum(record[f"hit@{hit_k}"] for record in records) / len(records),
            f"evidence_group_coverage@{hit_k}": statistics.fmean(
                record[f"evidence_coverage@{hit_k}"] for record in records
            ),
            f"mrr@{reciprocal_rank_k}": statistics.fmean(
                record[f"reciprocal_rank@{reciprocal_rank_k}"] for record in records
            ),
            "latency_ms_mean": statistics.fmean(latencies),
            "latency_ms_median": statistics.median(latencies),
        },
        "records": records,
    }


def write_evaluation(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

