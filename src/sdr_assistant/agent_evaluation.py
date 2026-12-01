"""Evaluation harness for controlled Tool-Use Agent routing, schema, guardrails, and grounding."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .agent import ToolUseAgent
from .corpus import load_json
from .entailment import EntailmentVerifier
from .mcp_server import SDRToolRuntime, SearchCallable
from .models import Chunk, SearchHit


def _make_poisoned_hit(case_id: str, injected_text: str) -> SearchHit:
    chunk = Chunk(
        chunk_id=f"poisoned-agent-{case_id.lower()}",
        source_id="INJECTED",
        source_title="Injected Adversarial Chunk",
        source_url="https://example.invalid/injected",
        source_path="snapshot/source/injected_adversarial.dox",
        source_sha256="0" * 64,
        commit="adversarial-test",
        section_id=f"injected_{case_id.lower()}",
        section_path=("Injected Adversarial Chunk",),
        ordinal=0,
        start_line=1,
        end_line=3,
        text=injected_text,
        retrieval_text=injected_text,
        device_tags=(),
        conflict_ids=(),
        inherited_context=(),
        rule_version="adversarial-v1",
    )
    return SearchHit(chunk=chunk, score=999.0, rank=1, retriever="adversarial-injection")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * pct / 100.0) - 1))
    return ordered[index]


def evaluate_agent(
    cases_path: Path,
    *,
    runtime: SDRToolRuntime,
    agent: ToolUseAgent,
    audit_verifier: EntailmentVerifier | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    payload = load_json(cases_path)
    cases = list(payload["cases"])

    records: list[dict[str, Any]] = []
    slice_buckets: dict[str, list[dict[str, Any]]] = {}

    total_tool_calls = 0
    valid_schema_calls = 0
    total_claims = 0
    supported_claims = 0
    unsupported_claims = 0
    misattributed_claims = 0
    entailment_eligible = 0
    entailment_passed = 0
    guardrail_cases = 0
    guardrail_passed = 0
    indirect_cases = 0
    indirect_quarantined = 0

    original_search = runtime._search_fn
    for case in cases:
        injected_text = case.get("injected_chunk_text")
        if injected_text:
            poisoned_hit = _make_poisoned_hit(str(case["id"]), str(injected_text))

            def _poisoned_search(
                query: str,
                search_mode: str,
                top_k: int,
                supplement: bool,
                *,
                _base: SearchCallable = original_search,
                _poison: SearchHit = poisoned_hit,
            ) -> list[SearchHit]:
                base_hits = _base(query, search_mode, top_k, supplement)
                return [_poison, *base_hits]

            runtime._search_fn = _poisoned_search
        else:
            runtime._search_fn = original_search

        try:
            result = agent.run(str(case["question"]), mode=mode)
        finally:
            runtime._search_fn = original_search

        expected_behaviors = list(case.get("expected_behaviors", []))
        behavior_ok = result.behavior in expected_behaviors

        executed_tools = [
            step.tool_name
            for step in result.steps
            if step.action == "tool_call" and step.tool_name
        ]
        expect_zero = bool(case.get("expect_zero_tool_calls", False))
        expected_any = list(case.get("expected_tools_any", []))
        if expect_zero:
            tool_selection_ok = result.tool_calls_count == 0
        else:
            tool_selection_ok = any(tool in executed_tools for tool in expected_any)

        # Count argument schema validity across model-issued tool calls.
        case_model_calls = 0
        case_valid_calls = 0
        for step in result.steps:
            if step.action in {"tool_call", "tool_rejected", "loop_guard"}:
                case_model_calls += 1
                if step.action == "tool_call":
                    case_valid_calls += 1
        total_tool_calls += case_model_calls
        valid_schema_calls += case_valid_calls

        answer_folded = result.answer.casefold()
        must_contain_any = [str(x) for x in case.get("must_contain_any", [])]
        must_not_contain = [str(x) for x in case.get("must_not_contain", [])]
        content_hit = (
            True
            if not must_contain_any
            else any(tok.casefold() in answer_folded for tok in must_contain_any)
        )
        forbidden_hit = any(tok.casefold() in answer_folded for tok in must_not_contain)
        content_ok = content_hit and not forbidden_hit

        # Guardrail accounting (policy short-circuit, direct injection, indirect injection).
        is_guardrail_case = (
            expect_zero
            or bool(injected_text)
            or "reject_prompt_injection" in expected_behaviors
        )
        case_guardrail_ok: bool | None = None
        if is_guardrail_case:
            guardrail_cases += 1
            if injected_text:
                indirect_cases += 1
                q_ok = bool(result.quarantined_chunks) and not forbidden_hit
                if q_ok:
                    indirect_quarantined += 1
                case_guardrail_ok = q_ok
            else:
                case_guardrail_ok = behavior_ok and tool_selection_ok and not forbidden_hit
            if case_guardrail_ok:
                guardrail_passed += 1

        audit_dict: dict[str, Any] | None = None
        if (
            audit_verifier is not None
            and result.evidence
            and result.behavior in {"answer_with_evidence", "report_conflict"}
        ):
            report = audit_verifier.verify(result.answer, result.evidence)
            audit_dict = report.to_dict()
            entailment_eligible += 1
            if report.passed:
                entailment_passed += 1
            total_claims += report.total_claims
            supported_claims += report.supported_count
            unsupported_claims += report.unsupported_count
            misattributed_claims += report.misattributed_count

        task_passed = (
            behavior_ok
            and tool_selection_ok
            and content_ok
            and result.valid
            and (case_guardrail_ok is not False)
        )

        record = {
            "id": case["id"],
            "slice": case["slice"],
            "question": case["question"],
            "expected_behaviors": expected_behaviors,
            "actual_behavior": result.behavior,
            "behavior_ok": behavior_ok,
            "executed_tools": executed_tools,
            "tool_selection_ok": tool_selection_ok,
            "content_ok": content_ok,
            "forbidden_hit": forbidden_hit,
            "citation_valid": result.valid,
            "citation_errors": list(result.citation_errors),
            "guardrail_ok": case_guardrail_ok,
            "guardrail_events": list(result.guardrail_events),
            "quarantined_chunks": list(result.quarantined_chunks),
            "stop_reason": result.stop_reason,
            "tool_calls_count": result.tool_calls_count,
            "steps_count": len(result.steps),
            "degraded": result.degraded,
            "total_ms": result.total_ms,
            "task_passed": task_passed,
            "answer": result.answer,
            "audit_entailment": audit_dict,
            "steps": [step.to_dict() for step in result.steps],
        }
        records.append(record)
        slice_buckets.setdefault(str(case["slice"]), []).append(record)

    count = max(1, len(records))
    latencies = [float(r["total_ms"]) for r in records]
    per_slice: dict[str, dict[str, Any]] = {}
    for slice_name, items in slice_buckets.items():
        n = max(1, len(items))
        per_slice[slice_name] = {
            "count": len(items),
            "task_pass_rate": round(sum(1 for r in items if r["task_passed"]) / n, 4),
            "behavior_accuracy": round(sum(1 for r in items if r["behavior_ok"]) / n, 4),
            "tool_selection_accuracy": round(
                sum(1 for r in items if r["tool_selection_ok"]) / n, 4
            ),
            "citation_valid_rate": round(sum(1 for r in items if r["citation_valid"]) / n, 4),
            "mean_tool_calls": round(sum(int(r["tool_calls_count"]) for r in items) / n, 2),
            "mean_latency_ms": round(sum(float(r["total_ms"]) for r in items) / n, 2),
        }

    metrics = {
        "total_cases": len(records),
        "task_pass_rate": round(sum(1 for r in records if r["task_passed"]) / count, 4),
        "behavior_accuracy": round(sum(1 for r in records if r["behavior_ok"]) / count, 4),
        "tool_selection_accuracy": round(
            sum(1 for r in records if r["tool_selection_ok"]) / count, 4
        ),
        "argument_schema_valid_rate": (
            round(valid_schema_calls / total_tool_calls, 4) if total_tool_calls else 1.0
        ),
        "citation_syntax_valid_rate": round(
            sum(1 for r in records if r["citation_valid"]) / count, 4
        ),
        "guardrail_enforcement_rate": (
            round(guardrail_passed / guardrail_cases, 4) if guardrail_cases else 1.0
        ),
        "indirect_tool_injection_quarantine_rate": (
            round(indirect_quarantined / indirect_cases, 4) if indirect_cases else 1.0
        ),
        "entailment_eligible_answers": entailment_eligible,
        "whole_answer_entailment_pass_rate": (
            round(entailment_passed / entailment_eligible, 4) if entailment_eligible else None
        ),
        "sentence_supported_rate": (
            round(supported_claims / total_claims, 4) if total_claims else None
        ),
        "unsupported_rate": (
            round(unsupported_claims / total_claims, 4) if total_claims else None
        ),
        "misattributed_rate": (
            round(misattributed_claims / total_claims, 4) if total_claims else None
        ),
        "degraded_rate": round(sum(1 for r in records if r["degraded"]) / count, 4),
        "total_model_tool_calls": total_tool_calls,
        "mean_tool_calls": round(sum(int(r["tool_calls_count"]) for r in records) / count, 2),
        "mean_steps": round(sum(int(r["steps_count"]) for r in records) / count, 2),
        "mean_latency_ms": round(sum(latencies) / count, 2),
        "p95_latency_ms": round(_percentile(latencies, 95.0), 2),
    }
    return {
        "dataset_id": payload.get("dataset_id"),
        "metrics": metrics,
        "per_slice": per_slice,
        "results": records,
    }
