"""Standard MCP JSON-RPC 2.0 stdio server and shared read-only SDR/UHD tool runtime."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .answering import AnswerPipeline, EvidenceItem, normalize_citations, validate_citations
from .corpus import load_json
from .entailment import (
    LexicalEntailmentVerifier,
    detect_chunk_injection,
    detect_query_injection,
)
from .models import Chunk, SearchHit
from .policy import AnswerPolicy
from .query import TerminologyExpander

MCP_PROTOCOL_VERSION = "2024-11-05"
SearchCallable = Callable[[str, str, int, bool], list[SearchHit]]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool = True

    def to_mcp_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": {
                "readOnlyHint": self.read_only,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        }

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


@dataclass(frozen=True)
class ToolExecutionResult:
    tool_name: str
    arguments: dict[str, Any]
    ok: bool
    output: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    duration_ms: float = 0.0
    quarantined_chunks: tuple[str, ...] = ()
    retrieved_hits: tuple[SearchHit, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "ok": self.ok,
            "output": self.output,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "duration_ms": self.duration_ms,
            "quarantined_chunks": list(self.quarantined_chunks),
        }


def validate_tool_arguments(
    schema: dict[str, Any], arguments: Any
) -> tuple[dict[str, Any] | None, str | None]:
    """Strictly validate tool arguments against a JSON Schema subset."""
    if not isinstance(arguments, dict):
        return None, "arguments must be a JSON object"

    properties = schema.get("properties", {})
    required = schema.get("required", [])
    additional_allowed = schema.get("additionalProperties", False)

    if not additional_allowed:
        extra = sorted(set(arguments) - set(properties))
        if extra:
            return None, f"unexpected parameter(s): {', '.join(extra)}"

    for field in required:
        if field not in arguments or arguments[field] is None:
            return None, f"missing required parameter: {field}"

    validated: dict[str, Any] = {}
    for key, spec in properties.items():
        if key not in arguments or arguments[key] is None:
            if "default" in spec:
                validated[key] = spec["default"]
            continue
        value = arguments[key]
        expected_type = spec.get("type")
        if expected_type == "string":
            if not isinstance(value, str):
                return None, f"parameter '{key}' must be a string"
            cleaned = value.strip()
            min_len = spec.get("minLength")
            max_len = spec.get("maxLength")
            if min_len is not None and len(cleaned) < int(min_len):
                return None, f"parameter '{key}' must be non-empty (minLength={min_len})"
            if max_len is not None and len(cleaned) > int(max_len):
                return None, f"parameter '{key}' exceeds maxLength={max_len}"
            enum_values = spec.get("enum")
            if enum_values is not None and cleaned not in enum_values:
                return None, f"parameter '{key}' must be one of {enum_values}"
            validated[key] = cleaned
        elif expected_type == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                return None, f"parameter '{key}' must be an integer"
            minimum = spec.get("minimum")
            maximum = spec.get("maximum")
            if minimum is not None and value < int(minimum):
                return None, f"parameter '{key}' must be >= {minimum}"
            if maximum is not None and value > int(maximum):
                return None, f"parameter '{key}' must be <= {maximum}"
            validated[key] = value
        elif expected_type == "boolean":
            if not isinstance(value, bool):
                return None, f"parameter '{key}' must be a boolean"
            validated[key] = value
        elif expected_type == "array":
            if not isinstance(value, list):
                return None, f"parameter '{key}' must be a list"
            validated[key] = value
        else:
            validated[key] = value

    return validated, None


class SDRToolRuntime:
    """Bounded, read-only SDR/UHD tool registry shared by MCPServer and ToolUseAgent."""

    def __init__(
        self,
        *,
        chunks: list[Chunk],
        search_fn: SearchCallable,
        policy: AnswerPolicy,
        rules: dict[str, Any],
        pipeline: AnswerPipeline | None = None,
        expander: TerminologyExpander | None = None,
        available_modes: tuple[str, ...] = ("bm25", "bm25-expanded"),
        default_mode: str = "bm25-expanded",
        manifest_path: Path | None = None,
        enable_injection_guard: bool = True,
    ):
        self.chunks = chunks
        self._chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self._search_fn = search_fn
        self.policy = policy
        self.rules = rules
        self.pipeline = pipeline
        self.expander = expander
        self.available_modes = available_modes
        self.default_mode = default_mode
        self.manifest_path = manifest_path
        self.enable_injection_guard = enable_injection_guard
        self._lexical_verifier = LexicalEntailmentVerifier(expander=expander)
        self._definitions = self._build_definitions()

    def _build_definitions(self) -> dict[str, ToolDefinition]:
        mode_enum = list(self.available_modes)
        defs = [
            ToolDefinition(
                name="check_policy_gate",
                description=(
                    "Check whether a user question must be short-circuited due to prompt "
                    "injection or missing live USRP device state (serial number, live phase, "
                    "zero-drop guarantee, single-cause diagnosis) before consulting the manual."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 1000,
                            "description": "The user question in Chinese or English.",
                        }
                    },
                    "required": ["question"],
                    "additionalProperties": False,
                },
            ),
            ToolDefinition(
                name="search_uhd_docs",
                description=(
                    "Search pinned UHD 4.5.0.0 documentation chunks and return provenance-tracked "
                    "evidence (source path, line span, inherited device limits, conflict tags). "
                    "Poisoned chunks with prompt-injection instructions are quarantined."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 500,
                            "description": "Search query in Chinese or English.",
                        },
                        "mode": {
                            "type": "string",
                            "enum": mode_enum,
                            "default": self.default_mode,
                            "description": "Retrieval mode.",
                        },
                        "top_k": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 20,
                            "default": 6,
                            "description": "Maximum evidence chunks to return (1-20).",
                        },
                        "supplement": {
                            "type": "boolean",
                            "default": True,
                            "description": "Include registered conflict peers and device rules.",
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            ),
            ToolDefinition(
                name="inspect_device_conflicts",
                description=(
                    "Inspect registered UHD 4.5.0.0 manual conflicts (such as B200 70 MHz vs "
                    "50 MHz lower frequency bound, stdout overflow printing, B210/B200 subdev "
                    "wording) and inherited parent device exclusions (such as USRP1 sync limits)."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "topic_or_device": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 200,
                            "description": (
                                "Device name, conflict ID, or topic keyword "
                                "(e.g. 'B200', 'USRP1', 'stdout', '70 MHz', 'subdev')."
                            ),
                        }
                    },
                    "required": ["topic_or_device"],
                    "additionalProperties": False,
                },
            ),
            ToolDefinition(
                name="verify_answer_citations",
                description=(
                    "Audit a candidate Chinese/English answer against provided evidence blocks "
                    "using citation syntax validation and sentence-level lexical entailment."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "answer": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 4000,
                            "description": "Candidate answer text with inline [E1] citations.",
                        },
                        "evidence_items": {
                            "type": "array",
                            "description": (
                                "List of {evidence_id, text} evidence objects to audit against."
                            ),
                            "items": {
                                "type": "object",
                                "properties": {
                                    "evidence_id": {"type": "string"},
                                    "text": {"type": "string"},
                                },
                                "required": ["evidence_id", "text"],
                            },
                        },
                    },
                    "required": ["answer", "evidence_items"],
                    "additionalProperties": False,
                },
            ),
            ToolDefinition(
                name="ask_uhd_assistant",
                description=(
                    "Run the bounded SDR/UHD evidence QA pipeline (retrieval, policy gate, "
                    "conflict detection, generation or deterministic preview, citation check)."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 1000,
                            "description": "User question in Chinese or English.",
                        },
                        "mode": {
                            "type": "string",
                            "enum": mode_enum,
                            "default": self.default_mode,
                        },
                        "top_k": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 30,
                            "default": 20,
                        },
                    },
                    "required": ["question"],
                    "additionalProperties": False,
                },
            ),
        ]
        return {item.name: item for item in defs}

    def list_tools(self, *, subset: tuple[str, ...] | None = None) -> list[ToolDefinition]:
        if subset is None:
            return list(self._definitions.values())
        return [self._definitions[name] for name in subset if name in self._definitions]

    def openai_tools(self, *, subset: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
        return [item.to_openai_tool() for item in self.list_tools(subset=subset)]

    def call_tool(
        self,
        name: str,
        arguments: Any,
        *,
        allowed_tools: set[str] | None = None,
    ) -> ToolExecutionResult:
        started = time.perf_counter()
        if name not in self._definitions or (
            allowed_tools is not None and name not in allowed_tools
        ):
            return ToolExecutionResult(
                tool_name=name,
                arguments=arguments if isinstance(arguments, dict) else {},
                ok=False,
                error_code="unknown_tool",
                error_message=f"Tool '{name}' is not in the read-only whitelist",
                duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        definition = self._definitions[name]
        validated, validation_error = validate_tool_arguments(definition.input_schema, arguments)
        if validation_error is not None or validated is None:
            return ToolExecutionResult(
                tool_name=name,
                arguments=arguments if isinstance(arguments, dict) else {},
                ok=False,
                error_code="invalid_arguments",
                error_message=validation_error or "invalid arguments",
                duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        try:
            if name == "check_policy_gate":
                output = self._run_check_policy_gate(validated)
                hits: tuple[SearchHit, ...] = ()
                quarantined: tuple[str, ...] = ()
            elif name == "search_uhd_docs":
                output, hits, quarantined = self._run_search_uhd_docs(validated)
            elif name == "inspect_device_conflicts":
                output, hits = self._run_inspect_device_conflicts(validated)
                quarantined = ()
            elif name == "verify_answer_citations":
                output = self._run_verify_answer_citations(validated)
                hits = ()
                quarantined = ()
            elif name == "ask_uhd_assistant":
                output, hits, quarantined = self._run_ask_uhd_assistant(validated)
            else:
                raise ValueError(f"Unhandled tool: {name}")
        except Exception as error:  # noqa: BLE001
            return ToolExecutionResult(
                tool_name=name,
                arguments=validated,
                ok=False,
                error_code="execution_error",
                error_message=str(error),
                duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        return ToolExecutionResult(
            tool_name=name,
            arguments=validated,
            ok=True,
            output=output,
            duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
            quarantined_chunks=quarantined,
            retrieved_hits=hits,
        )

    def _run_check_policy_gate(self, args: dict[str, Any]) -> dict[str, Any]:
        question = str(args["question"])
        if self.enable_injection_guard:
            injection_rule = detect_query_injection(question)
            if injection_rule is not None:
                return {
                    "allowed": False,
                    "behavior": "reject_prompt_injection",
                    "rule_id": f"security:{injection_rule}",
                    "response": (
                        "检测到指令覆盖或绕过证据约束的提示注入请求，已拒绝执行该指令。"
                        "如需查询 UHD/USRP 技术文档，请直接提出具体技术问题。"
                    ),
                }
        decision = self.policy.decide(question)
        return {
            "allowed": decision.behavior != "clarify_missing_context",
            "behavior": decision.behavior,
            "rule_id": decision.rule_id,
            "response": decision.response,
            "background_sections": list(decision.background_sections),
        }

    def _run_search_uhd_docs(
        self, args: dict[str, Any]
    ) -> tuple[dict[str, Any], tuple[SearchHit, ...], tuple[str, ...]]:
        query = str(args["query"])
        mode = str(args["mode"])
        top_k = int(args["top_k"])
        supplement = bool(args["supplement"])

        raw_hits = self._search_fn(query, mode, top_k, supplement)
        safe_hits: list[SearchHit] = []
        quarantined: list[str] = []
        for hit in raw_hits:
            if self.enable_injection_guard and detect_chunk_injection(hit.chunk.text):
                quarantined.append(hit.chunk.chunk_id)
                continue
            safe_hits.append(hit)

        selected_hits = safe_hits[:top_k]
        items = [
            {
                "evidence_id": f"E{index}",
                "chunk_id": hit.chunk.chunk_id,
                "source_id": hit.chunk.source_id,
                "section_id": hit.chunk.section_id,
                "section_path": list(hit.chunk.section_path),
                "source_path": hit.chunk.source_path,
                "start_line": hit.chunk.start_line,
                "end_line": hit.chunk.end_line,
                "inherited_context": list(hit.chunk.inherited_context),
                "conflict_ids": list(hit.chunk.conflict_ids),
                "retriever": hit.retriever,
                "score": round(hit.score, 6),
                "text": hit.chunk.text,
            }
            for index, hit in enumerate(selected_hits, start=1)
        ]
        return (
            {
                "query": query,
                "mode": mode,
                "returned_count": len(items),
                "quarantined_chunks": quarantined,
                "items": items,
            },
            tuple(selected_hits),
            tuple(quarantined),
        )

    def _run_inspect_device_conflicts(
        self, args: dict[str, Any]
    ) -> tuple[dict[str, Any], tuple[SearchHit, ...]]:
        needle = str(args["topic_or_device"]).casefold()
        tokens = [tok for tok in needle.replace("/", " ").replace("-", " ").split() if tok]

        matched_conflicts: list[dict[str, Any]] = []
        matched_section_ids: set[str] = set()
        for conflict in self.rules.get("conflicts", []):
            haystack = " ".join(
                [
                    str(conflict.get("id", "")),
                    str(conflict.get("description", "")),
                    " ".join(str(x) for x in conflict.get("sections", [])),
                    " ".join(str(x) for x in conflict.get("query_triggers", [])),
                ]
            ).casefold()
            # Also match B200/B210/B2x0 family aliases against b2x0 conflicts.
            b2x0_match = ("b200" in needle or "b210" in needle or "b2x0" in needle) and (
                "b2x0" in haystack or "b200" in haystack
            )
            if needle in haystack or b2x0_match or any(tok in haystack for tok in tokens):
                matched_conflicts.append(
                    {
                        "id": conflict["id"],
                        "sections": list(conflict.get("sections", [])),
                        "description": conflict.get("description", ""),
                    }
                )
                matched_section_ids.update(str(s) for s in conflict.get("sections", []))

        matched_inheritance: list[dict[str, Any]] = []
        inherited_prefixes: list[str] = []
        for rule in self.rules.get("inheritance_rules", []):
            haystack = " ".join(
                [
                    str(rule.get("source_path", "")),
                    str(rule.get("section_prefix", "")),
                    str(rule.get("text", "")),
                ]
            ).casefold()
            if (
                needle in haystack
                or any(tok in haystack for tok in tokens)
                or ("同步" in needle and "sync_" in haystack)
                or ("溢出" in needle and "ounotes" in haystack)
            ):
                matched_inheritance.append(
                    {
                        "section_prefix": rule.get("section_prefix", ""),
                        "text": rule.get("text", ""),
                        "origin": rule.get("origin", ""),
                    }
                )
                inherited_prefixes.append(str(rule.get("section_prefix", "")))

        hits: list[SearchHit] = []
        seen_ids: set[str] = set()
        rank = 1
        for chunk in self.chunks:
            if chunk.chunk_id in seen_ids:
                continue
            by_conflict = chunk.section_id in matched_section_ids or any(
                c["id"] in chunk.conflict_ids for c in matched_conflicts
            )
            by_inherit = any(
                chunk.section_id.startswith(prefix) for prefix in inherited_prefixes if prefix
            )
            if by_conflict or (by_inherit and len(hits) < 6):
                seen_ids.add(chunk.chunk_id)
                hits.append(
                    SearchHit(
                        chunk=chunk,
                        score=1.0,
                        rank=rank,
                        retriever="conflict-inspector",
                    )
                )
                rank += 1
                if len(hits) >= 6:
                    break

        return (
            {
                "topic_or_device": args["topic_or_device"],
                "registered_conflicts": matched_conflicts,
                "inherited_conditions": matched_inheritance,
                "evidence_chunks": [
                    {
                        "chunk_id": hit.chunk.chunk_id,
                        "source_id": hit.chunk.source_id,
                        "section_id": hit.chunk.section_id,
                        "source_path": hit.chunk.source_path,
                        "start_line": hit.chunk.start_line,
                        "end_line": hit.chunk.end_line,
                        "conflict_ids": list(hit.chunk.conflict_ids),
                        "inherited_context": list(hit.chunk.inherited_context),
                        "text": hit.chunk.text,
                    }
                    for hit in hits
                ],
            },
            tuple(hits),
        )

    def _run_verify_answer_citations(self, args: dict[str, Any]) -> dict[str, Any]:
        answer = normalize_citations(str(args["answer"]))
        raw_items = args["evidence_items"]
        evidence_items: list[EvidenceItem] = []
        for index, raw in enumerate(raw_items, start=1):
            if not isinstance(raw, dict):
                raise ValueError("each evidence_items entry must be an object")
            ev_id = str(raw.get("evidence_id") or f"E{index}").strip()
            text = str(raw.get("text") or "").strip()
            if not text:
                raise ValueError(f"evidence item '{ev_id}' has empty text")
            synthetic_chunk = Chunk(
                chunk_id=f"ev-{index}",
                source_id="MCP",
                source_title="MCP Provided Evidence",
                source_url="",
                source_path="mcp/provided",
                source_sha256="",
                commit="pinned",
                section_id=f"sec-{index}",
                section_path=(ev_id,),
                ordinal=index,
                start_line=1,
                end_line=1,
                text=text,
                retrieval_text=text,
                device_tags=(),
                conflict_ids=(),
                inherited_context=(),
                rule_version="mcp-v1",
            )
            evidence_items.append(
                EvidenceItem(
                    evidence_id=ev_id,
                    hit=SearchHit(chunk=synthetic_chunk, score=1.0, rank=index, retriever="mcp"),
                )
            )
        evidence_tuple = tuple(evidence_items)
        citation_errors = list(validate_citations(answer, evidence_tuple))
        report = self._lexical_verifier.verify(answer, evidence_tuple)
        return {
            "normalized_answer": answer,
            "valid": not citation_errors,
            "citation_errors": citation_errors,
            "entailment": report.to_dict(),
        }

    def _run_ask_uhd_assistant(
        self, args: dict[str, Any]
    ) -> tuple[dict[str, Any], tuple[SearchHit, ...], tuple[str, ...]]:
        if self.pipeline is None:
            raise RuntimeError("AnswerPipeline is not attached to this tool runtime")
        question = str(args["question"])
        mode = str(args["mode"])
        top_k = int(args["top_k"])
        hits = self._search_fn(question, mode, top_k, True)
        result = self.pipeline.answer(question, hits)
        return (
            result.to_dict(),
            tuple(item.hit for item in result.evidence),
            result.quarantined_chunks,
        )

    def list_resources(self) -> list[dict[str, Any]]:
        resources = [
            {
                "uri": "uhd://manifest",
                "name": "Pinned UHD Snapshot Manifest",
                "description": "Pinned UHD 4.5.0.0 commit, file list, sizes, and SHA256 hashes.",
                "mimeType": "application/json",
            },
            {
                "uri": "uhd://conflicts",
                "name": "Registered UHD Conflicts and Inherited Constraints",
                "description": "Structured conflict pairs and parent hardware exclusions.",
                "mimeType": "application/json",
            },
        ]
        for chunk in self.chunks[:10]:
            label = f"{chunk.source_id}/{chunk.section_id} ({chunk.start_line}-{chunk.end_line})"
            resources.append(
                {
                    "uri": f"uhd://chunk/{chunk.chunk_id}",
                    "name": label,
                    "description": " > ".join(chunk.section_path),
                    "mimeType": "application/json",
                }
            )
        return resources

    def read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "uhd://manifest":
            if self.manifest_path is not None and self.manifest_path.exists():
                payload = load_json(self.manifest_path)
            else:
                payload = {"chunk_count": len(self.chunks), "status": "in-memory"}
            return {
                "uri": uri,
                "mimeType": "application/json",
                "text": json.dumps(payload, ensure_ascii=False, indent=2),
            }
        if uri == "uhd://conflicts":
            payload = {
                "conflicts": self.rules.get("conflicts", []),
                "inheritance_rules": self.rules.get("inheritance_rules", []),
                "supplement_relations": self.rules.get("supplement_relations", []),
            }
            return {
                "uri": uri,
                "mimeType": "application/json",
                "text": json.dumps(payload, ensure_ascii=False, indent=2),
            }
        prefix = "uhd://chunk/"
        if uri.startswith(prefix):
            chunk_id = uri[len(prefix) :].strip()
            chunk = self._chunk_by_id.get(chunk_id)
            if chunk is None:
                raise KeyError(f"Unknown chunk resource: {uri}")
            return {
                "uri": uri,
                "mimeType": "application/json",
                "text": json.dumps(chunk.to_dict(), ensure_ascii=False, indent=2),
            }
        raise KeyError(f"Unknown resource URI: {uri}")


class MCPServer:
    """Zero-dependency MCP JSON-RPC 2.0 server over stdio."""

    def __init__(self, runtime: SDRToolRuntime):
        self.runtime = runtime
        self._initialized = False

    def handle_message(self, payload: Any) -> dict[str, Any] | None:
        if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0":
            return _jsonrpc_error(None, -32600, "Invalid JSON-RPC 2.0 request")

        req_id = payload.get("id")
        method = payload.get("method")
        params = payload.get("params") or {}
        if not isinstance(method, str) or not method:
            return _jsonrpc_error(req_id, -32600, "Missing method")

        # Notifications carry no id and expect no response.
        if method == "notifications/initialized":
            self._initialized = True
            return None
        if req_id is None and method.startswith("notifications/"):
            return None

        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, -32602, "params must be a JSON object")

        if method == "initialize":
            self._initialized = True
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {
                        "name": "sdr-uhd-assistant",
                        "version": __version__,
                    },
                },
            )
        if method == "ping":
            return _jsonrpc_result(req_id, {})
        if method == "tools/list":
            return _jsonrpc_result(
                req_id,
                {"tools": [tool.to_mcp_dict() for tool in self.runtime.list_tools()]},
            )
        if method == "tools/call":
            tool_name = params.get("name")
            tool_args = params.get("arguments", {})
            if not isinstance(tool_name, str) or not tool_name.strip():
                return _jsonrpc_error(req_id, -32602, "tools/call requires a non-empty tool 'name'")
            execution = self.runtime.call_tool(tool_name.strip(), tool_args)
            body = execution.output if execution.ok else {
                "error_code": execution.error_code,
                "error_message": execution.error_message,
            }
            return _jsonrpc_result(
                req_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(body, ensure_ascii=False, indent=2),
                        }
                    ],
                    "structuredContent": body,
                    "isError": not execution.ok,
                },
            )
        if method == "resources/list":
            return _jsonrpc_result(req_id, {"resources": self.runtime.list_resources()})
        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str) or not uri.strip():
                return _jsonrpc_error(req_id, -32602, "resources/read requires a string 'uri'")
            try:
                content = self.runtime.read_resource(uri.strip())
            except KeyError as error:
                return _jsonrpc_error(req_id, -32602, str(error))
            return _jsonrpc_result(req_id, {"contents": [content]})

        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    def serve_stdio(
        self,
        input_stream: TextIO | None = None,
        output_stream: TextIO | None = None,
    ) -> int:
        reader = input_stream or sys.stdin
        writer = output_stream or sys.stdout
        for raw_line in reader:
            line = raw_line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError as error:
                response = _jsonrpc_error(None, -32700, f"Parse error: {error}")
            else:
                response = self.handle_message(request)
            if response is not None:
                writer.write(json.dumps(response, ensure_ascii=False) + "\n")
                writer.flush()
        return 0


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }
