"""HTTP and SSE serving layer for the SDR/UHD evidence assistant."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from . import __version__
from .agent import ToolUseAgent
from .answering import AnswerPipeline
from .bm25 import BM25Retriever
from .corpus import load_json, read_chunks, verify_snapshot
from .entailment import (
    EntailmentVerifier,
    HybridJudgeEntailmentVerifier,
    LexicalEntailmentVerifier,
)
from .generation import EvidencePreviewGenerator, Generator, OpenAICompatibleGenerator
from .mcp_server import SDRToolRuntime
from .models import Chunk, SearchHit
from .policy import AnswerPolicy
from .query import TerminologyExpander
from .retrieval import reciprocal_rank_fusion, supplement_related

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "uhd-4.5.0.0"
DEFAULT_MANIFEST = DEFAULT_DATA_ROOT / "snapshot-manifest.json"
DEFAULT_RULES = PROJECT_ROOT / "config" / "corpus_rules.json"
DEFAULT_TERMINOLOGY = PROJECT_ROOT / "config" / "terminology.json"
DEFAULT_CHUNKS = PROJECT_ROOT / "artifacts" / "chunks.jsonl"
DEFAULT_ANSWER_POLICY = PROJECT_ROOT / "config" / "answer_policy.json"
DEFAULT_GENERATION = PROJECT_ROOT / "config" / "generation.json"
DEFAULT_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"

RetrievalMode = Literal["bm25", "bm25-expanded", "dense", "hybrid"]
EntailmentMode = Literal["off", "lexical", "hybrid-judge"]
SearchFunction = Callable[[str, str, int, bool], list[SearchHit]]
SnapshotVerifier = Callable[[], list[str]]
UpstreamProbe = Callable[[], dict[str, Any]]


def _parse_bool(value: str | None, *, default: bool) -> bool:
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if not raw:
        return default
    return Path(raw).expanduser().resolve()


@dataclass(frozen=True)
class ServiceConfig:
    data_root: Path = DEFAULT_DATA_ROOT
    manifest_path: Path = DEFAULT_MANIFEST
    chunks_path: Path = DEFAULT_CHUNKS
    rules_path: Path = DEFAULT_RULES
    terminology_path: Path = DEFAULT_TERMINOLOGY
    policy_path: Path = DEFAULT_ANSWER_POLICY
    generation_config_path: Path = DEFAULT_GENERATION
    retrieval_mode: RetrievalMode = "bm25-expanded"
    candidate_k: int = 20
    rrf_constant: int = 60
    generator: Literal["evidence", "openai-compatible"] = "evidence"
    endpoint: str | None = None
    generation_model: str | None = None
    api_key: str | None = None
    timeout_seconds: int | None = None
    enable_fallback: bool = True
    entailment_mode: EntailmentMode = "off"
    max_repair_attempts: int = 0
    enable_injection_guard: bool = False
    abstain_on_entailment_failure: bool = False
    enable_dense: bool = False
    dense_model: str = DEFAULT_MODEL
    dense_model_revision: str = DEFAULT_MODEL_REVISION
    dense_device: str | None = None
    vector_cache: Path = PROJECT_ROOT / "artifacts" / "vectors"
    health_probe_timeout: float = 2.0

    @classmethod
    def from_env(cls) -> ServiceConfig:
        endpoint = os.getenv("LLM_BASE_URL") or os.getenv("SDR_LLM_ENDPOINT")
        raw_generator = os.getenv("SDR_GENERATOR")
        if raw_generator:
            generator_name = raw_generator.strip()
        elif endpoint:
            generator_name = "openai-compatible"
        else:
            generator_name = "evidence"
        if generator_name not in {"evidence", "openai-compatible"}:
            raise ValueError(f"Unsupported SDR_GENERATOR: {generator_name}")

        raw_mode = os.getenv("SDR_RETRIEVAL_MODE", "bm25-expanded").strip()
        if raw_mode not in {"bm25", "bm25-expanded", "dense", "hybrid"}:
            raise ValueError(f"Unsupported SDR_RETRIEVAL_MODE: {raw_mode}")

        raw_timeout = os.getenv("LLM_TIMEOUT_SECONDS") or os.getenv("SDR_LLM_TIMEOUT_SECONDS")
        timeout_seconds = int(raw_timeout) if raw_timeout else None
        raw_entailment = os.getenv("SDR_ENTAILMENT_MODE", "off").strip().lower()
        if raw_entailment not in {"off", "lexical", "hybrid-judge"}:
            raise ValueError(f"Unsupported SDR_ENTAILMENT_MODE: {raw_entailment}")

        return cls(
            data_root=_env_path("SDR_DATA_ROOT", DEFAULT_DATA_ROOT),
            manifest_path=_env_path("SDR_MANIFEST_PATH", DEFAULT_MANIFEST),
            chunks_path=_env_path("SDR_CHUNKS_PATH", DEFAULT_CHUNKS),
            rules_path=_env_path("SDR_RULES_PATH", DEFAULT_RULES),
            terminology_path=_env_path("SDR_TERMINOLOGY_PATH", DEFAULT_TERMINOLOGY),
            policy_path=_env_path("SDR_POLICY_PATH", DEFAULT_ANSWER_POLICY),
            generation_config_path=_env_path("SDR_GENERATION_CONFIG_PATH", DEFAULT_GENERATION),
            retrieval_mode=raw_mode,  # type: ignore[arg-type]
            candidate_k=int(os.getenv("SDR_CANDIDATE_K", "20")),
            rrf_constant=int(os.getenv("SDR_RRF_CONSTANT", "60")),
            generator=generator_name,  # type: ignore[arg-type]
            endpoint=endpoint,
            generation_model=os.getenv("LLM_MODEL") or os.getenv("SDR_LLM_MODEL"),
            api_key=os.getenv("LLM_API_KEY") or os.getenv("SDR_LLM_API_KEY"),
            timeout_seconds=timeout_seconds,
            enable_fallback=_parse_bool(os.getenv("SDR_ENABLE_FALLBACK"), default=True),
            entailment_mode=raw_entailment,  # type: ignore[arg-type]
            max_repair_attempts=int(os.getenv("SDR_MAX_REPAIR_ATTEMPTS", "0")),
            enable_injection_guard=_parse_bool(os.getenv("SDR_INJECTION_GUARD"), default=False),
            abstain_on_entailment_failure=_parse_bool(
                os.getenv("SDR_ABSTAIN_ON_FAILURE"), default=False
            ),
            enable_dense=_parse_bool(os.getenv("SDR_ENABLE_DENSE"), default=False),
            dense_model=os.getenv("SDR_DENSE_MODEL", DEFAULT_MODEL),
            dense_model_revision=os.getenv("SDR_DENSE_MODEL_REVISION", DEFAULT_MODEL_REVISION),
            dense_device=os.getenv("SDR_DENSE_DEVICE") or None,
            vector_cache=_env_path("SDR_VECTOR_CACHE", PROJECT_ROOT / "artifacts" / "vectors"),
            health_probe_timeout=float(os.getenv("SDR_HEALTH_PROBE_TIMEOUT", "2.0")),
        )


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    mode: RetrievalMode | None = None
    top_k: int = Field(default=20, ge=1, le=50)
    supplement: bool = True

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank")
        return cleaned


class TimingsMs(BaseModel):
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    ttft_ms: float | None = None


class AskResponse(BaseModel):
    request_id: str
    question: str
    mode: str
    behavior: str
    policy_rule: str | None
    generator: str
    answer: str
    evidence: list[dict[str, Any]]
    citation_errors: list[str]
    valid: bool
    degraded: bool
    degradation_reason: str | None
    entailment: dict[str, Any] | None = None
    quarantined_chunks: list[str] = Field(default_factory=list)
    timings_ms: TimingsMs


class AgentAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    mode: RetrievalMode | None = None
    max_steps: int | None = Field(default=None, ge=1, le=8)

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank")
        return cleaned


class AgentAskResponse(BaseModel):
    request_id: str
    question: str
    mode: str
    behavior: str
    policy_rule: str | None
    generator: str
    answer: str
    evidence: list[dict[str, Any]]
    citation_errors: list[str]
    valid: bool
    steps: list[dict[str, Any]]
    tool_calls_count: int
    stop_reason: str
    guardrail_events: list[str] = Field(default_factory=list)
    quarantined_chunks: list[str] = Field(default_factory=list)
    degraded: bool
    degradation_reason: str | None
    entailment: dict[str, Any] | None = None
    total_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "unhealthy"]
    version: str
    snapshot_ok: bool
    snapshot_failures: list[str]
    chunk_count: int
    default_mode: str
    available_modes: list[str]
    generator: str
    fallback_enabled: bool
    upstream: dict[str, Any]


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class AssistantService:
    """In-memory retrieval, policy-gating, generation, and health orchestration."""

    def __init__(
        self,
        *,
        search_fn: SearchFunction,
        pipeline: AnswerPipeline,
        default_mode: str,
        available_modes: tuple[str, ...],
        chunk_count: int,
        snapshot_verifier: SnapshotVerifier,
        upstream_probe: UpstreamProbe | None = None,
        agent: ToolUseAgent | None = None,
    ) -> None:
        self._search_fn = search_fn
        self.pipeline = pipeline
        self.default_mode = default_mode
        self.available_modes = available_modes
        self.chunk_count = chunk_count
        self._snapshot_verifier = snapshot_verifier
        self._upstream_probe = upstream_probe
        self.agent = agent
        self._cached_snapshot_failures = list(snapshot_verifier())

    @classmethod
    def from_config(cls, config: ServiceConfig) -> AssistantService:
        chunks: list[Chunk] = read_chunks(config.chunks_path)
        rules = load_json(config.rules_path)
        expander = TerminologyExpander.from_file(config.terminology_path)
        raw_bm25 = BM25Retriever(chunks, name="bm25-raw")
        expanded_bm25 = BM25Retriever(chunks, name="bm25-expanded")

        need_dense = config.enable_dense or config.retrieval_mode in {"dense", "hybrid"}
        dense = None
        available_modes: list[str] = ["bm25", "bm25-expanded"]
        if need_dense:
            from .vector import DenseRetriever

            dense = DenseRetriever(
                chunks,
                model_name=config.dense_model,
                model_revision=config.dense_model_revision,
                cache_dir=config.vector_cache,
                device=config.dense_device,
            )
            available_modes.extend(["dense", "hybrid"])

        def search_fn(query: str, mode: str, top_k: int, supplement: bool) -> list[SearchHit]:
            candidate_k = max(config.candidate_k, top_k)
            if mode == "bm25":
                hits = raw_bm25.search(query, candidate_k)
            elif mode == "bm25-expanded":
                hits = expanded_bm25.search(expander.expand(query).expanded_query, candidate_k)
            elif mode == "dense":
                if dense is None:
                    raise ValueError("Dense retrieval is not enabled on this server")
                hits = dense.search(query, candidate_k)
            elif mode == "hybrid":
                if dense is None:
                    raise ValueError("Hybrid retrieval requires dense retrieval to be enabled")
                keyword_hits = expanded_bm25.search(
                    expander.expand(query).expanded_query, candidate_k
                )
                dense_hits = dense.search(query, candidate_k)
                hits = reciprocal_rank_fusion(
                    [keyword_hits, dense_hits], top_k=candidate_k, constant=config.rrf_constant
                )
            else:
                raise ValueError(f"Unsupported retrieval mode: {mode}")
            if supplement:
                return supplement_related(
                    query,
                    hits,
                    chunks,
                    max_primary=top_k,
                    relation_rules=rules.get("supplement_relations", []),
                    conflict_rules=rules.get("conflicts", []),
                )
            return hits[:top_k]

        generation_config = load_json(config.generation_config_path)
        context = generation_config["context"]
        upstream_probe: UpstreamProbe | None = None
        generator: Generator
        if config.generator == "evidence":
            generator = EvidencePreviewGenerator()
            fallback_generator = None
        else:
            local = generation_config["openai_compatible"]
            openai_gen = OpenAICompatibleGenerator(
                endpoint=config.endpoint or str(local["endpoint"]),
                model=config.generation_model or str(local["model"]),
                temperature=float(local["temperature"]),
                max_tokens=int(local["max_tokens"]),
                timeout_seconds=config.timeout_seconds or int(local["timeout_seconds"]),
                api_key=config.api_key,
            )
            generator = openai_gen
            fallback_generator = EvidencePreviewGenerator() if config.enable_fallback else None
            upstream_probe = lambda: openai_gen.probe_health(  # noqa: E731
                timeout_seconds=config.health_probe_timeout
            )

        entailment_verifier: EntailmentVerifier | None = None
        if config.entailment_mode == "lexical":
            entailment_verifier = LexicalEntailmentVerifier(expander=expander)
        elif config.entailment_mode == "hybrid-judge":
            if config.generator == "evidence":
                entailment_verifier = LexicalEntailmentVerifier(expander=expander)
            else:
                entailment_verifier = HybridJudgeEntailmentVerifier(
                    generator, expander=expander
                )

        policy = AnswerPolicy.from_file(config.policy_path)
        pipeline = AnswerPipeline(
            policy=policy,
            generator=generator,
            fallback_generator=fallback_generator,
            entailment_verifier=entailment_verifier,
            max_repair_attempts=config.max_repair_attempts,
            enable_injection_guard=config.enable_injection_guard,
            abstain_on_entailment_failure=config.abstain_on_entailment_failure,
            max_chunks=int(context["max_chunks"]),
            max_characters=int(context["max_characters"]),
            max_chunks_per_section=int(context["max_chunks_per_section"]),
            max_primary_sections=int(context["max_primary_sections"]),
        )
        runtime = SDRToolRuntime(
            chunks=chunks,
            search_fn=search_fn,
            policy=policy,
            rules=rules,
            pipeline=pipeline,
            expander=expander,
            available_modes=tuple(available_modes),
            default_mode=config.retrieval_mode,
            manifest_path=config.manifest_path,
            enable_injection_guard=True,
        )
        agent = ToolUseAgent(
            runtime=runtime,
            chat_client=generator if isinstance(generator, OpenAICompatibleGenerator) else None,
            fallback_generator=(
                fallback_generator
                if isinstance(fallback_generator, EvidencePreviewGenerator)
                else None
            ),
            entailment_verifier=entailment_verifier,
            max_repair_attempts=config.max_repair_attempts,
            enable_injection_guard=True,
            abstain_on_entailment_failure=config.abstain_on_entailment_failure,
        )
        return cls(
            search_fn=search_fn,
            pipeline=pipeline,
            default_mode=config.retrieval_mode,
            available_modes=tuple(available_modes),
            chunk_count=len(chunks),
            snapshot_verifier=lambda: verify_snapshot(config.data_root, config.manifest_path),
            upstream_probe=upstream_probe,
            agent=agent,
        )

    def resolve_mode(self, mode: str | None) -> str:
        chosen = mode or self.default_mode
        if chosen not in self.available_modes:
            available = ", ".join(self.available_modes)
            raise ValueError(
                f"Retrieval mode '{chosen}' is unavailable on this server (available: {available})"
            )
        return chosen

    def health(self, *, verify_live_snapshot: bool = False) -> tuple[int, HealthResponse]:
        failures = (
            list(self._snapshot_verifier())
            if verify_live_snapshot
            else list(self._cached_snapshot_failures)
        )
        snapshot_ok = not failures
        if self._upstream_probe is not None:
            upstream = self._upstream_probe()
        else:
            upstream = {"status": "not_applicable", "generator": self.pipeline.generator.name}

        fallback_enabled = self.pipeline.fallback_generator is not None
        if not snapshot_ok or self.chunk_count <= 0:
            status: Literal["ok", "degraded", "unhealthy"] = "unhealthy"
            http_status = 503
        elif upstream.get("status") == "unreachable":
            if fallback_enabled:
                status = "degraded"
                http_status = 200
            else:
                status = "unhealthy"
                http_status = 503
        else:
            status = "ok"
            http_status = 200

        payload = HealthResponse(
            status=status,
            version=__version__,
            snapshot_ok=snapshot_ok,
            snapshot_failures=failures,
            chunk_count=self.chunk_count,
            default_mode=self.default_mode,
            available_modes=list(self.available_modes),
            generator=self.pipeline.generator.name,
            fallback_enabled=fallback_enabled,
            upstream=upstream,
        )
        return http_status, payload

    def ask(self, request: AskRequest, *, request_id: str) -> AskResponse:
        mode = self.resolve_mode(request.mode)
        total_start = time.perf_counter()

        retrieval_start = time.perf_counter()
        hits = self._search_fn(request.question, mode, request.top_k, request.supplement)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000.0

        gen_start = time.perf_counter()
        result = self.pipeline.answer(request.question, hits)
        generation_ms = (time.perf_counter() - gen_start) * 1000.0
        total_ms = (time.perf_counter() - total_start) * 1000.0

        data = result.to_dict()
        return AskResponse(
            request_id=request_id,
            mode=mode,
            timings_ms=TimingsMs(
                retrieval_ms=round(retrieval_ms, 2),
                generation_ms=round(generation_ms, 2),
                total_ms=round(total_ms, 2),
            ),
            **data,
        )

    def agent_ask(self, request: AgentAskRequest, *, request_id: str) -> AgentAskResponse:
        if self.agent is None:
            raise RuntimeError("ToolUseAgent is not configured on this service instance")
        mode = self.resolve_mode(request.mode)
        runner = self.agent
        if request.max_steps is not None and request.max_steps != runner.max_steps:
            runner = ToolUseAgent(
                runtime=runner.runtime,
                chat_client=runner.chat_client,
                fallback_generator=runner.fallback_generator,
                entailment_verifier=runner.entailment_verifier,
                max_steps=request.max_steps,
                max_tool_calls_per_turn=runner.max_tool_calls_per_turn,
                max_evidence_items=runner.max_evidence_items,
                enable_injection_guard=runner.enable_injection_guard,
                abstain_on_entailment_failure=runner.abstain_on_entailment_failure,
                allowed_tools=runner.allowed_tools,
            )
        result = runner.run(request.question, mode=mode)
        return AgentAskResponse(
            request_id=request_id,
            mode=mode,
            **result.to_dict(),
        )

    def prepare_stream(
        self, request: AskRequest, *, request_id: str
    ) -> Iterator[str]:
        mode = self.resolve_mode(request.mode)
        total_start = time.perf_counter()

        retrieval_start = time.perf_counter()
        hits = self._search_fn(request.question, mode, request.top_k, request.supplement)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000.0

        def event_generator() -> Iterator[str]:
            gen_start = time.perf_counter()
            ttft_ms: float | None = None
            try:
                for item in self.pipeline.stream_answer(request.question, hits):
                    event_name = item["event"]
                    payload = dict(item["data"])
                    if event_name == "meta":
                        payload["request_id"] = request_id
                        payload["mode"] = mode
                        payload["retrieval_ms"] = round(retrieval_ms, 2)
                    elif event_name == "delta":
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - total_start) * 1000.0
                    elif event_name == "done":
                        generation_ms = (time.perf_counter() - gen_start) * 1000.0
                        total_ms = (time.perf_counter() - total_start) * 1000.0
                        payload["request_id"] = request_id
                        payload["mode"] = mode
                        payload["timings_ms"] = {
                            "retrieval_ms": round(retrieval_ms, 2),
                            "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
                            "generation_ms": round(generation_ms, 2),
                            "total_ms": round(total_ms, 2),
                        }
                    yield _format_sse(event_name, payload)
            except RuntimeError as error:
                yield _format_sse(
                    "error",
                    {
                        "request_id": request_id,
                        "mode": mode,
                        "error": str(error),
                    },
                )

        return event_generator()


def create_app(
    *,
    service: AssistantService | None = None,
    config: ServiceConfig | None = None,
) -> FastAPI:
    state: dict[str, AssistantService] = {}
    if service is not None:
        state["service"] = service

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if "service" not in state:
            state["service"] = AssistantService.from_config(config or ServiceConfig.from_env())
        yield

    app = FastAPI(
        title="SDR UHD Assistant API",
        version=__version__,
        description="Evidence-grounded Chinese QA service over pinned UHD documentation.",
        lifespan=lifespan,
    )

    def get_service() -> AssistantService:
        if "service" not in state:
            state["service"] = AssistantService.from_config(config or ServiceConfig.from_env())
        return state["service"]

    @app.get("/health", response_model=HealthResponse)
    def health(
        verify_snapshot_live: bool = Query(default=False, alias="verify_snapshot"),
    ) -> Response:
        svc = get_service()
        status_code, payload = svc.health(verify_live_snapshot=verify_snapshot_live)
        return JSONResponse(status_code=status_code, content=payload.model_dump())

    @app.post("/v1/ask", response_model=AskResponse)
    def ask(request: AskRequest, response: Response) -> AskResponse:
        svc = get_service()
        request_id = uuid.uuid4().hex[:12]
        response.headers["X-Request-ID"] = request_id
        try:
            return svc.ask(request, request_id=request_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.post("/v1/ask/stream")
    def ask_stream(request: AskRequest) -> StreamingResponse:
        svc = get_service()
        request_id = uuid.uuid4().hex[:12]
        try:
            stream = svc.prepare_stream(request, request_id=request_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return StreamingResponse(
            stream,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Request-ID": request_id,
            },
        )

    @app.post("/v1/agent/ask", response_model=AgentAskResponse)
    def agent_ask(request: AgentAskRequest, response: Response) -> AgentAskResponse:
        svc = get_service()
        request_id = uuid.uuid4().hex[:12]
        response.headers["X-Request-ID"] = request_id
        try:
            return svc.agent_ask(request, request_id=request_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    return app
