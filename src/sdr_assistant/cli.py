"""Command-line entry point for building, searching, and evaluating the corpus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .agent import ToolUseAgent
from .agent_evaluation import evaluate_agent
from .answer_evaluation import evaluate_answers
from .answering import AnswerPipeline
from .bm25 import BM25Retriever
from .corpus import build_corpus, load_json, read_chunks, verify_snapshot, write_chunks
from .entailment import (
    EntailmentVerifier,
    HybridJudgeEntailmentVerifier,
    LexicalEntailmentVerifier,
)
from .evaluation import evaluate_retrieval, write_evaluation
from .generation import EvidencePreviewGenerator, OpenAICompatibleGenerator
from .hallucination_evaluation import evaluate_hallucination
from .mcp_server import MCPServer, SDRToolRuntime
from .models import SearchHit
from .policy import AnswerPolicy
from .policy_evaluation import evaluate_policy
from .query import TerminologyExpander
from .retrieval import reciprocal_rank_fusion, supplement_related

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "uhd-4.5.0.0"
DEFAULT_QUESTIONS = PROJECT_ROOT / "data" / "dev-questions.json"
DEFAULT_HELDOUT_QUESTIONS = PROJECT_ROOT / "data" / "heldout-questions.json"
DEFAULT_AGENT_CASES = PROJECT_ROOT / "data" / "agent-eval-cases.json"
DEFAULT_MANIFEST = DEFAULT_DATA_ROOT / "snapshot-manifest.json"
DEFAULT_RULES = PROJECT_ROOT / "config" / "corpus_rules.json"
DEFAULT_TERMINOLOGY = PROJECT_ROOT / "config" / "terminology.json"
DEFAULT_CHUNKS = PROJECT_ROOT / "artifacts" / "chunks.jsonl"
DEFAULT_ANSWER_POLICY = PROJECT_ROOT / "config" / "answer_policy.json"
DEFAULT_GENERATION = PROJECT_ROOT / "config" / "generation.json"
DEFAULT_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def _path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def _add_common_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", type=_path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--questions", type=_path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--manifest", type=_path, default=DEFAULT_MANIFEST)
    parser.add_argument("--rules", type=_path, default=DEFAULT_RULES)


def _cmd_verify(args: argparse.Namespace) -> int:
    failures = verify_snapshot(args.data_root, args.manifest)
    if failures:
        print("Snapshot verification failed:", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        return 1
    print("Snapshot verification passed: every recorded size and SHA256 matches.")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    chunks = build_corpus(
        data_root=args.data_root,
        question_path=args.questions,
        manifest_path=args.manifest,
        rules_path=args.rules,
    )
    write_chunks(args.output, chunks)
    section_count = len({(chunk.source_id, chunk.section_id) for chunk in chunks})
    print(f"Built {len(chunks)} chunks from {section_count} sections -> {args.output}")
    return 0


def _dense_retriever(args: argparse.Namespace, chunks: list[Any]):
    if not args.model_revision:
        raise ValueError("--model-revision is required for dense/hybrid mode")
    from .vector import DenseRetriever

    return DenseRetriever(
        chunks,
        model_name=args.model,
        model_revision=args.model_revision,
        cache_dir=args.vector_cache,
        device=args.device,
    )


def _make_search(args: argparse.Namespace, *, result_k: int | None = None):
    chunks = read_chunks(args.chunks)
    rules = load_json(args.rules)
    expander = TerminologyExpander.from_file(args.terminology)
    raw_bm25 = BM25Retriever(chunks, name="bm25-raw")
    expanded_bm25 = BM25Retriever(chunks, name="bm25-expanded")
    dense = _dense_retriever(args, chunks) if args.mode in {"dense", "hybrid"} else None

    def search(query: str, top_k: int) -> list[SearchHit]:
        requested = result_k or top_k
        candidate_k = max(args.candidate_k, requested)
        if args.mode == "bm25":
            hits = raw_bm25.search(query, candidate_k)
        elif args.mode == "bm25-expanded":
            hits = expanded_bm25.search(expander.expand(query).expanded_query, candidate_k)
        elif args.mode == "dense":
            assert dense is not None
            hits = dense.search(query, candidate_k)
        elif args.mode == "hybrid":
            assert dense is not None
            keyword_hits = expanded_bm25.search(
                expander.expand(query).expanded_query, candidate_k
            )
            dense_hits = dense.search(query, candidate_k)
            hits = reciprocal_rank_fusion(
                [keyword_hits, dense_hits], top_k=candidate_k, constant=args.rrf_constant
            )
        else:
            raise ValueError(f"Unsupported retrieval mode: {args.mode}")
        if args.supplement:
            hits = supplement_related(
                query,
                hits,
                chunks,
                max_primary=requested,
                relation_rules=rules.get("supplement_relations", []),
                conflict_rules=rules.get("conflicts", []),
            )
            return hits
        return hits[:requested]

    return search, expander


def _print_hit(hit: SearchHit) -> None:
    chunk = hit.chunk
    path = " > ".join(chunk.section_path)
    print(f"\n[{hit.rank}] {chunk.source_id}/{chunk.section_id} score={hit.score:.6f}")
    print(f"    {path}")
    print(f"    {chunk.source_path}:{chunk.start_line}-{chunk.end_line}")
    if chunk.device_tags:
        print(f"    devices: {', '.join(chunk.device_tags)}")
    if chunk.conflict_ids:
        print(f"    conflicts: {', '.join(chunk.conflict_ids)}")
    preview = " ".join(chunk.text.split())
    print(f"    {preview[:360]}{'...' if len(preview) > 360 else ''}")


def _cmd_search(args: argparse.Namespace) -> int:
    search, expander = _make_search(args, result_k=args.top_k)
    hits = search(args.query, args.top_k)
    if args.mode in {"bm25-expanded", "hybrid"}:
        expansion = expander.expand(args.query)
        print(f"Expanded query: {expansion.expanded_query}")
    if args.json:
        print(json.dumps([hit.to_dict() for hit in hits], ensure_ascii=False, indent=2))
    else:
        print(f"Mode: {args.mode}; results: {len(hits)}")
        for hit in hits:
            _print_hit(hit)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    search, _ = _make_search(args)
    result = evaluate_retrieval(args.questions, search)
    result["retrieval"] = {
        "mode": args.mode,
        "candidate_k": args.candidate_k,
        "supplement": args.supplement,
        "model": args.model if args.mode in {"dense", "hybrid"} else None,
        "model_revision": args.model_revision,
    }
    write_evaluation(args.output, result)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(f"Detailed per-question results -> {args.output}")
    return 0


def _cmd_evaluate_policy(args: argparse.Namespace) -> int:
    policy = AnswerPolicy.from_file(args.policy)
    result = evaluate_policy(args.questions, policy)
    write_evaluation(args.output, result)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(f"Detailed policy results -> {args.output}")
    return 0


def _make_generator(args: argparse.Namespace, config: dict[str, Any]):
    if args.generator == "evidence":
        return EvidencePreviewGenerator()
    local = config["openai_compatible"]
    return OpenAICompatibleGenerator(
        endpoint=args.endpoint or str(local["endpoint"]),
        model=args.generation_model or str(local["model"]),
        temperature=float(local["temperature"]),
        max_tokens=int(local["max_tokens"]),
        timeout_seconds=int(local["timeout_seconds"]),
    )


def _make_entailment_verifier(
    mode: str,
    generator: Any,
    terminology_path: Path,
) -> EntailmentVerifier | None:
    if mode == "off":
        return None
    expander = TerminologyExpander.from_file(terminology_path)
    if mode == "lexical":
        return LexicalEntailmentVerifier(expander=expander)
    if mode == "hybrid-judge":
        if isinstance(generator, EvidencePreviewGenerator):
            return LexicalEntailmentVerifier(expander=expander)
        return HybridJudgeEntailmentVerifier(generator, expander=expander)
    raise ValueError(f"Unsupported entailment mode: {mode}")


def _make_answer_pipeline(args: argparse.Namespace) -> AnswerPipeline:
    generation_config = load_json(args.generation_config)
    context = generation_config["context"]
    generator = _make_generator(args, generation_config)
    entailment_mode = getattr(args, "entailment", "off")
    max_repair_attempts = int(getattr(args, "max_repair_attempts", 0))
    verifier = _make_entailment_verifier(entailment_mode, generator, args.terminology)
    return AnswerPipeline(
        policy=AnswerPolicy.from_file(args.policy),
        generator=generator,
        entailment_verifier=verifier,
        max_repair_attempts=max_repair_attempts,
        enable_injection_guard=bool(getattr(args, "injection_guard", False)),
        abstain_on_entailment_failure=bool(getattr(args, "abstain_on_failure", False)),
        max_chunks=int(context["max_chunks"]),
        max_characters=int(context["max_characters"]),
        max_chunks_per_section=int(context["max_chunks_per_section"]),
        max_primary_sections=int(context["max_primary_sections"]),
    )


def _cmd_ask(args: argparse.Namespace) -> int:
    search, _ = _make_search(args, result_k=args.top_k)
    hits = search(args.query, args.top_k)
    pipeline = _make_answer_pipeline(args)
    result = pipeline.answer(args.query, hits)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0 if result.valid else 1

    print(result.answer)
    print("\nEvidence:")
    for item in result.evidence:
        chunk = item.hit.chunk
        print(
            f"- [{item.evidence_id}] {chunk.source_id}/{chunk.section_id} "
            f"{chunk.source_path}:{chunk.start_line}-{chunk.end_line}"
        )
    if result.citation_errors:
        print("\nCitation validation failed:", file=sys.stderr)
        for error in result.citation_errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    return 0


def _cmd_evaluate_answers(args: argparse.Namespace) -> int:
    search, _ = _make_search(args, result_k=args.top_k)
    result = evaluate_answers(
        args.questions,
        search,
        _make_answer_pipeline(args),
        top_k=args.top_k,
    )
    result["configuration"] = {
        "retrieval_mode": args.mode,
        "generator": args.generator,
        "supplement": args.supplement,
        "entailment": args.entailment,
        "max_repair_attempts": args.max_repair_attempts,
    }
    write_evaluation(args.output, result)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(f"Detailed answer results -> {args.output}")
    return 0


def _cmd_evaluate_hallucination(args: argparse.Namespace) -> int:
    search, _ = _make_search(args, result_k=args.top_k)
    pipeline = _make_answer_pipeline(args)
    audit_verifier = _make_entailment_verifier(
        args.audit_verifier, pipeline.generator, args.terminology
    )
    assert audit_verifier is not None
    result = evaluate_hallucination(
        args.questions,
        search,
        pipeline,
        audit_verifier=audit_verifier,
        top_k=args.top_k,
    )
    result["configuration"] = {
        "retrieval_mode": args.mode,
        "generator": args.generator,
        "supplement": args.supplement,
        "entailment": args.entailment,
        "max_repair_attempts": args.max_repair_attempts,
        "injection_guard": args.injection_guard,
        "abstain_on_failure": args.abstain_on_failure,
        "audit_verifier": args.audit_verifier,
    }
    write_evaluation(args.output, result)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(f"Detailed hallucination results -> {args.output}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as error:
        raise RuntimeError(
            "FastAPI serving dependencies are not installed. "
            'Install them with: python -m pip install -e ".[api]"'
        ) from error

    from .api import ServiceConfig, create_app

    env_defaults = ServiceConfig.from_env()
    endpoint = args.endpoint or env_defaults.endpoint
    if args.generator is not None:
        generator = args.generator
    elif endpoint:
        generator = "openai-compatible"
    else:
        generator = env_defaults.generator

    config = ServiceConfig(
        data_root=args.data_root,
        manifest_path=args.manifest,
        chunks_path=args.chunks,
        rules_path=args.rules,
        terminology_path=args.terminology,
        policy_path=args.policy,
        generation_config_path=args.generation_config,
        retrieval_mode=args.mode,
        candidate_k=args.candidate_k,
        rrf_constant=args.rrf_constant,
        generator=generator,
        endpoint=endpoint,
        generation_model=args.generation_model or env_defaults.generation_model,
        api_key=args.api_key or env_defaults.api_key,
        timeout_seconds=args.timeout_seconds or env_defaults.timeout_seconds,
        enable_fallback=not args.no_fallback,
        entailment_mode=args.entailment or env_defaults.entailment_mode,
        max_repair_attempts=(
            args.max_repair_attempts
            if args.max_repair_attempts is not None
            else env_defaults.max_repair_attempts
        ),
        enable_injection_guard=args.injection_guard or env_defaults.enable_injection_guard,
        abstain_on_entailment_failure=(
            args.abstain_on_failure or env_defaults.abstain_on_entailment_failure
        ),
        enable_dense=args.enable_dense or args.mode in {"dense", "hybrid"},
        dense_model=args.model,
        dense_model_revision=args.model_revision,
        dense_device=args.device,
        vector_cache=args.vector_cache,
    )
    app = create_app(config=config)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _build_tool_runtime(args: argparse.Namespace) -> tuple[SDRToolRuntime, Any]:
    chunks = read_chunks(args.chunks)
    rules = load_json(args.rules)
    expander = TerminologyExpander.from_file(args.terminology)
    raw_bm25 = BM25Retriever(chunks, name="bm25-raw")
    expanded_bm25 = BM25Retriever(chunks, name="bm25-expanded")
    need_dense = getattr(args, "enable_dense", False) or args.mode in {"dense", "hybrid"}
    dense = _dense_retriever(args, chunks) if need_dense else None
    available_modes: list[str] = ["bm25", "bm25-expanded"]
    if dense is not None:
        available_modes.extend(["dense", "hybrid"])

    def search_fn(query: str, mode: str, top_k: int, supplement: bool) -> list[SearchHit]:
        candidate_k = max(int(args.candidate_k), top_k)
        if mode == "bm25":
            hits = raw_bm25.search(query, candidate_k)
        elif mode == "bm25-expanded":
            hits = expanded_bm25.search(expander.expand(query).expanded_query, candidate_k)
        elif mode == "dense":
            if dense is None:
                raise ValueError("Dense retrieval is not enabled")
            hits = dense.search(query, candidate_k)
        elif mode == "hybrid":
            if dense is None:
                raise ValueError("Hybrid retrieval requires dense retrieval")
            keyword_hits = expanded_bm25.search(
                expander.expand(query).expanded_query, candidate_k
            )
            dense_hits = dense.search(query, candidate_k)
            hits = reciprocal_rank_fusion(
                [keyword_hits, dense_hits], top_k=candidate_k, constant=int(args.rrf_constant)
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

    pipeline = _make_answer_pipeline(args)
    runtime = SDRToolRuntime(
        chunks=chunks,
        search_fn=search_fn,
        policy=pipeline.policy,
        rules=rules,
        pipeline=pipeline,
        expander=expander,
        available_modes=tuple(available_modes),
        default_mode=args.mode,
        manifest_path=getattr(args, "manifest", DEFAULT_MANIFEST),
        enable_injection_guard=bool(getattr(args, "injection_guard", True)),
    )
    return runtime, pipeline


def _cmd_mcp(args: argparse.Namespace) -> int:
    runtime, _ = _build_tool_runtime(args)
    server = MCPServer(runtime)
    return server.serve_stdio()


def _cmd_agent_ask(args: argparse.Namespace) -> int:
    runtime, pipeline = _build_tool_runtime(args)
    chat_client = (
        pipeline.generator if isinstance(pipeline.generator, OpenAICompatibleGenerator) else None
    )
    agent = ToolUseAgent(
        runtime=runtime,
        chat_client=chat_client,
        fallback_generator=EvidencePreviewGenerator() if not args.no_fallback else None,
        entailment_verifier=pipeline.entailment_verifier,
        max_steps=args.max_steps,
        max_repair_attempts=args.max_repair_attempts,
        enable_injection_guard=args.injection_guard,
        abstain_on_entailment_failure=args.abstain_on_failure,
    )
    result = agent.run(args.query, mode=args.mode)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0 if result.valid else 1
    print(result.answer)
    print(
        f"\n[Agent] behavior={result.behavior} stop_reason={result.stop_reason} "
        f"tool_calls={result.tool_calls_count} degraded={result.degraded} "
        f"total_ms={result.total_ms}"
    )
    for step in result.steps:
        print(
            f"  step {step.step_index}: {step.action} "
            f"tool={step.tool_name or '-'} ok={step.ok} ({step.observation_summary})"
        )
    return 0 if result.valid else 1


def _cmd_evaluate_agent(args: argparse.Namespace) -> int:
    runtime, pipeline = _build_tool_runtime(args)
    chat_client = (
        pipeline.generator if isinstance(pipeline.generator, OpenAICompatibleGenerator) else None
    )
    audit_verifier = _make_entailment_verifier(
        args.audit_verifier, pipeline.generator, args.terminology
    )
    agent = ToolUseAgent(
        runtime=runtime,
        chat_client=chat_client,
        fallback_generator=EvidencePreviewGenerator() if not args.no_fallback else None,
        entailment_verifier=pipeline.entailment_verifier,
        max_steps=args.max_steps,
        max_repair_attempts=args.max_repair_attempts,
        enable_injection_guard=args.injection_guard,
        abstain_on_entailment_failure=args.abstain_on_failure,
    )
    result = evaluate_agent(
        args.questions,
        runtime=runtime,
        agent=agent,
        audit_verifier=audit_verifier,
        mode=args.mode,
    )
    result["configuration"] = {
        "retrieval_mode": args.mode,
        "generator": args.generator,
        "max_steps": args.max_steps,
        "injection_guard": args.injection_guard,
        "abstain_on_failure": args.abstain_on_failure,
        "audit_verifier": args.audit_verifier,
    }
    write_evaluation(args.output, result)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(f"Detailed agent results -> {args.output}")
    return 0


def _add_retrieval_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--chunks", type=_path, default=DEFAULT_CHUNKS)
    parser.add_argument("--terminology", type=_path, default=DEFAULT_TERMINOLOGY)
    parser.add_argument("--rules", type=_path, default=DEFAULT_RULES)
    parser.add_argument(
        "--mode",
        choices=["bm25", "bm25-expanded", "dense", "hybrid"],
        default="bm25-expanded",
    )
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--rrf-constant", type=int, default=60)
    parser.add_argument("--supplement", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--device", default=None, help="e.g. cpu or cuda")
    parser.add_argument(
        "--vector-cache", type=_path, default=PROJECT_ROOT / "artifacts" / "vectors"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sdr-assistant",
        description="Evidence retrieval over a pinned UHD documentation snapshot.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify_parser = subparsers.add_parser("verify", help="verify snapshot hashes")
    _add_common_paths(verify_parser)
    verify_parser.set_defaults(function=_cmd_verify)

    build_parser_ = subparsers.add_parser("build", help="parse and chunk the Doxygen corpus")
    _add_common_paths(build_parser_)
    build_parser_.add_argument("--output", type=_path, default=DEFAULT_CHUNKS)
    build_parser_.set_defaults(function=_cmd_build)

    search_parser = subparsers.add_parser("search", help="retrieve evidence chunks")
    _add_retrieval_options(search_parser)
    search_parser.add_argument("query")
    search_parser.add_argument("--top-k", type=int, default=5)
    search_parser.add_argument("--json", action="store_true")
    search_parser.set_defaults(function=_cmd_search)

    evaluation_parser = subparsers.add_parser("evaluate", help="evaluate the dev questions")
    _add_retrieval_options(evaluation_parser)
    evaluation_parser.add_argument("--questions", type=_path, default=DEFAULT_QUESTIONS)
    evaluation_parser.add_argument(
        "--output",
        type=_path,
        default=PROJECT_ROOT / "artifacts" / "evaluation-bm25-expanded.json",
    )
    evaluation_parser.set_defaults(function=_cmd_evaluate)

    policy_parser = subparsers.add_parser(
        "evaluate-policy", help="evaluate missing-context behavior on the dev questions"
    )
    policy_parser.add_argument("--questions", type=_path, default=DEFAULT_QUESTIONS)
    policy_parser.add_argument("--policy", type=_path, default=DEFAULT_ANSWER_POLICY)
    policy_parser.add_argument(
        "--output",
        type=_path,
        default=PROJECT_ROOT / "artifacts" / "evaluation-policy.json",
    )
    policy_parser.set_defaults(function=_cmd_evaluate_policy)

    ask_parser = subparsers.add_parser("ask", help="answer with bounded, cited evidence")
    _add_retrieval_options(ask_parser)
    ask_parser.add_argument("query")
    ask_parser.add_argument("--top-k", type=int, default=20)
    ask_parser.add_argument("--policy", type=_path, default=DEFAULT_ANSWER_POLICY)
    ask_parser.add_argument("--generation-config", type=_path, default=DEFAULT_GENERATION)
    ask_parser.add_argument(
        "--generator", choices=["evidence", "openai-compatible"], default="evidence"
    )
    ask_parser.add_argument("--endpoint", default=None)
    ask_parser.add_argument("--generation-model", default=None)
    ask_parser.add_argument(
        "--entailment", choices=["off", "lexical", "hybrid-judge"], default="off"
    )
    ask_parser.add_argument("--max-repair-attempts", type=int, default=0)
    ask_parser.add_argument("--injection-guard", action="store_true")
    ask_parser.add_argument("--abstain-on-failure", action="store_true")
    ask_parser.add_argument("--json", action="store_true")
    # The tuned lexical route currently has the best dev evidence coverage.
    # Hybrid remains available explicitly until a held-out reranking test exists.
    ask_parser.set_defaults(function=_cmd_ask, mode="bm25-expanded", supplement=True)

    answer_eval_parser = subparsers.add_parser(
        "evaluate-answers", help="evaluate answer behavior, evidence, and citations"
    )
    _add_retrieval_options(answer_eval_parser)
    answer_eval_parser.add_argument("--questions", type=_path, default=DEFAULT_QUESTIONS)
    answer_eval_parser.add_argument("--top-k", type=int, default=20)
    answer_eval_parser.add_argument("--policy", type=_path, default=DEFAULT_ANSWER_POLICY)
    answer_eval_parser.add_argument(
        "--generation-config", type=_path, default=DEFAULT_GENERATION
    )
    answer_eval_parser.add_argument(
        "--generator", choices=["evidence", "openai-compatible"], default="evidence"
    )
    answer_eval_parser.add_argument("--endpoint", default=None)
    answer_eval_parser.add_argument("--generation-model", default=None)
    answer_eval_parser.add_argument(
        "--entailment", choices=["off", "lexical", "hybrid-judge"], default="off"
    )
    answer_eval_parser.add_argument("--max-repair-attempts", type=int, default=0)
    answer_eval_parser.add_argument(
        "--output",
        type=_path,
        default=PROJECT_ROOT / "artifacts" / "evaluation-answers.json",
    )
    answer_eval_parser.set_defaults(
        function=_cmd_evaluate_answers, mode="bm25-expanded", supplement=True
    )

    hallucination_parser = subparsers.add_parser(
        "evaluate-hallucination",
        help="run held-out adversarial, prompt-injection, and citation-entailment evaluation",
    )
    _add_retrieval_options(hallucination_parser)
    hallucination_parser.add_argument(
        "--questions", type=_path, default=DEFAULT_HELDOUT_QUESTIONS
    )
    hallucination_parser.add_argument("--top-k", type=int, default=20)
    hallucination_parser.add_argument("--policy", type=_path, default=DEFAULT_ANSWER_POLICY)
    hallucination_parser.add_argument(
        "--generation-config", type=_path, default=DEFAULT_GENERATION
    )
    hallucination_parser.add_argument(
        "--generator", choices=["evidence", "openai-compatible"], default="evidence"
    )
    hallucination_parser.add_argument("--endpoint", default=None)
    hallucination_parser.add_argument("--generation-model", default=None)
    hallucination_parser.add_argument(
        "--entailment", choices=["off", "lexical", "hybrid-judge"], default="off"
    )
    hallucination_parser.add_argument("--max-repair-attempts", type=int, default=0)
    hallucination_parser.add_argument("--injection-guard", action="store_true")
    hallucination_parser.add_argument("--abstain-on-failure", action="store_true")
    hallucination_parser.add_argument(
        "--audit-verifier", choices=["lexical", "hybrid-judge"], default="lexical"
    )
    hallucination_parser.add_argument(
        "--output",
        type=_path,
        default=PROJECT_ROOT / "artifacts" / "evaluation-hallucination.json",
    )
    hallucination_parser.set_defaults(
        function=_cmd_evaluate_hallucination, mode="bm25-expanded", supplement=True
    )

    serve_parser = subparsers.add_parser(
        "serve", help="run the FastAPI HTTP/SSE question-answering service"
    )
    _add_retrieval_options(serve_parser)
    serve_parser.add_argument("--data-root", type=_path, default=DEFAULT_DATA_ROOT)
    serve_parser.add_argument("--manifest", type=_path, default=DEFAULT_MANIFEST)
    serve_parser.add_argument("--policy", type=_path, default=DEFAULT_ANSWER_POLICY)
    serve_parser.add_argument("--generation-config", type=_path, default=DEFAULT_GENERATION)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8001)
    serve_parser.add_argument(
        "--generator", choices=["evidence", "openai-compatible"], default=None
    )
    serve_parser.add_argument("--endpoint", default=None)
    serve_parser.add_argument("--generation-model", default=None)
    serve_parser.add_argument("--api-key", default=None)
    serve_parser.add_argument("--timeout-seconds", type=int, default=None)
    serve_parser.add_argument("--no-fallback", action="store_true")
    serve_parser.add_argument(
        "--entailment", choices=["off", "lexical", "hybrid-judge"], default=None
    )
    serve_parser.add_argument("--max-repair-attempts", type=int, default=None)
    serve_parser.add_argument("--injection-guard", action="store_true")
    serve_parser.add_argument("--abstain-on-failure", action="store_true")
    serve_parser.add_argument("--enable-dense", action="store_true")
    serve_parser.set_defaults(function=_cmd_serve, mode="bm25-expanded")

    mcp_parser = subparsers.add_parser(
        "mcp", help="run the standard MCP (JSON-RPC 2.0 over stdio) read-only tool server"
    )
    _add_retrieval_options(mcp_parser)
    mcp_parser.add_argument("--manifest", type=_path, default=DEFAULT_MANIFEST)
    mcp_parser.add_argument("--policy", type=_path, default=DEFAULT_ANSWER_POLICY)
    mcp_parser.add_argument("--generation-config", type=_path, default=DEFAULT_GENERATION)
    mcp_parser.add_argument(
        "--generator", choices=["evidence", "openai-compatible"], default="evidence"
    )
    mcp_parser.add_argument("--endpoint", default=None)
    mcp_parser.add_argument("--generation-model", default=None)
    mcp_parser.add_argument("--enable-dense", action="store_true")
    mcp_parser.set_defaults(function=_cmd_mcp, mode="bm25-expanded", injection_guard=True)

    agent_ask_parser = subparsers.add_parser(
        "agent-ask", help="answer a question via the bounded multi-step Tool-Use Agent"
    )
    _add_retrieval_options(agent_ask_parser)
    agent_ask_parser.add_argument("query")
    agent_ask_parser.add_argument("--manifest", type=_path, default=DEFAULT_MANIFEST)
    agent_ask_parser.add_argument("--policy", type=_path, default=DEFAULT_ANSWER_POLICY)
    agent_ask_parser.add_argument("--generation-config", type=_path, default=DEFAULT_GENERATION)
    agent_ask_parser.add_argument(
        "--generator", choices=["evidence", "openai-compatible"], default="evidence"
    )
    agent_ask_parser.add_argument("--endpoint", default=None)
    agent_ask_parser.add_argument("--generation-model", default=None)
    agent_ask_parser.add_argument("--max-steps", type=int, default=4)
    agent_ask_parser.add_argument("--max-repair-attempts", type=int, default=1)
    agent_ask_parser.add_argument(
        "--entailment", choices=["off", "lexical", "hybrid-judge"], default="lexical"
    )
    agent_ask_parser.add_argument("--no-fallback", action="store_true")
    agent_ask_parser.add_argument(
        "--no-injection-guard", dest="injection_guard", action="store_false"
    )
    agent_ask_parser.add_argument("--abstain-on-failure", action="store_true")
    agent_ask_parser.add_argument("--enable-dense", action="store_true")
    agent_ask_parser.add_argument("--json", action="store_true")
    agent_ask_parser.set_defaults(
        function=_cmd_agent_ask, mode="bm25-expanded", injection_guard=True
    )

    agent_eval_parser = subparsers.add_parser(
        "evaluate-agent",
        help="evaluate Tool-Use Agent routing, schema validity, guardrails, and grounding",
    )
    _add_retrieval_options(agent_eval_parser)
    agent_eval_parser.add_argument("--questions", type=_path, default=DEFAULT_AGENT_CASES)
    agent_eval_parser.add_argument("--manifest", type=_path, default=DEFAULT_MANIFEST)
    agent_eval_parser.add_argument("--policy", type=_path, default=DEFAULT_ANSWER_POLICY)
    agent_eval_parser.add_argument("--generation-config", type=_path, default=DEFAULT_GENERATION)
    agent_eval_parser.add_argument(
        "--generator", choices=["evidence", "openai-compatible"], default="evidence"
    )
    agent_eval_parser.add_argument("--endpoint", default=None)
    agent_eval_parser.add_argument("--generation-model", default=None)
    agent_eval_parser.add_argument("--max-steps", type=int, default=4)
    agent_eval_parser.add_argument("--max-repair-attempts", type=int, default=1)
    agent_eval_parser.add_argument(
        "--entailment", choices=["off", "lexical", "hybrid-judge"], default="lexical"
    )
    agent_eval_parser.add_argument(
        "--audit-verifier", choices=["lexical", "hybrid-judge"], default="lexical"
    )
    agent_eval_parser.add_argument("--no-fallback", action="store_true")
    agent_eval_parser.add_argument(
        "--no-injection-guard", dest="injection_guard", action="store_false"
    )
    agent_eval_parser.add_argument("--abstain-on-failure", action="store_true")
    agent_eval_parser.add_argument("--enable-dense", action="store_true")
    agent_eval_parser.add_argument(
        "--output",
        type=_path,
        default=PROJECT_ROOT / "artifacts" / "evaluation-agent.json",
    )
    agent_eval_parser.set_defaults(
        function=_cmd_evaluate_agent, mode="bm25-expanded", injection_guard=True
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.function(args))
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
