"""Command-line entry point for building, searching, and evaluating the corpus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .bm25 import BM25Retriever
from .corpus import build_corpus, load_json, read_chunks, verify_snapshot, write_chunks
from .evaluation import evaluate_retrieval, write_evaluation
from .models import SearchHit
from .query import TerminologyExpander
from .retrieval import reciprocal_rank_fusion, supplement_related

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "uhd-4.5.0.0"
DEFAULT_QUESTIONS = PROJECT_ROOT / "data" / "dev-questions.json"
DEFAULT_MANIFEST = DEFAULT_DATA_ROOT / "snapshot-manifest.json"
DEFAULT_RULES = PROJECT_ROOT / "config" / "corpus_rules.json"
DEFAULT_TERMINOLOGY = PROJECT_ROOT / "config" / "terminology.json"
DEFAULT_CHUNKS = PROJECT_ROOT / "artifacts" / "chunks.jsonl"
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
