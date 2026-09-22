"""Rank fusion and deterministic condition/conflict supplementation."""

from __future__ import annotations

from collections import defaultdict

from .models import Chunk, SearchHit


def reciprocal_rank_fusion(
    result_sets: list[list[SearchHit]], *, top_k: int = 20, constant: int = 60
) -> list[SearchHit]:
    scores: dict[str, float] = defaultdict(float)
    ranks: dict[str, dict[str, int]] = defaultdict(dict)
    chunks: dict[str, Chunk] = {}
    for result_set in result_sets:
        for hit in result_set:
            chunk_id = hit.chunk.chunk_id
            scores[chunk_id] += 1.0 / (constant + hit.rank)
            ranks[chunk_id][hit.retriever] = hit.rank
            chunks[chunk_id] = hit.chunk
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:top_k]
    return [
        SearchHit(
            chunk=chunks[chunk_id],
            score=scores[chunk_id],
            rank=rank,
            retriever="rrf",
            component_ranks=ranks[chunk_id],
        )
        for rank, chunk_id in enumerate(ordered, start=1)
    ]


def supplement_related(
    query: str,
    hits: list[SearchHit],
    corpus: list[Chunk],
    *,
    max_primary: int = 5,
    max_supplement: int = 3,
    relation_rules: list[dict[str, object]] | None = None,
    conflict_rules: list[dict[str, object]] | None = None,
) -> list[SearchHit]:
    """Add registered conflict peers and explicitly named device conditions.

    Supplementation is deliberately visible as a separate retriever label so
    evaluation cannot accidentally credit rule-based additions to BM25/vector.
    """
    selected = list(hits[:max_primary])
    selected_ids = {hit.chunk.chunk_id for hit in selected}
    retrieved_conflict_ids = {
        conflict_id for hit in selected for conflict_id in hit.chunk.conflict_ids
    }
    query_folded = query.casefold()
    if conflict_rules is None:
        active_conflict_ids = retrieved_conflict_ids
    else:
        active_conflict_ids = {
            str(rule["id"])
            for rule in conflict_rules
            if str(rule["id"]) in retrieved_conflict_ids
            and any(
                str(trigger).casefold() in query_folded
                for trigger in rule.get("query_triggers", [])
            )
        }
    additions: list[tuple[int, Chunk]] = []
    for chunk in corpus:
        if chunk.chunk_id in selected_ids:
            continue
        is_conflict_peer = bool(active_conflict_ids.intersection(chunk.conflict_ids))
        if is_conflict_peer:
            additions.append((0, chunk))

    selected_sections = {hit.chunk.section_id for hit in selected}
    targets: set[str] = set()
    for relation in relation_rules or []:
        devices = [str(item).casefold() for item in relation.get("query_devices", [])]
        prefixes = [str(item) for item in relation.get("when_section_prefixes", [])]
        if not any(device in query_folded for device in devices):
            continue
        if not any(
            section_id.startswith(prefix)
            for section_id in selected_sections
            for prefix in prefixes
        ):
            continue
        targets.update(str(item) for item in relation.get("target_sections", []))

    for chunk in corpus:
        target_key = f"{chunk.source_id}/{chunk.section_id}"
        if chunk.chunk_id not in selected_ids and target_key in targets:
            additions.append((1, chunk))
    additions.sort(
        key=lambda item: (
            item[0],
            item[1].source_id,
            item[1].section_id,
            item[1].ordinal,
        )
    )
    seen_additions: set[str] = set()
    for _, chunk in additions:
        if chunk.chunk_id in seen_additions:
            continue
        if len(seen_additions) >= max_supplement:
            break
        seen_additions.add(chunk.chunk_id)
        selected.append(
            SearchHit(
                chunk=chunk,
                score=0.0,
                rank=len(selected) + 1,
                retriever="rule-supplement",
            )
        )
    return selected
