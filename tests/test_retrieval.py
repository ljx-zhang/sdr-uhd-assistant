import unittest

from sdr_assistant.bm25 import BM25Retriever
from sdr_assistant.models import Chunk, SearchHit
from sdr_assistant.retrieval import reciprocal_rank_fusion, supplement_related


def make_chunk(identifier: str, text: str, **kwargs) -> Chunk:
    return Chunk(
        chunk_id=identifier,
        source_id="S01",
        source_title="Demo",
        source_url="https://example.test",
        source_path="demo.dox",
        source_sha256="abc",
        commit="deadbeef",
        section_id=f"section_{identifier}",
        section_path=("Demo", identifier),
        ordinal=0,
        start_line=1,
        end_line=2,
        text=text,
        retrieval_text=text,
        **kwargs,
    )


class RetrievalTest(unittest.TestCase):
    def test_bm25_ranks_matching_identifier(self) -> None:
        chunks = [
            make_chunk("a", "thread priority scheduling warning"),
            make_chunk("b", "rx_streamer recv calls must be serialized"),
        ]
        hits = BM25Retriever(chunks).search("rx_streamer recv", top_k=2)
        self.assertEqual(hits[0].chunk.chunk_id, "b")

    def test_rrf_merges_duplicate_chunks(self) -> None:
        first = make_chunk("a", "first")
        second = make_chunk("b", "second")
        result = reciprocal_rank_fusion(
            [
                [SearchHit(first, 1.0, 1, "one"), SearchHit(second, 0.5, 2, "one")],
                [SearchHit(first, 0.9, 1, "two")],
            ]
        )
        self.assertEqual(result[0].chunk.chunk_id, "a")
        self.assertEqual(result[0].component_ranks, {"one": 1, "two": 1})

    def test_conflict_supplement_is_explicit(self) -> None:
        first = make_chunk("a", "stdout claim one", conflict_ids=("conflict-stdout",))
        second = make_chunk("b", "stdout claim two", conflict_ids=("conflict-stdout",))
        hits = supplement_related(
            "stdout?",
            [SearchHit(first, 1.0, 1, "bm25")],
            [first, second],
            conflict_rules=[
                {"id": "conflict-stdout", "query_triggers": ["stdout"]}
            ],
        )
        self.assertEqual([hit.chunk.chunk_id for hit in hits], ["a", "b"])
        self.assertEqual(hits[-1].retriever, "rule-supplement")

    def test_device_supplement_requires_explicit_relation(self) -> None:
        sync = make_chunk("sync", "common synchronization reference")
        condition = make_chunk("condition", "B210 known issue", device_tags=("B210",))
        unrelated = make_chunk("unrelated", "B210 frontend", device_tags=("B210",))
        condition = Chunk(
            **{
                **condition.to_dict(),
                "section_path": condition.section_path,
                "device_tags": condition.device_tags,
                "conflict_ids": condition.conflict_ids,
                "inherited_context": condition.inherited_context,
                "context_sources": condition.context_sources,
                "source_id": "S06",
                "section_id": "b200_known_issues",
            }
        )
        hits = supplement_related(
            "两台 B210 如何同步？",
            [SearchHit(sync, 1.0, 1, "bm25")],
            [sync, condition, unrelated],
            relation_rules=[
                {
                    "query_devices": ["B210"],
                    "when_section_prefixes": ["section_sync"],
                    "target_sections": ["S06/b200_known_issues"],
                }
            ],
        )
        self.assertEqual([hit.chunk.chunk_id for hit in hits], ["sync", "condition"])


if __name__ == "__main__":
    unittest.main()
