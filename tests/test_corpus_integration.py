import json
import unittest
from pathlib import Path

from sdr_assistant.corpus import build_corpus, verify_snapshot

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CorpusIntegrationTest(unittest.TestCase):
    def test_snapshot_and_corpus_build(self) -> None:
        data_root = PROJECT_ROOT / "data" / "uhd-4.5.0.0"
        manifest = data_root / "snapshot-manifest.json"
        self.assertEqual(verify_snapshot(data_root, manifest), [])
        chunks = build_corpus(
            data_root=data_root,
            question_path=PROJECT_ROOT / "data" / "dev-questions.json",
            manifest_path=manifest,
            rules_path=PROJECT_ROOT / "config" / "corpus_rules.json",
        )
        self.assertGreater(len(chunks), 180)
        thread_chunks = [
            chunk for chunk in chunks if chunk.section_id == "general_threading_safety"
        ]
        self.assertTrue(thread_chunks)
        self.assertTrue(all(chunk.source_sha256 for chunk in chunks))
        self.assertTrue(all(len(chunk.text) <= 1000 for chunk in chunks))
        overflow = [chunk for chunk in chunks if chunk.section_id == "general_ounotes_overflow"]
        self.assertIn(
            "The overflow/underflow notes do not apply to USRP1.",
            overflow[0].inherited_context,
        )

        questions = json.loads(
            (PROJECT_ROOT / "data" / "dev-questions.json").read_text(encoding="utf-8")
        )
        available = {(chunk.source_id, chunk.section_id) for chunk in chunks}
        expected = {
            (evidence["source_id"], evidence["section_id"])
            for question in questions["questions"]
            for evidence in question.get("evidence", [])
        }
        self.assertEqual(expected - available, set())


if __name__ == "__main__":
    unittest.main()
