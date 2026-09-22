import json
import tempfile
import unittest
from pathlib import Path

from sdr_assistant.query import TerminologyExpander


class TerminologyExpanderTest(unittest.TestCase):
    def test_expands_each_term_once(self) -> None:
        payload = {
            "entries": [
                {"triggers": ["线程"], "terms": ["thread", "concurrent"]},
                {"triggers": ["并发"], "terms": ["concurrent", "simultaneously"]},
            ]
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "terms.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            expansion = TerminologyExpander.from_file(path).expand("线程并发")

        self.assertEqual(expansion.added_terms, ("thread", "concurrent", "simultaneously"))
        self.assertIn("thread", expansion.expanded_query)


if __name__ == "__main__":
    unittest.main()

