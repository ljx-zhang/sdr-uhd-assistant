import tempfile
import unittest
from pathlib import Path

from sdr_assistant.doxygen import chunk_section, parse_sections
from sdr_assistant.models import SourceSpec


class DoxygenParserTest(unittest.TestCase):
    def test_preserves_hierarchy_and_line_provenance(self) -> None:
        content = """/*! \\page page_demo Demo Page

Page condition.

\\section demo_parent Parent

Parent text.

\\subsection demo_child Child

Child text with \\c recv().
*/
"""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = root / "demo.dox"
            path.write_text(content, encoding="utf-8")
            source = SourceSpec("S00", "Demo", "https://example.test", "demo.dox", "abc")
            sections = parse_sections(source, root)

        self.assertEqual(
            [section.section_id for section in sections],
            ["page_demo", "demo_parent", "demo_child"],
        )
        self.assertEqual(sections[-1].section_path, ("Demo Page", "Parent", "Child"))
        self.assertEqual(sections[-1].body_start_line, 10)

    def test_chunk_id_is_deterministic_and_context_is_searchable(self) -> None:
        content = """\\section demo_parent Parent

Technical evidence.
"""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "demo.dox").write_text(content, encoding="utf-8")
            source = SourceSpec("S00", "Demo", "https://example.test", "demo.dox", "abc")
            section = parse_sections(source, root)[0]
            kwargs = dict(
                commit="deadbeef",
                rule_version="test-v1",
                max_words=100,
                max_chars=1000,
                overlap_words=10,
                inherited_context=("Does not apply to Demo1.",),
                context_sources=("demo.dox:1",),
            )
            first = chunk_section(section, **kwargs)
            second = chunk_section(section, **kwargs)

        self.assertEqual(first[0].chunk_id, second[0].chunk_id)
        self.assertIn("Inherited condition", first[0].retrieval_text)
        self.assertEqual(first[0].context_sources, ("demo.dox:1",))


if __name__ == "__main__":
    unittest.main()
