from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from rag_lab.corpus import prepare_corpus


def _pdf_fixture() -> bytes:
    streams = [
        b"BT /F1 18 Tf 72 725 Td (1. Graph algorithms) Tj ET\n"
        b"BT /F1 11 Tf 72 702 Td (Each edge links two vertices.) Tj ET\n"
        b"BT /F1 11 Tf 72 688 Td (This example graph has five edges.) Tj ET",
        b"BT /F1 11 Tf 700 702 Td (An off-page overlay text.) Tj ET",
        b"BT /F1 14 Tf 72 725 Td (1.1. 0-1 BFS) Tj ET\n"
        b"BT /F1 11 Tf 72 702 Td (Weights in this example are nonnegative.) Tj ET\n"
        b"BT /F1 11 Tf 72 688 Td (The queue stores tentative distances.) Tj ET",
    ]
    streams = [b"BT /F1 9 Tf 72 770 Td (Repeated course header.) Tj ET\n" + stream for stream in streams]
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>",
        *(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
          f"/Resources << /Font << /F1 6 0 R >> >> /Contents {number} 0 R >>".encode()
          for number in range(7, 10)),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        *(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"
          for stream in streams),
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
               f"startxref\n{xref}\n%%EOF\n".encode())
    return bytes(pdf)


class FixtureTests(unittest.TestCase):
    def manifest(self, root: Path, notes: dict[str, str | bytes]) -> Path:
        files = []
        for name, body in notes.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            data = body.encode() if isinstance(body, str) else body
            path.write_bytes(data)
            files.append({
                "path": name,
                "source": "fixture",
                "lang": "en",
                "role": "document",
                "sha256": hashlib.sha256(data).hexdigest(),
            })
        path = root / "manifest.json"
        path.write_text(json.dumps({"format": 1, "files": files}), encoding="utf-8")
        return path

    def test_fenced_heading_remains_owned_code_and_known_unknown_anchor_stays_unresolved(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.manifest(Path(temp), {
                "core/example.md": (
                    "# Root\n\n## Implementation\n\n```python\n# This is a comment\n"
                    "```\n\n[Known](#implementation) and [missing](#missing).\n"
                ),
            })
            corpus = prepare_corpus(path)
        root, implementation = corpus["sections"]
        self.assertEqual(root["id"], implementation["parent_id"])
        self.assertEqual(
            [(link["line"], link["target_section_id"]) for link in corpus["links"]],
            [(9, implementation["id"]), (9, None)],
        )
        code = implementation["blocks"][1]
        self.assertEqual((5, 7), (code["line_start"], code["line_end"]))
        document = corpus["documents"][0]
        self.assertIn("# This is a comment", document["text"][code["start"]:code["end"]])

    def test_manifest_can_opt_in_to_additional_document_prefixes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.manifest(Path(temp), {
                "core/example.md": "# Core\n\nThe default document.\n",
                "expanded/example.md": "# Expanded\n\nAn optional document.\n",
                "parallel/example.md": "# Parallel\n\nA separate document.\n",
            })
            default_corpus = prepare_corpus(path)

            manifest = json.loads(path.read_bytes())
            manifest["document_prefixes"] = ["core/", "expanded/"]
            path.write_text(json.dumps(manifest), encoding="utf-8")
            expanded_corpus = prepare_corpus(path)

        self.assertEqual([doc["path"] for doc in default_corpus["documents"]], ["core/example.md"])
        self.assertEqual(
            [doc["path"] for doc in expanded_corpus["documents"]],
            ["core/example.md", "expanded/example.md"],
        )
        self.assertEqual(expanded_corpus["documents"][0], default_corpus["documents"][0])

    def test_historical_parallel_translations_can_be_absent(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            translation = "parallel/dijkstra-translations/README.md"
            license_path = "parallel/dijkstra-translations/LICENSE"
            path = self.manifest(root, {
                "core/example.md": "# Core\n\nThe indexed document.\n",
                translation: "# Dijkstra\n\nAn archived translation.\n",
                license_path: "MIT License\n",
            })
            manifest = json.loads(path.read_bytes())
            for entry in manifest["files"]:
                if entry["path"].startswith("parallel/"):
                    entry["source"] = "dijkstra-translations"
                if entry["path"] == license_path:
                    entry["role"] = "license"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            expected = prepare_corpus(path)

            (root / translation).write_text("Unexpected translation contents", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corpus checksum mismatch"):
                prepare_corpus(path)
            (root / translation).unlink()
            (root / license_path).unlink()
            self.assertEqual(prepare_corpus(path), expected)

            manifest["document_prefixes"] = ["core/", "parallel/dijkstra-translations/"]
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                prepare_corpus(path)

    def test_html_recovers_headings_and_resolves_links_to_original_sections(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.manifest(Path(temp), {
                "core/example.html": (
                    '<main><nav><p>Navigation</p></nav><h3>Published today</h3><h1>Root</h1>'
                    '<section id="section"><span id="legacy"></span><h2>Section'
                    '<a class="headerlink" href="#section">¶</a></h2>'
                    '<p>See <a href="other.html#topic">the other page</a> and '
                    '<a href="old/topic">the legacy URL</a>.</p>'
                    '<div class="toctree-wrapper"><ul><li>'
                    '<a href="other.html#data">Data table</a></li></ul></div>'
                    '<ul><li>Outer<ul><li>Inner</li></ul></li></ul>'
                    '<pre>if ready:\n    run()</pre></section></main>'
                ),
                "core/other.html": (
                    '<main><h1>Other</h1><h2 id="topic">Topic</h2><p>Text.</p>'
                    '<table id="data"><caption>Data</caption><tr><td>Value</td></tr></table></main>'
                ),
            })
            manifest = json.loads(path.read_bytes())
            for entry in manifest["files"]:
                entry.update(
                    selector="main", heading_selector="h1, h2",
                    url=f"https://example.test/docs/{Path(entry['path']).name}",
                )
            manifest["redirects"] = {
                "https://example.test/docs/old/topic": "https://example.test/docs/example.html#legacy",
            }
            path.write_text(json.dumps(manifest), encoding="utf-8")
            corpus = prepare_corpus(path)

        root, section, _, topic = corpus["sections"]
        self.assertEqual(root["title"], "Root")
        self.assertEqual(section["parent_id"], root["id"])
        self.assertEqual(section["title"], "Section")
        self.assertEqual(section["html_anchor"], "section")
        self.assertEqual(
            [link["target_section_id"] for link in corpus["links"]],
            [topic["id"], section["id"], topic["id"]],
        )
        text = corpus["documents"][0]["text"]
        self.assertNotIn("Navigation", text)
        self.assertEqual(text.count("Inner"), 1)
        self.assertIn("Published today\n\nRoot", text)
        self.assertIn("if ready:\n    run()", text)

    def test_pdf_preserves_page_numbers_and_heading_hierarchy_in_mixed_corpus(self):
        pdf_path = "core/notes.pdf"
        with tempfile.TemporaryDirectory() as temp:
            path = self.manifest(Path(temp), {
                pdf_path: _pdf_fixture(),
                "core/example.md": "# Markdown\n\nMarkdown stays indexable.\n",
            })
            manifest = json.loads(path.read_text())
            manifest["files"][0]["title"] = "Example graph notes"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            corpus = prepare_corpus(path)

        pdf, markdown = corpus["documents"]
        self.assertEqual(pdf["title"], "Example graph notes")
        self.assertIn("Markdown stays indexable.", markdown["text"])
        self.assertNotIn("An off-page overlay text.", pdf["text"])
        self.assertNotIn("Repeated course header.", pdf["text"])
        sections = [section for section in corpus["sections"] if section["document_id"] == pdf_path]
        root = next(section for section in sections if section["parent_id"] is None)
        chapter = next(section for section in sections if section["title"].endswith("Graph algorithms"))
        subsection = next(section for section in sections if section["title"].endswith("0-1 BFS"))
        self.assertEqual(root["title"], pdf["title"])
        self.assertEqual(chapter["parent_id"], root["id"])
        self.assertEqual(subsection["parent_id"], chapter["id"])
        excerpts = [
            (block["page"], pdf["text"][block["start"]:block["end"]])
            for section in sections for block in section["blocks"]
        ]
        self.assertEqual({page for page, _ in excerpts}, {1, 3})
        self.assertTrue(any(page == 1 and "Each edge links two vertices." in text for page, text in excerpts))
        self.assertTrue(any(page == 3 and "The queue stores tentative distances." in text for page, text in excerpts))
        self.assertIn(
            (pdf_path, 2, "missing_pdf_text"),
            [(item["path"], item.get("page"), item["reason"]) for item in corpus["diagnostics"]],
        )

    def test_pdf_page_ranges_keep_physical_pages_and_reject_out_of_bounds(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.manifest(Path(temp), {"core/notes.pdf": _pdf_fixture()})
            manifest = json.loads(path.read_text())
            entry, = manifest["files"]
            entry["page_ranges"] = [[3, 3]]
            path.write_text(json.dumps(manifest), encoding="utf-8")
            corpus = prepare_corpus(path)

            entry["page_ranges"] = [[4, 4]]
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"page[_ ]range"):
                prepare_corpus(path)

        self.assertEqual({block["page"] for section in corpus["sections"]
                          for block in section["blocks"]}, {3})
        self.assertIn("The queue stores tentative distances.", corpus["documents"][0]["text"])
        self.assertNotIn("Each edge links two vertices.", corpus["documents"][0]["text"])

    def test_manifest_corruption_is_detected_before_import(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = self.manifest(root, {"core/a.md": "# Original\n"})
            (root / "core/a.md").write_text("# Changed\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch: core/a.md"):
                prepare_corpus(manifest)


class FixedCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        default_path = Path(__file__).resolve().parents[2] / "rag-l6-corpus/manifest.json"
        cls.manifest = Path(os.environ.get("RAG_CORPUS_MANIFEST", default_path))
        if not cls.manifest.is_file():
            raise unittest.SkipTest("the separately acquired L6 corpus is unavailable")
        cls.corpus = prepare_corpus(cls.manifest)
        cls.sections = {section["id"]: section for section in cls.corpus["sections"]}

    def test_pinned_links_target_the_document_root_and_preserve_rankable_child(self):
        priority = next(s for s in self.sections.values() if s["title"] == "priority_queue")
        self.assertEqual(self.sections[priority["parent_id"]]["title"], "Implementation")
        self.assertEqual(priority["blocks"][0]["line_start"], 87)
        self.assertIn((102, 134), [
            (block["line_start"], block["line_end"]) for block in priority["blocks"]
        ])

        for source, line in (
            ("core/cp-algorithms/src/graph/dijkstra.md", 91),
            ("core/usaco-guide/content/4_Gold/Shortest_Paths.mdx", 269),
        ):
            target = next(
                link["target_section_id"] for link in self.corpus["links"]
                if self.sections[link["source_section_id"]]["document_id"] == source
                and link["line"] == line
            )
            root = self.sections[target]
            self.assertEqual(root["title"], "Dijkstra on sparse graphs")
            self.assertIsNone(root["parent_id"])
            self.assertEqual(self.sections[priority["parent_id"]]["parent_id"], root["id"])

    def test_localized_output_and_shared_output_format_are_disjoint(self):
        path = "core/library-checker/graph/shortest_path/task.md"
        output = next(section for section in self.sections.values()
                      if section["id"].endswith("#output") and section["document_id"] == path)
        document = next(doc for doc in self.corpus["documents"] if doc["id"] == path)
        self.assertEqual(document["problem"]["params"]["N_MAX"], 500_000)
        children = {s["id"].rsplit("@", 1)[-1]: s for s in self.sections.values()
                    if s["parent_id"] == output["id"]}
        self.assertEqual(set(children), {"en", "ja"})
        for language, line in (("en", 42), ("ja", 45)):
            snippet = children[language]["blocks"][0]
            self.assertEqual(snippet["line_start"], line)
            self.assertEqual(snippet["languages"], [language])
            self.assertIn("-1", document["text"][snippet["start"]:snippet["end"]])
        shared = next(block for block in output["blocks"] if block["line_start"] == 48)
        self.assertEqual(shared["languages"], ["en", "ja"])
        self.assertIn("$X$ $Y$", document["text"][shared["start"]:shared["end"]])

    def test_verification_fixture_is_provenance_and_not_a_search_document(self):
        relation, = self.corpus["verification_relations"]
        self.assertEqual(relation["kind"], "verified_by")
        self.assertTrue(relation["source_section_id"].endswith("dijkstra.md#ダイクストラ法"))
        self.assertTrue(relation["target_section_id"].endswith("shortest_path/task.md#document"))
        self.assertEqual(relation["fixture"]["line"], 1)
        self.assertTrue(relation["fixture"]["url"].endswith("yosupo-shortest-path.test.cpp#L1"))
        self.assertNotIn(relation["fixture"]["path"], {doc["id"] for doc in self.corpus["documents"]})
        self.assertNotIn(relation, self.corpus["links"])

    def test_import_is_repeatable_and_blocks_partition_the_canonical_text(self):
        self.assertEqual(self.corpus, prepare_corpus(self.manifest))
        self.assertEqual(len(self.corpus["documents"]), 20)
        for doc in self.corpus["documents"]:
            spans = sorted(
                (block["start"], block["end"]) for section in self.sections.values()
                if section["document_id"] == doc["id"] for block in section["blocks"]
            )
            self.assertEqual(spans[0][0], 0, doc["id"])
            self.assertEqual(spans[-1][1], len(doc["text"]), doc["id"])
            for (_, left), (right, _) in zip(spans, spans[1:]):
                self.assertEqual(doc["text"][left:right], "\n\n", doc["id"])


if __name__ == "__main__":
    unittest.main()
