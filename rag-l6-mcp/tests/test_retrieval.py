import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, PngImagePlugin

from rag_lab.corpus import prepare_corpus
from rag_lab.evaluation import compare_reranking
from rag_lab.index import build_index, load_index
from rag_lab.lexical import FullTextIndex
from rag_lab.search import search_sections
from rag_lab.visual import build_visual_index, load_visual_index, read_visual_image, search_images


class FixtureEncoder:
    identity = {"model_id": "fixture", "model_revision": "a", "dimensions": 2, "max_tokens": 512}

    def __init__(self, scores=None):
        self.scores = scores or {}

    def offsets(self, text):
        return [(index, index + 1) for index in range(len(text)) if not text[index].isspace()]

    def encode_passages(self, texts):
        cosines = np.array([2 * self.scores.get(text[0], 0.5) - 1 for text in texts])
        return np.column_stack((cosines, np.sqrt(1 - cosines**2))).astype(np.float32)

    def encode_query(self, query):
        return np.array([1.0, 0.0], dtype=np.float32)


def make_corpus(items):
    document = {
        "id": "fixture",
        "source": "fixture",
        "path": "fixture.md",
        "url": "https://example.test/fixture.md",
        "references": [],
        "text": "",
    }
    sections = []
    for order, (name, text, parent, languages) in enumerate(items):
        start = len(document["text"])
        document["text"] += text + "\n\n"
        sections.append({
            "id": name,
            "document_id": "fixture",
            "parent_id": parent,
            "title": name,
            "title_path": [name],
            "ordinal": order,
            "blocks": [{
                "start": start, "end": start + len(text), "line_start": order * 2 + 1,
                "line_end": order * 2 + 1, "languages": languages,
            }] if text else [],
        })
    return {
        "format": 1,
        "manifest_sha256": "fixture-manifest",
        "documents": [document],
        "sections": sections,
        "links": [],
        "diagnostics": [],
    }


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_baseline_assigns_one_winner_and_breaks_ties_by_source_order(self):
        encoder = FixtureEncoder()
        for first, expected in ((4, "A-second"), (5, "Z-first")):
            with self.subTest(first=first):
                corpus = make_corpus([
                    ("Z-first", "b" * first, None, ["en"]),
                    ("A-second", "a" * (10 - first), None, ["en"]),
                ])
                path = self.root / str(first)
                build_index(corpus, path, encoder, window=10, overlap=0)
                view = load_index(path, "baseline", encoder.identity)
                self.assertEqual([chunk["section_id"] for chunk in view.chunks], [expected])
                hit = search_sections(view, encoder.encode_query, "question", 1)["hits"][0]
                self.assertEqual(hit["section_id"], expected)
                self.assertEqual([fragment["source_section_id"] for fragment in hit["fragments"]], [expected])
                self.assertEqual(hit["fragments"][0]["text"], "b" * first if first == 5 else "a" * 6)

                direct = load_index(path, "section_direct", encoder.identity)
                hits = search_sections(direct, encoder.encode_query, "question", 2)["hits"]
                self.assertEqual([hit["section_id"] for hit in hits], ["Z-first", "A-second"])

    def test_short_section_is_unreachable_in_baseline_and_has_own_structured_window(self):
        encoder = FixtureEncoder()
        corpus = make_corpus([
            ("A", "a" * 220, None, ["en"]),
            ("B", "b" * 16, None, ["en"]),
            ("C", "c" * 244, None, ["en"]),
        ])
        path = self.root / "example"
        snapshot_id = build_index(corpus, path, encoder)
        baseline = load_index(path, "baseline", encoder.identity)
        self.assertEqual([chunk["section_id"] for chunk in baseline.chunks], ["A", "C"])
        self.assertEqual([chunk["ranges"] for chunk in baseline.chunks], [[[0, 260]], [[226, 484]]])
        structure = load_index(path, "structure", encoder.identity)
        diagnostic = load_index(path, "section_direct", encoder.identity)
        self.assertEqual(set(chunk["section_id"] for chunk in structure.chunks), {"A", "B", "C"})
        self.assertEqual(diagnostic.matrix_id, structure.matrix_id)
        self.assertEqual(baseline.snapshot_id, snapshot_id)

    def test_tree_can_promote_parent_outside_witness_pool_and_retains_all_direct_hits(self):
        scores = {"A": 0.9, "B": 0.8, "Q": 0.72, "P": 0.3, "D": 0.24, "E": 0.23, "T": 0.29}
        encoder = FixtureEncoder(scores)
        items = [("P", "P", None, ["en"])]
        items.extend((child, child, "P", ["en"]) for child in ("A", "B", "D", "E"))
        items.extend((f"Q{number}", "Q", None, ["en"]) for number in range(13))
        items.append(("T", "T", None, ["en"]))
        path = self.root / "tree"
        build_index(make_corpus(items), path, encoder)
        structure = search_sections(
            load_index(path, "structure", encoder.identity), encoder.encode_query, "question", 17, trace=True
        )
        direct = search_sections(
            load_index(path, "section_direct", encoder.identity), encoder.encode_query, "question", 17, trace=True
        )
        self.assertEqual(direct["trace"]["ranks"]["P"], 16)
        self.assertEqual(structure["trace"]["ranks"]["P"], 1)
        self.assertEqual(structure["trace"]["matrix_id"], direct["trace"]["matrix_id"])
        self.assertEqual(structure["trace"]["candidates"], direct["trace"]["candidates"])
        self.assertEqual(structure["trace"]["direct_scores"], direct["trace"]["direct_scores"])
        self.assertEqual(structure["hits"][16]["section_id"], "T")
        hit = structure["hits"][0]
        self.assertAlmostEqual(hit["score"], 1.14)
        self.assertEqual([fragment["source_section_id"] for fragment in hit["fragments"]], ["A", "B"])
        self.assertEqual(hit["fragments"][0]["source_ref"]["url"], "https://example.test/fixture.md#L3")

    def test_tree_deduplicates_witnesses_and_requires_half_of_children(self):
        encoder = FixtureEncoder({"P": 0.12, "A": 0.9, "B": 0.8, "D": 0.1, "Q": 0.5})
        for eligible_children in (1, 2):
            with self.subTest(eligible_children=eligible_children):
                items = [("P", "P", None, ["en"]), ("A", "A" * 24, "P", ["en"])]
                text = "B" if eligible_children == 2 else "D"
                items.append(("B", text, "P", ["en"]))
                items.extend((f"D{number}", "D", "P", ["en"]) for number in range(3))
                items.extend((f"Q{number}", "Q", None, ["en"]) for number in range(14))
                path = self.root / str(eligible_children)
                build_index(make_corpus(items), path, encoder, window=10, overlap=2)
                view = load_index(path, "structure", encoder.identity)
                result = search_sections(view, encoder.encode_query, "question", 10, trace=True)
                self.assertNotIn("P", result["trace"]["tree_scores"])
                self.assertEqual(result["trace"]["branches"]["P"], "direct")

    def test_direct_evidence_wins_even_with_an_equal_tree_score(self):
        corpus = make_corpus([
            ("P", "P", None, ["en"]), ("A", "A", "P", ["en"]), ("B", "B", "P", ["en"])
        ])
        cases = ((0.99, 0.60, 0.55), (0.9375, 0.75, 0.625))
        for index, (parent, first, second) in enumerate(cases):
            with self.subTest(parent=parent):
                encoder = FixtureEncoder({"P": parent, "A": first, "B": second})
                path = self.root / str(index)
                build_index(corpus, path, encoder)
                view = load_index(path, "structure", encoder.identity)
                result = search_sections(view, encoder.encode_query, "question", 1, trace=True)
                self.assertIn("P", result["trace"]["tree_scores"])
                self.assertEqual(result["trace"]["branches"]["P"], "direct")
                self.assertEqual([item["source_section_id"] for item in result["hits"][0]["fragments"]], ["P"])

    def test_language_mask_keeps_shared_blocks_and_preserves_surviving_scores(self):
        encoder = FixtureEncoder()
        corpus = make_corpus([
            ("EN", "English", None, ["en"]),
            ("JA", "Japanese", None, ["ja"]),
            ("Shared", "Shared", None, ["en", "ja"]),
        ])
        path = self.root / "language"
        build_index(corpus, path, encoder)
        view = load_index(path, "section_direct", encoder.identity)
        mixed = search_sections(view, encoder.encode_query, "query", 3, trace=True)
        for language in ("en", "ja"):
            with self.subTest(language=language):
                filtered = search_sections(view, encoder.encode_query, "query", 3, language=language, trace=True)
                self.assertEqual(
                    [hit["section_id"] for hit in filtered["hits"]], [language.upper(), "Shared"]
                )
                for section_id, score in filtered["trace"]["direct_scores"].items():
                    self.assertEqual(score, mixed["trace"]["direct_scores"][section_id])

    def test_full_text_search_keeps_literal_identifiers_and_skips_unmatched_chunks(self):
        encoder = FixtureEncoder({"I": 0.1, "D": 0.9})
        corpus = make_corpus([
            ("Exact", "Identifier d_v avoids decrease-key in this implementation.", None, ["en"]),
            ("Unrelated", "Distances decrease and the key changes when d equals v.", None, ["en"]),
            ("Chinese", "求最短路径时使用队列。", None, ["zh-Hans"]),
            ("German", "Die Straße führt zur Wurzel.", None, ["de"]),
        ])
        path = self.root / "full-text"
        build_index(corpus, path, encoder)
        view = load_index(path, "section_direct", encoder.identity)
        full_text = FullTextIndex(view)
        query = '"d_v" + (decrease-key)'
        dense = search_sections(view, encoder.encode_query, query, 2)
        self.assertEqual(dense["hits"][0]["section_id"], "Unrelated")
        lexical = search_sections(view, None, query, 2, full_text=full_text, trace=True)
        self.assertEqual([hit["section_id"] for hit in lexical["hits"]], ["Exact"])
        self.assertGreater(lexical["hits"][0]["score"], 0)
        self.assertEqual(set(lexical["trace"]["direct_scores"]), {"Exact"})
        self.assertEqual(lexical["hits"][0]["fragments"][0]["source_ref"]["url"], "https://example.test/fixture.md#L1")

        for query, section in (("短路", "Chinese"), ("路", "Chinese"), ("STRASSE", "German")):
            with self.subTest(query=query):
                result = search_sections(view, None, query, 2, full_text=full_text)
                self.assertEqual([hit["section_id"] for hit in result["hits"]], [section])

        for query in ("distance*", '"()'):
            with self.subTest(query=query):
                result = search_sections(view, None, query, 2, full_text=full_text, trace=True)
                self.assertEqual(result["hits"], [])
                self.assertEqual(result["trace"]["candidates"], [])

    def test_hybrid_fuses_chunk_positions_and_retains_dense_only_matches(self):
        encoder = FixtureEncoder({"A": 0.9, "B": 0.7, "C": 0.1, "D": 0.5})
        corpus = make_corpus([
            ("Dense", "A related background.", None, ["en"]),
            ("Agreement", "B keyword note.", None, ["en"]),
            ("Lexical", "C keyword keyword.", None, ["en"]),
            ("Unmatched", "D unrelated material.", None, ["en"]),
        ])
        path = self.root / "hybrid"
        build_index(corpus, path, encoder)
        view = load_index(path, "section_direct", encoder.identity)
        full_text = FullTextIndex(view)

        dense = search_sections(view, encoder.encode_query, "keyword", 4)
        lexical = search_sections(view, None, "keyword", 4, full_text=full_text)
        self.assertEqual([hit["section_id"] for hit in dense["hits"]], [
            "Dense", "Agreement", "Unmatched", "Lexical",
        ])
        self.assertEqual([hit["section_id"] for hit in lexical["hits"]], ["Lexical", "Agreement"])

        result = search_sections(view, encoder.encode_query, "keyword", 4, full_text=full_text,
                                 hybrid=True, trace=True)
        self.assertEqual([hit["section_id"] for hit in result["hits"]], [
            "Agreement", "Lexical", "Dense", "Unmatched",
        ])
        self.assertEqual(result["trace"]["direct_scores"], {
            "Agreement": 2 / 62,
            "Lexical": 1 / 64 + 1 / 61,
            "Dense": 1 / 61,
            "Unmatched": 1 / 63,
        })

        no_lexical_matches = search_sections(view, encoder.encode_query, "absent", 4, full_text=full_text,
                                            hybrid=True)
        self.assertEqual([hit["section_id"] for hit in no_lexical_matches["hits"]], [
            "Dense", "Agreement", "Unmatched", "Lexical",
        ])
        self.assertEqual([hit["score"] for hit in no_lexical_matches["hits"]], [
            1 / 61, 1 / 62, 1 / 63, 1 / 64,
        ])

    def test_document_access_filters_ranking_context_and_trace_for_user(self):
        files = []
        for name, access, text in (
            ("solution", "admin", "# Answer\n\nPrivate editorial marker. [Task](problem.md).\n"),
            ("problem", "public", "# Task\n\nRead the [reference](solution.md).\n"),
        ):
            document = self.root / f"core/{name}.md"
            document.parent.mkdir(exist_ok=True)
            data = text.encode()
            document.write_bytes(data)
            files.append({
                "path": f"core/{name}.md", "access": access, "source": "fixture",
                "lang": "en", "role": "document", "sha256": hashlib.sha256(data).hexdigest(),
            })
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"format": 2, "files": files}))
        corpus = prepare_corpus(manifest)
        self.assertEqual(corpus["format"], 2)
        encoder = FixtureEncoder({"T": 0.9, "A": 0.1})
        path = self.root / "access"
        build_index(corpus, path, encoder)
        self.assertEqual(json.loads((path / "manifest.json").read_text())["format"], 2)
        with self.assertRaisesRegex(ValueError, "Restricted documents require"):
            build_index({**corpus, "format": 1}, self.root / "legacy", encoder)

        for mode in ("baseline", "structure", "section_direct"):
            with self.subTest(mode=mode):
                ordinary = load_index(path, mode, encoder.identity)
                admin = load_index(path, mode, encoder.identity, role="admin")
                self.assertEqual(set(ordinary.documents), {"core/problem.md"})
                self.assertEqual({chunk["document_id"] for chunk in ordinary.chunks}, {"core/problem.md"})
                public_rows = [i for i, chunk in enumerate(admin.chunks)
                               if chunk["document_id"] == "core/problem.md"]
                self.assertNotEqual(public_rows[0], 0)
                np.testing.assert_array_equal(ordinary.vectors, admin.vectors[public_rows])
                self.assertEqual(ordinary.corpus["links"], [])
                self.assertEqual(len(admin.corpus["links"]), 2)
                self.assertNotEqual(ordinary.matrix_id, admin.matrix_id)
                for view, expected in ((ordinary, False), (admin, True)):
                    result = search_sections(
                        view, encoder.encode_query, "Show the solution", 10, extra_context=True, trace=True
                    )
                    payload = json.dumps(result)
                    self.assertEqual("Private editorial marker" in payload, expected)
                    self.assertEqual("core/solution.md" in payload, expected)
                    full_text = FullTextIndex(view)
                    lexical = search_sections(
                        view, None, "editorial", 10, extra_context=True, trace=True, full_text=full_text
                    )
                    self.assertEqual(bool(lexical["hits"]), expected)
                    self.assertEqual("Private editorial marker" in json.dumps(lexical), expected)

                with self.assertRaises(ValueError):
                    search_sections(ordinary, None, "editorial", 10, full_text=FullTextIndex(admin))
        with self.assertRaisesRegex(ValueError, "Unsupported index role"):
            load_index(path, "structure", encoder.identity, role="operator")

        manifest.write_text(json.dumps({"format": 1, "files": files}))
        with self.assertRaisesRegex(ValueError, "Restricted documents require"):
            prepare_corpus(manifest)

        files[-1]["access"] = "unrecognised"
        manifest.write_text(json.dumps({"format": 2, "files": files}))
        with self.assertRaisesRegex(ValueError, "Invalid document access"):
            prepare_corpus(manifest)

        del files[-1]["access"]
        manifest.write_text(json.dumps({"format": 2, "files": files}))
        with self.assertRaisesRegex(ValueError, "Missing document access"):
            prepare_corpus(manifest)

        del corpus["documents"][0]["access"]
        with self.assertRaisesRegex(ValueError, "Missing or invalid document access"):
            build_index(corpus, self.root / "missing-access", encoder)

    def test_rerank_reorders_only_the_first_hundred_sections(self):
        encoder = FixtureEncoder()
        corpus = make_corpus([(f"S{i}", "Text", None, ["en"]) for i in range(101)])
        path = self.root / "rerank"
        build_index(corpus, path, encoder, window=4, overlap=0)
        view = load_index(path, "section_direct", encoder.identity)
        expected = [f"S{i}" for i in range(100)]

        def rerank(query, candidates):
            self.assertEqual(query, "question")
            self.assertEqual([hit["section_id"] for hit in candidates], expected)
            return [0.0] * 99 + [3.0]

        result = search_sections(view, encoder.encode_query, "question", 3, rerank=rerank, trace=True)
        self.assertEqual(result["trace"]["retrieval_candidates"], expected)
        self.assertNotIn("S100", result["trace"]["ranks"])
        self.assertEqual([hit["section_id"] for hit in result["hits"]], ["S99", "S0", "S1"])
        self.assertEqual(result["hits"][0]["score"], 3.0)
        self.assertEqual(result["hits"][0]["retrieval_score"], 0.5)
        self.assertEqual(result["hits"][0]["fragments"][0]["source_section_id"], "S99")

        with self.assertRaisesRegex(ValueError, "one finite score"):
            search_sections(view, encoder.encode_query, "question", 3, rerank=lambda _, __: [])

    def test_reranking_benchmark_passes_scores_from_each_primary_method(self):
        encoder = FixtureEncoder({"A": 0.1, "B": 0.9})
        corpus = make_corpus([
            ("A", "A needle needle needle relevant", None, ["en"]),
            ("B", "B needle filler filler irrelevant", None, ["en"]),
        ])
        path = self.root / "evaluate-rerank"
        build_index(corpus, path, encoder)
        view = load_index(path, "section_direct", encoder.identity)
        dataset = self.root / "questions.jsonl"
        dataset.write_text(json.dumps({
            "question_id": "benchmark", "query": "needle", "type": "local", "language": "en",
            "target": {"path": "fixture", "line": 1},
            "evidence": [{"path": "fixture", "line": 1, "contains": "relevant"}],
        }))

        report = compare_reranking(view, encoder.encode_query, lambda _, hits: [h["score"] for h in hits], dataset)
        dense, full_text = (report["metrics"]["all"][mode] for mode in ("dense", "full-text"))
        self.assertEqual(full_text["ndcg_at_10_after"], 1.0)
        self.assertAlmostEqual(dense["ndcg_at_10_after"], 0.6309297535714575)
        for metrics in (dense, full_text):
            self.assertEqual(metrics["recall_at_100"], 1)
            self.assertEqual(metrics["ndcg_at_10_after"], metrics["ndcg_at_10_before"])

    def test_snapshot_identity_is_reproducible_and_corruption_fails_loading(self):
        encoder = FixtureEncoder()
        corpus = make_corpus([("A", "a", None, ["en"])])
        path = self.root / "first"
        self.assertEqual(
            build_index(corpus, path, encoder), build_index(corpus, self.root / "second", encoder)
        )
        with self.assertRaisesRegex(ValueError, "encoder identity"):
            load_index(path, "baseline", {**encoder.identity, "model_revision": "b"})

        chunks = path / "flat" / "chunks.jsonl"
        with chunks.open("ab") as file:
            file.write(b"\n")
        with self.assertRaisesRegex(ValueError, "Artifact hash mismatch"):
            load_index(path, "baseline", encoder.identity)

        manifest_path = path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        matrix = manifest["matrices"]["flat"]
        matrix["chunks_sha256"] = hashlib.sha256(chunks.read_bytes()).hexdigest()
        pair = [matrix["chunks_sha256"], matrix["vectors_sha256"]]
        matrix["matrix_id"] = hashlib.sha256(json.dumps(pair, separators=(",", ":")).encode()).hexdigest()
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "snapshot ID"):
            load_index(path, "baseline", encoder.identity)


    def test_visual_ranking_uses_pixels_and_rejects_replaced_or_private_images(self):
        class PixelEncoder(FixtureEncoder):
            def encode_images(self, images):
                return np.array([[1, 0] if image.getpixel((0, 0))[0] else [0, 1]
                                 for image in images], dtype=np.float32)

        encoder = PixelEncoder()
        (self.root / "images").mkdir()
        rows = []
        for image_id, pixels, title in (
            ("other", "blue", "A red image"),
            ("red", "red", "A blue image"),
            ("tie", "red", "Third image"),
        ):
            path = self.root / "images" / f"{image_id}.png"
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("Comment", "Metadata kept only in the source file")
            Image.new("RGB", (4, 4), pixels).save(path, pnginfo=metadata)
            rows.append({
                "id": image_id, "path": str(path.relative_to(self.root)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "title": title, "access": "public",
                "source_ref": {"url": "https://example.test/1.pdf#page=3", "author": "fixture",
                               "page": 3, "license": "CC0"},
            })
        manifest = self.root / "visual.json"
        manifest.write_text(json.dumps({"format": 1, "images": rows}), encoding="utf-8")
        snapshot = self.root / "visual"
        snapshot_id = build_visual_index(manifest, snapshot, encoder)
        index = load_visual_index(snapshot, encoder.identity)
        found = search_images(index, encoder.encode_query, "red", 3)
        self.assertEqual(found["snapshot_id"], snapshot_id)
        self.assertEqual([hit["id"] for hit in found["hits"]], ["red", "tie", "other"])
        self.assertEqual(found["hits"][0]["source_ref"]["page"], 3)
        with Image.open(BytesIO(read_visual_image(index, "images/red.png"))) as image:
            self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
            self.assertNotIn("Comment", image.info)

        (snapshot / "images/red.png").write_bytes((self.root / "images/other.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            read_visual_image(index, "images/red.png")

        snapshot_manifest = snapshot / "manifest.json"
        legacy = json.loads(snapshot_manifest.read_text())
        del legacy["snapshot_id"], legacy["images"][0]["source_sha256"]
        encoded = json.dumps(legacy, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        legacy["snapshot_id"] = hashlib.sha256(encoded).hexdigest()
        snapshot_manifest.write_text(json.dumps(legacy))
        with self.assertRaisesRegex(ValueError, "normalize its images"):
            load_visual_index(snapshot, encoder.identity)

        rows[0]["access"] = "admin"
        manifest.write_text(json.dumps({"format": 1, "images": rows}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "explicitly public"):
            build_visual_index(manifest, self.root / "private", encoder)
