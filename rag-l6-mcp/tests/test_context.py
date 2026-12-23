from __future__ import annotations

import math

import numpy as np
import pytest

from rag_lab.context_eval import _validate_extra
from rag_lab.contracts import SearchView
from rag_lab.search import search_sections


def _link(source, target, line, *, kind=None):
    value = {"source_section_id": source, "target_section_id": target, "line": line, "url": "target.md"}
    if kind:
        value["kind"] = kind
    return value


def _view(items, windows, links=()):
    documents, sections, children = {}, {}, {}
    for ordinal, (section_id, doc_id, parent, blocks) in enumerate(items):
        document = documents.setdefault(doc_id, {
            "path": f"{doc_id}.md", "url": f"https://example.test/pinned/{doc_id}.md", "references": [], "text": "",
        })
        records = []
        for text, langs in blocks:
            offset = len(document["text"])
            line = document["text"].count("\n") + 1
            document["text"] += text + "\n\n"
            records.append({
                "start": offset, "end": offset + len(text), "line_start": line,
                "line_end": line + text.count("\n"), "languages": langs.split("+"),
            })
        sections[section_id] = {
            "id": section_id, "document_id": doc_id, "parent_id": parent, "title": section_id,
            "title_path": [section_id], "ordinal": ordinal, "blocks": records,
        }
        if parent is not None:
            children.setdefault(parent, []).append(section_id)

    chunks, vectors = [], []
    for row, (section_id, score, lang, *pieces) in enumerate(windows):
        ranges = []
        for block_index, left_trim, right_trim in pieces:
            block = sections[section_id]["blocks"][block_index]
            ranges.append([block["start"] + left_trim, block["end"] - right_trim])
        chunks.append({
            "chunk_id": f"chunk-{row}", "section_id": section_id, "ranges": ranges, "languages": [lang],
        })
        vectors.append([score, math.sqrt(1 - score ** 2)])

    return SearchView(
        corpus={"links": list(links)}, chunks=tuple(chunks), vectors=np.array(vectors, np.float32),
        matrix_id="matrix", snapshot_id="snapshot", mode="structure",
        documents=documents, sections=sections, children={k: tuple(v) for k, v in children.items()},
    )


def _query(view, *, k=1, lang=None, extra=True):
    return search_sections(
        view, lambda _: np.array([1, 0], np.float32), "example",
        k, trace=True, language=lang, extra_context=extra,
    )


def test_pdf_fragments_link_to_their_own_pages_and_markdown_keeps_line_anchors():
    view = _view([
        ("Notes", "notes", None, [("Graph algorithms.", "en"), ("Shortest paths.", "en")]),
        ("Example", "example", None, [("Worked example.", "en")]),
    ], [
        ("Notes", .95, "en", (0, 0, 0), (1, 0, 0)),
        ("Example", .85, "en", (0, 0, 0)),
    ])
    view.documents["notes"].update(id="notes", path="notes.pdf", url="https://example.test/notes.pdf#previous")
    for block, page in zip(view.sections["Notes"]["blocks"], (2, 8), strict=True):
        block["page"] = page
    pdf, markdown = _query(view, k=2, extra=False)["hits"]

    assert [(fragment["source_ref"]["page"], fragment["source_ref"]["url"])
            for fragment in pdf["fragments"]] == [
        (2, "https://example.test/notes.pdf#page=2"),
        (8, "https://example.test/notes.pdf#page=8"),
    ]
    source = markdown["fragments"][0]["source_ref"]
    assert source["url"] == "https://example.test/pinned/example.md#L1"
    assert "page" not in source

    excerpt = {**pdf["fragments"][1], "context_kind": "preceding_prose"}
    _validate_extra(view, [], [excerpt])
    excerpt["source_ref"] = {**excerpt["source_ref"], "url": "https://example.test/notes.pdf#page=2"}
    with pytest.raises(ValueError, match="incorrect provenance"):
        _validate_extra(view, [], [excerpt])


def test_whole_prose_and_resolved_ancestor_link_add_evidence_without_reranking():
    view = _view([
        ("Root", "target", None, [("Root", "en")]),
        ("Focus", "target", "Root", [
            ("Earlier context.", "en"), ("This explains the stale check.", "en"),
            ("This explains the priority order.", "en"), ("\x60\x60\x60cpp\npop();\n\x60\x60\x60", "en"),
        ]),
        ("Source", "src", None, [("See a sparse implementation.", "en")]),
    ], [
        ("Focus", .95, "en", (3, 7, 0)),
        ("Source", .8, "en", (0, 0, 0)),
    ], [_link("Source", "Root", 1)])
    plain = _query(view, extra=False)
    expanded = _query(view)
    added = expanded.pop("additional_evidence")
    assert expanded == plain
    assert plain["hits"][0]["fragments"][0]["text"].startswith("pop();")
    assert [fragment["text"] for fragment in added] == [
        "This explains the stale check.", "This explains the priority order.", "See a sparse implementation.",
    ]
    assert [fragment["context_kind"] for fragment in added] == [
        "preceding_prose", "preceding_prose", "incoming_link",
    ]
    assert added[0]["source_section_id"] == "Focus"
    assert added[0]["source_ref"]["url"] == "https://example.test/pinned/target.md#L5"
    assert added[2]["source_ref"]["url"] == "https://example.test/pinned/src.md#L1"
    assert added[2]["source_section_id"] == "Source"
    assert (added[2]["target_section_id"], added[2]["link_line"]) == ("Root", 1)


def test_backlink_ranking_uses_target_rank_then_source_score_and_deduplicates():
    view = _view([
        ("First", "a", None, [("First result.", "en")]),
        ("Second", "b", None, [("Second result.", "en")]),
        ("Covered", "c", None, [("Already returned.", "en")]),
        ("Lower", "d", None, [("Lower score incoming link.", "en")]),
        ("Higher", "e", None, [("Higher score incoming link.", "en")]),
        ("Other", "f", None, [("Highest source score but linked to second result.", "en")]),
    ], [
        ("First", .99, "en", (0, 0, 0)), ("Second", .98, "en", (0, 0, 0)),
        ("Covered", .97, "en", (0, 0, 7), (0, 7, 0)),
        ("Other", .9, "en", (0, 0, 0)), ("Lower", .7, "en", (0, 0, 0)),
        ("Higher", .8, "en", (0, 0, 0)),
    ], [
        _link("Lower", "First", 1), _link("Covered", "First", 1),
        _link("Other", "Second", 1), _link("Higher", "First", 1),
    ])
    added = _query(view, k=3)["additional_evidence"]
    assert [(fragment["source_section_id"], fragment["target_section_id"]) for fragment in added] == [
        ("Higher", "First"),
    ]


def test_language_prior_fence_and_unsupported_links_restrict_expansion():
    view = _view([
        ("Root", "a", None, [("Another section.", "en")]),
        ("Focus", "a", "Root", [
            ("Before a different fence.", "en"), ("\x60\x60\x60cpp\nold();\n\x60\x60\x60", "en"),
            ("別の言語", "ja"), ("A relevant explanation.", "en+ja"), ("\x60\x60\x60cpp\nnewer();\n\x60\x60\x60", "en"),
        ]),
        ("Wrong language", "other", None, [("Scored English prose.", "en"), ("リンク先", "ja")]),
        ("Relation only", "fixture", None, [("A verification origin.", "en")]),
        ("Dangling", "dangling", None, [("Unresolved target.", "en")]),
        ("Unreachable", "u", None, [("No indexed window.", "en")]),
    ], [
        ("Focus", .95, "en", (4, 0, 0)),
        ("Wrong language", .89, "en", (0, 0, 0)),
        ("Relation only", .88, "en", (0, 0, 0)), ("Dangling", .87, "en", (0, 0, 0)),
    ], [
        _link("Wrong language", "Root", 3), _link("Relation only", "Root", 1, kind="verified_by"),
        _link("Dangling", None, 1), _link("Unreachable", "Root", 1),
    ])
    added = _query(view, lang="en")["additional_evidence"]
    assert [(fragment["context_kind"], fragment["text"]) for fragment in added] == [
        ("preceding_prose", "A relevant explanation."),
    ]


def test_budget_skips_whole_blocks_that_do_not_fit():
    view = _view([
        ("Focus", "target", None, [("a" * 1500, "en"), ("b" * 101, "en"), ("\x60\x60\x60cpp\ncode();\n\x60\x60\x60", "en")]),
        ("Too large", "big", None, [("c" * 101, "en")]),
        ("Fits", "small", None, [("d" * 100, "en")]),
    ], [
        ("Focus", .95, "en", (2, 0, 0)), ("Too large", .9, "en", (0, 0, 0)),
        ("Fits", .8, "en", (0, 0, 0)),
    ], [_link("Too large", "Focus", 1), _link("Fits", "Focus", 1)])
    added = _query(view)["additional_evidence"]
    assert [fragment["text"] for fragment in added] == ["a" * 1500, "d" * 100]
    assert sum(len(fragment["text"]) for fragment in added) == 1600
