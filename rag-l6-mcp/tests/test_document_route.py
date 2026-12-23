import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from rag_lab.context import fragment_from_span
from rag_lab.contracts import SearchView
from rag_lab.document_route import DocumentRoute


def _view(extra=()):
    documents, sections = {}, {}
    for section_id, document_id, parent, text in (
        ("root", "article", None, " Introduction"),
        ("seed", "article", "root", "Matched code."),
        ("sibling", "article", "root", "Sibling explanation."),
        ("linked", "other", None, "a" * 3200 + "b" * 800),
        ("unrelated", "other", None, "Unrelated."),
        *extra,
    ):
        document = documents.setdefault(document_id, {
            "path": f"{document_id}.md", "url": f"https://example.test/{document_id}.md",
            "references": [], "text": "", "title": document_id,
        })
        start = len(document["text"])
        document["text"] += text + "\n\n"
        block = {"start": start, "end": start + len(text), "line_start": 3, "line_end": 3}
        sections[section_id] = {
            "document_id": document_id, "parent_id": parent, "title": section_id,
            "title_path": [section_id], "blocks": [block],
        }
    return SearchView(
        corpus={"links": [
            {"source_section_id": "seed", "target_section_id": "linked"},
            {"source_section_id": "seed", "target_section_id": "private"},
        ]}, chunks=(), vectors=np.empty((0, 0)), matrix_id="matrix", snapshot_id="snapshot",
        mode="structure", documents=documents, sections=sections, children={"root": ("seed", "sibling")},
    )


def _seed(route, view, targets=(), include_linked=False, extra=()):
    source = view.sections["seed"]["blocks"][0]
    fragment = fragment_from_span(view, "seed", source, source["start"], source["end"])
    hits = [{"section_id": "root", "title_path": ["root"], "score": 0.9, "fragments": [fragment]}]
    if include_linked:
        source = view.sections["linked"]["blocks"][0]
        linked = fragment_from_span(view, "linked", source, source["start"], source["start"] + 30)
        hits.append({"section_id": "linked", "title_path": ["linked"], "score": 0.8, "fragments": [linked]})
    with route.call(seed=True):
        return route.seed({
            "snapshot_id": view.snapshot_id, "mode": view.mode,
            "hits": hits,
            "additional_evidence": [
                *({**fragment, "context_kind": "incoming_link", "target_section_id": target} for target in targets),
                *extra,
            ],
        })


def test_route_reads_discovered_sections_in_pages_with_source_coordinates():
    view = _view()
    route = DocumentRoute(view, budget=8)
    _seed(route, view)

    with pytest.raises(ToolError, match="returned by search_sections or expand_section"):
        route.read("unrelated", offset=0)

    expansion = route.expand("seed")
    assert expansion["parent"] == {"section_id": "root", "title": "root"}
    assert expansion["links"] == [{"section_id": "linked", "title": "linked"}]
    assert expansion["remaining_calls"] == 5

    root = route.expand("root")
    assert [node["section_id"] for node in root["children"]] == ["seed", "sibling"]
    first = route.read("linked", offset=0)
    second = route.read("linked", offset=first["next_offset"])
    assert first["next_offset"] == 3200 and second["next_offset"] is None
    assert [page["fragments"][0]["text"] for page in (first, second)] == ["a" * 3200, "b" * 800]
    assert second["fragments"][0]["start"] == first["fragments"][0]["end"]
    assert second["fragments"][0]["source_ref"]["url"] == "https://example.test/other.md#L3"
    assert route.read("sibling", offset=0)["fragments"][0]["text"] == "Sibling explanation."


def test_route_requires_seed_and_enforces_single_search_and_shared_budget():
    view = _view()
    route = DocumentRoute(view, budget=3)
    with pytest.raises(ToolError, match="Run search_sections"):
        route.expand("seed")
    _seed(route, view)
    with pytest.raises(ToolError, match="initial search is already complete"), route.call(seed=True):
        pytest.fail("A second seed search was admitted")
    with pytest.raises(ToolError, match="budget exhausted"):
        route.expand("seed")


def test_expand_paginates_children_and_links_without_discovering_the_unreturned_nodes():
    children = [f"child-{i}" for i in range(48)]
    targets = [f"link-{i}" for i in range(16)]
    view = _view([
        *((child, "article", "seed", "Child explanation.") for child in children),
        *((target, "other", None, "Linked explanation.") for target in targets),
    ])
    view.children["seed"] = tuple(children)
    view.corpus["links"].extend({"source_section_id": "seed", "target_section_id": target} for target in targets)
    view.corpus["links"].append({"source_section_id": "seed", "target_section_id": "linked"})
    links = ["linked", *targets]
    route = DocumentRoute(view, budget=8)
    _seed(route, view)

    first = route.expand("seed")
    assert first["next_offset"] == 1
    with pytest.raises(ToolError, match="returned by search_sections or expand_section"):
        route.read(children[16], offset=0)
    second = route.expand("seed", offset=first["next_offset"])
    assert second["next_offset"] == 2
    assert route.read(children[16], offset=0)["fragments"][0]["text"] == "Child explanation."
    third = route.expand("seed", offset=second["next_offset"])

    assert third["next_offset"] is None
    assert all(page["parent"] == first["parent"] for page in (second, third))
    assert [entry["section_id"] for page in (first, second, third) for entry in page["children"]] == children
    assert [entry["section_id"] for page in (first, second, third) for entry in page["links"]] == links
    with pytest.raises(ToolError, match="past the end"):
        route.expand("seed", offset=3)


def test_seed_discovers_only_visible_targets_named_in_additional_evidence():
    view = _view()
    route = DocumentRoute(view, budget=3)
    _seed(route, view, targets=["linked", "private"])

    assert route.read("linked", offset=0)["fragments"]
    with pytest.raises(ToolError, match="returned by search_sections or expand_section"):
        route.read("private", offset=0)


def test_rst_keeps_complete_headings_and_replaces_windows_per_document():
    view = _view()
    document = view.documents["article"]
    start = len(document["text"])
    document["text"] += "A content sibling in the same section."
    view.sections["seed"]["blocks"].append({
        "start": start, "end": len(document["text"]), "line_start": 12, "line_end": 12,
    })
    route = DocumentRoute(view, budget=10, rst=True)
    seed = _seed(route, view, include_linked=True)
    assert [doc["document_id"] for doc in seed["documents"]] == ["article", "other"]
    assert seed["documents"][0]["headings"] == [
        {"section_id": "root", "parent_id": None, "title": "root"},
        {"section_id": "seed", "parent_id": "root", "title": "seed"},
        {"section_id": "sibling", "parent_id": "root", "title": "sibling"},
    ]
    assert [fragment["text"] for fragment in seed["windows"][0]["fragments"]] == [
        "Matched code.", "A content sibling in the same section.",
    ]

    with pytest.raises(ToolError, match="Open this heading"):
        route.read("sibling", offset=0)
    expanded = route.expand("sibling")
    assert expanded["rst_window"]["document_id"] == "article"
    assert [f["text"] for f in expanded["rst_window"]["fragments"]] == ["Sibling explanation."]
    with pytest.raises(ToolError, match="Open this heading"):
        route.read("seed", offset=0)
    assert route.read("linked", offset=0)["fragments"][0]["text"] == "a" * 3200

    last = route.expand("linked", offset=3200)
    assert last["rst_window"]["fragments"][0]["text"] == "b" * 800
    assert last["next_offset"] is None
    assert route.read("sibling", offset=0)["fragments"] == expanded["rst_window"]["fragments"]
    assert route.read("linked", offset=0)["fragments"][0]["source_ref"]["url"] == "https://example.test/other.md#L3"
    assert [f["source_section_id"] for f in seed["windows"][0]["fragments"]] == ["seed", "seed"]


def test_rst_limits_expand_and_read_to_seed_documents():
    view = _view()
    route = DocumentRoute(view, budget=5, rst=True)
    seed = _seed(route, view, targets=["linked", "private"])
    assert [doc["document_id"] for doc in seed["documents"]] == ["article"]
    with pytest.raises(ToolError, match="document returned by the initial RST search"):
        route.expand("linked")
    with pytest.raises(ToolError, match="document returned by the initial RST search"):
        route.read("private", offset=0)
    with pytest.raises(ToolError, match="Use expand_section"):
        route.read("seed", offset=1)


def test_hybrid_rst_opens_an_advertised_heading_and_preserves_existing_windows():
    view = _view((
        ("target-section", "other", "linked", "Here is the missing fact."),
        ("next", "third", None, "A later source."),
    ))
    view.children["linked"] = ("target-section",)
    view.corpus["links"].extend((
        {"source_section_id": "linked", "target_section_id": "next"},
        {"source_section_id": "target-section", "target_section_id": "seed"},
    ))
    route = DocumentRoute(view, budget=10, rst=True, hybrid_rst=True)
    seed = _seed(route, view)
    link, = seed["links"]
    assert link["from_section_id"] == "seed" and link["section_id"] == "linked"
    assert link["direction"] == "outgoing"
    assert [heading["section_id"] for heading in link["headings"]] == ["linked", "target-section"]

    with pytest.raises(ToolError, match="earlier result"):
        route.follow("outgoing:999", "A missing fact")
    with pytest.raises(ToolError, match="open document"):
        route.expand("target-section")
    with pytest.raises(ToolError, match="missing fact"):
        route.follow(link["link_id"], "  ")
    with pytest.raises(ToolError, match="offered link"):
        route.follow(link["link_id"], "A missing fact", section_id="unrelated")
    opened = route.follow(link["link_id"], "A missing fact", section_id="target-section")

    assert opened["document"]["document_id"] == "other"
    assert [heading["section_id"] for heading in opened["document"]["headings"]] == [
        "linked", "unrelated", "target-section",
    ]
    assert [entry["section_id"] for entry in opened["rst_links"]] == ["next"]
    assert route.read("seed", offset=0)["fragments"] == seed["windows"][0]["fragments"]
    read = route.read("target-section", offset=0)
    assert read["fragments"] == opened["rst_window"]["fragments"]
    assert read["fragments"][0]["source_ref"]["url"] == "https://example.test/other.md#L3"
    assert read["remaining_calls"] == 2
    with pytest.raises(ToolError, match="already open"):
        route.follow(link["link_id"], "A missing fact")


def test_hybrid_rst_offers_only_incoming_links_attested_by_seed_evidence():
    view = _view((
        ("incoming", "inbound", None, "A verified incoming reference."),
        ("other-incoming", "not-shown", None, "A hidden incoming reference."),
    ))
    view.corpus["links"].extend((
        {"source_section_id": "incoming", "target_section_id": "root", "line": 3},
        {"source_section_id": "other-incoming", "target_section_id": "root", "line": 3},
    ))
    fragments = []
    for section_id, line in (("incoming", 3), ("other-incoming", 4)):
        block = view.sections[section_id]["blocks"][0]
        fragment = fragment_from_span(view, section_id, block, block["start"], block["end"])
        fragments.append({**fragment, "context_kind": "incoming_link", "target_section_id": "root", "link_line": line})

    route = DocumentRoute(view, budget=6, rst=True, hybrid_rst=True)
    seed = _seed(route, view, extra=fragments)
    assert [(entry["section_id"], entry["direction"]) for entry in seed["links"]] == [
        ("incoming", "incoming"), ("linked", "outgoing"),
    ]
    with pytest.raises(ToolError, match="open document"):
        route.read("incoming", offset=0)
    arrived = route.follow(seed["links"][0]["link_id"], "What does the incoming source say?")
    assert arrived["section_id"] == "incoming"
    assert route.read("incoming", offset=0)["fragments"][0]["text"] == "A verified incoming reference."


def test_hybrid_rst_bounds_preview_but_shows_complete_tree_after_following():
    children = [f"child-{i}" for i in range(24)]
    view = _view([(child, "other", "linked", "Explanation.") for child in children])
    view.children["linked"] = tuple(children)
    route = DocumentRoute(view, budget=5, rst=True, hybrid_rst=True)
    link, = _seed(route, view)["links"]
    assert [heading["section_id"] for heading in link["headings"]] == ["linked", *children[:11]]
    with pytest.raises(ToolError, match="offered link"):
        route.follow(link["link_id"], "A missing fact", section_id=children[-1])

    final = route.follow(link["link_id"], "A missing fact")
    assert {heading["section_id"] for heading in final["document"]["headings"]} == {
        "linked", "unrelated", *children,
    }
    assert route.expand(children[-1])["rst_window"]["fragments"][0]["text"] == "Explanation."
