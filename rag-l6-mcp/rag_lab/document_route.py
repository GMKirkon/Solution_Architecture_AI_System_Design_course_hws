from collections import deque
from collections.abc import Iterable, Iterator, Set
from contextlib import contextmanager
from threading import Lock
from typing import Literal, TypedDict

from mcp.server.mcpserver.exceptions import ToolError

from rag_lab.context import fragment_from_span
from rag_lab.contracts import (
    Fragment, HybridRstSeed, RstDocument, RstHeading, RstLink, RstSeed, RstWindow, SearchResult, SearchView,
)


EXPAND_TOOL = "expand_section"
READ_TOOL = "read_section"
FOLLOW_TOOL = "follow_link"
MAX_ROUTE_BUDGET = 10
MAX_MISSING_FACT = 240
_MAX_CHILDREN = 16
_MAX_LINKS = 8
_MAX_PREVIEW_HEADINGS = 12
_PAGE_CHARS = 3200
_PAGE_FRAGMENTS = 16


class RouteNode(TypedDict):
    section_id: str
    title: str


class ExpandResult(TypedDict):
    snapshot_id: str
    section_id: str
    title_path: list[str]
    parent: RouteNode | None
    children: list[RouteNode]
    links: list[RouteNode]
    next_offset: int | None
    remaining_calls: int


class RstExpandResult(ExpandResult):
    rst_window: RstWindow


class HybridRstExpandResult(RstExpandResult):
    rst_links: list[RstLink]


class FollowLinkResult(TypedDict):
    snapshot_id: str
    link_id: str
    section_id: str
    title_path: list[str]
    document: RstDocument
    rst_window: RstWindow
    rst_links: list[RstLink]
    next_offset: int | None
    remaining_calls: int


class ReadResult(TypedDict):
    snapshot_id: str
    section_id: str
    title_path: list[str]
    fragments: list[Fragment]
    next_offset: int | None
    remaining_calls: int


def _fragment_page(
    view: SearchView, section_id: str, offset: int, *, chars: int = _PAGE_CHARS, count: int = _PAGE_FRAGMENTS,
) -> tuple[list[Fragment], int | None]:
    blocks = view.sections[section_id]["blocks"]
    total = sum(block["end"] - block["start"] for block in blocks)
    if offset and offset >= total:
        raise ToolError("Section offset is past the end. Use next_offset from the previous page.")

    fragments = []
    position = 0
    cursor = offset
    limit = min(offset + chars, total)
    for block in blocks:
        size = block["end"] - block["start"]
        if cursor < position + size:
            end = min(limit, position + size)
            start_in_doc = block["start"] + cursor - position
            end_in_doc = block["start"] + end - position
            fragment = fragment_from_span(view, section_id, block, start_in_doc, end_in_doc)
            if fragment is not None:
                fragments.append(fragment)
            cursor = end
            if cursor >= limit or len(fragments) == count:
                break
        position += size
    return fragments, cursor if cursor < total else None


def _seed_offset(blocks: list[dict], anchor: int, chars: int, count: int) -> int:
    position = 0
    for index, block in enumerate(blocks):
        if block["start"] <= anchor < block["end"]:
            offset = position + anchor - block["start"]
            return 0 if index < count and offset < chars else max(position, offset - chars // 3)
        position += block["end"] - block["start"]
    return 0


class DocumentRoute:
    def __init__(self, view: SearchView, budget: int, *, rst: bool = False, hybrid_rst: bool = False) -> None:
        if type(budget) is not int or not 1 <= budget <= MAX_ROUTE_BUDGET:
            raise ValueError(f"Route budget must be an integer from 1 to {MAX_ROUTE_BUDGET}")
        if hybrid_rst and not rst:
            raise ValueError("Hybrid RST requires RST mode")
        self._view = view
        self._remaining = budget
        self._discovered: set[str] = set()
        self._windows: dict[str, list[Fragment]] | None = {} if rst else None
        self._offered_links: dict[str, RstLink] | None = {} if hybrid_rst else None
        self._seeded = False
        self._lock = Lock()

    @contextmanager
    def call(self, *, seed: bool = False) -> Iterator[None]:
        with self._lock:
            if self._remaining == 0:
                raise ToolError("Document routing budget exhausted. Use the evidence already collected.")
            self._remaining -= 1
            if seed and self._seeded:
                raise ToolError("The initial search is already complete. Expand or read a discovered section.")
            if not seed and not self._seeded:
                raise ToolError("Run search_sections before navigating a document.")
            yield

    def seed(self, result: SearchResult) -> RstSeed | None:
        if self._windows is not None:
            seed = self._seed_subtree(result)
            self._windows.update((window["document_id"], window["fragments"]) for window in seed["windows"])
            self._seeded = True
            if self._offered_links is not None:
                anchors = {hit["section_id"] for hit in result["hits"]}
                anchors.update(
                    fragment["source_section_id"] for hit in result["hits"] for fragment in hit["fragments"]
                )
                incoming = {
                    (fragment["source_section_id"], fragment["target_section_id"], fragment["link_line"])
                    for fragment in result.get("additional_evidence", ())
                    if fragment["context_kind"] == "incoming_link"
                    and "target_section_id" in fragment and "link_line" in fragment
                }
                hybrid_seed: HybridRstSeed = {**seed, "links": self._offer_links(anchors, incoming)}
                return hybrid_seed
            return seed

        for hit in result["hits"]:
            self._discovered.add(hit["section_id"])
            self._discovered.update(fragment["source_section_id"] for fragment in hit["fragments"])
        for fragment in result.get("additional_evidence", ()):
            self._discovered.add(fragment["source_section_id"])
            if (target_id := fragment.get("target_section_id")) in self._view.sections:
                self._discovered.add(target_id)
        self._seeded = True
        return None

    def _seed_subtree(self, result: SearchResult) -> RstSeed:
        anchors: dict[str, dict[str, int | None]] = {}
        for hit in result["hits"]:
            section = self._view.sections[hit["section_id"]]
            document_id = section["document_id"]
            document_anchors = anchors.setdefault(document_id, {})
            for fragment in hit["fragments"]:
                section_id = fragment["source_section_id"]
                if self._view.sections[section_id]["document_id"] == document_id:
                    document_anchors.setdefault(section_id, fragment["start"])
            if not hit["fragments"]:
                document_anchors.setdefault(hit["section_id"], None)

        windows: list[RstWindow] = []
        for document_id, document_anchors in anchors.items():
            fragments: list[Fragment] = []
            remaining_chars = _PAGE_CHARS
            open_sections = list(document_anchors.items())[:_PAGE_FRAGMENTS]
            for index, (section_id, anchor) in enumerate(open_sections):
                remaining_sections = len(open_sections) - index
                chars = remaining_chars // remaining_sections
                count = (_PAGE_FRAGMENTS - len(fragments)) // remaining_sections
                blocks = self._view.sections[section_id]["blocks"]
                offset = 0 if anchor is None else _seed_offset(blocks, anchor, chars, count)
                page, _ = _fragment_page(self._view, section_id, offset, chars=chars, count=count)
                fragments.extend(page)
                remaining_chars -= sum(len(fragment["text"]) for fragment in page)
            fragments.sort(key=lambda fragment: fragment["start"])
            windows.append({"document_id": document_id, "fragments": fragments})
        return {"documents": self._documents(anchors), "windows": windows}

    def _heading(self, section_id: str) -> RstHeading:
        section = self._view.sections[section_id]
        return {"section_id": section_id, "parent_id": section["parent_id"], "title": section["title"]}

    def _documents(self, document_ids: Iterable[str]) -> list[RstDocument]:
        documents: dict[str, RstDocument] = {
            document_id: {
                "document_id": document_id, "title": self._view.documents[document_id]["title"], "headings": [],
            }
            for document_id in document_ids
        }
        for section_id, section in self._view.sections.items():
            document = documents.get(section["document_id"])
            if document is not None:
                document["headings"].append(self._heading(section_id))
        return list(documents.values())

    def _preview(self, section_id: str) -> list[RstHeading]:
        pending = deque([section_id])
        headings = []
        while pending and len(headings) < _MAX_PREVIEW_HEADINGS:
            current = pending.popleft()
            headings.append(self._heading(current))
            pending.extend(self._view.children.get(current, ()))
        return headings

    def _offer_links(self, anchors: set[str], incoming: Set[tuple[str, str, int]] = frozenset()) -> list[RstLink]:
        assert self._windows is not None and self._offered_links is not None
        incoming_links, outgoing_links = [], []
        for index, edge in enumerate(self._view.corpus["links"]):
            if edge.get("kind") not in (None, "link"):
                continue
            source_id, target_id = edge["source_section_id"], edge["target_section_id"]
            if source_id not in self._view.sections or target_id not in self._view.sections:
                continue
            if (source_id, target_id, edge.get("line")) in incoming:
                incoming_links.append((index, target_id, source_id))
            if source_id in anchors:
                outgoing_links.append((index, source_id, target_id))

        candidates: list[tuple[int, str, str, Literal["incoming", "outgoing"]]] = [
            *((index, origin, entry, "incoming") for index, origin, entry in incoming_links),
            *((index, origin, entry, "outgoing") for index, origin, entry in outgoing_links),
        ]
        offered = []
        seen: set[tuple[str, str]] = set()
        for index, origin, entry, direction in candidates:
            from_document = self._view.sections[origin]["document_id"]
            document_id = self._view.sections[entry]["document_id"]
            if from_document not in self._windows or document_id in self._windows or (origin, entry) in seen:
                continue
            link_id = f"{direction}:{index}"
            if link_id not in self._offered_links:
                self._offered_links[link_id] = {
                    "link_id": link_id,
                    "from_section_id": origin,
                    "section_id": entry,
                    "document_id": document_id,
                    "title": self._view.sections[entry]["title"][:180],
                    "direction": direction,
                    "headings": self._preview(entry),
                }
            offered.append(self._offered_links[link_id])
            seen.add((origin, entry))
            if len(offered) == _MAX_LINKS:
                break
        return offered

    def _section(self, section_id: str) -> dict:
        if self._windows is not None:
            section = self._view.sections.get(section_id)
            if section is None or section["document_id"] not in self._windows:
                if self._offered_links is not None:
                    raise ToolError("Choose a heading in an open document, or admit it with follow_link.")
                raise ToolError("Choose a heading in a document returned by the initial RST search.")
            return section
        if section_id not in self._discovered or section_id not in self._view.sections:
            raise ToolError("Choose a section ID returned by search_sections or expand_section.")
        return self._view.sections[section_id]

    def _node(self, section_id: str) -> RouteNode:
        return {"section_id": section_id, "title": self._view.sections[section_id]["title"][:180]}

    def expand(self, section_id: str, offset: int = 0) -> ExpandResult:
        with self.call():
            section = self._section(section_id)
            parent_id = section["parent_id"]
            parent = self._node(parent_id) if parent_id is not None else None
            if self._windows is not None:
                fragments, next_offset = _fragment_page(self._view, section_id, offset)
                document_id = section["document_id"]
                self._windows[document_id] = fragments
                result: RstExpandResult = {
                    "snapshot_id": self._view.snapshot_id,
                    "section_id": section_id,
                    "title_path": section["title_path"],
                    "parent": parent,
                    "children": [],
                    "links": [],
                    "next_offset": next_offset,
                    "remaining_calls": self._remaining,
                    "rst_window": {"document_id": document_id, "fragments": fragments},
                }
                if self._offered_links is not None:
                    hybrid_result: HybridRstExpandResult = {**result, "rst_links": self._offer_links({section_id})}
                    return hybrid_result
                return result

            child_ids = self._view.children.get(section_id, ())

            link_targets: dict[str, None] = {}
            for link in self._view.corpus["links"]:
                if link["source_section_id"] != section_id or link.get("kind") not in (None, "link"):
                    continue
                target_id = link["target_section_id"]
                target = self._view.sections.get(target_id)
                if target is not None and target["document_id"] != section["document_id"]:
                    link_targets[target_id] = None

            child_start, link_start = offset * _MAX_CHILDREN, offset * _MAX_LINKS
            child_end, link_end = child_start + _MAX_CHILDREN, link_start + _MAX_LINKS
            if offset and child_start >= len(child_ids) and link_start >= len(link_targets):
                raise ToolError("Neighbor page is past the end. Use next_offset from the previous expansion.")
            children = [self._node(child) for child in child_ids[child_start:child_end]]
            linked_ids = list(link_targets)[link_start:link_end]
            has_next = child_end < len(child_ids) or link_end < len(link_targets)

            links = [self._node(target_id) for target_id in linked_ids]
            self._discovered.update(linked_ids)
            self._discovered.update(child["section_id"] for child in children)
            if parent_id is not None:
                self._discovered.add(parent_id)
            return {
                "snapshot_id": self._view.snapshot_id,
                "section_id": section_id,
                "title_path": [title[:180] for title in section["title_path"][-6:]],
                "parent": parent,
                "children": children,
                "links": links,
                "next_offset": offset + 1 if has_next else None,
                "remaining_calls": self._remaining,
            }

    def follow(self, link_id: str, missing_fact: str, section_id: str | None = None) -> FollowLinkResult:
        assert self._windows is not None and self._offered_links is not None
        with self.call():
            if not missing_fact.strip() or len(missing_fact) > MAX_MISSING_FACT:
                raise ToolError(f"Give the missing fact in at most {MAX_MISSING_FACT} characters.")
            link = self._offered_links.get(link_id)
            if link is None:
                raise ToolError("Choose a link ID offered by an earlier result.")
            document_id = link["document_id"]
            if document_id in self._windows:
                raise ToolError("This document is already open. Use expand_section to change its window.")
            if section_id is None:
                section_id = link["section_id"]
            if not any(heading["section_id"] == section_id for heading in link["headings"]):
                raise ToolError("Choose a target heading listed in the offered link.")
            fragments, next_offset = _fragment_page(self._view, section_id, 0)
            self._windows[document_id] = fragments
            return {
                "snapshot_id": self._view.snapshot_id,
                "link_id": link_id,
                "section_id": section_id,
                "title_path": self._view.sections[section_id]["title_path"],
                "document": self._documents((document_id,))[0],
                "rst_window": {"document_id": document_id, "fragments": fragments},
                "rst_links": self._offer_links({link["section_id"], section_id}),
                "next_offset": next_offset,
                "remaining_calls": self._remaining,
            }

    def read(self, section_id: str, offset: int) -> ReadResult:
        with self.call():
            section = self._section(section_id)
            if self._windows is None:
                fragments, next_offset = _fragment_page(self._view, section_id, offset)
            else:
                if offset:
                    raise ToolError("Use expand_section with next_offset to open another page in the RST.")
                fragments = [
                    fragment for fragment in self._windows[section["document_id"]]
                    if fragment["source_section_id"] == section_id
                ]
                if not fragments:
                    raise ToolError("Open this heading with expand_section before selecting its text.")
                next_offset = None
            return {
                "snapshot_id": self._view.snapshot_id,
                "section_id": section_id,
                "title_path": [title[:180] for title in section["title_path"][-6:]],
                "fragments": fragments,
                "next_offset": next_offset,
                "remaining_calls": self._remaining,
            }
