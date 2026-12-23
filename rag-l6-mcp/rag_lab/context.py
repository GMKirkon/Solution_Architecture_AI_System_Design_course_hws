"""Add bounded, attributable evidence after section ranking."""
from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING
from urllib.parse import quote

if TYPE_CHECKING:
    from .contracts import AdditionalEvidence, Fragment, SearchView, SectionHit, SourceRef


_CONTEXT_BUDGET = 1600


def fragment_from_span(
    view: SearchView, section_id: str, block: dict, start: int, end: int
) -> Fragment | None:
    section = view.sections[section_id]
    document = view.documents[section["document_id"]]
    text = document["text"][start:end]
    if not text.strip():
        return None

    first_line, last_line = block["line_start"], block["line_end"]
    source: SourceRef = {"path": document["path"], "line_start": first_line, "line_end": last_line}
    page = block.get("page")
    if page is not None:
        source["page"] = page
        anchor = f"page={page}"
    elif "html_anchor" in section:
        source["anchor"] = section["html_anchor"]
        anchor = quote(section["html_anchor"], safe="")
    else:
        anchor = f"L{first_line}"
        if last_line != first_line:
            anchor += f"-L{last_line}"
    if document["url"]:
        base_url = document["url"].split("#", 1)[0]
        source["url"] = f"{base_url}#{anchor}" if anchor else base_url
    if document["references"]:
        source["references"] = list(document["references"])
    return {
        "source_section_id": section_id,
        "text": text,
        "start": start,
        "end": end,
        "source_ref": source,
    }


def _is_fence(text: str) -> bool:
    return text.lstrip().startswith(("```", "~~~"))


def _preceding_prose(view: SearchView, fragments: list[Fragment]) -> list[tuple[str, dict]]:
    for fragment in fragments:
        section_id = fragment["source_section_id"]
        section = view.sections[section_id]
        text = view.documents[section["document_id"]]["text"]
        blocks = section["blocks"]
        for index, block in enumerate(blocks):
            if not block["start"] <= fragment["start"] < block["end"]:
                continue
            if not _is_fence(text[block["start"]:block["end"]]):
                break

            preceding = []
            for previous in reversed(blocks[:index]):
                content = text[previous["start"]:previous["end"]].strip()
                if _is_fence(content):
                    break
                if content and content != section["title"]:
                    preceding.append((section_id, previous))
                    if len(preceding) == 2:
                        break
            return preceding[::-1]
    return []


def _target_ranks(view: SearchView, hits: list[SectionHit]) -> dict[str, int]:
    ranks = {}
    for rank, hit in enumerate(hits):
        section_id = hit["section_id"]
        while section_id is not None and section_id not in ranks:
            ranks[section_id] = rank
            section_id = view.sections[section_id]["parent_id"]
    return ranks


def _incoming_links(
    view: SearchView, target_ranks: dict[str, int], direct_scores: dict[str, float]
) -> list[dict]:
    def is_candidate(link: dict) -> bool:
        source_id = link["source_section_id"]
        target_id = link["target_section_id"]
        return (
            link.get("kind") in (None, "link")
            and target_id in target_ranks
            and source_id in direct_scores
            and view.sections[source_id]["document_id"] != view.sections[target_id]["document_id"]
        )

    def ranking(link: dict) -> tuple[int, float, int, int]:
        source_id = link["source_section_id"]
        return (
            target_ranks[link["target_section_id"]],
            -direct_scores[source_id],
            view.sections[source_id]["ordinal"],
            link["line"],
        )

    return sorted(filter(is_candidate, view.corpus["links"]), key=ranking)


def _fully_covered(block: dict, spans: list[tuple[int, int]]) -> bool:
    cursor = block["start"]
    for start, end in spans:
        if start > cursor:
            break
        cursor = max(cursor, end)
        if cursor >= block["end"]:
            return True
    return False


def additional_evidence(
    view: SearchView,
    hits: list[SectionHit],
    direct_scores: dict[str, float],
    language: str | None,
) -> list[AdditionalEvidence]:
    fragments = [fragment for hit in hits for fragment in hit["fragments"]]
    covered = defaultdict(list)
    for fragment in fragments:
        covered[fragment["source_section_id"]].append((fragment["start"], fragment["end"]))
    for spans in covered.values():
        spans.sort()

    remaining = _CONTEXT_BUDGET
    result: list[AdditionalEvidence] = []

    def eligible_fragment(section_id: str, block: dict) -> Fragment | None:
        if language is not None and language not in block["languages"]:
            return None
        start, end = block["start"], block["end"]
        if end - start > remaining or _fully_covered(block, covered[section_id]):
            return None
        return fragment_from_span(view, section_id, block, start, end)

    for section_id, block in _preceding_prose(view, fragments):
        fragment = eligible_fragment(section_id, block)
        if fragment is not None:
            result.append({**fragment, "context_kind": "preceding_prose"})
            remaining -= len(fragment["text"])
            spans = covered[section_id]
            spans.append((fragment["start"], fragment["end"]))
            spans.sort()

    for link in _incoming_links(view, _target_ranks(view, hits), direct_scores):
        source_id = link["source_section_id"]
        block = next(
            (block for block in view.sections[source_id]["blocks"]
             if block["line_start"] <= link["line"] <= block["line_end"]),
            None,
        )
        if block is None:
            continue
        fragment = eligible_fragment(source_id, block)
        if fragment is not None and not _is_fence(fragment["text"]):
            result.append({
                **fragment,
                "context_kind": "incoming_link",
                "target_section_id": link["target_section_id"],
                "link_line": link["line"],
            })
            break

    return result
