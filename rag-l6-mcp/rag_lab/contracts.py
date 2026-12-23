"""Records shared by preprocessing, retrieval and the entry points."""

from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

import numpy as np


class QueryLengthError(ValueError):
    """An input exceeds the embedding model context limit."""


@dataclass(frozen=True)
class SearchView:
    corpus: dict
    chunks: tuple[dict, ...]
    vectors: np.ndarray
    matrix_id: str
    snapshot_id: str
    mode: str
    documents: dict[str, dict]
    sections: dict[str, dict]
    children: dict[str, tuple[str, ...]]


class SourceRef(TypedDict):
    path: str
    line_start: int
    line_end: int
    page: NotRequired[int]
    anchor: NotRequired[str]
    url: NotRequired[str]
    references: NotRequired[list[str]]


class Fragment(TypedDict):
    source_section_id: str
    text: str
    start: int
    end: int
    source_ref: SourceRef


class AdditionalEvidence(Fragment):
    context_kind: Literal["preceding_prose", "incoming_link"]
    target_section_id: NotRequired[str]
    link_line: NotRequired[int]


class SectionHit(TypedDict):
    section_id: str
    title_path: list[str]
    score: float
    fragments: list[Fragment]
    retrieval_score: NotRequired[float]


class SearchResult(TypedDict):
    snapshot_id: str
    mode: str
    hits: list[SectionHit]
    additional_evidence: NotRequired[list[AdditionalEvidence]]


class RstHeading(TypedDict):
    section_id: str
    parent_id: str | None
    title: str


class RstDocument(TypedDict):
    document_id: str
    title: str
    headings: list[RstHeading]


class RstWindow(TypedDict):
    document_id: str
    fragments: list[Fragment]


class RstSeed(TypedDict):
    documents: list[RstDocument]
    windows: list[RstWindow]


class RstSearchResult(SearchResult):
    rst: RstSeed


class RstLink(TypedDict):
    link_id: str
    from_section_id: str
    section_id: str
    document_id: str
    title: str
    direction: Literal["outgoing", "incoming"]
    headings: list[RstHeading]


class HybridRstSeed(RstSeed):
    links: list[RstLink]


class HybridRstSearchResult(SearchResult):
    rst: HybridRstSeed
