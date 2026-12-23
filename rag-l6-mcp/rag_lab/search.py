"""Section ranking from dense, full-text, or fused chunk scores."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

from .context import additional_evidence, fragment_from_span

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .contracts import Fragment, SearchView, SectionHit
    from .lexical import FullTextIndex


RRF_OFFSET = 60
RERANK_CANDIDATES = 100


def _rank(view: SearchView, scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda section_id: (
        -scores[section_id], view.sections[section_id]["ordinal"], section_id
    ))


def _tree_candidates(
    view: SearchView, direct_scores: dict[str, float]
) -> tuple[dict[str, float], dict[str, list[str]]]:
    from_children = defaultdict(list)
    for child in _rank(view, direct_scores)[:15]:
        parent = view.sections[child]["parent_id"]
        if parent is not None and view.sections[parent]["blocks"]:
            from_children[parent].append(child)

    tree_scores, witnesses = {}, {}
    for parent, children in from_children.items():
        if len(children) < 2 or 2 * len(children) < len(view.children[parent]):
            continue
        best, *other = children
        tree_scores[parent] = direct_scores[best] + 0.3 * sum(direct_scores[child] for child in other)
        witnesses[parent] = children
    return tree_scores, witnesses


def _fragments(view: SearchView, chunk: dict) -> list[Fragment]:
    section_id = chunk["section_id"]
    section = view.sections[section_id]
    result = []
    for block in section["blocks"]:
        for start, end in chunk["ranges"]:
            left, right = max(start, block["start"]), min(end, block["end"])
            if left < right:
                fragment = fragment_from_span(view, section_id, block, left, right)
                if fragment is not None:
                    result.append(fragment)
    return result


def _dense_cosines(
    view: SearchView, encode_query: Callable[[str], NDArray] | None, query: str,
) -> NDArray:
    import numpy as np

    if encode_query is None:
        raise ValueError("Dense search requires a query encoder")
    vector = np.asarray(encode_query(query), dtype=np.float32)
    if vector.shape != (view.vectors.shape[1],) or not np.all(np.isfinite(vector)):
        raise ValueError("Query embedding has an incompatible shape or non-finite elements")
    if not np.isclose(np.linalg.norm(vector), 1, atol=1e-5, rtol=0):
        raise ValueError("Query embedding must be a unit vector")
    # Score the same matrix in every language condition. The mask changes only eligibility.
    return np.clip(view.vectors @ vector, -1.0, 1.0)


def _rrf_scores(
    view: SearchView, cosines: NDArray, lexical_scores: dict[int, float], language: str | None,
) -> dict[int, float]:
    dense_ranking = sorted(range(len(view.chunks)), key=lambda row: (-float(cosines[row]), row))
    lexical_ranking = sorted(lexical_scores, key=lambda row: (-lexical_scores[row], row))
    fused = defaultdict(float)
    for ranking in (dense_ranking, lexical_ranking):
        eligible = (row for row in ranking if language is None or language in view.chunks[row]["languages"])
        for rank, row in enumerate(eligible, start=1):
            fused[row] += 1 / (RRF_OFFSET + rank)
    return dict(fused)


def search_sections(
    view: SearchView,
    encode_query: Callable[[str], NDArray] | None,
    query: str,
    k: int,
    *,
    trace: bool = False,
    language: str | None = None,
    extra_context: bool = False,
    full_text: FullTextIndex | None = None,
    hybrid: bool = False,
    rerank: Callable[[str, list[SectionHit]], list[float]] | None = None,
) -> dict:
    query = query.strip()
    if not query:
        raise ValueError("Query must not be blank")
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if rerank is not None and k > RERANK_CANDIDATES:
        raise ValueError(f"Reranked search can return at most {RERANK_CANDIDATES} sections")

    if full_text is None:
        if hybrid:
            raise ValueError("Hybrid search requires a full-text index")
        cosines = _dense_cosines(view, encode_query, query)
        scored_chunks = zip(view.chunks, cosines, strict=True)
    else:
        chunk_scores = full_text.scores(view, query)
        if hybrid:
            cosines = _dense_cosines(view, encode_query, query)
            chunk_scores = _rrf_scores(view, cosines, chunk_scores, language)
        scored_chunks = ((view.chunks[row], score) for row, score in chunk_scores.items())

    return rank_chunk_scores(
        view, scored_chunks, query, k, dense=full_text is None, trace=trace, language=language,
        extra_context=extra_context, rerank=rerank,
    )


def rank_chunk_scores(
    view: SearchView, scored_chunks: Iterable[tuple[dict, float]], query: str, k: int, *,
    dense: bool, trace: bool = False, language: str | None = None, extra_context: bool = False,
    rerank: Callable[[str, list[SectionHit]], list[float]] | None = None,
) -> dict:
    candidates, direct_scores, best_chunks = [], {}, {}
    for chunk, raw_score in scored_chunks:
        if language is not None and language not in chunk["languages"]:
            continue
        score = float(raw_score)
        if dense:
            score = (1 + score) / 2
        section_id = chunk["section_id"]
        if trace:
            candidate = {**chunk}
            if dense:
                candidate["cosine"] = float(raw_score)
            candidate["score"] = score
            candidates.append(candidate)
        if section_id not in direct_scores or score > direct_scores[section_id]:
            direct_scores[section_id] = score
            best_chunks[section_id] = chunk

    scores = dict(direct_scores)
    branches = dict.fromkeys(direct_scores, "direct")
    tree_scores, witnesses = {}, {}
    if view.mode == "structure":
        tree_scores, witnesses = _tree_candidates(view, direct_scores)
        for parent, score in tree_scores.items():
            if parent not in scores or score > scores[parent]:
                scores[parent] = score
                branches[parent] = "tree"

    ranked = _rank(view, scores)
    candidates_limit = RERANK_CANDIDATES if rerank is not None else k
    retrieval_candidates = ranked[:candidates_limit]
    hits: list[SectionHit] = []
    for section_id in retrieval_candidates:
        sources = witnesses[section_id] if branches[section_id] == "tree" else [section_id]
        hits.append({
            "section_id": section_id,
            "title_path": list(view.sections[section_id]["title_path"]),
            "score": scores[section_id],
            "fragments": [
                fragment
                for source in sources
                for fragment in _fragments(view, best_chunks[source])
            ],
        })

    if rerank is not None:
        import numpy as np

        rerank_scores = rerank(query, hits) if hits else []
        if len(rerank_scores) != len(hits) or not np.all(np.isfinite(rerank_scores)):
            raise ValueError("Reranking requires one finite score per candidate")
        ordered = sorted(zip(hits, rerank_scores, strict=True), key=lambda item: -item[1])
        ranked = [hit["section_id"] for hit, _ in ordered]
        hits = [{**hit, "retrieval_score": hit["score"], "score": float(score)} for hit, score in ordered[:k]]

    result = {"snapshot_id": view.snapshot_id, "mode": view.mode, "hits": hits}
    if extra_context:
        result["additional_evidence"] = additional_evidence(view, hits, direct_scores, language)
    if trace:
        result["trace"] = {
            "matrix_id": view.matrix_id,
            "candidates": candidates,
            "direct_scores": direct_scores,
            "tree_scores": tree_scores,
            "tree_children": witnesses,
            "branches": branches,
            "ranks": {section_id: rank for rank, section_id in enumerate(ranked, start=1)},
        }
        if rerank is not None:
            result["trace"]["retrieval_candidates"] = retrieval_candidates
    return result
