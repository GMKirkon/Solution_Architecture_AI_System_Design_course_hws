"""Resolve gold evidence, compare retrieval policies, and report L6 metrics."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from math import log2
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .contracts import SearchView, SectionHit


MODES = ("baseline", "structure", "section_direct")
KINDS = ("local", "hierarchical", "cross-reference")
DEV_COUNTS = (2, 2, 1)
MIN_TEST_CASES_PER_TYPE = 10


@dataclass(frozen=True)
class EvidenceSpan:
    source_section_id: str
    document_id: str
    start: int
    end: int
    path: str
    line: int
    text: str


@dataclass(frozen=True)
class GoldQuestion:
    question_id: str
    language: str
    type: str
    query: str
    target_section_id: str
    evidence: tuple[EvidenceSpan, ...]
    xref: tuple[str, str] | None = None


class CorpusLookup:
    def __init__(self, corpus: dict[str, Any]) -> None:
        self.documents = {doc["id"]: doc for doc in corpus["documents"]}
        self.sections = {section["id"]: section for section in corpus["sections"]}
        self.blocks: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        for section in self.sections.values():
            self.blocks[section["document_id"]].extend(
                (section["id"], block) for block in section["blocks"]
            )
        self.links = corpus["links"]

    def at_line(self, path: str, line: int) -> list[tuple[str, dict[str, Any]]]:
        if path not in self.documents or type(line) is not int or line < 1:
            raise ValueError(f"Unknown source or invalid line: {path}:{line}")
        matches = [
            (section_id, block)
            for section_id, block in self.blocks[path]
            if block["line_start"] <= line <= block["line_end"]
        ]
        if not matches:
            raise ValueError(f"No normalized text at {path}:{line}")
        return matches

    def section_at(self, path: str, line: int) -> str:
        section_ids = {section_id for section_id, _ in self.at_line(path, line)}
        if len(section_ids) != 1:
            raise ValueError(f"Ambiguous target section at {path}:{line}")
        return next(iter(section_ids))

    def resolve_evidence(self, selector: dict[str, Any]) -> EvidenceSpan:
        path, line, phrase = selector["path"], selector["line"], selector["contains"]
        if not phrase.strip():
            raise ValueError(f"Empty evidence phrase at {path}:{line}")
        text = self.documents[path]["text"]
        # The parser may normalize wrapping without changing the source words.
        pattern = re.compile(r"\s+".join(map(re.escape, phrase.split())))
        matches = {
            (section_id, match.start(), match.end())
            for section_id, block in self.at_line(path, line)
            for match in pattern.finditer(text, block["start"], block["end"])
        }
        if len(matches) != 1:
            raise ValueError(f"Expected one occurrence of {phrase!r} at {path}:{line}, got {len(matches)}")
        section_id, start, end = next(iter(matches))
        return EvidenceSpan(
            section_id, path, start, end, self.documents[path]["path"], line, text[start:end]
        )

    def descendant_of(self, section_id: str, ancestor_id: str) -> bool:
        seen: set[str] = set()
        while section_id is not None and section_id not in seen:
            if section_id == ancestor_id:
                return True
            seen.add(section_id)
            section_id = self.sections[section_id]["parent_id"]
        return False

    def resolve_link(self, selector: dict[str, Any], target_id: str) -> tuple[str, str]:
        source_id = self.section_at(selector["path"], selector["line"])
        destinations = {
            link["target_section_id"]
            for link in self.links
            if link["source_section_id"] == source_id
            and link["line"] == selector["line"]
            and link["target_section_id"] in self.sections
            and self.sections[link["target_section_id"]]["document_id"] == selector["destination_path"]
        }
        if len(destinations) != 1:
            raise ValueError(f"Expected one resolved corpus link: {selector}")
        destination_id = next(iter(destinations))
        if not self.descendant_of(target_id, destination_id):
            raise ValueError(f"Target {target_id} is outside destination {destination_id}")
        return source_id, destination_id


def load_questions(dataset_path: Path, corpus: dict[str, Any]) -> list[GoldQuestion]:
    lookup = CorpusLookup(corpus)
    questions = []
    with Path(dataset_path).open(encoding="utf-8") as file:
        for line_number, raw in enumerate(file, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
                kind = row["type"]
                query = row["query"]
                if kind not in KINDS or not isinstance(query, str) or not query.strip() or not row["question_id"]:
                    raise ValueError("Invalid question type, query, or ID")
                target_id = lookup.section_at(row["target"]["path"], row["target"]["line"])
                if row.get("target_section_id", target_id) != target_id:
                    raise ValueError("Declared target_section_id differs from the source selector")
                evidence = tuple(lookup.resolve_evidence(item) for item in row["evidence"])
                if not evidence or len(set(evidence)) != len(evidence):
                    raise ValueError("Expected distinct nonempty evidence spans")
                xref = lookup.resolve_link(row["xref"], target_id) if "xref" in row else None
                if (kind == "cross-reference") != (xref is not None):
                    raise ValueError("Cross-reference cases require a verified corpus link")
                if xref is not None:
                    if not any(item.source_section_id == xref[0] for item in evidence):
                        raise ValueError("Cross-reference case lacks evidence at the link source")
                    if not any(lookup.descendant_of(item.source_section_id, target_id) for item in evidence):
                        raise ValueError("Cross-reference case lacks evidence at the target")
                elif any(not lookup.descendant_of(item.source_section_id, target_id) for item in evidence):
                    raise ValueError("Evidence falls outside the target section")
                if kind == "local" and any(item.source_section_id != target_id for item in evidence):
                    raise ValueError("Local case must use evidence from the exact target section")
                if kind == "hierarchical" and len({item.source_section_id for item in evidence}) < 2:
                    raise ValueError("Hierarchical case must cite multiple sections")
                questions.append(GoldQuestion(
                    row["question_id"], row["language"], kind, query.strip(), target_id, evidence, xref,
                ))
            except (TypeError, KeyError, ValueError) as error:
                raise ValueError(f"{dataset_path}:{line_number}: {error}") from error
    if not questions:
        raise ValueError(f"No questions in {dataset_path}")
    _validate_unique(questions)
    return questions


def _validate_unique(questions: Sequence[GoldQuestion]) -> None:
    for label, values in (
        ("question IDs", [question.question_id for question in questions]),
        ("questions", [" ".join(question.query.casefold().split()) for question in questions]),
        ("directed links", [question.xref for question in questions if question.xref is not None]),
    ):
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate {label}")


def validate_datasets(dev_path: Path, test_path: Path, corpus: dict[str, Any]) -> dict[str, list[GoldQuestion]]:
    splits = {name: load_questions(path, corpus) for name, path in (("dev", dev_path), ("test", test_path))}
    for name, questions in splits.items():
        counts = Counter(question.type for question in questions)
        distribution = tuple(counts[kind] for kind in KINDS)
        if (name == "dev" and distribution != DEV_COUNTS) or (
            name == "test" and any(count < MIN_TEST_CASES_PER_TYPE for count in distribution)
        ):
            raise ValueError(f"{name}: unexpected distribution of question types: {dict(counts)}")
    _validate_unique(splits["dev"] + splits["test"])
    return splits


def rank_metrics(rank: int | None) -> tuple[int, float]:
    if rank is None:
        return 0, 0.0
    if rank < 1:
        raise ValueError("Rank is one-based")
    return int(rank <= 5), (1 / rank if rank <= 10 else 0.0)


def covers_evidence(span: EvidenceSpan, fragments: Sequence[dict[str, Any]], text: str) -> bool:
    intervals = []
    for fragment in fragments:
        start, end = fragment["start"], fragment["end"]
        if (fragment["source_section_id"] == span.source_section_id
                and 0 <= start < end <= len(text)
                and isinstance(fragment.get("text"), str)
                and text[start:end] == fragment["text"]):
            intervals.append((start, end))
    covered_to = span.start
    for start, end in sorted(intervals):
        if start > covered_to:
            break
        covered_to = max(covered_to, end)
        if covered_to >= span.end:
            return True
    return False


def _score(question: GoldQuestion, result: dict[str, Any], corpus_text: dict[str, str]) -> dict[str, Any]:
    ids = [hit["section_id"] for hit in result["hits"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Metrics require unique ranked sections")
    full_rank = result["trace"]["ranks"].get(question.target_section_id)
    returned_rank = ids.index(question.target_section_id) + 1 if question.target_section_id in ids else None
    if returned_rank != (full_rank if full_rank is not None and full_rank <= 10 else None):
        raise ValueError(f"Search trace disagrees with returned top ten: {question.question_id}")
    hit_at_5, rr_at_10 = rank_metrics(full_rank)
    fragments = [fragment for hit in result["hits"][:5] for fragment in hit["fragments"]]
    missing = [
        {"path": span.path, "line": span.line, "source_section_id": span.source_section_id}
        for span in question.evidence
        if not covers_evidence(span, fragments, corpus_text[span.document_id])
    ]
    return {
        "rank": full_rank,
        "hit_at_5": hit_at_5,
        "rr_at_10": rr_at_10,
        "all_evidence_at_5": int(not missing) if question.type == "cross-reference" else None,
        "missing_evidence_at_5": missing,
    }


def _summarize(records: Sequence[dict[str, Any]], mode: str) -> dict[str, Any]:
    values = [record["runs"][mode]["metrics"] for record in records]
    evidence = [value["all_evidence_at_5"] for value in values if value["all_evidence_at_5"] is not None]
    return {
        "n": len(values),
        "hit_at_5": mean(value["hit_at_5"] for value in values) if values else None,
        "mrr_at_10": mean(value["rr_at_10"] for value in values) if values else None,
        "all_evidence_at_5": mean(evidence) if evidence else None,
    }


def _paired(records: Sequence[dict[str, Any]], source: str, destination: str) -> dict[str, Any]:
    before = _summarize(records, source)
    after = _summarize(records, destination)
    differences = [
        (record["runs"][source]["metrics"]["rank"], record["runs"][destination]["metrics"]["rank"])
        for record in records
    ]
    return {
        "n": len(records),
        "delta_hit_at_5": after["hit_at_5"] - before["hit_at_5"] if records else None,
        "delta_mrr_at_10": after["mrr_at_10"] - before["mrr_at_10"] if records else None,
        "moved_up": sum(new is not None and (old is None or new < old) for old, new in differences),
        "moved_down": sum(old is not None and (new is None or new > old) for old, new in differences),
        "unchanged": sum(old == new for old, new in differences),
    }


def compare_retrieval(
    view: SearchView, encode_query: Callable[[str], Any], dataset_path: Path,
) -> dict[str, Any]:
    from .lexical import FullTextIndex
    from .search import RRF_OFFSET, search_sections

    dataset_path = Path(dataset_path)
    questions = load_questions(dataset_path, view.corpus)
    full_text = FullTextIndex(view)
    texts = {document["id"]: document["text"] for document in view.corpus["documents"]}
    modes = ("dense", "full-text", "hybrid")
    records = []
    for question in questions:
        query_vector = encode_query(question.query)

        def shared_encoder(text: str) -> Any:
            if text != question.query:
                raise ValueError(f"Search changed the evaluation query: {question.question_id}")
            return query_vector

        runs = {}
        for mode, encoder, lexical, hybrid in (
            ("dense", shared_encoder, None, False),
            ("full-text", None, full_text, False),
            ("hybrid", shared_encoder, full_text, True),
        ):
            result = search_sections(
                view, encoder, question.query, k=10, trace=True, full_text=lexical, hybrid=hybrid,
            )
            metrics = _score(question, result, texts)
            runs[mode] = {
                "metrics": {key: metrics[key] for key in ("rank", "hit_at_5", "rr_at_10", "all_evidence_at_5")},
                "top_10": [hit["section_id"] for hit in result["hits"]],
            }
        records.append({
            "question_id": question.question_id,
            "type": question.type,
            "query": question.query,
            "target_section_id": question.target_section_id,
            "runs": runs,
        })

    groups = {"all": records, **{
        kind: [record for record in records if record["type"] == kind] for kind in KINDS
    }}
    return {
        "dataset": dataset_path.name,
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "snapshot_id": view.snapshot_id,
        "corpus_manifest_sha256": view.corpus["manifest_sha256"],
        "matrix_id": view.matrix_id,
        "mode": view.mode,
        "rrf_offset": RRF_OFFSET,
        "corpus_size": {"documents": len(texts), "sections": len(view.sections), "chunks": len(view.chunks)},
        "metrics": {
            group: {mode: _summarize(group_records, mode) for mode in modes}
            for group, group_records in groups.items()
        },
        "queries": records,
    }


def ndcg_at_10(rank: int | None) -> float:
    if rank is None:
        return 0.0
    if rank < 1:
        raise ValueError("Rank is one-based")
    return 1 / log2(rank + 1) if rank <= 10 else 0.0


def compare_reranking(
    view: SearchView, encode_query: Callable[[str], Any],
    rerank: Callable[[str, list[SectionHit]], list[float]], dataset_path: Path,
) -> dict[str, Any]:
    from .lexical import FullTextIndex
    from .search import RERANK_CANDIDATES, RRF_OFFSET, search_sections

    dataset_path = Path(dataset_path)
    dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    questions = load_questions(dataset_path, view.corpus)
    full_text = FullTextIndex(view)
    modes = ("dense", "full-text", "hybrid")
    rows = []
    for question in questions:
        query_vector = encode_query(question.query)

        def shared_encoder(text: str) -> Any:
            if text != question.query:
                raise ValueError(f"Search changed the evaluation query: {question.question_id}")
            return query_vector

        runs = {}
        for mode, encoder, lexical, hybrid in (
            ("dense", shared_encoder, None, False),
            ("full-text", None, full_text, False),
            ("hybrid", shared_encoder, full_text, True),
        ):
            result = search_sections(
                view, encoder, question.query, k=10, trace=True,
                full_text=lexical, hybrid=hybrid, rerank=rerank,
            )
            before = result["trace"]["retrieval_candidates"]
            after = [hit["section_id"] for hit in result["hits"]]
            candidate_ids = set(before)
            if (len(before) != len(candidate_ids) or len(before) > RERANK_CANDIDATES
                    or len(after) != min(10, len(before)) or len(after) != len(set(after))
                    or not set(after) <= candidate_ids):
                raise ValueError(f"Invalid reranking candidate pool: {question.question_id}, {mode}")

            target = question.target_section_id
            rank_before = before.index(target) + 1 if target in candidate_ids else None
            rank_after = after.index(target) + 1 if target in after else None
            runs[mode] = {
                "retrieval_candidates": before,
                "top_10": after,
                "rank_before": rank_before,
                "rank_after": rank_after,
                "candidate_count": len(before),
                "recall_at_100": int(rank_before is not None),
                "ndcg_at_10_before": ndcg_at_10(rank_before),
                "ndcg_at_10_after": ndcg_at_10(rank_after),
            }

        rows.append({
            "question_id": question.question_id,
            "type": question.type,
            "query": question.query,
            "target_section_id": question.target_section_id,
            "runs": runs,
        })

    if hashlib.sha256(dataset_path.read_bytes()).hexdigest() != dataset_sha256:
        raise ValueError(f"Question dataset changed during evaluation: {dataset_path}")
    groups = {"all": rows, **{kind: [row for row in rows if row["type"] == kind] for kind in KINDS}}
    columns = {
        "recall_at_100": "recall_at_100",
        "ndcg_at_10_before": "ndcg_at_10_before",
        "ndcg_at_10_after": "ndcg_at_10_after",
        "mean_candidates": "candidate_count",
    }
    return {
        "dataset": dataset_path.name,
        "dataset_sha256": dataset_sha256,
        "snapshot_id": view.snapshot_id,
        "corpus_manifest_sha256": view.corpus["manifest_sha256"],
        "matrix_id": view.matrix_id,
        "mode": view.mode,
        "rrf_offset": RRF_OFFSET,
        "candidate_limit": RERANK_CANDIDATES,
        "corpus_size": {"documents": len(view.documents), "sections": len(view.sections), "chunks": len(view.chunks)},
        "metrics": {
            group: {
                mode: {
                    "n": len(group_rows),
                    **{
                        metric: mean(row["runs"][mode][key] for row in group_rows) if group_rows else None
                        for metric, key in columns.items()
                    },
                }
                for mode in modes
            }
            for group, group_rows in groups.items()
        },
        "queries": rows,
    }


def run_evaluation(
    views: dict[str, SearchView],
    encode_query: Callable[[str], Any],
    dataset_path: Path,
    output_dir: Path,
    *,
    questions: Sequence[GoldQuestion] | None = None,
    index_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from .search import search_sections

    if any(views[mode].mode != mode for mode in MODES):
        raise ValueError("Evaluation views must match the three named policies")
    if len({views[mode].snapshot_id for mode in MODES}) != 1:
        raise ValueError("All evaluation policies must use one snapshot")
    baseline, structure, control = (views[mode] for mode in MODES)
    if structure.matrix_id != control.matrix_id:
        raise ValueError("The diagnostic control must use the structural matrix")
    dataset_path = Path(dataset_path)
    if questions is None:
        questions = load_questions(dataset_path, baseline.corpus)
    if index_manifest is not None and index_manifest["snapshot_id"] != baseline.snapshot_id:
        raise ValueError("Report settings are from a different snapshot")

    texts = {document["id"]: document["text"] for document in baseline.corpus["documents"]}
    baseline_sections = {chunk["section_id"] for chunk in baseline.chunks}
    records = []
    for question in questions:
        query_vector = encode_query(question.query)

        def shared_encoder(text: str) -> Any:
            if text != question.query:
                raise ValueError(f"Search changed the evaluation query: {question.question_id}")
            return query_vector

        runs = {}
        for mode in MODES:
            result = search_sections(views[mode], shared_encoder, question.query, k=10, trace=True)
            runs[mode] = {**result, "metrics": _score(question, result, texts)}
        for key in ("matrix_id", "candidates", "direct_scores"):
            if runs["structure"]["trace"][key] != runs["section_direct"]["trace"][key]:
                raise ValueError(f"B/C disagree before the tree bonus for {question.question_id}: {key}")
        records.append({
            **asdict(question),
            "baseline_reachable": question.target_section_id in baseline_sections,
            "runs": runs,
        })

    groups = {"all": records, **{
        kind: [record for record in records if record["type"] == kind] for kind in KINDS
    }}
    strata = {
        label: [record for record in records if record["baseline_reachable"] == reachable]
        for label, reachable in (("reachable", True), ("unreachable", False))
    }
    comparisons = (("baseline", "structure"), ("baseline", "section_direct"), ("section_direct", "structure"))
    summary = {
        "dataset": dataset_path.name,
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "snapshot_id": baseline.snapshot_id,
        "corpus_manifest_sha256": baseline.corpus["manifest_sha256"],
        "corpus_size": {
            "documents": len(texts),
            "sections": len(baseline.sections),
            "canonical_characters": sum(map(len, texts.values())),
        },
        "matrix_ids": {mode: views[mode].matrix_id for mode in MODES},
        "metrics": {
            group: {mode: _summarize(group_records, mode) for mode in MODES}
            for group, group_records in groups.items()
        },
        "paired": {
            label: {
                f"{before}->{after}": _paired(group_records, before, after)
                for before, after in comparisons
            }
            for label, group_records in {"all": records, **strata}.items()
        },
    }
    if index_manifest is not None:
        summary["settings"] = {key: index_manifest[key] for key in ("encoder", "window", "overlap")}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    traces_path = output_dir / "traces.jsonl"
    with traces_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    report_path = output_dir / "report.md"
    report_path.write_text(_report(summary, records), encoding="utf-8")
    summary["report_files_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (traces_path, report_path)
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return summary


def _display(value: float | int | None) -> str:
    return "—" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)


def _report(summary: dict[str, Any], records: Sequence[dict[str, Any]]) -> str:
    size = summary["corpus_size"]
    lines = [
        "# Оценка поиска L6", "",
        f"Набор `{summary['dataset']}`, SHA-256 `{summary['dataset_sha256']}`.",
        f"Снимок `{summary['snapshot_id']}`, манифест корпуса `{summary['corpus_manifest_sha256']}`.",
        f"Объём канонического корпуса — {size['documents']} документов, "
        f"{size['sections']} раздела и {size['canonical_characters']} символа.",
        "Матрицы и полные результаты — в [metrics.json](metrics.json) и [traces.jsonl](traces.jsonl).",
        "", "## Итоговые метрики", "",
        "| Тип | Режим | n | Hit@5 | MRR@10 | AllEvidence@5 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    if "settings" in summary:
        settings = summary["settings"]
        model = settings["encoder"]
        lines[4:4] = [
            f"Модель {model['model_id']}, ревизия {model['model_revision']}. "
            f"Окна {settings['window']} токенов, перекрытие {settings['overlap']}.",
        ]
    for group, modes in summary["metrics"].items():
        for mode, metrics in modes.items():
            cells = [metrics[key] for key in ("n", "hit_at_5", "mrr_at_10", "all_evidence_at_5")]
            lines.append(f"| {group} | {mode} | " + " | ".join(map(_display, cells)) + " |")

    lines += [
        "", "## Парные изменения", "",
        "A→B меняет нарезку и агрегацию. A→C меняет нарезку и назначение окон при прямом ранге.",
        "C→B проверяет дерево на тех же чанках, векторе вопроса и прямых оценках.",
        "Строки о достижимости показывают влияние назначения окна в baseline.",
        "", "| Группа | Сравнение | n | Δ Hit@5 | Δ MRR@10 | Выше | Ниже | Без изменения |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, pairs in summary["paired"].items():
        for comparison, metrics in pairs.items():
            cells = [metrics[key] for key in (
                "n", "delta_hit_at_5", "delta_mrr_at_10", "moved_up", "moved_down", "unchanged",
            )]
            lines.append(f"| {group} | {comparison} | " + " | ".join(map(_display, cells)) + " |")

    lines += ["", "## Разборы запросов", ""]
    tree_gain = next((record for record in records if (
        record["runs"]["structure"]["metrics"]["rr_at_10"]
        > record["runs"]["section_direct"]["metrics"]["rr_at_10"]
    )), None)
    all_miss = next((record for record in records if all(
        not run["metrics"]["rr_at_10"] for run in record["runs"].values()
    )), None)
    cross_gap = next((record for record in records if (
        record["type"] == "cross-reference"
        and any(run["metrics"]["hit_at_5"] and not run["metrics"]["all_evidence_at_5"]
                for run in record["runs"].values())
    )), None)
    cases = {}
    for case in (tree_gain, all_miss, cross_gap, *records):
        if case is not None and case["question_id"] not in cases:
            cases[case["question_id"]] = case
        if len(cases) == 3:
            break

    for question_id, record in cases.items():
        target = record["target_section_id"]
        lines += [
            f"### {question_id}", "", record["query"], "",
            f"Цель `{target}`. Достижима в baseline — {'да' if record['baseline_reachable'] else 'нет'}.",
            "",
        ]
        for mode, run in record["runs"].items():
            trace, metrics = run["trace"], run["metrics"]
            candidate = max(
                (item for item in trace["candidates"] if item["section_id"] == target),
                key=lambda item: item["score"], default=None,
            )
            best = run["hits"][0] if run["hits"] else None
            first_source = best["fragments"][0]["source_ref"] if best and best["fragments"] else None
            first = f"первый раздел `{best['section_id']}`" if best else "пустая выдача"
            if first_source is not None:
                link = first_source.get("url")
                coordinates = f"{first_source['path']}:{first_source['line_start']}"
                first += f", [фрагмент]({link})" if link else f", фрагмент `{coordinates}`"
            chunk = f"`{candidate['chunk_id']}` ({candidate['cosine']:.4f})" if candidate else "—"
            direct = _display(trace["direct_scores"].get(target))
            bonus = _display(trace["tree_scores"].get(target))
            branch = trace["branches"].get(target, "—")
            missing = ", ".join(f"`{item['path']}:{item['line']}`" for item in metrics["missing_evidence_at_5"])
            lines.append(
                f"- **{mode}** · ранг {_display(metrics['rank'])}, лучший чанк цели {chunk}, "
                f"прямая оценка {direct}, оценка по дереву {bonus}, выбранная ветвь {branch}, {first}."
            )
            if missing:
                lines.append(f"  В первых пяти результатах отсутствуют требуемые диапазоны {missing}.")
        lines.append("")
    lines.append("Выводы ограничены версиями корпуса и модели в этом снимке и размеченными вопросами.")
    return "\n".join(lines) + "\n"
