"""Compare evidence coverage with and without post-ranking context."""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from .cli import write_json
from .evaluation import EvidenceSpan, GoldQuestion, covers_evidence, load_questions
from .index import load_index
from .search import search_sections

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

    from .contracts import SearchView


def _validate_extra(view: SearchView, ranked_fragments: list[dict], extras: list[dict]) -> None:
    kinds = [fragment["context_kind"] for fragment in extras]
    if (any(kind not in ("preceding_prose", "incoming_link") for kind in kinds)
            or kinds.count("preceding_prose") > 2 or kinds.count("incoming_link") > 1
            or sum(len(fragment["text"]) for fragment in extras) > 1600):
        raise ValueError("Additional evidence exceeds the block or character budget")
    seen: set[tuple[str, int, int]] = set()
    for fragment in extras:
        section_id = fragment["source_section_id"]
        section = view.sections[section_id]
        doc = view.documents[section["document_id"]]
        start, end = fragment["start"], fragment["end"]
        source = fragment["source_ref"]
        block = next(
            (item for item in section["blocks"] if (item["start"], item["end"]) == (start, end)), None
        )
        if block is None or doc["text"][start:end] != fragment["text"] or not fragment["text"].strip():
            raise ValueError(f"Additional evidence is not a full canonical block: {section_id}:{start}")
        first, last = block["line_start"], block["line_end"]
        page = block.get("page")
        if (source["path"], source["line_start"], source["line_end"], source.get("page")) != (
            doc["path"], first, last, page,
        ):
            raise ValueError(f"Additional evidence has incorrect source coordinates: {section_id}:{start}")
        if page is not None:
            anchor = f"page={page}"
        else:
            anchor = f"L{first}" if first == last else f"L{first}-L{last}"
        expected_url = f"{doc['url'].split('#', 1)[0]}#{anchor}" if doc["url"] else None
        if source.get("url") != expected_url or source.get("references", []) != doc["references"]:
            raise ValueError(f"Additional evidence has incorrect provenance: {section_id}:{start}")
        if fragment["context_kind"] == "incoming_link":
            target, line = fragment["target_section_id"], fragment["link_line"]
            if target not in view.sections or not first <= line <= last or not any(
                link["source_section_id"] == section_id and link["target_section_id"] == target
                and link["line"] == line and link.get("kind") in (None, "link")
                for link in view.corpus["links"]
            ):
                raise ValueError(f"Additional evidence has no canonical link: {section_id}:{line}")
        key = (section_id, start, end)
        span = EvidenceSpan(section_id, doc["id"], start, end, doc["path"], first, fragment["text"])
        if key in seen or covers_evidence(span, ranked_fragments, doc["text"]):
            raise ValueError(f"Additional evidence repeats a fully covered block: {section_id}:{start}")
        seen.add(key)


def measure(
    view: SearchView, question: GoldQuestion, encode_query: Callable[[str], np.ndarray]
) -> dict:
    vector = encode_query(question.query)
    vector.setflags(write=False)

    def shared_encoder(query: str) -> np.ndarray:
        if query != question.query:
            raise ValueError(f"Search changed the query: {question.question_id}")
        return vector

    before = search_sections(view, shared_encoder, question.query, k=5, trace=True)
    after = search_sections(view, shared_encoder, question.query, k=5, trace=True, extra_context=True)
    for key in ("snapshot_id", "mode", "hits"):
        if before[key] != after[key]:
            raise ValueError(f"Context changed ranked output ({key}): {question.question_id}")
    for key in ("matrix_id", "candidates", "direct_scores", "tree_scores", "branches", "ranks"):
        if before["trace"][key] != after["trace"][key]:
            raise ValueError(f"Context changed retrieval state ({key}): {question.question_id}")

    ranked_fragments = [fragment for hit in before["hits"] for fragment in hit["fragments"]]
    extras = after.get("additional_evidence", [])
    _validate_extra(view, ranked_fragments, extras)
    missing_before, missing_after, gained = [], [], []
    for span in question.evidence:
        text = view.documents[span.document_id]["text"]
        if not covers_evidence(span, ranked_fragments, text):
            missing_before.append(span)
            if covers_evidence(span, ranked_fragments + extras, text):
                gained.append(span)
            else:
                missing_after.append(span)
    blocks = [
        {
            **fragment,
            "characters": len(fragment["text"]),
            "added_evidence": [
                {"path": span.path, "line": span.line}
                for span in gained
                if fragment["source_section_id"] == span.source_section_id
                and fragment["start"] <= span.start < span.end <= fragment["end"]
            ],
        }
        for fragment in extras
    ]
    trace = before["trace"]
    target_candidates = [c for c in trace["candidates"] if c["section_id"] == question.target_section_id]
    return {
        "question_id": question.question_id,
        "type": question.type,
        "query": question.query,
        "target_section_id": question.target_section_id,
        "query_vector_sha256": hashlib.sha256(vector.tobytes()).hexdigest(),
        "target_rank": trace["ranks"].get(question.target_section_id),
        "target_best_chunk": max(target_candidates, key=lambda item: item["score"])["chunk_id"]
        if target_candidates else None,
        "xref_source_rank": trace["ranks"].get(question.xref[0]) if question.xref else None,
        "ordered_hits": [{"section_id": hit["section_id"], "score": hit["score"]} for hit in before["hits"]],
        "required_evidence_count": len(question.evidence),
        "missing_before": [asdict(span) for span in missing_before],
        "missing_after": [asdict(span) for span in missing_after],
        "additional_blocks": blocks,
        "additional_characters": sum(block["characters"] for block in blocks),
        "additional_blocks_without_new_gold": sum(not block["added_evidence"] for block in blocks),
    }


def _missing_refs(spans: list[dict]) -> str:
    return ", ".join(f"`{span['path']}:{span['line']}`" for span in spans) or "—"


def report(summary: dict) -> str:
    rows = summary["cases"]
    lines = [
        "# Проверка дополнительных свидетельств", "",
        f"Снимок `{summary['snapshot_id']}`, структурная матрица `{summary['matrix_id']}`.",
        "Для каждого вопроса использован один вектор. Проверены одинаковые кандидаты, ранги, "
        "баллы и фрагменты ранжированного top-5. Дополнительные блоки проверены по исходным координатам.",
        "",
        f"Полный набор свидетельств до сборки контекста — {summary['complete_before']}/{len(rows)}, "
        f"после — {summary['complete_after']}/{len(rows)}.", "",
        "| Вопрос | Ранг цели | Свидетельства до | После | Новые блоки | Символов | Блоки без новых эталонных строк |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        count = row["required_evidence_count"]
        cells = [
            row["question_id"], row["target_rank"] or "—",
            f"{count - len(row['missing_before'])}/{count}", f"{count - len(row['missing_after'])}/{count}",
            len(row["additional_blocks"]), row["additional_characters"],
            row["additional_blocks_without_new_gold"],
        ]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines.extend(["", "## Разборы", ""])
    for row in rows:
        lines.extend([f"### {row['question_id']}", "", row["query"], ""])
        if row["question_id"] == "dev-05":
            lines.extend([
                f"Целевой раздел найден на месте {row['target_rank']}. Его лучший чанк "
                f"`{row['target_best_chunk']}` захватывает код с условием пропуска устаревшей пары. "
                "Объясняющий абзац L89–96 расположен перед этим кодом. "
                f"Исходная статья с перекрёстной ссылкой занимает место {row['xref_source_rank']}, "
                "поэтому её ссылка не попадает в ранжированный top-5.", "",
            ])
        lines.extend([
            f"До дополнения отсутствовали {_missing_refs(row['missing_before'])}.",
            f"После дополнения отсутствуют {_missing_refs(row['missing_after'])}.", "",
        ])
        for block in row["additional_blocks"]:
            source = block["source_ref"]
            first, last = source["line_start"], source["line_end"]
            if "page" in source:
                location = f"стр. {source['page']}"
            else:
                location = first if first == last else f"{first}–{last}"
            label = f"{source['path']}:{location}"
            citation = f"[{label}]({source['url']})" if source.get("url") else f"`{label}`"
            if block["added_evidence"]:
                effect = "Восстановлены " + _missing_refs(block["added_evidence"]) + "."
            else:
                effect = "Блок без нового эталонного свидетельства."
            kind = "Входящая ссылка" if block["context_kind"] == "incoming_link" else "Абзац перед кодом"
            lines.append(f"- {kind}, {block['characters']} символов. {effect} {citation}")
        if row["additional_blocks"]:
            lines.append("")
    lines.append(
        "В пилоте два известных вопроса и три новых вопроса по реальным ссылкам. "
        "Блок без нового эталонного свидетельства учитывается как дополнительный объём. "
        "Его общая релевантность этой проверкой не оценивалась."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default="artifacts/index")
    parser.add_argument("--dev", type=Path, default="eval/dev.jsonl")
    parser.add_argument("--checks", type=Path, default="eval/context_checks.jsonl")
    parser.add_argument("--out", type=Path, default="results/context")
    args = parser.parse_args()

    from .embeddings import E5Encoder

    try:
        encoder = E5Encoder()
        view = load_index(args.index, "structure", encoder.identity)
        dev = {question.question_id: question for question in load_questions(args.dev, view.corpus)}
        questions = [dev["dev-05"], dev["dev-01"], *load_questions(args.checks, view.corpus)]
        if len({question.question_id for question in questions}) != len(questions):
            raise ValueError("Duplicate diagnostic question ID")
        rows = [measure(view, question, encoder.encode_query) for question in questions]
        summary = {
            "snapshot_id": view.snapshot_id,
            "matrix_id": view.matrix_id,
            "complete_before": sum(not row["missing_before"] for row in rows),
            "complete_after": sum(not row["missing_after"] for row in rows),
            "cases": rows,
        }
        write_json(args.out / "metrics.json", summary)
        (args.out / "report.md").write_text(report(summary), encoding="utf-8")
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"context_eval: {error}\n")


if __name__ == "__main__":
    main()
