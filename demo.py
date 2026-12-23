from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "rag-l6-mcp"
INDEX = PROJECT / "artifacts/index"
TEST = PROJECT / "eval/test.jsonl"

sys.path.insert(0, str(PROJECT))

from rag_lab.evaluation import KINDS, MODES, _score, _summarize, load_questions
from rag_lab.search import rank_chunk_scores


LABELS = {
    "baseline": "Baseline",
    "structure": "Structure-aware",
    "section_direct": "Section direct",
}


def _read_checked(path: Path, expected_hash: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"Контрольная сумма не совпала: {path.name}")
    return data


def _matrix(path: Path, meta: dict, dimensions: int) -> tuple:
    data = _read_checked(path, meta["vectors_sha256"])
    if data[:8] != b"\x93NUMPY\x01\x00":
        raise ValueError("Ожидается матрица NPY 1.0")
    offset = 10 + int.from_bytes(data[8:10], "little")
    header = ast.literal_eval(data[10:offset].decode("ascii"))
    if header != {"descr": "<f4", "fortran_order": False, "shape": (meta["rows"], dimensions)}:
        raise ValueError("Формат матрицы не совпал с манифестом")
    vectors = tuple(struct.iter_unpack(f"<{dimensions}f", data[offset:]))
    if len(vectors) != meta["rows"]:
        raise ValueError("Число векторов не совпало с манифестом")
    return vectors


def _load():
    manifest = json.loads((INDEX / "manifest.json").read_bytes())
    snapshot_id = manifest.pop("snapshot_id")
    canonical = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if sha256(canonical.encode()).hexdigest() != snapshot_id:
        raise ValueError("Некорректный ID снимка")
    corpus = json.loads(_read_checked(INDEX / "corpus.json", manifest["corpus_sha256"]))
    bundle = json.loads((ROOT / "demo_queries.json").read_bytes())
    if bundle["encoder"] != manifest["encoder"] or bundle["snapshot_id"] != snapshot_id:
        raise ValueError("Векторы вопросов относятся к другому индексу")
    _read_checked(TEST, bundle["test_sha256"])
    questions = load_questions(TEST, corpus)
    vectors = bundle["vectors"]
    dimensions = manifest["encoder"]["dimensions"]
    if set(vectors) != {question.question_id for question in questions} or any(
        len(vector) != dimensions or not all(map(isfinite, vector)) for vector in vectors.values()
    ):
        raise ValueError("Набор векторов вопросов неполный или некорректный")

    documents = {doc["id"]: doc for doc in corpus["documents"]}
    sections = {section["id"]: section for section in corpus["sections"]}
    children = defaultdict(list)
    for section in sections.values():
        if section["parent_id"] is not None:
            children[section["parent_id"]].append(section["id"])
    matrices = {}
    for name in ("flat", "section"):
        meta = manifest["matrices"][name]
        data = _read_checked(INDEX / name / "chunks.jsonl", meta["chunks_sha256"])
        chunks = tuple(map(json.loads, data.splitlines()))
        if len(chunks) != meta["rows"]:
            raise ValueError("Число чанков не совпало с манифестом")
        matrices[name] = {
            "chunks": chunks,
            "vectors": _matrix(INDEX / name / "vectors.npy", meta, dimensions),
            "matrix_id": meta["matrix_id"],
        }
    views = {
        mode: SimpleNamespace(
            snapshot_id=snapshot_id, mode=mode, corpus=corpus,
            documents=documents, sections=sections, children=children,
            **matrices["flat" if mode == "baseline" else "section"],
        )
        for mode in MODES
    }
    return manifest, questions, vectors, views


def _run(questions, vectors, views):
    texts = {name: doc["text"] for name, doc in views["baseline"].documents.items()}
    records = []
    for question in questions:
        vector = vectors[question.question_id]
        runs = {}
        for mode, view in views.items():
            cosines = (
                max(-1.0, min(1.0, fsum(a * b for a, b in zip(row, vector, strict=True))))
                for row in view.vectors
            )
            result = rank_chunk_scores(
                view, zip(view.chunks, cosines, strict=True), question.query, k=10, dense=True, trace=True,
            )
            runs[mode] = {"metrics": _score(question, result, texts), "hits": result["hits"][:5]}
        records.append({"question": question, "runs": runs})
    return records


def _report(records):
    groups = {"Все": records, **{
        kind: [record for record in records if record["question"].type == kind] for kind in KINDS
    }}
    print(f"\n{'Группа':<17} {'n':>3}   Режим                 Hit@5   MRR@10")
    for name, group in groups.items():
        for mode in MODES:
            metrics = _summarize(group, mode)
            print(f"{name:<17} {metrics['n']:>3}   {LABELS[mode]:<20}"
                  f" {metrics['hit_at_5']:>6.1%}   {metrics['mrr_at_10']:.4f}")
    print("\nПодробности: python3 demo.py --question test-09")


def _show_question(record):
    question = record["question"]
    print(f"\n{question.question_id}  {question.query}")
    print(f"Эталон: {question.target_section_id}")
    for mode, run in record["runs"].items():
        rank = run["metrics"]["rank"]
        print(f"\n{LABELS[mode]}  ранг эталона: {rank if rank is not None else 'нет в индексе'}")
        for number, hit in enumerate(run["hits"], 1):
            print(f"  {number}. {' / '.join(hit['title_path'])}")
            if hit["fragments"]:
                source = hit["fragments"][0]["source_ref"]
                print(f"     {source['path']}:{source['line_start']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Офлайн-оценка HW1 на готовых E5-векторах")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="показать ранг эталона по каждому вопросу")
    mode.add_argument("--question", help="показать топ-5 для одного тестового вопроса, например test-09")
    args = parser.parse_args()
    try:
        manifest, questions, vectors, views = _load()
        if args.question:
            questions = [question for question in questions if question.question_id == args.question]
            if not questions:
                raise ValueError(f"Нет тестового вопроса с ID {args.question}")
        records = _run(questions, vectors, views)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Демо: {error}\n")

    scope = questions[0].question_id if args.question else f"{len(questions)} вопросов"
    print(f"HW1 · {scope} · {manifest['encoder']['model_id']}")
    print("Косинусы и ранги считаются заново. Векторы вопросов и чанков подготовлены заранее.")
    if args.question:
        _show_question(records[0])
        return
    _report(records)
    if args.all:
        print("\nМесто эталона в выдаче\nID          Baseline  Structure-aware  Section direct")
        for record in records:
            ranks = [str(record["runs"][mode]["metrics"]["rank"] or "—") for mode in MODES]
            print(f"{record['question'].question_id:<12}{ranks[0]:<10}{ranks[1]:<17}{ranks[2]}")


if __name__ == "__main__":
    main()
