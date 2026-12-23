"""Evaluate the existing Codex/MCP answer path on frozen gold questions."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

from .cli import write_json
from .gui_answer import AnswerError, _NO_EVIDENCE, answer_query
from .index import load_index
from .mcp_check import _all_fragments


def _load_cases(paths: list[Path]) -> tuple[list[dict], dict[str, str]]:
    cases, digests = [], {}
    for path in paths:
        raw = path.read_bytes()
        digests[str(path)] = hashlib.sha256(raw).hexdigest()
        for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
                if not all(isinstance(case[key], str) and case[key].strip() for key in ("id", "query", "reason")):
                    raise ValueError("Expected a nonempty id, query and annotation")
                if type(case["answerable"]) is not bool:
                    raise ValueError("answerable must be a boolean")
                for key in ("expected_facts", "gold_sources"):
                    values = case[key]
                    if (not isinstance(values, list) or not all(isinstance(value, str) and value.strip()
                                                                 for value in values)
                            or bool(values) != case["answerable"]):
                        raise ValueError(f"{key} must be a nonempty string list only for answerable questions")
                case["query"] = case["query"].strip()
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            cases.append(case)
    if {case["answerable"] for case in cases} != {False, True}:
        raise ValueError("Expected both answerable and unanswerable cases")
    for key in ("id", "query"):
        if len({case[key] for case in cases}) != len(cases):
            raise ValueError(f"Duplicate answer evaluation {key}")
    return cases, digests


def _generate(args: argparse.Namespace, snapshot_id: str, case: dict) -> dict:
    started = perf_counter()
    try:
        response = answer_query(
            args.index, args.hf_home, query=case["query"], mode="structure",
            k=5, extra_context=True, model=args.model, retrieval=args.retrieval, rerank=args.rerank,
        )
        if response["retrieval"]["snapshot_id"] != snapshot_id:
            raise ValueError("Answer used a different snapshot")
        status = "refusal" if response["answer"] == _NO_EVIDENCE and not response["citations"] else "answer"
        row = {"case": case, "status": status, **response}
    except AnswerError as exc:
        row = {"case": case, "status": "error", "error": str(exc)}
    row["elapsed_ms"] = round((perf_counter() - started) * 1000)
    print(f"{case['id']}: {row['status']}", file=sys.stderr, flush=True)
    return row


def _judge_input(row: dict) -> dict:
    citations = set(row["citations"])
    fragments = dict.fromkeys(
        (fragment["source_ref"]["url"], fragment["source_section_id"], fragment["text"])
        for fragment in _all_fragments(row["retrieval"])
        if fragment["source_ref"].get("url") in citations
    )
    case = row["case"]
    return {
        "id": case["id"], "query": case["query"], "answerable": case["answerable"],
        "expected_facts": case["expected_facts"], "answer": row["answer"],
        "cited_fragments": [
            {"url": url, "source_section_id": section, "text": text}
            for url, section, text in fragments
        ],
    }


def _verified_claims(case: dict, claims: list[dict]) -> list[dict]:
    cited = {}
    for fragment in case["cited_fragments"]:
        cited.setdefault(fragment["url"], []).append(" ".join(fragment["text"].split()))
    checked = []
    for claim in claims:
        quote = " ".join((claim["quote"] or "").split())
        has_quote = bool(quote) and any(quote in text for text in cited.get(claim["url"], ()))
        checked.append({**claim, "verified_support": claim["supported"] and has_quote})
    return checked


def _ratio(numerator: int, denominator: int) -> dict:
    return {"count": numerator, "total": denominator, "rate": numerator / denominator if denominator else None}


def score_answers(rows: list[dict], reviews: list[dict]) -> dict:
    by_id = {review["id"]: review for review in reviews}
    expected = {row["case"]["id"] for row in rows if row["status"] == "answer"}
    if set(by_id) != expected or len(by_id) != len(reviews):
        raise ValueError("Judge must review each generated answer exactly once")

    findings = []
    for row in rows:
        case = row["case"]
        review = by_id.get(case["id"])
        finding = {"id": case["id"], "answerable": case["answerable"], "status": row["status"]}
        if review is not None:
            claims = _verified_claims(_judge_input(row), review["claims"])
            finding.update(
                correct=case["answerable"] and review["correct"],
                reason=review["reason"], claims=claims,
                fully_supported=bool(claims) and all(claim["verified_support"] for claim in claims),
            )
        findings.append(finding)

    positives = [row for row in findings if row["answerable"]]
    negatives = [row for row in findings if not row["answerable"]]
    answered = [row for row in findings if row["status"] == "answer"]
    claims = [claim for row in answered for claim in row["claims"]]
    return {
        "metrics": {
            "answer_accuracy": _ratio(sum(row.get("correct", False) for row in positives), len(positives)),
            "fully_supported_answers": _ratio(sum(row["fully_supported"] for row in answered), len(answered)),
            "supported_claims": _ratio(sum(claim["verified_support"] for claim in claims), len(claims)),
            "correct_refusals": _ratio(sum(row["status"] == "refusal" for row in negatives), len(negatives)),
            "false_refusals": _ratio(sum(row["status"] == "refusal" for row in positives), len(positives)),
            "execution_errors": _ratio(sum(row["status"] == "error" for row in findings), len(findings)),
        },
        "cases": findings,
    }


def run(args: argparse.Namespace) -> dict:
    from .answer_judge import RUBRIC_SHA256, judge_answers

    cases, digests = _load_cases(args.datasets)
    view = load_index(args.index, "structure", role="user")
    available = {doc.get("url") for doc in view.documents.values() if doc.get("url")}
    for case in cases:
        for url in case["gold_sources"]:
            if url.split("#", 1)[0] not in available:
                raise ValueError(f"{case['id']} references a source outside the public snapshot: {url}")

    config = {
        "dataset_sha256": digests, "snapshot_id": view.snapshot_id, "matrix_id": view.matrix_id,
        "role": "user", "mode": "structure", "retrieval": args.retrieval, "k": 5, "extra_context": True,
        "answer_model": args.model,
    }
    if args.rerank:
        config["rerank"] = True
    saved = args.out / "responses.json"
    generated_digests = digests
    if args.regrade and not saved.is_file():
        raise ValueError("--regrade requires saved responses")
    if saved.is_file():
        previous = json.loads(saved.read_text(encoding="utf-8"))
        rows = previous["responses"]
        original_cases = [row["case"] for row in rows]
        if args.regrade:
            generated_digests = previous["config"]["dataset_sha256"]
            original_config = {**previous["config"], "dataset_sha256": digests}
            original_questions = [(case["id"], case["query"]) for case in original_cases]
            current_questions = [(case["id"], case["query"]) for case in cases]
            if original_config != config or original_questions != current_questions:
                raise ValueError("Regrading requires the same questions and generation configuration")
            rows = [{**row, "case": case} for row, case in zip(rows, cases, strict=True)]
        elif previous["config"] != config or original_cases != cases:
            raise ValueError("Saved answers differ from this evaluation configuration. Use a new --out directory.")
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            rows = list(pool.map(lambda case: _generate(args, view.snapshot_id, case), cases))
        write_json(saved, {"config": config, "responses": rows})

    judge_inputs = [_judge_input(row) for row in rows if row["status"] == "answer"]
    reviews = []
    for start in range(0, len(judge_inputs), 4):
        reviews.extend(judge_answers(judge_inputs[start:start + 4], model=args.judge_model))
    report_config = {**config, "judge_model": args.judge_model, "judge_rubric_sha256": RUBRIC_SHA256}
    if generated_digests != digests:
        report_config["generated_dataset_sha256"] = generated_digests
    report = {"config": report_config, **score_answers(rows, reviews)}
    write_json(args.out / "report.json", report)
    return report["metrics"]


def main() -> None:
    from .answer_judge import JudgeError

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("artifacts/study-index"))
    parser.add_argument("--hf-home", type=Path, default=Path("artifacts/hf"))
    parser.add_argument("--datasets", type=Path, nargs="+", default=[Path("eval/answerable.jsonl"), Path("eval/unanswerable.jsonl")])
    parser.add_argument("--out", type=Path, default=Path("results/answer-eval"))
    parser.add_argument("--regrade", action="store_true", help="reuse saved answers after rubric-only edits")
    parser.add_argument("--retrieval", choices=("dense", "full-text", "hybrid"), default="dense")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--model", default="gpt-6-sol")
    parser.add_argument("--judge-model", default="gpt-6-sol")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    try:
        metrics = run(args)
    except (OSError, ValueError, JudgeError) as exc:
        parser.exit(1, f"answer-eval: {exc}\n")
    print(json.dumps({"report": str(args.out / "report.json"), "metrics": metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
