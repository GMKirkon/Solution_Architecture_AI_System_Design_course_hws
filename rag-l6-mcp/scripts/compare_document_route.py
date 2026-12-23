"""Compare Codex retrieval strategies on a frozen set of questions."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from time import perf_counter

from rag_lab.answer_eval import _judge_input, _load_cases, _ratio, score_answers
from rag_lab.answer_judge import RUBRIC_SHA256, JudgeError, judge_answers
from rag_lab.cli import write_json
from rag_lab.gui_answer import AnswerError, _NO_EVIDENCE, answer_query
from rag_lab.index import load_index
from rag_lab.mcp_check import _all_fragments


def _generate(args: argparse.Namespace, settings: dict, case: dict, strategy: str) -> dict:
    budget = settings["budgets"][strategy]
    uses_rst = strategy in ("rst", "hybrid_rst")
    started = perf_counter()
    try:
        response = answer_query(
            args.index, args.hf_home, query=case["query"], mode=settings["mode"], k=settings["k"],
            extra_context=settings["extra_context"], model=args.model, retrieval=args.retrieval,
            route_budget=budget, **({"reasoning_effort": args.answer_effort} if args.answer_effort else {}),
            **({"rst": True} if uses_rst else {}),
            **({"hybrid_rst": True} if strategy == "hybrid_rst" else {}),
        )
        if response["retrieval"]["snapshot_id"] != settings["snapshot_id"]:
            raise AnswerError("Ответ использовал другой снимок.")
        if budget and not response.get("route_steps"):
            raise AnswerError("В ответе отсутствует трасса последовательного поиска.")
        if uses_rst and "rst" not in response["retrieval"]:
            raise AnswerError("В ответе отсутствует начальное состояние RST.")
        status = "refusal" if response["answer"] == _NO_EVIDENCE and not response["citations"] else "answer"
        row = {"case": case, "strategy": strategy, "status": status, **response}
    except AnswerError as exc:
        row = {"case": case, "strategy": strategy, "status": "error", "error": str(exc)}
    row["elapsed_ms"] = round((perf_counter() - started) * 1000)
    print(f"{strategy} {case['id']}: {row['status']}", file=sys.stderr, flush=True)
    return row


def _covered(selectors: list[dict], fragments) -> list[int]:
    spans = [(f["source_section_id"], " ".join(f["text"].split())) for f in fragments]
    return [
        number
        for number, item in enumerate(selectors, 1)
        if any(section == item["section_id"] and " ".join(item["contains"].split()) in text
               for section, text in spans)
    ]


def _read_fragments(steps: list[dict]) -> list[dict]:
    fragments = sorted(
        (fragment for step in steps if step["tool"] == "read_section"
         for fragment in (step.get("result") or {}).get("fragments", ())),
        key=lambda fragment: (fragment["source_section_id"], fragment["start"], fragment["end"]),
    )
    joined = []
    for fragment in fragments:
        if joined:
            previous = joined[-1]
            if previous == fragment:
                continue
            # NB: Pagination can split one source block, while its coordinates and URL stay intact.
            if (previous["source_section_id"] == fragment["source_section_id"]
                    and previous["source_ref"] == fragment["source_ref"] and previous["end"] == fragment["start"]):
                joined[-1] = {
                    **previous, "end": fragment["end"], "text": previous["text"] + fragment["text"],
                }
                continue
        joined.append(fragment)
    return joined


def _rst_changes(seed: dict, steps: list[dict]) -> list[dict]:
    windows = {window["document_id"]: window["fragments"] for window in seed["windows"]}
    changes = []
    for number, step in enumerate(steps, 1):
        window = (step.get("result") or {}).get("rst_window")
        if window is None:
            continue
        document_id, fragments = window["document_id"], window["fragments"]
        previous = windows.get(document_id, [])
        before = {fragment["source_section_id"] for fragment in previous}
        after = {fragment["source_section_id"] for fragment in fragments}
        changes.append({
            "step": number,
            "document_id": document_id,
            "new_document": document_id not in windows,
            "replaced_content": fragments != previous,
            "opened_sections": sorted(after - before),
            "closed_sections": sorted(before - after),
            "active_fragments": len(fragments),
        })
        windows[document_id] = fragments
    return changes


def _grade(
    rows: list[dict], judge_model: str, judge_effort: str | None, section_documents: dict[str, str],
) -> dict:
    judge_rows, details = [], []
    for row in rows:
        case = row["case"]
        details.append(detail := {"id": case["id"], "elapsed_ms": row["elapsed_ms"]})
        if row["status"] == "error":
            detail["error"] = row["error"]
            detail.update(tool_calls=None, failed_tool_calls=None, seed_evidence=[], final_evidence=[])
            judge_rows.append(row)
            continue
        seed = row["retrieval"]
        steps = row.get("route_steps", [])
        uses_rst = row["strategy"] in ("rst", "hybrid_rst")
        reads = _read_fragments(steps)
        seed_fragments = list(_all_fragments(seed))
        combined = (
            {"hits": [], "additional_evidence": reads}
            if uses_rst
            else {**seed, "additional_evidence": [*seed.get("additional_evidence", ()), *reads]}
        )
        seed_documents = (
            {document["document_id"] for document in seed["rst"]["documents"]}
            if uses_rst else {section_documents[hit["section_id"]] for hit in seed["hits"]}
        )
        reached_documents = seed_documents | {
            section_documents[step["result"]["section_id"]]
            for step in steps if "section_id" in (step.get("result") or {})
        }
        if not uses_rst:
            reached_documents.update(section_documents[fragment["source_section_id"]] for fragment in seed_fragments)
        follows = [step for step in steps if step["tool"] == "follow_link"]
        judge_rows.append({**row, "retrieval": combined})
        detail.update(
            tool_calls=len(steps) if steps else 1,
            failed_tool_calls=sum("error" in step for step in steps),
            steps=[
                {key: step[key] for key in ("tool", "arguments", "error") if key in step}
                for step in steps
            ],
            seed_evidence=_covered(case["evidence"], seed_fragments),
            read_evidence=_covered(case["evidence"], reads),
            final_evidence=_covered(case["evidence"], _all_fragments(combined)),
            seed_documents=sorted(seed_documents),
            reached_documents=sorted(reached_documents),
            seed_document_evidence=[
                number for number, item in enumerate(case["evidence"], 1)
                if section_documents[item["section_id"]] in seed_documents
            ],
            reached_document_evidence=[
                number for number, item in enumerate(case["evidence"], 1)
                if section_documents[item["section_id"]] in reached_documents
            ],
            follow_attempts=len(follows),
            followed_documents=[
                step["result"]["document"]["document_id"] for step in follows if "result" in step
            ],
        )
        if uses_rst:
            detail["rst_seed_documents"] = [document["document_id"] for document in seed["rst"]["documents"]]
            detail["rst_changes"] = _rst_changes(seed["rst"], steps)

    reviews = judge_answers(
        [_judge_input(row) for row in judge_rows if row["status"] == "answer"], model=judge_model,
        **({"reasoning_effort": judge_effort} if judge_effort else {}),
    )
    report = score_answers(judge_rows, reviews)
    positive = [(row["case"], result) for row, result in zip(rows, details, strict=True)
                if row["case"]["answerable"]]
    report["metrics"].update(
        complete_seed_evidence=_ratio(
            sum(len(case["evidence"]) == len(detail["seed_evidence"]) for case, detail in positive), len(positive),
        ),
        complete_final_evidence=_ratio(
            sum(len(case["evidence"]) == len(detail["final_evidence"]) for case, detail in positive), len(positive),
        ),
        observed_failed_tool_calls=sum(detail["failed_tool_calls"] or 0 for detail in details),
        total_tool_calls=sum(detail["tool_calls"] or 0 for detail in details),
        total_follow_attempts=sum(detail.get("follow_attempts", 0) for detail in details),
        total_successful_follows=sum(len(detail.get("followed_documents", ())) for detail in details),
        rst_content_replacements=sum(
            change["replaced_content"] and not change["new_document"]
            for detail in details for change in detail.get("rst_changes", ())
        ),
        complete_seed_document_scope=_ratio(
            sum(len(case["evidence"]) == len(detail.get("seed_document_evidence", ()))
                for case, detail in positive), len(positive),
        ),
        complete_reached_document_scope=_ratio(
            sum(len(case["evidence"]) == len(detail.get("reached_document_evidence", ()))
                for case, detail in positive), len(positive),
        ),
        median_elapsed_ms=median(row["elapsed_ms"] for row in rows),
    )
    for finding, detail in zip(report["cases"], details, strict=True):
        finding.update(detail)
    return report


def run(args: argparse.Namespace) -> dict:
    cases, digests = _load_cases([args.dataset])
    view = load_index(args.index, "structure", role="user")
    urls = {doc.get("url") for doc in view.documents.values()}
    for case in cases:
        for url in case["gold_sources"]:
            if url.split("#", 1)[0] not in urls:
                raise ValueError(f"{case['id']} references a source outside the public snapshot")
        if bool(case["evidence"]) != case["answerable"]:
            raise ValueError(f"{case['id']}: expected evidence only for answerable questions")
        for item in case["evidence"]:
            section = view.sections[item["section_id"]]
            document = view.documents[section["document_id"]]
            phrase = " ".join(item["contains"].split())
            if not phrase or not any(
                phrase in " ".join(document["text"][block["start"]:block["end"]].split())
                for block in section["blocks"]
            ):
                raise ValueError(f"{case['id']}: gold evidence is missing from {item['section_id']}")

    codex = shutil.which("codex")
    if codex is None:
        raise ValueError("Codex CLI is missing from PATH.")
    version = subprocess.run(
        [codex, "--version"], capture_output=True, text=True, timeout=10, check=True,
    ).stdout.strip()
    if args.compare_hybrid_rst:
        budgets = dict.fromkeys(("route", "rst", "hybrid_rst"), args.route_budget)
    elif args.compare_rst:
        budgets = dict.fromkeys(("route", "rst"), args.route_budget)
    else:
        budgets = {"single": 0, "route": args.route_budget}
    config = {
        "dataset_sha256": digests, "snapshot_id": view.snapshot_id, "matrix_id": view.matrix_id,
        "role": "user", "mode": "structure", "retrieval": args.retrieval, "k": args.k, "extra_context": True,
        "answer_model": args.model, "budgets": budgets,
        "codex_cli": {"executable": codex, "version": version, "provider_config": "built-in (--ignore-user-config)"},
    }
    if args.answer_effort:
        config["answer_reasoning_effort"] = args.answer_effort
    saved = args.out / "responses.json"
    previous = json.loads(saved.read_bytes()) if saved.is_file() else {"config": config, "responses": {}}
    if previous["config"] != config:
        raise ValueError("Saved responses use different settings. Choose a new --out directory.")
    responses = previous["responses"]
    strategies = tuple(budgets)
    jobs = []
    for index, case in enumerate(cases):
        start = index % len(strategies)
        for mode in strategies[start:] + strategies[:start]:
            key = f"{mode}/{case['id']}"
            if key not in responses:
                jobs.append((case, mode, key))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending = [pool.submit(_generate, args, config, case, mode) for case, mode, _ in jobs]
        for (_, _, key), future in zip(jobs, pending, strict=True):
            responses[key] = future.result()
            write_json(saved, previous)

    section_documents = {section_id: section["document_id"] for section_id, section in view.sections.items()}
    judge_jobs = min(args.jobs, len(strategies)) if args.compare_hybrid_rst else 1
    with ThreadPoolExecutor(max_workers=judge_jobs) as pool:
        grading = {
            mode: pool.submit(
                _grade, [responses[f"{mode}/{case['id']}"] for case in cases],
                args.judge_model, args.judge_effort, section_documents,
            )
            for mode in strategies
        }
        evaluated = {mode: future.result() for mode, future in grading.items()}
    rubric = {"judge_model": args.judge_model, "judge_rubric_sha256": RUBRIC_SHA256}
    if args.judge_effort:
        rubric["judge_reasoning_effort"] = args.judge_effort
    report = {
        "config": {**config, **rubric},
        "strategies": evaluated,
    }
    if args.compare_rst or args.compare_hybrid_rst:
        seed_parity = {}
        for case in cases:
            case_id = case["id"]
            seeds = [responses[f"{mode}/{case_id}"].get("retrieval") for mode in strategies]
            comparable = [
                {key: value for key, value in seed.items() if key != "rst"}
                for seed in seeds if seed is not None
            ]
            seed_parity[case_id] = (
                None if len(comparable) != len(strategies)
                else all(seed == comparable[0] for seed in comparable[1:])
            )
        report["seed_parity"] = seed_parity
    write_json(args.out / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("artifacts/index"))
    parser.add_argument("--hf-home", type=Path, default=Path("artifacts/hf"))
    parser.add_argument("--dataset", type=Path, default=Path("eval/document_route.jsonl"))
    parser.add_argument("--out", type=Path)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-rst", action="store_true", help="Compare document routing against explicit RST")
    comparison.add_argument("--compare-hybrid-rst", action="store_true", help="Compare routing, RST and link-following RST")
    parser.add_argument("--retrieval", choices=("dense", "full-text", "hybrid"), default="dense")
    parser.add_argument("--k", type=int, choices=range(1, 11), default=5)
    parser.add_argument("--route-budget", type=int, choices=range(3, 11), default=8)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--answer-effort", default="low")
    parser.add_argument("--judge-model", default="gpt-6.3-astra")
    parser.add_argument("--judge-effort", default="max")
    args = parser.parse_args()
    if args.out is None:
        if args.compare_hybrid_rst:
            args.out = Path("results/document-route-vs-rst-vs-hybrid-sol-light-astra-max")
        elif args.compare_rst:
            args.out = Path("results/document-route-vs-rst-sol-light-astra-max")
        else:
            args.out = Path("results/document-route-sol-light-astra-max-desktop-cli")
    try:
        report = run(args)
    except (OSError, KeyError, ValueError, JudgeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"compare-document-route: {exc}\n")
    print(json.dumps({mode: result["metrics"] for mode, result in report["strategies"].items()},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
