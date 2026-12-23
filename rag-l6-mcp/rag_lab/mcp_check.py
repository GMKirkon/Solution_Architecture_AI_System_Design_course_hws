"""Verify the L6 search through the real stdio client and, optionally, Codex."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from mcp import Client, StdioServerParameters

from rag_lab.index import load_index
from rag_lab.search import search_sections

if TYPE_CHECKING:
    from rag_lab.embeddings import E5Encoder

_PROJECT = Path(__file__).resolve().parents[1]
_SERVER = "l6_docs"
_TOOL = "search_sections"
_STARTUP_TIMEOUT = 45
_EVIDENCE_CASES = ("dev-05", "dev-01")


class CheckError(RuntimeError):
    """Report a failed acceptance check."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise CheckError(message)


def _canonical_json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _hash(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _stdio(index: Path, mode: str, env: dict[str, str], *, extra_context: bool = False) -> StdioServerParameters:
    args = ["-m", "rag_lab.mcp_server", "--index", str(index), "--variant", mode]
    if extra_context:
        args.append("--extra-context")
    return StdioServerParameters(
        command=sys.executable,
        args=args,
        env=env,
        cwd=_PROJECT,
    )


def _text_payload(content: list[dict]) -> dict:
    _check(len(content) == 1 and content[0].get("type") == "text", "Missing MCP result as a text block")
    try:
        value = json.loads(content[0]["text"])
    except (ValueError, KeyError, TypeError) as exc:
        raise CheckError("MCP text block does not contain a JSON result") from exc
    _check(isinstance(value, dict), "MCP text block is not a result object")
    return value


async def _parity(client: Client, case: dict, expected: dict, k: int) -> dict:
    args = {"query": case["query"], "k": k}
    reply = (await client.call_tool(_TOOL, args)).model_dump(by_alias=True)
    label = f"{expected['mode']} {case['question_id']} k={k}"
    _check(not reply["isError"], f"Tool rejected valid search: {label}")
    structured = reply["structuredContent"]
    textual = _text_payload(reply["content"])
    _check(structured == expected, f"Structured result differs from direct search: {label}")
    _check(textual == expected, f"Text result differs from direct search: {label}")
    return {"case": case["question_id"], "arguments": args, "result_sha256": _hash(_canonical_json(expected)),
            "section_ids": [hit["section_id"] for hit in expected["hits"]]}


def _all_fragments(payload: dict):
    for hit in payload["hits"]:
        yield from hit["fragments"]
    yield from payload.get("additional_evidence", ())


async def _transport(
    index: Path, encoder: E5Encoder, cases: dict[str, dict], env: dict[str, str], *, extra_context: bool = False,
) -> dict:
    report = {}
    long_query = "ض " * 850
    token_count = len(encoder.tokenizer("query: " + long_query.strip(), verbose=False)["input_ids"])
    _check(len(long_query) <= 2000 and token_count > encoder.identity["max_tokens"],
           "The over-limit query fixture does not reach E5 validation")
    for mode in ("baseline", "structure"):
        view = load_index(index, mode, encoder.identity)
        runs = [(case, search_sections(view, encoder.encode_query, case["query"], 5,
                                        extra_context=extra_context)) for case in cases.values()]
        first, expected_first = runs[0]
        other = next(
            ((case, expected) for case, expected in runs[1:]
             if expected["hits"][0]["section_id"] != expected_first["hits"][0]["section_id"]), None
        )
        _check(other is not None, f"Dev does not provide contrasting top results for {mode}")
        async with Client(_stdio(index, mode, env, extra_context=extra_context),
                          read_timeout_seconds=_STARTUP_TIMEOUT) as client:
            tools = (await client.list_tools()).model_dump(by_alias=True)["tools"]
            _check([tool["name"] for tool in tools] == [_TOOL], "MCP server exposes an unexpected tool list")
            schema = tools[0]["inputSchema"]["properties"]
            _check(schema["query"]["type"] == "string" and schema["query"]["maxLength"] == 2000
                   and schema["k"]["type"] == "integer" and schema["k"]["minimum"] == 1
                   and schema["k"]["maximum"] == 10 and schema["k"]["default"] == 5,
                   "MCP tool input schema differs from the search contract")
            _check(bool(tools[0]["outputSchema"]), "Tool has no structured output schema")

            second, expected_second = other
            comparisons = [
                await _parity(client, first, expected_first, 5),
                await _parity(client, second, expected_second, 5),
            ]
            expected_one = search_sections(view, encoder.encode_query, first["query"], 1,
                                           extra_context=extra_context)
            _check(expected_one["hits"] == expected_first["hits"][:1], "Direct k=1 is not a prefix")
            comparisons.append(await _parity(client, first, expected_one, 1))

            invalid = (
                ("blank", {"query": " \t ", "k": 5}),
                ("zero_k", {"query": first["query"], "k": 0}),
                ("over_token_limit", {"query": long_query, "k": 1}),
            )
            rejected = []
            for name, args in invalid:
                error = (await client.call_tool(_TOOL, args)).model_dump(by_alias=True)
                _check(error["isError"] and not error["structuredContent"] and bool(error["content"]),
                       f"Expected a transport-visible tool error: {mode} {name}")
                rejected.append(name)

            report[mode] = {
                "protocol": client.protocol_version, "snapshot_id": view.snapshot_id, "tool": tools[0],
                "parity": comparisons, "rejected": rejected, "limit_example_tokens": token_count,
            }

            if mode == "structure":
                note = cases["dev-05"]
                expected_note = search_sections(view, encoder.encode_query, note["query"], 5,
                                                extra_context=extra_context)
                note_sources = [f["source_ref"] for f in _all_fragments(expected_note)
                                if f["source_ref"]["path"].startswith("core/study-notes/")]
                _check(bool(note_sources) and all(s["references"] and "url" not in s for s in note_sources),
                       "Expected a study note with local coordinates and independent references")
                report[mode]["note_provenance"] = {
                    "parity": await _parity(client, note, expected_note, 5), "sources": note_sources,
                }

    structure = load_index(index, "structure", encoder.identity)
    example = cases["dev-01"]
    async with Client(_stdio(index, "structure", env, extra_context=extra_context), mode="legacy",
                      read_timeout_seconds=_STARTUP_TIMEOUT) as client:
        _check([tool.name for tool in (await client.list_tools()).tools] == [_TOOL],
               "Tool discovery failed after the initialize handshake")
        expected = search_sections(structure, encoder.encode_query, example["query"], 5,
                                    extra_context=extra_context)
        report["legacy"] = {"protocol": client.protocol_version,
                            "parity": await _parity(client, example, expected, 5)}
    return report


def _rejections(index: Path, env: dict[str, str]) -> dict:
    cases = (
        ("wrong_revision", "Snapshot encoder identity does not match the query encoder"),
        ("changed_chunks", "Artifact hash mismatch: chunks.jsonl"),
        ("stale_snapshot_id", "Invalid snapshot format or snapshot ID"),
    )
    reported = {}
    with tempfile.TemporaryDirectory(prefix="rag-l6-mcp-") as directory:
        for name, expected in cases:
            modified = Path(directory) / name
            shutil.copytree(index, modified)
            manifest_path = modified / "manifest.json"
            manifest = json.loads(manifest_path.read_bytes())
            if name == "wrong_revision":
                manifest["encoder"]["model_revision"] = "incompatible-test-revision"
                del manifest["snapshot_id"]
                manifest["snapshot_id"] = _hash(_canonical_json(manifest))
            else:
                chunks_path = modified / "section/chunks.jsonl"
                chunk_bytes = chunks_path.read_bytes() + b"\n"
                chunks_path.write_bytes(chunk_bytes)
                if name == "stale_snapshot_id":
                    section = manifest["matrices"]["section"]
                    section["chunks_sha256"] = _hash(chunk_bytes)
                    section["matrix_id"] = _hash(
                        _canonical_json([section["chunks_sha256"], section["vectors_sha256"]])
                    )
            _save_json(manifest_path, manifest)
            params = _stdio(modified, "structure", env)
            failed = subprocess.run(
                [params.command, *params.args], cwd=params.cwd, env={**os.environ, **env},
                input="", capture_output=True, encoding="utf-8", timeout=_STARTUP_TIMEOUT,
            )
            _check(failed.returncode != 0 and not failed.stdout.strip() and expected in failed.stderr,
                   f"The server did not refuse startup for the expected reason: {name}")
            reported[name] = {"returncode": failed.returncode, "diagnostic": expected}
    return reported


def _evidence_urls(payload: dict, requirement: dict) -> set[str]:
    phrase = " ".join(requirement["contains"].split())
    return {
        source["url"]
        for fragment in _all_fragments(payload)
        if (source := fragment["source_ref"]) and source.get("url")
        and source["path"] == requirement["path"]
        and source["line_start"] <= requirement["line"] <= source["line_end"]
        and phrase in " ".join(fragment["text"].split())
    }


def _missing(payload: dict, case: dict) -> list[dict]:
    return [requirement for requirement in case["evidence"] if not _evidence_urls(payload, requirement)]


def _answer_schema(case: dict) -> dict:
    properties = {"source_url": {"type": "string"}}
    if case["question_id"] == "dev-05":
        properties.update({
            "on_improvement": {"type": "string", "enum": ["push_keep_old", "remove_old"]},
            "stale_when": {"type": "string", "enum": ["distance_differs", "distance_matches"]},
            "on_stale": {"type": "string", "enum": ["skip", "process"]},
        })
    else:
        properties["condition"] = {"type": "string", "enum": ["path_absent", "path_exists"]}
        properties["output_value"] = {"type": "integer"}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _grounded_answer(answer: str, case: dict, expected: dict) -> tuple[str, str, dict]:
    """Validate the typed rule and its permalink against the returned evidence."""
    try:
        value = json.loads(answer)
    except ValueError as exc:
        raise CheckError("Final answer does not match the declared JSON format") from exc
    schema = _answer_schema(case)
    _check(isinstance(value, dict) and value.keys() == schema["properties"].keys(),
           "Final answer does not match the declared JSON fields")
    evidence = case["evidence"]
    if case["question_id"] == "dev-05":
        evidence = [requirement for requirement in evidence if "dijkstra_sparse.md" in requirement["path"]]
        _check(value["on_improvement"] == "push_keep_old" and value["on_stale"] == "skip"
               and value["stale_when"] == "distance_differs",
               "The final answer does not explain the stale-distance check")
        statement = (
            "При улучшении расстояния добавьте новую пару, сохранив старую. "
            "Пропустите извлечённую пару, если её расстояние отличается от текущего."
        )
    else:
        _check(value["condition"] == "path_absent"
               and type(value["output_value"]) is int and value["output_value"] == -1,
               "The final answer does not specify -1 when there is no path")
        statement = f"Если пути нет, выведите {value['output_value']}."
    supported = set().union(*(_evidence_urls(expected, requirement) for requirement in evidence))
    url = value["source_url"]
    _check(isinstance(url, str) and url in supported,
           "Final answer does not cite any returned URL carrying the required evidence")
    return f"{statement} [Источник]({url})", url, value


def verify_demo(events: list[dict], case: dict, expected: dict) -> dict:
    """Check one completed turn, the exact call, model-visible evidence, and the final citation."""
    started = [i for i, event in enumerate(events) if event["type"] == "turn.started"]
    completed = [i for i, event in enumerate(events) if event["type"] == "turn.completed"]
    _check(len(started) == len(completed) == 1 and started[0] < completed[0],
           "Codex log does not contain exactly one completed turn")
    items = [event["item"] for event in events[started[0] + 1:completed[0]]
             if event["type"] == "item.completed"]
    _check(all(item["type"] not in {"command_execution", "file_change", "web_search"} for item in items),
           "Codex consulted a source outside the MCP search")
    messages = [i for i, item in enumerate(items) if item["type"] == "agent_message"]
    _check(bool(messages), "Codex produced no final agent message")
    final_index = messages[-1]
    final = items[final_index]
    _check(final.get("phase") in (None, "final_answer"), "The last agent message is not a final answer")
    _check(sum(item["type"] == "mcp_tool_call" for item in items) == 1,
           "The demonstration must contain exactly one completed MCP tool call")
    matched = [item for item in items[:final_index]
               if item["type"] == "mcp_tool_call" and item["status"] == "completed"
               and item["server"] == _SERVER and item["tool"] == _TOOL
               and item["arguments"] == {"query": case["query"], "k": 5}]
    _check(bool(matched), "No matching completed search_sections call before the final answer")
    call = matched[-1]
    payload = _text_payload((call.get("result") or {}).get("content", []))
    _check(payload == expected, "The model-visible MCP result differs from the direct search")
    answer, url, model_fields = _grounded_answer(final["text"], case, payload)
    citations = [url]
    evidence = {
        (fragment["source_section_id"], fragment["start"], fragment["end"]): fragment
        for fragment in _all_fragments(payload) if fragment["source_ref"].get("url") in citations
    }
    return {
        "case": case["question_id"], "tool_item_id": call["id"],
        "result_sha256": _hash(_canonical_json(payload)),
        "citations": citations, "answer": answer, "model_fields": model_fields, "evidence": list(evidence.values()),
    }


def _demo(index: Path, encoder: E5Encoder, cases: dict[str, dict], env: dict[str, str],
          output: Path, model: str, *, extra_context: bool = False) -> dict:
    view = load_index(index, "structure", encoder.identity)
    preflight = {}
    case_ids = ("dev-05",) if extra_context else _EVIDENCE_CASES
    for case_id in case_ids:
        case = cases[case_id]
        direct = search_sections(view, encoder.encode_query, case["query"], 5, extra_context=extra_context)
        missing = _missing(direct, case)
        preflight[case_id] = {"missing": missing, "section_ids": [hit["section_id"] for hit in direct["hits"]]}
        if not missing:
            break
    _save_json(output / "preflight.json", preflight)
    _check(not missing, f"No complete evidence for the requested Codex demo: {case_ids}")

    params = _stdio(index, "structure", env, extra_context=extra_context)
    settings = {
        f"mcp_servers.{_SERVER}.command": params.command,
        f"mcp_servers.{_SERVER}.args": params.args,
        f"mcp_servers.{_SERVER}.startup_timeout_sec": _STARTUP_TIMEOUT,
        f"mcp_servers.{_SERVER}.required": True,
        f"mcp_servers.{_SERVER}.enabled_tools": [_TOOL],
        **{f"mcp_servers.{_SERVER}.env.{key}": value for key, value in env.items()},
    }
    command = ["codex", "exec", "--json", "--ephemeral", "--ignore-user-config",
               "--sandbox", "read-only", "--disable", "plugins", "--disable", "apps", "--model", model]
    for key, value in settings.items():
        command.extend(["-c", f"{key}={json.dumps(value, ensure_ascii=False)}"])
    condition = (
        "В condition укажи, при каком условии применяется выдача одного числа. "
        "В output_value запиши это число из текста источника. "
        if case["question_id"] == "dev-01" else
        "Выбери действие при улучшении расстояния из push_keep_old (добавить новую и сохранить старую) "
        "и remove_old (удалить старую). Из источника определи stale_when (отношение извлечённого "
        "и текущего расстояний) и выбери skip (пропустить) или process (обработать) для устаревшей пары. "
    )
    schema_path = output / "answer-schema.json"
    _save_json(schema_path, _answer_schema(case))
    command.extend(["--output-schema", str(schema_path)])
    prompt = (
        f"Ответь по закреплённому корпусу. Ровно один раз вызови {_SERVER}.{_TOOL} "
        "с k=5 и передай вопрос дословно в аргумент query. "
        "Используй только этот MCP-инструмент, без других инструментов или чтения файлов. "
        "Возьми подтверждение из результата и укажи тот же URL целиком в source_url. "
        f"{condition}\n\n{case['query']}"
    )
    actual = subprocess.run(
        [*command, prompt], cwd=_PROJECT, stdin=subprocess.DEVNULL, capture_output=True,
        encoding="utf-8", timeout=180,
    )
    if actual.returncode:
        # Keep process diagnostics separate from the reproducible success evidence.
        events = [json.loads(line) for line in actual.stdout.splitlines() if line.startswith("{")]
        _save_json(output / "demo-failure.json", {
            "returncode": actual.returncode,
            "event_types": [event.get("type") for event in events],
            "stderr_present": bool(actual.stderr.strip()),
        })
        raise CheckError(f"Codex exited with status {actual.returncode}; see demo-failure.json")
    events = [json.loads(line) for line in actual.stdout.splitlines() if line.strip()]
    try:
        proof = verify_demo(events, case, direct)
    except CheckError as error:
        (output / "codex-unverified.jsonl").write_text(actual.stdout, encoding="utf-8")
        _save_json(output / "demo-failure.json", {
            "diagnostic": str(error),
            "event_types": [event.get("type") for event in events],
        })
        raise
    (output / "codex.jsonl").write_text(actual.stdout, encoding="utf-8")
    (output / "demo-failure.json").unlink(missing_ok=True)
    version = subprocess.run(["codex", "--version"], check=True, capture_output=True,
                             text=True, timeout=10).stdout.strip()
    return {**proof, "codex_version": version, "model": model, "snapshot_id": view.snapshot_id}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=_PROJECT / "artifacts/index")
    parser.add_argument("--dev", type=Path, default=_PROJECT / "eval/dev.jsonl")
    parser.add_argument("--hf-home", type=Path, default=_PROJECT / "artifacts/hf")
    parser.add_argument("--output", type=Path, default=_PROJECT / "results/mcp")
    parser.add_argument("--demo", action="store_true", help="also run a real Codex CLI turn")
    parser.add_argument("--extra-context", action="store_true", help="verify supporting excerpts and require dev-05 for --demo")
    parser.add_argument("--model", default="gpt-6-sol", help="Codex model for --demo")
    args = parser.parse_args()
    env = {"HF_HOME": str(args.hf_home.resolve()), "HF_HUB_OFFLINE": "1",
           "PYTHONDONTWRITEBYTECODE": "1"}
    os.environ.update(env)
    from rag_lab.embeddings import E5Encoder
    cases = {case["question_id"]: case
             for case in map(json.loads, args.dev.read_text(encoding="utf-8").splitlines())}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        index = args.index.resolve(strict=True)
        encoder = E5Encoder()
        report = asyncio.run(_transport(index, encoder, cases, env, extra_context=args.extra_context))
        report["startup_rejections"] = _rejections(index, env)
        _save_json(output / "transport.json", report)
        print(f"MCP transport acceptance passed: {output / 'transport.json'}", flush=True)
        if args.demo:
            proof = _demo(index, encoder, cases, env, output, args.model, extra_context=args.extra_context)
            _save_json(output / "demo.json", proof)
            print(f"Codex tool-call acceptance passed: {output / 'demo.json'}")
    except (CheckError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"MCP check failed: {exc}\n")


if __name__ == "__main__":
    main()
