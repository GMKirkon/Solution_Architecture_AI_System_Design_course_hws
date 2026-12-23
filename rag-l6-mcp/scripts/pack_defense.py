"""Pack the committed project, verified corpus and local defense evidence."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile


_PROJECT = Path(__file__).resolve().parents[1]
_CODE = "rag-l6-mcp/"
_CORPUS = "rag-l6-corpus/"
_MAX_BYTES = 32 * 1024 * 1024
_ROOT_FILES = {".gitignore", ".python-version", "DEFENSE.md", "LAB_REPORT.md", "README.md", "pyproject.toml", "uv.lock"}
_CODE_DIRS = {"eval", "rag_lab", "scripts", "tests"}
_REPORTS = (
    "results/l6/metrics.json", "results/l6/report.md", "results/l6/traces.jsonl",
    "results/l6/corpus-print.pdf",
    "results/languages/metrics.json", "results/languages/report.md",
    "results/languages/geometry.png", "results/languages/geometry_pairs.jsonl",
    "results/languages/heatmap.png", "results/languages/search_traces.jsonl",
    "results/defense-mcp/preflight.json", "results/defense-mcp/transport.json",
    "results/defense-mcp/demo.json", "results/defense-mcp/answer-schema.json",
    "results/context/metrics.json", "results/context/report.md",
)
_OPTIONAL_REPORTS = ("results/defense-mcp/semantic-review.md",)


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    excluded = {".git", ".venv", "__pycache__", ".pytest_cache"}
    if (
        path.is_absolute() or path.as_posix() != name or name == "."
        or "\\" in name or {"..", *excluded}.intersection(path.parts)
    ):
        raise ValueError(f"Unsafe archive path: {name}")
    return path


def _read(root: Path, name: str) -> bytes:
    path = root / _relative(name)
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Expected a regular file inside input directory: {name}")
    if path.stat().st_size > _MAX_BYTES:
        raise ValueError(f"File too large for the defense archive: {name}")
    return path.read_bytes()


def _git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(
        ["git", "-c", "core.fsmonitor=false", *args], cwd=repo,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
    )


def _code_entries(repo: Path) -> tuple[str, dict[str, bytes]]:
    if _git(repo, "status", "--porcelain=v1", "--untracked-files=all"):
        raise ValueError("Commit intended project files before packing")
    commit = _git(repo, "rev-parse", "HEAD").decode().strip()
    entries = {}
    for entry in _git(repo, "ls-tree", "-rlz", "--full-tree", commit).split(b"\0"):
        if not entry:
            continue
        metadata, raw_name = entry.split(b"\t", 1)
        mode, kind, oid, size = metadata.split()
        name = raw_name.decode()
        parts = _relative(name).parts
        if parts[0] == "practice":
            # NB: The practice pack contains admin-only editorials.
            continue
        allowed = name in _ROOT_FILES or (
            len(parts) > 1 and parts[0] in _CODE_DIRS
            and all(not part.startswith(".") and part != "__pycache__" for part in parts)
        )
        if not allowed or kind != b"blob" or mode not in (b"100644", b"100755"):
            raise ValueError(f"Unexpected tracked entry in the project: {name}")
        if int(size) > _MAX_BYTES:
            raise ValueError(f"Tracked file too large for the defense archive: {name}")
        entries[_CODE + name] = _git(repo, "cat-file", "blob", oid.decode())
    return commit, entries


def _corpus_entries(root: Path) -> tuple[str, dict[str, bytes]]:
    manifest_bytes = _read(root, "manifest.json")
    manifest = json.loads(manifest_bytes)
    if manifest.get("format") != 1 or not manifest["files"]:
        raise ValueError("Expected the pinned input corpus manifest")
    entries = {"manifest.json": manifest_bytes, "README.md": _read(root, "README.md")}
    seen = set(entries)
    for file in manifest["files"]:
        name = file["path"]
        if name in seen or _relative(name).parts[0] not in {"core", "parallel"}:
            raise ValueError(f"Unexpected or duplicate corpus entry: {name}")
        seen.add(name)
        try:
            data = _read(root, name)
        except FileNotFoundError:
            if (
                name.startswith("parallel/dijkstra-translations/")
                and file.get("source") == "dijkstra-translations"
                and file.get("role") in {"document", "license"}
            ):
                continue
            raise
        if _sha(data) != file["sha256"]:
            raise ValueError(f"Corpus checksum mismatch: {name}")
        entries[name] = data
    return _sha(manifest_bytes), {_CORPUS + name: data for name, data in entries.items()}


def _index_entries(repo: Path, corpus_id: str) -> tuple[str, dict[str, bytes]]:
    root = repo / "artifacts/index"
    entries = {"manifest.json": _read(root, "manifest.json")}
    manifest = json.loads(entries["manifest.json"])
    snapshot_id = manifest.pop("snapshot_id")
    if manifest["format"] != 1 or snapshot_id != _sha(_json_bytes(manifest)):
        raise ValueError("Invalid snapshot ID")
    if manifest["source_manifest_sha256"] != corpus_id:
        raise ValueError("Snapshot belongs to another source corpus")
    expected = {"corpus.json": manifest["corpus_sha256"]}
    for name in ("flat", "section"):
        matrix = manifest["matrices"][name]
        expected[f"{name}/chunks.jsonl"] = matrix["chunks_sha256"]
        expected[f"{name}/vectors.npy"] = matrix["vectors_sha256"]
    for name, digest in expected.items():
        data = _read(root, name)
        if _sha(data) != digest:
            raise ValueError(f"Snapshot checksum mismatch: {name}")
        entries[name] = data
    return snapshot_id, {_CODE + "artifacts/index/" + name: data for name, data in entries.items()}


def _portable_turn(raw: bytes, demo: dict, snapshot_id: str, query: str) -> bytes:
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    starts = [i for i, event in enumerate(events) if event["type"] == "turn.started"]
    finishes = [i for i, event in enumerate(events) if event["type"] == "turn.completed"]
    if len(starts) != 1 or len(finishes) != 1 or starts[0] >= finishes[0]:
        raise ValueError("Expected exactly one completed live turn")
    items = [event["item"] for event in events[starts[0] + 1:finishes[0]]
             if event["type"] == "item.completed"]
    forbidden = {"command_execution", "file_change", "web_search"}
    if any(item["type"] in forbidden for item in items):
        raise ValueError("Live turn used a source outside the MCP search")
    calls = [(i, item) for i, item in enumerate(items) if item["type"] == "mcp_tool_call"]
    final = [(i, item) for i, item in enumerate(items) if item["type"] == "agent_message"]
    if len(calls) != 1 or not final or calls[0][0] >= final[-1][0]:
        raise ValueError("Expected a single search call before the final answer")
    call = calls[0][1]
    message = final[-1][1]
    if (call["id"], call["server"], call["tool"], call["status"], call["arguments"]) != (
        demo["tool_item_id"], "l6_docs", "search_sections", "completed", {"query": query, "k": 5}
    ):
        raise ValueError("Live turn does not prove the accepted search call")
    content = [{"type": block["type"], "text": block["text"]}
               for block in call["result"]["content"]]
    if len(content) != 1 or content[0]["type"] != "text":
        raise ValueError("Expected the actual MCP result as one text block")
    payload = json.loads(content[0]["text"])
    if payload["snapshot_id"] != snapshot_id or _sha(_json_bytes(payload)) != demo["result_sha256"]:
        raise ValueError("Live call payload differs from the accepted result or snapshot")
    model_fields = json.loads(message["text"])
    if model_fields != demo["model_fields"] or [model_fields["source_url"]] != demo["citations"]:
        raise ValueError("Final model fields differ from the accepted answer")
    if message.get("phase") not in (None, "final_answer"):
        raise ValueError("Expected a final model answer")
    call_fields = {key: call[key] for key in ("type", "id", "server", "tool", "status", "arguments")}
    portable = (
        {"type": "turn.started"},
        {"type": "item.completed", "item": {**call_fields, "result": {"content": content}}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": message["text"]}},
        {"type": "turn.completed"},
    )
    return b"\n".join(map(_json_bytes, portable)) + b"\n"


def _report_entries(repo: Path, snapshot_id: str, dev: bytes, test: bytes) -> dict[str, bytes]:
    raw = {name: _read(repo, name) for name in _REPORTS}
    for name in _OPTIONAL_REPORTS:
        if (repo / name).exists():
            raw[name] = _read(repo, name)
    defense = "results/defense-mcp/"
    demo, preflight, transport = (json.loads(raw[defense + name])
                                  for name in ("demo.json", "preflight.json", "transport.json"))
    metrics = [json.loads(raw[f"results/{suite}/metrics.json"]) for suite in ("l6", "languages", "context")]
    if any(item["snapshot_id"] != snapshot_id
           for item in (*metrics, demo, transport["baseline"], transport["structure"])):
        raise ValueError("Saved reports do not all use the packed snapshot")
    if metrics[0].get("dataset_sha256") != _sha(test):
        raise ValueError("L6 report is from a different test dataset")
    recorded = metrics[0].get("report_files_sha256", {})
    for name in ("traces.jsonl", "report.md"):
        if recorded.get(name) != _sha(raw[f"results/l6/{name}"]):
            raise ValueError(f"L6 artifact differs from the evaluated run: {name}")
    case = next(row for row in map(json.loads, dev.splitlines()) if row["question_id"] == "dev-05")
    if demo["case"] != "dev-05" or preflight["dev-05"]["missing"]:
        raise ValueError("Run the live --extra-context Dijkstra demo before packing")
    raw[defense + "codex.jsonl"] = _portable_turn(
        _read(repo, defense + "codex.jsonl"), demo, snapshot_id, case["query"]
    )
    return {_CODE + name: data for name, data in raw.items()}


def _write_archive(output: Path, files: dict[str, bytes]) -> None:
    if output.suffixes[-2:] != [".tar", ".gz"] or output.is_symlink():
        raise ValueError("Output must be a regular .tar.gz path")
    if sum(map(len, files.values())) > _MAX_BYTES:
        raise ValueError("Defense files exceed 32 MiB before compression")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".defense-", dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        with temporary.open("wb") as stream, gzip.GzipFile(
            filename="", fileobj=stream, mode="wb", mtime=0
        ) as compressed, tarfile.open(fileobj=compressed, mode="w") as archive:
            for name, data in sorted(files.items()):
                _relative(name)
                member = tarfile.TarInfo(name)
                member.size, member.mode = len(data), 0o644
                archive.addfile(member, io.BytesIO(data))
        temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=_PROJECT.parent / "rag-l6-corpus")
    parser.add_argument("--output", type=Path, default=_PROJECT / "results/handoff/rag-l6-defense.tar.gz")
    args = parser.parse_args()
    try:
        commit, code = _code_entries(_PROJECT)
        corpus_id, corpus = _corpus_entries(args.corpus.resolve())
        snapshot_id, index = _index_entries(_PROJECT, corpus_id)
        test = code[_CODE + "eval/test.jsonl"]
        reports = _report_entries(_PROJECT, snapshot_id, code[_CODE + "eval/dev.jsonl"], test)
        manifest = {"commit": commit, "snapshot_id": snapshot_id, "corpus_manifest_sha256": corpus_id,
                    "test_dataset_sha256": _sha(test)}
        files = {**code, **corpus, **index, **reports,
                 _CODE + "artifacts/handoff.json": _json_bytes(manifest) + b"\n"}
        _write_archive(args.output, files)
    except (OSError, ValueError, KeyError, TypeError, StopIteration, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Could not pack defense: {error}\n")
    print(json.dumps({**manifest, "archive": str(args.output), "files": len(files),
                      "sha256": _sha(args.output.read_bytes())}, indent=2))


if __name__ == "__main__":
    main()
