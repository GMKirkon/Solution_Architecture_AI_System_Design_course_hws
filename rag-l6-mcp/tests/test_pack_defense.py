from __future__ import annotations

import hashlib
import json
import tarfile

import pytest

from scripts import pack_defense
from scripts.pack_defense import _corpus_entries, _portable_turn, _write_archive


def test_corpus_archive_uses_only_manifest_paths_and_rejects_mismatched_hash(tmp_path):
    (tmp_path / "core").mkdir()
    (tmp_path / "README.md").write_text("source attribution")
    document = tmp_path / "core/example.md"
    document.write_bytes(b"fixture")
    (tmp_path / "auth.json").write_text("not in manifest")
    manifest = {"format": 1, "files": [{
        "path": "core/example.md", "sha256": hashlib.sha256(b"fixture").hexdigest()
    }]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    _, files = _corpus_entries(tmp_path)
    assert set(files) == {
        "rag-l6-corpus/README.md", "rag-l6-corpus/manifest.json", "rag-l6-corpus/core/example.md",
    }
    one, two = (tmp_path / f"{n}.tar.gz" for n in ("one", "two"))
    _write_archive(one, files)
    _write_archive(two, files)
    assert one.read_bytes() == two.read_bytes()
    with tarfile.open(one) as archive:
        assert archive.getnames() == sorted(files)
    document.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Corpus checksum mismatch"):
        _corpus_entries(tmp_path)
    manifest["files"][0]["path"] = "core/../auth.json"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unsafe archive path"):
        _corpus_entries(tmp_path)


def test_portable_turn_removes_session_identity_and_preserves_returned_evidence():
    payload = {"snapshot_id": "fixed", "hits": []}
    answer = {"source_url": "https://example.invalid/admissible"}
    call = {
        "type": "mcp_tool_call", "server": "l6_docs", "tool": "search_sections",
        "status": "completed", "id": "tool-id", "arguments": {"query": "q", "k": 5},
        "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
    }
    raw = [
        {"type": "thread.started", "thread_id": "local session"},
        {"type": "turn.started"},
        {"type": "item.completed", "item": call},
        {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(answer)}},
        {"type": "turn.completed", "usage": {}},
    ]
    demo = {
        "tool_item_id": "tool-id", "model_fields": answer, "citations": [answer["source_url"]],
        "result_sha256": hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    def encode(events):
        return "\n".join(map(json.dumps, events)).encode()

    cleaned = list(map(json.loads, _portable_turn(encode(raw), demo, "fixed", "q").splitlines()))
    assert [event["type"] for event in cleaned] == [
        "turn.started", "item.completed", "item.completed", "turn.completed",
    ]
    assert cleaned[1]["item"] == call
    with pytest.raises(ValueError, match="accepted result or snapshot"):
        _portable_turn(encode(raw), demo, "other snapshot", "q")


def test_context_report_is_required_and_must_match_the_snapshot(monkeypatch, tmp_path):
    def with_context_mismatch(repo, name):
        if name == "results/context/metrics.json":
            return b'{"snapshot_id":"stale"}'
        if name.endswith("/metrics.json") or name.endswith("/demo.json"):
            return b'{"snapshot_id":"current"}'
        if name.endswith("/transport.json"):
            return b'{"baseline":{"snapshot_id":"current"},"structure":{"snapshot_id":"current"}}'
        return b"{}"

    monkeypatch.setattr(pack_defense, "_read", with_context_mismatch)
    with pytest.raises(ValueError, match="packed snapshot"):
        pack_defense._report_entries(tmp_path, "current", b"", b"new test")

    def without_context_report(repo, name):
        if name == "results/context/report.md":
            raise FileNotFoundError(name)
        return with_context_mismatch(repo, name)

    monkeypatch.setattr(pack_defense, "_read", without_context_report)
    with pytest.raises(FileNotFoundError, match="results/context/report.md"):
        pack_defense._report_entries(tmp_path, "current", b"", b"new test")


def test_archive_refuses_metrics_for_another_question_set(monkeypatch, tmp_path):
    def read_report(repo, name):
        if name == "results/l6/metrics.json":
            return json.dumps({
                "snapshot_id": "current",
                "dataset_sha256": hashlib.sha256(b"old test").hexdigest(),
            }).encode()
        if name.endswith("/metrics.json") or name.endswith("/demo.json"):
            return b'{"snapshot_id":"current"}'
        if name.endswith("/transport.json"):
            return b'{"baseline":{"snapshot_id":"current"},"structure":{"snapshot_id":"current"}}'
        return b"{}"

    monkeypatch.setattr(pack_defense, "_read", read_report)
    with pytest.raises(ValueError, match="different test dataset"):
        pack_defense._report_entries(tmp_path, "current", b"", b"new test")


@pytest.mark.parametrize("stale_artifact", ["report.md", "traces.jsonl"])
def test_archive_refuses_mixed_l6_runs(monkeypatch, tmp_path, stale_artifact):
    test_data = b"frozen questions"
    matching = b"written by this evaluation run"

    def read_report(repo, name):
        if name == "results/l6/metrics.json":
            return json.dumps({
                "snapshot_id": "current",
                "dataset_sha256": hashlib.sha256(test_data).hexdigest(),
                "report_files_sha256": {
                    item: hashlib.sha256(matching).hexdigest()
                    for item in ("traces.jsonl", "report.md")
                },
            }).encode()
        if name == f"results/l6/{stale_artifact}":
            return b"from a different run"
        if name.endswith("/preflight.json"):
            return b"{}"
        if name.endswith(("/metrics.json", "/demo.json")):
            return b'{"snapshot_id":"current"}'
        if name.endswith("/transport.json"):
            return b'{"baseline":{"snapshot_id":"current"},"structure":{"snapshot_id":"current"}}'
        return matching

    monkeypatch.setattr(pack_defense, "_read", read_report)
    with pytest.raises(ValueError, match="artifact differs"):
        pack_defense._report_entries(tmp_path, "current", b"", test_data)


def test_code_entries_excludes_admin_practice_content(monkeypatch, tmp_path):
    def git(repo, *args):
        return {
            "status": b"",
            "rev-parse": b"commit\n",
            "ls-tree": (b"100644 blob a 5\tREADME.md\0"
                        b"100644 blob b 16\tpractice/core/solutions/dijkstra.md\0"),
            "cat-file": b"guide" if args[-1] == "a" else b"private editorial",
        }[args[0]]

    monkeypatch.setattr(pack_defense, "_git", git)
    commit, entries = pack_defense._code_entries(tmp_path)
    assert commit == "commit"
    assert entries == {"rag-l6-mcp/README.md": b"guide"}
