"""Check the model-visible MCP proof and the one-turn local command."""

import json
from pathlib import Path
import subprocess

import pytest

from rag_lab.gui_answer import AnswerError, _parse_turn, answer_query

_QUERY = "Какая асимптотика?"
_URL = "https://example.test/graph.md#L14-L20"


def _events():
    retrieval = {
        "snapshot_id": "pinned",
        "mode": "structure",
        "hits": [{
            "section_id": "dijkstra",
            "title_path": ["Дейкстра"],
            "score": 0.9,
            "fragments": [{
                "source_section_id": "dijkstra", "text": "O(m log n)", "start": 2, "end": 12,
                "source_ref": {"path": "graph.md", "url": _URL, "line_start": 14, "line_end": 20},
            }],
        }],
    }
    return [
        {"type": "turn.started"},
        {"type": "item.completed", "item": {
            "id": "item_1", "type": "mcp_tool_call", "server": "l6_docs", "tool": "search_sections",
            "status": "completed", "arguments": {"query": _QUERY, "k": 3},
            "result": {"content": [{"type": "text", "text": json.dumps(retrieval)}]},
        }},
        {"type": "item.completed", "item": {
            "type": "agent_message", "text": json.dumps({"answer": "O(m log n).", "citations": [_URL]}),
        }},
        {"type": "turn.completed"},
    ]


def _stdout(events):
    return "\n".join(json.dumps(event) for event in events)


def _parse(events):
    return _parse_turn(_stdout(events), query=_QUERY, k=3, mode="structure",
                       extra_context=False, snapshot_id="pinned", model="pinned-model")


def test_returns_answer_from_the_verified_turn():
    result = _parse(_events())
    assert result["answer"] == "O(m log n)."
    assert result["citations"] == [_URL]
    assert result["retrieval"]["hits"][0]["section_id"] == "dijkstra"
    assert result["tool_call_id"] == "item_1"


def test_accepts_exact_citation_to_additional_evidence():
    events = _events()
    block = events[1]["item"]["result"]["content"][0]
    retrieval = json.loads(block["text"])
    fragment = retrieval["hits"][0]["fragments"][0]
    source_url = "https://example.test/graph.md#L91"
    retrieval["additional_evidence"] = [{
        **fragment, "context_kind": "incoming_link",
        "source_ref": {**fragment["source_ref"], "url": source_url},
    }]
    block["text"] = json.dumps(retrieval)
    events[2]["item"]["text"] = json.dumps({"answer": "O(m log n).", "citations": [source_url]})
    proof = _parse_turn(_stdout(events), query=_QUERY, k=3, mode="structure",
                        extra_context=True, snapshot_id="pinned", model="pinned-model")
    assert proof["citations"] == [source_url]


def test_rejects_rewritten_citation_and_unsupported_answer():
    events = _events()
    final = events[2]["item"]
    final["text"] = json.dumps({"answer": "O(m log n).", "citations": [_URL + "0"]})
    with pytest.raises(AnswerError, match="ссылку"):
        _parse(events)
    final["text"] = json.dumps({"answer": "O(m log n).", "citations": []})
    with pytest.raises(AnswerError, match="без подтверждающей ссылки"):
        _parse(events)


def test_allows_explicit_no_evidence_answer():
    events = _events()
    events[2]["item"]["text"] = json.dumps(
        {"answer": "В корпусе не найдено подтверждение для ответа.", "citations": []}
    )
    assert _parse(events)["citations"] == []


@pytest.mark.parametrize("change", ["different query", "late call", "shell command", "another snapshot"])
def test_failed_proof_is_rejected(change):
    events = _events()
    if change == "different query":
        events[1]["item"]["arguments"]["query"] = "Другой запрос"
    elif change == "late call":
        events[1], events[2] = events[2], events[1]
    elif change == "shell command":
        events.insert(1, {"type": "item.started", "item": {"type": "command_execution"}})
    else:
        content = events[1]["item"]["result"]["content"][0]
        retrieval = json.loads(content["text"])
        retrieval["snapshot_id"] = "stale"
        content["text"] = json.dumps(retrieval)
    with pytest.raises(AnswerError):
        _parse(events)


def _route_events():
    events = _events()
    seed = events[1]
    source_url = "https://example.test/graph.md#L42"
    fragment = {
        "source_section_id": "neighbor", "text": "A second fact", "start": 80, "end": 93,
        "source_ref": {"path": "graph.md", "url": source_url, "line_start": 42, "line_end": 42},
    }
    expand = {
        "snapshot_id": "pinned", "section_id": "dijkstra", "title_path": ["Дейкстра"],
        "parent": None, "children": [{"section_id": "neighbor", "title": "Соседний раздел"}],
        "links": [], "next_offset": None, "remaining_calls": 6,
    }
    read = {
        "snapshot_id": "pinned", "section_id": "neighbor", "title_path": ["Соседний раздел"],
        "fragments": [fragment], "next_offset": None, "remaining_calls": 5,
    }
    calls = [seed["item"]]
    for i, (tool, section_id, payload) in enumerate((
        ("expand_section", "dijkstra", expand), ("read_section", "neighbor", read),
    ), 2):
        calls.append({
            "id": f"item_{i}", "type": "mcp_tool_call", "server": "l6_docs", "tool": tool,
            "status": "completed", "arguments": {"section_id": section_id},
            "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
        })
    events[2]["item"]["text"] = json.dumps({"answer": "A second fact.", "citations": [source_url]})
    tool_events = [
        {"type": state, "item": {**call}}
        for call in calls for state in ("item.started", "item.completed")
    ]
    return [events[0], *tool_events, *events[2:]]


def _parse_route(events, *, budget=8, rst=False, hybrid_rst=False):
    return _parse_turn(
        _stdout(events), query=_QUERY, k=3, mode="structure", extra_context=False,
        snapshot_id="pinned", model="pinned-model", route_budget=budget, rst=rst, hybrid_rst=hybrid_rst,
    )


def test_document_route_accepts_citations_from_later_reads_and_preserves_steps():
    result = _parse_route(_route_events())
    assert [step["tool"] for step in result["route_steps"]] == [
        "search_sections", "expand_section", "read_section",
    ]
    assert result["route_steps"][-1]["result"]["fragments"][0]["source_section_id"] == "neighbor"
    assert result["citations"] == ["https://example.test/graph.md#L42"]


def _rst_events():
    events = _route_events()
    seed_block = events[2]["item"]["result"]["content"][0]
    seed = json.loads(seed_block["text"])
    seed["rst"] = {
        "documents": [{
            "document_id": "graph", "title": "Граф",
            "headings": [
                {"section_id": "dijkstra", "parent_id": None, "title": "Дейкстра"},
                {"section_id": "neighbor", "parent_id": "dijkstra", "title": "Подраздел"},
            ],
        }],
        "windows": [{"document_id": "graph", "fragments": seed["hits"][0]["fragments"]}],
    }
    seed_block["text"] = json.dumps(seed)
    expand = events[4]["item"]
    expand["arguments"]["section_id"] = "neighbor"
    expand_block = expand["result"]["content"][0]
    expanded = json.loads(expand_block["text"])
    expanded["section_id"] = "neighbor"
    read = json.loads(events[6]["item"]["result"]["content"][0]["text"])
    expanded["rst_window"] = {"document_id": "graph", "fragments": read["fragments"]}
    expand_block["text"] = json.dumps(expanded)
    return events


def test_rst_accepts_the_selected_passage_after_replacing_the_window():
    result = _parse_route(_rst_events(), rst=True)
    assert result["retrieval"]["rst"]["documents"][0]["headings"][1]["parent_id"] == "dijkstra"
    assert result["route_steps"][1]["result"]["rst_window"]["document_id"] == "graph"
    assert result["citations"] == ["https://example.test/graph.md#L42"]


def test_rst_rejects_seed_citations_that_were_never_selected():
    events = _rst_events()
    events[7]["item"]["text"] = json.dumps({"answer": "O(m log n).", "citations": [_URL]})
    with pytest.raises(AnswerError, match="ссылку"):
        _parse_route(events, rst=True)


def test_rst_rejects_a_read_from_a_window_that_has_been_replaced():
    events = _rst_events()
    read = events[6]["item"]
    read["arguments"]["section_id"] = "dijkstra"
    block = read["result"]["content"][0]
    payload = json.loads(block["text"])
    payload["section_id"] = "dijkstra"
    seed = json.loads(events[2]["item"]["result"]["content"][0]["text"])
    payload["fragments"] = seed["hits"][0]["fragments"]
    block["text"] = json.dumps(payload)
    with pytest.raises(AnswerError, match="открытого окна RST"):
        _parse_route(events, rst=True)


def _hybrid_rst_events():
    events = _rst_events()
    seed_block = events[2]["item"]["result"]["content"][0]
    seed = json.loads(seed_block["text"])
    seed["rst"]["documents"][0]["headings"].pop()
    heading = {"section_id": "neighbor", "parent_id": None, "title": "Второй документ"}
    seed["rst"]["links"] = [{
        "link_id": "link-1", "from_section_id": "dijkstra", "section_id": "neighbor",
        "document_id": "other", "title": "Второй документ", "direction": "outgoing", "headings": [heading],
    }]
    seed_block["text"] = json.dumps(seed)

    read = json.loads(events[6]["item"]["result"]["content"][0]["text"])
    follow = {
        "snapshot_id": "pinned", "link_id": "link-1", "section_id": "neighbor", "title_path": ["Второй документ"],
        "document": {"document_id": "other", "title": "Второй документ", "headings": [heading]},
        "rst_window": {"document_id": "other", "fragments": read["fragments"]},
        "rst_links": [], "next_offset": None, "remaining_calls": 6,
    }
    for event in events[3:5]:
        event["item"]["tool"] = "follow_link"
        event["item"]["arguments"] = {"link_id": "link-1", "missing_fact": "Нужна вторая часть ответа."}
        event["item"]["result"] = {"content": [{"type": "text", "text": json.dumps(follow)}]}
    return events


def test_hybrid_rst_can_cite_a_read_after_following_an_offered_link():
    result = _parse_route(_hybrid_rst_events(), rst=True, hybrid_rst=True)
    assert [step["tool"] for step in result["route_steps"]] == [
        "search_sections", "follow_link", "read_section",
    ]
    assert result["route_steps"][1]["result"]["document"]["document_id"] == "other"
    assert result["citations"] == ["https://example.test/graph.md#L42"]


def test_hybrid_rst_transcript_rejects_a_transition_that_was_not_offered():
    events = _hybrid_rst_events()
    events[4]["item"]["arguments"]["link_id"] = "unoffered-link"
    with pytest.raises(AnswerError, match="без предложенной ссылки"):
        _parse_route(events, rst=True, hybrid_rst=True)


def test_hybrid_rst_transcript_rejects_a_tree_that_drops_an_offered_heading():
    events = _hybrid_rst_events()
    block = events[2]["item"]["result"]["content"][0]
    search = json.loads(block["text"])
    search["rst"]["links"][0]["headings"].append({
        "section_id": "unreturned-heading", "parent_id": "neighbor", "title": "Подраздел",
    })
    block["text"] = json.dumps(search)
    with pytest.raises(AnswerError, match="другой документ"):
        _parse_route(events, rst=True, hybrid_rst=True)


def test_hybrid_rst_transcript_rejects_rebinding_an_offered_link():
    events = _hybrid_rst_events()
    initial = json.loads(events[2]["item"]["result"]["content"][0]["text"])
    block = events[4]["item"]["result"]["content"][0]
    followed = json.loads(block["text"])
    followed["rst_links"] = [{**initial["rst"]["links"][0], "document_id": "unexpected"}]
    block["text"] = json.dumps(followed)
    with pytest.raises(AnswerError, match="изменил уже предложенную ссылку"):
        _parse_route(events, rst=True, hybrid_rst=True)


@pytest.mark.parametrize("offset", [3201, -1])
def test_document_route_keeps_successful_evidence_when_a_later_read_fails(offset):
    events = _route_events()
    failed = events[6]["item"]
    failed["status"] = "failed"
    failed["error"] = {"message": "Section offset is past the end."}
    failed["arguments"]["offset"] = offset
    del failed["result"]
    events[7]["item"]["text"] = json.dumps({"answer": "O(m log n).", "citations": [_URL]})
    result = _parse_route(events)
    assert result["citations"] == [_URL]
    assert result["route_steps"][-1]["error"]
    assert "result" not in result["route_steps"][-1]


@pytest.mark.parametrize("change", ["overlap", "budget", "foreign snapshot", "incorrect section"])
def test_document_route_rejects_invalid_tool_proof(change):
    events = _route_events()
    budget = 8
    if change == "overlap":
        events[2], events[3] = events[3], events[2]
    elif change == "budget":
        budget = 2
    else:
        content = events[6]["item"]["result"]["content"][0]
        result = json.loads(content["text"])
        key = "snapshot_id" if change == "foreign snapshot" else "section_id"
        result[key] = "different"
        content["text"] = json.dumps(result)
    with pytest.raises(AnswerError):
        _parse_route(events, budget=budget)


@pytest.mark.parametrize(("retrieval", "rerank"), [("dense", False), ("full-text", True)])
def test_answer_query_runs_validated_read_only_command(tmp_path, monkeypatch, retrieval, rerank):
    (tmp_path / "manifest.json").write_text(json.dumps({"snapshot_id": "pinned"}), encoding="utf-8")

    codex = "/test/bin/codex" if rerank else "codex"

    def run(command, **kwargs):
        assert command[:2] == [codex, "exec"]
        assert "--ignore-user-config" in command
        assert command[command.index("--sandbox") + 1] == "read-only"
        assert 'web_search="disabled"' in command
        assert "shell_tool" in command
        assert "mcp_servers.l6_docs.enabled_tools=[\"search_sections\"]" in command
        prefix = "mcp_servers.l6_docs.args="
        server_args = json.loads(next(arg[len(prefix):] for arg in command if arg.startswith(prefix)))
        if rerank:
            assert server_args[-3:] == ["--retrieval", retrieval, "--rerank"]
        else:
            assert "--retrieval" not in server_args and "--rerank" not in server_args
        assert kwargs["timeout"] == 180
        schema = Path(command[command.index("--output-schema") + 1])
        assert set(json.loads(schema.read_text())["required"]) == {"answer", "citations"}
        return subprocess.CompletedProcess(command, 0, stdout=_stdout(_events()), stderr="")

    monkeypatch.setattr("rag_lab.gui_answer.subprocess.run", run)
    response = answer_query(
        tmp_path, tmp_path, query=_QUERY, mode="structure", k=3, extra_context=False, model="pinned-model",
        retrieval=retrieval, rerank=rerank, codex=codex,
    )
    assert response["citations"] == [_URL]
