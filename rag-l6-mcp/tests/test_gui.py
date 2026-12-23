import json
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from rag_lab.gui import Application, LocalServer, Request as GuiRequest
from rag_lab.gui_answer import DOCUMENT_ROUTE_BUDGET, AnswerError


class FakeApplication:
    requests = []

    def status(self):
        return {"documents": 20}

    def search(self, request):
        self.requests.append(("search", request))
        return {"hits": [], "mode": request.mode}

    def answer(self, request):
        self.requests.append(("answer", request))
        return {"answer": "fixture"}


@pytest.fixture
def app_url():
    app = FakeApplication()
    app.requests = []
    with LocalServer(("127.0.0.1", 0), app) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", app
        finally:
            server.shutdown()
            thread.join()


def post(base, route, payload, **headers):
    request = Request(
        base + route,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **headers},
    )
    return json.load(urlopen(request, timeout=5))


def test_serves_local_assets_and_status(app_url):
    base, _ = app_url
    with urlopen(base + "/", timeout=5) as response:
        html = response.read()
        assert b"/app.js" in html
        assert b'id="compare-methods-toggle"' in html
        assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    with urlopen(base + "/app.css", timeout=5) as response:
        assert response.headers.get_content_type() == "text/css"
    with urlopen(base + "/api/status", timeout=5) as response:
        assert json.load(response)["documents"] == 20


def test_routes_same_query_options_to_search_and_answer(app_url):
    base, app = app_url
    data = {"query": "  Дейкстра  ", "mode": "baseline", "k": 3, "extra_context": True, "retrieval": "hybrid"}
    assert post(base, "/api/search", data)["mode"] == "baseline"
    assert post(base, "/api/answer", data)["answer"] == "fixture"
    assert [operation for operation, _ in app.requests] == ["search", "answer"]
    assert app.requests[0][1] == app.requests[1][1]
    assert app.requests[0][1].query == "Дейкстра"
    assert app.requests[0][1].extra_context is True
    assert app.requests[0][1].retrieval == "hybrid"
    assert app.requests[1][1].document_route is False
    assert post(base, "/api/answer", {**data, "document_route": True})["answer"] == "fixture"
    assert app.requests[2][1].document_route is True
    assert app.requests[2][1].rst is False
    assert post(base, "/api/answer", {**data, "rst": True})["answer"] == "fixture"
    assert app.requests[3][1].document_route is True
    assert app.requests[3][1].rst is True
    assert app.requests[3][1].hybrid_rst is False
    assert post(base, "/api/answer", {**data, "hybrid_rst": True})["answer"] == "fixture"
    assert app.requests[4][1].document_route is True
    assert app.requests[4][1].rst is True
    assert app.requests[4][1].hybrid_rst is True


def test_search_and_answer_use_the_requested_corpus_without_changing_the_default(monkeypatch):
    def load_index(index, mode, identity):
        return SimpleNamespace(snapshot_id=index.name, mode=mode, documents={}, sections={})

    def search(view, encode_query, query, k, *, extra_context, full_text, hybrid):
        return {"snapshot_id": view.snapshot_id, "mode": view.mode}

    def answer(index, hf_home, *, query, mode, k, extra_context, model, retrieval, route_budget, reasoning_effort,
               rst, hybrid_rst, codex):
        assert codex == "/test/bin/codex"
        assert retrieval == "dense"
        used_indexes.append((index, route_budget, rst, hybrid_rst))
        return {"retrieval": {"snapshot_id": index.name}}

    used_indexes = []
    monkeypatch.setattr("rag_lab.gui.load_index", load_index)
    monkeypatch.setattr("rag_lab.gui.search_sections", search)
    monkeypatch.setattr("rag_lab.gui.answer_query", answer)
    indexes = {"algorithms": ("Algorithms", Path("algorithms-index")), "python": ("Python", Path("python-index"))}
    app = Application(
        indexes, Path("hf"), "model", SimpleNamespace(identity={}, encode_query=None), codex="/test/bin/codex",
    )
    default = GuiRequest("same query", "structure", 5, False)
    python = GuiRequest("same query", "baseline", 5, False, "python")

    assert app.status()["default_corpus"] == "algorithms"
    assert [entry["id"] for entry in app.status()["corpora"]] == ["algorithms", "python"]
    assert app.search(default)["snapshot_id"] == "algorithms-index"
    assert app.search(python) == {"snapshot_id": "python-index", "mode": "baseline"}
    assert app.answer(python)["retrieval"]["snapshot_id"] == "python-index"
    assert app.answer(default)["retrieval"]["snapshot_id"] == "algorithms-index"
    assert app.answer(GuiRequest("same query", "baseline", 5, False, "python", True))[
        "retrieval"
    ]["snapshot_id"] == "python-index"
    rst = GuiRequest.parse(b'{"query": "same query", "corpus": "python", "rst": true}')
    assert app.answer(rst)["retrieval"]["snapshot_id"] == "python-index"
    hybrid_rst = GuiRequest.parse(b'{"query": "same query", "corpus": "python", "hybrid_rst": true}')
    assert app.answer(hybrid_rst)["retrieval"]["snapshot_id"] == "python-index"
    assert used_indexes == [
        (Path("python-index"), 0, False, False),
        (Path("algorithms-index"), 0, False, False),
        (Path("python-index"), DOCUMENT_ROUTE_BUDGET, False, False),
        (Path("python-index"), DOCUMENT_ROUTE_BUDGET, True, False),
        (Path("python-index"), DOCUMENT_ROUTE_BUDGET, True, True),
    ]
    assert app.search(default)["snapshot_id"] == "algorithms-index"

    unknown = GuiRequest("same query", "structure", 5, False, "missing")
    for operation in (app.search, app.answer):
        with pytest.raises(ValueError, match="корпус"):
            operation(unknown)

    monkeypatch.setattr("rag_lab.gui.answer_query", lambda *args, **kwargs: {
        "retrieval": {"snapshot_id": "algorithms-index"},
    })
    with pytest.raises(AnswerError, match="Снимок индекса сменился"):
        app.answer(python)


def test_retrieval_methods_use_the_correct_scorers_and_share_a_lexical_index(monkeypatch):
    def load_index(index, mode, identity):
        return SimpleNamespace(snapshot_id=index.name, mode=mode)

    def build_lexical(view):
        lexical_views.append(view)
        return SimpleNamespace(view=view)

    def search(view, encode_query, query, k, *, extra_context, full_text, hybrid):
        search_calls.append((encode_query, full_text, hybrid))
        return {"snapshot_id": view.snapshot_id}

    def answer(index, hf_home, *, retrieval, **kwargs):
        answer_methods.append(retrieval)
        return {"retrieval": {"snapshot_id": index.name}}

    def encode_query(query):
        return query

    lexical_views, search_calls, answer_methods = [], [], []
    monkeypatch.setattr("rag_lab.gui.load_index", load_index)
    monkeypatch.setattr("rag_lab.gui.FullTextIndex", build_lexical)
    monkeypatch.setattr("rag_lab.gui.search_sections", search)
    monkeypatch.setattr("rag_lab.gui.answer_query", answer)
    app = Application(
        {"python": ("Python", Path("python-index"))}, Path("hf"), "model",
        SimpleNamespace(identity={}, encode_query=encode_query),
    )
    for method in ("dense", "full-text", "hybrid"):
        request = GuiRequest.parse(json.dumps({"query": "same query", "retrieval": method}).encode())
        assert app.search(request)["snapshot_id"] == "python-index"
        assert app.answer(request)["retrieval"]["snapshot_id"] == "python-index"

    assert answer_methods == ["dense", "full-text", "hybrid"]
    assert lexical_views == [app.corpora["python"].views["structure"]]
    lexical = search_calls[1][1]
    assert search_calls == [(encode_query, None, False), (None, lexical, False), (encode_query, lexical, True)]


def test_discovery_keeps_ready_corpora_when_another_index_is_incomplete(monkeypatch, capsys):
    def load_index(index, mode, identity):
        if index.name == "incomplete":
            raise FileNotFoundError("vectors.npy")
        return SimpleNamespace(snapshot_id=index.name, documents={}, sections={})

    monkeypatch.setattr("rag_lab.gui.load_index", load_index)
    encoder = SimpleNamespace(identity={})
    indexes = {"python": ("Python", Path("incomplete")), "django": ("Django", Path("ready"))}

    app = Application(indexes, Path("hf"), "model", encoder, skip_unavailable=True)
    assert app.status()["default_corpus"] == "django"
    assert [entry["id"] for entry in app.status()["corpora"]] == ["django"]
    assert "vectors.npy" in capsys.readouterr().err
    with pytest.raises(ValueError, match="Python .*vectors.npy"):
        Application(indexes, Path("hf"), "model", encoder)


def test_rejects_bad_query_and_foreign_web_origin_before_running_the_model(app_url):
    base, app = app_url
    for data in ({"query": " ", "k": 5}, {"query": "question", "k": True},
                 {"query": "question", "mode": "other"}, {"query": "question", "corpus": []},
                 {"query": "question", "retrieval": "rrf"}, {"query": "question", "retrieval": []}):
        with pytest.raises(HTTPError) as error:
            post(base, "/api/search", data)
        assert error.value.code == 400
    with pytest.raises(HTTPError) as error:
        post(base, "/api/answer", {"query": "question", "document_route": "true"})
    assert error.value.code == 400
    with pytest.raises(HTTPError) as error:
        post(base, "/api/answer", {"query": "question", "rst": "true"})
    assert error.value.code == 400
    with pytest.raises(HTTPError) as error:
        post(base, "/api/answer", {"query": "question", "hybrid_rst": "true"})
    assert error.value.code == 400
    with pytest.raises(HTTPError) as error:
        post(base, "/api/answer", {"query": "question"}, Origin="https://example.com")
    assert error.value.code == 403
    assert not app.requests
