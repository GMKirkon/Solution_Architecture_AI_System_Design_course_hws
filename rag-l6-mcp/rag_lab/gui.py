"""Local browser interface for the pinned RAG corpora."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import sys
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit
import webbrowser

from rag_lab.contracts import SearchView
from rag_lab.gui_answer import DOCUMENT_ROUTE_BUDGET, AnswerError, answer_query
from rag_lab.index import load_index
from rag_lab.lexical import FullTextIndex
from rag_lab.search import search_sections


_PROJECT = Path(__file__).resolve().parents[1]
_ASSETS = Path(__file__).with_name("gui_assets")
_CODEX_DESKTOP = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"
_MODES = ("baseline", "structure")
_RETRIEVALS = ("dense", "full-text", "hybrid")
_MAX_BODY = 32 * 1024
_FILES = {
    "/": ("index.html", "text/html"),
    "/app.css": ("app.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}
_INDEXES = {
    "algorithms-expanded": ("Спортивное программирование · расширенный", _PROJECT / "artifacts/expanded-index"),
    "algorithms": ("Спортивное программирование", _PROJECT / "artifacts/index"),
    "postgresql": ("PostgreSQL 17", _PROJECT / "artifacts/corpora/postgresql/index"),
    "python": ("Python 3.12.13", _PROJECT / "artifacts/corpora/python/index"),
    "pro-git": ("Pro Git", _PROJECT / "artifacts/corpora/pro-git/index"),
    "constitution": ("Конституция РФ · 2020", _PROJECT / "artifacts/corpora/constitution/index"),
    "django": ("Django 5.2", _PROJECT / "artifacts/corpora/django/index"),
}


@dataclass(frozen=True)
class Request:
    query: str
    mode: str
    k: int
    extra_context: bool
    corpus: str | None = None
    document_route: bool = False
    rst: bool = False
    hybrid_rst: bool = False
    retrieval: str = "dense"

    @classmethod
    def parse(cls, body: bytes) -> Request:
        try:
            fields = json.loads(body)
        except (UnicodeError, ValueError) as exc:
            raise ValueError("Запрос должен быть в формате JSON.") from exc
        if not isinstance(fields, dict):
            raise ValueError("Ожидается объект запроса.")
        query = fields.get("query")
        mode = fields.get("mode", "structure")
        k = fields.get("k", 5)
        extra = fields.get("extra_context", False)
        corpus = fields.get("corpus")
        document_route = fields.get("document_route", False)
        rst = fields.get("rst", False)
        hybrid_rst = fields.get("hybrid_rst", False)
        retrieval = fields.get("retrieval", "dense")
        if not isinstance(query, str) or not query.strip() or len(query) > 2000:
            raise ValueError("Введи вопрос длиной от 1 до 2000 символов.")
        if mode not in _MODES:
            raise ValueError("Выбери baseline или structure.")
        if retrieval not in _RETRIEVALS:
            raise ValueError("Неизвестный метод поиска.")
        if type(k) is not int or not 1 <= k <= 10:
            raise ValueError("Число результатов должно быть целым от 1 до 10.")
        if type(extra) is not bool:
            raise ValueError("Дополнительный контекст должен быть включён или выключен.")
        if corpus is not None and not isinstance(corpus, str):
            raise ValueError("Выбери корпус из списка.")
        if type(document_route) is not bool:
            raise ValueError("Укажи, требуется ли исследование по разделам.")
        if type(rst) is not bool:
            raise ValueError("Укажи, требуется ли исследование по RST.")
        if type(hybrid_rst) is not bool:
            raise ValueError("Укажи, требуется ли гибридный RST.")
        rst = rst or hybrid_rst
        return cls(query.strip(), mode, k, extra, corpus, document_route or rst, rst, hybrid_rst, retrieval)


class AnswerBusyError(RuntimeError):
    """Only one Codex turn runs at a time in this local UI."""


@dataclass(frozen=True)
class Corpus:
    label: str
    index: Path
    views: dict[str, SearchView]
    full_text: dict[str, FullTextIndex] = field(default_factory=dict)


class Application:
    def __init__(
        self, indexes: dict[str, tuple[str, Path]], hf_home: Path, model: str, encoder, *,
        skip_unavailable: bool = False, reasoning_effort: str | None = None, codex: str = "codex",
    ) -> None:
        self.hf_home = hf_home
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.codex = codex
        self.encoder = encoder
        self.corpora: dict[str, Corpus] = {}
        for key, (label, index) in indexes.items():
            try:
                views = {mode: load_index(index, mode, encoder.identity) for mode in _MODES}
            except (OSError, KeyError, TypeError, ValueError) as exc:
                if not skip_unavailable:
                    raise ValueError(f"{label} ({index}): {exc}") from exc
                print(f"GUI · {label} ({index}): {exc}", file=sys.stderr)
                continue
            self.corpora[key] = Corpus(label, index, views)
        if not self.corpora:
            raise ValueError("Не найдено ни одного доступного индекса.")
        self.default_corpus = next(iter(self.corpora))
        self._search_lock = Lock()
        self._answer_lock = Lock()

    def status(self) -> dict:
        corpora = []
        for key, corpus in self.corpora.items():
            view = corpus.views["structure"]
            corpora.append({
                "id": key,
                "label": corpus.label,
                "snapshot_id": view.snapshot_id,
                "documents": len(view.documents),
                "sections": len(view.sections),
            })
        return {
            **corpora[0],
            "default_corpus": self.default_corpus,
            "corpora": corpora,
            "answer_model": self.model,
            "answer_effort": self.reasoning_effort,
            "codex_available": shutil.which(self.codex) is not None,
        }

    def _corpus(self, request: Request) -> Corpus:
        key = self.default_corpus if request.corpus is None else request.corpus
        if key not in self.corpora:
            raise ValueError("Выбери корпус из списка.")
        return self.corpora[key]

    def search(self, request: Request) -> dict:
        corpus = self._corpus(request)
        view = corpus.views[request.mode]
        with self._search_lock:
            full_text = None
            if request.retrieval != "dense":
                if request.mode not in corpus.full_text:
                    corpus.full_text[request.mode] = FullTextIndex(view)
                full_text = corpus.full_text[request.mode]
            return search_sections(
                view,
                None if request.retrieval == "full-text" else self.encoder.encode_query,
                request.query,
                request.k,
                extra_context=request.extra_context,
                full_text=full_text,
                hybrid=request.retrieval == "hybrid",
            )

    def answer(self, request: Request) -> dict:
        corpus = self._corpus(request)
        if not self._answer_lock.acquire(blocking=False):
            raise AnswerBusyError("Codex уже отвечает на другой запрос.")
        try:
            result = answer_query(
                corpus.index,
                self.hf_home,
                query=request.query,
                mode=request.mode,
                k=request.k,
                extra_context=request.extra_context,
                model=self.model,
                retrieval=request.retrieval,
                route_budget=DOCUMENT_ROUTE_BUDGET if request.document_route else 0,
                reasoning_effort=self.reasoning_effort,
                codex=self.codex,
                rst=request.rst,
                hybrid_rst=request.hybrid_rst,
            )
            if result["retrieval"]["snapshot_id"] != corpus.views[request.mode].snapshot_id:
                raise AnswerError("Снимок индекса сменился. Перезапусти интерфейс и повтори запрос.")
            return result
        finally:
            self._answer_lock.release()


class LocalServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], app: Application):
        self.app = app
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    server: LocalServer

    def _address_allowed(self) -> bool:
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") not in hosts or (
            origin is not None and origin not in {f"http://{host}" for host in hosts}
        ):
            self._json(HTTPStatus.FORBIDDEN, {"error": "Интерфейс доступен с локального адреса."})
            return False
        return True

    def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
        )
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _json(self, status: HTTPStatus, data: dict) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        if not self._address_allowed():
            return
        path = urlsplit(self.path).path
        if path == "/api/status":
            self._json(HTTPStatus.OK, self.server.app.status())
        elif path == "/favicon.ico":
            self._send(HTTPStatus.NO_CONTENT, b"", "image/x-icon")
        elif path in _FILES:
            filename, content_type = _FILES[path]
            self._send(HTTPStatus.OK, (_ASSETS / filename).read_bytes(), f"{content_type}; charset=utf-8")
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Страница не найдена."})

    def do_POST(self) -> None:
        if not self._address_allowed():
            return
        path = urlsplit(self.path).path
        if path not in ("/api/search", "/api/answer"):
            self._json(HTTPStatus.NOT_FOUND, {"error": "Страница не найдена."})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Используй формат JSON."})
            return
        self.connection.settimeout(15)
        started = perf_counter()
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= _MAX_BODY or self.headers.get("Transfer-Encoding"):
                raise ValueError("Недопустимый размер запроса.")
            request = Request.parse(self.rfile.read(length))
            operation = self.server.app.search if path == "/api/search" else self.server.app.answer
            result = operation(request)
        except (TimeoutError, ValueError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc) or "Не удалось прочитать запрос."})
        except AnswerBusyError as exc:
            self._json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except AnswerError as exc:
            self._json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
        else:
            self._json(HTTPStatus.OK, {**result, "elapsed_ms": round((perf_counter() - started) * 1000)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, help="Open only this index instead of the available corpora")
    parser.add_argument("--hf-home", type=Path, default=_PROJECT / "artifacts/hf")
    parser.add_argument("--codex", help="Codex CLI executable, defaults to the desktop CLI or codex on PATH")
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--reasoning-effort", help="Override the reasoning effort for Codex answers")
    parser.add_argument("--port", type=int, default=8765, help="Local port, or 0 for an available port")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    os.environ["HF_HOME"] = str(args.hf_home.resolve())

    from rag_lab.embeddings import E5Encoder

    try:
        if args.index is None:
            indexes = {key: entry for key, entry in _INDEXES.items() if (entry[1] / "manifest.json").is_file()}
        else:
            index = args.index.resolve(strict=True)
            key, label = next(
                ((key, label) for key, (label, path) in _INDEXES.items() if path.resolve() == index),
                ("custom", index.name),
            )
            indexes = {key: (label, index)}
        app = Application(
            indexes, args.hf_home.resolve(), args.model, E5Encoder(), skip_unavailable=args.index is None,
            reasoning_effort=args.reasoning_effort, codex=args.codex or shutil.which(_CODEX_DESKTOP) or "codex",
        )
        server = LocalServer(("127.0.0.1", args.port), app)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"GUI: {exc}\n")

    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"GUI · {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
