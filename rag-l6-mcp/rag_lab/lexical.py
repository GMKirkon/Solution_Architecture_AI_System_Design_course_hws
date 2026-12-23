from __future__ import annotations

import re
import sqlite3
from threading import Lock
import unicodedata

from .contracts import SearchView


_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")
_TERM = re.compile(r"\w+(?:-\w+)*")


def _terms(text: str, *, index_characters: bool = False) -> list[str]:
    def split_cjk(match: re.Match[str]) -> str:
        value = match[0]
        parts = [value[i:i + 2] for i in range(len(value) - 1)]
        if index_characters or not parts:
            parts.extend(value)
        return " " + " ".join(parts) + " "

    normalized = unicodedata.normalize("NFKC", text).casefold()
    return _TERM.findall(_CJK.sub(split_cjk, normalized))


class FullTextIndex:
    def __init__(self, view: SearchView) -> None:
        self._view = view
        self._lock = Lock()
        connection = sqlite3.connect(":memory:", check_same_thread=False)
        try:
            connection.execute(
                """CREATE VIRTUAL TABLE chunks USING fts5(
                    body, tokenize = "unicode61 tokenchars '-_'"
                )"""
            )
            with connection:
                for row, chunk in enumerate(view.chunks, start=1):
                    document = view.documents[chunk["document_id"]]["text"]
                    text = "\n\n".join(document[start:end] for start, end in chunk["ranges"])
                    terms = " ".join(_terms(text, index_characters=True))
                    connection.execute("INSERT INTO chunks (rowid, body) VALUES (?, ?)", (row, terms))
        except sqlite3.OperationalError as exc:
            connection.close()
            raise ValueError(f"Could not build SQLite FTS5 index: {exc}") from exc
        self._connection = connection

    def scores(self, view: SearchView, query: str) -> dict[int, float]:
        if view is not self._view:
            raise ValueError("Full-text index is bound to a different search view")
        terms = dict.fromkeys(_terms(query))
        if not terms:
            return {}
        expression = " OR ".join(f'"{term}"' for term in terms)
        with self._lock:
            rows = self._connection.execute(
                "SELECT rowid, -bm25(chunks) FROM chunks WHERE chunks MATCH ?", (expression,),
            ).fetchall()
        return {rowid - 1: score for rowid, score in rows}
