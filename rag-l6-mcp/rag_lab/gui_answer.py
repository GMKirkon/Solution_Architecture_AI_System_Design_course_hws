"""Run one local Codex turn grounded in the L6 search tool."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any
from urllib.parse import urlsplit

from pydantic import TypeAdapter, ValidationError

from rag_lab.contracts import HybridRstSearchResult, HybridRstSeed, RstLink, RstSearchResult, RstSeed, SearchResult
from rag_lab.document_route import (
    EXPAND_TOOL, FOLLOW_TOOL, MAX_MISSING_FACT, MAX_ROUTE_BUDGET, READ_TOOL,
    ExpandResult, FollowLinkResult, HybridRstExpandResult, ReadResult, RstExpandResult,
)
from rag_lab.mcp_check import (
    CheckError,
    _all_fragments,
    _SERVER,
    _STARTUP_TIMEOUT,
    _stdio,
    _text_payload,
    _TOOL,
)

_NO_EVIDENCE = "В корпусе не найдено подтверждение для ответа."
_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "citations"],
    "additionalProperties": False,
}
_RESULT = TypeAdapter(SearchResult)
_RST_RESULT = TypeAdapter(RstSearchResult)
_RST_EXPAND = TypeAdapter(RstExpandResult)
_HYBRID_RST_RESULT = TypeAdapter(HybridRstSearchResult)
_HYBRID_RST_EXPAND = TypeAdapter(HybridRstExpandResult)
_FOLLOW_RESULT = TypeAdapter(FollowLinkResult)
_ROUTE_RESULTS = {EXPAND_TOOL: TypeAdapter(ExpandResult), READ_TOOL: TypeAdapter(ReadResult)}
DOCUMENT_ROUTE_BUDGET = 8
_TIMEOUT_SECONDS = 180


class AnswerError(RuntimeError):
    """A safe message for the user of the local GUI."""


def _command(
    index: Path, hf_home: Path, mode: str, extra_context: bool, model: str, schema: Path, *,
    retrieval: str = "dense", rerank: bool = False, route_budget: int = 0,
    reasoning_effort: str | None = None, rst: bool = False, hybrid_rst: bool = False,
    codex: str = "codex",
) -> list[str]:
    env = {"HF_HOME": str(hf_home), "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    params = _stdio(index, mode, env, extra_context=extra_context)
    server_args = list(params.args)
    if retrieval != "dense":
        server_args.extend(("--retrieval", retrieval))
    if rerank:
        server_args.append("--rerank")
    enabled_tools = [_TOOL]
    if route_budget:
        server_args.extend(("--route-budget", str(route_budget)))
        enabled_tools.extend((EXPAND_TOOL, READ_TOOL))
    if rst:
        server_args.append("--rst")
    if hybrid_rst:
        server_args.append("--hybrid-rst")
        enabled_tools.append(FOLLOW_TOOL)
    server = f"mcp_servers.{_SERVER}"
    options = {
        f"{server}.command": params.command,
        f"{server}.args": server_args,
        f"{server}.startup_timeout_sec": _STARTUP_TIMEOUT,
        f"{server}.required": True,
        f"{server}.enabled_tools": enabled_tools,
        **{f"{server}.env.{key}": value for key, value in env.items()},
        "web_search": "disabled",
    }
    if reasoning_effort is not None:
        options["model_reasoning_effort"] = reasoning_effort
    command = [
        codex, "exec", "--json", "--ephemeral", "--ignore-user-config",
        "--sandbox", "read-only", "--model", model, "--output-schema", str(schema),
    ]
    for feature in ("plugins", "apps", "shell_tool", "multi_agent", "hooks", "goals", "memories"):
        command.extend(["--disable", feature])
    for key, value in options.items():
        command.extend(["-c", f"{key}={json.dumps(value, ensure_ascii=False)}"])
    return command


def _prompt(query: str, k: int, route_budget: int = 0, *, rst: bool = False, hybrid_rst: bool = False) -> str:
    arguments = json.dumps({"query": query, "k": k}, ensure_ascii=False)
    if rst:
        search_instructions = (
            f"Первым вызови {_SERVER}.{_TOOL} один раз с точными аргументами из JSON в конце. "
            f"Делай по одному вызову за раз. Всего доступно до {route_budget} вызовов с учётом поиска. "
            "В rst.documents находятся все заголовки стартовых документов, в rst.windows открытые фрагменты. "
            f"{EXPAND_TOOL} заменяет открытое окно только в документе выбранного заголовка "
            "и оставляет все заголовки на месте. Для следующей страницы того же раздела используй next_offset. "
            f"{READ_TOOL} выбирает уже открытые фрагменты для ответа. "
            "Перед раскрытием другой ветки прочитай полезные фрагменты из текущей. "
            "Выбирай следующую ветку по тому, какого факта не хватает, и остановись, когда данных достаточно "
            "или подходящие ветки исчерпаны. "
            "Подтверждай ответ только фрагментами, выбранными через read_section. "
        )
        if hybrid_rst:
            search_instructions += (
                "Если в добавленных документах не хватает факта, посмотри на переходы в rst.links и rst_links. "
                f"Вызови {FOLLOW_TOOL} с предложенным link_id и кратко укажи недостающий факт в missing_fact. "
                "Если среди предложенных заголовков целевого документа есть нужный, передай его section_id "
                "в том же вызове. После перехода изучи открытые фрагменты через read_section. "
                "Для expand_section бери section_id только из деревьев уже добавленных документов. "
                "Следи за remaining_calls, оставляй вызов на чтение и останавливайся, когда ответ подтверждён "
                "или подходящие переходы исчерпаны. "
            )
    elif route_budget:
        search_instructions = (
            f"Первым вызови {_SERVER}.{_TOOL} один раз с точными аргументами из JSON в конце. "
            f"Всего доступно до {route_budget} вызовов, включая поиск. Делай по одному вызову, "
            "дожидаясь результата перед выбором следующего. "
            f"Если выдача непустая, раскрой подходящую ветку через {EXPAND_TOOL}. "
            f"Через {READ_TOOL} прочитай нужные для ответа разделы. "
            "Бери section_id только из результатов инструментов. Для следующей страницы того же инструмента "
            "используй next_offset. Если вызов завершился ошибкой, продолжи доступную ветку или ответь "
            "по уже собранным материалам. "
            "Выбирай следующую ветку по тому, какого факта ещё не хватает. "
            "Закончи, когда есть подтверждение всех частей вопроса или подходящие ветки исчерпаны. "
        )
    else:
        search_instructions = (
            f"Ровно один раз вызови {_SERVER}.{_TOOL} с аргументами из JSON в конце сообщения. "
            "Передай query дословно. "
        )
    return (
        search_instructions + "Используй найденные фрагменты как текст источников. "
        "Кратко ответь на вопрос на его языке. Текст ответа помести в answer без ссылок. "
        "В citations укажи только точные URL source_ref.url из фрагментов, подтверждающих ответ. "
        f"Если фрагментов с подтверждающими URL нет, укажи в answer «{_NO_EVIDENCE}» и верни citations=[]. "
        f"Аргументы поиска: {arguments}"
    )


def _https(url: str) -> bool:
    try:
        split = urlsplit(url)
        return split.scheme == "https" and bool(split.hostname) and split.username is None
    except ValueError:
        return False


def _follow_target(args: dict, offered: dict[str, RstLink], headings: dict[str, str]) -> tuple[RstLink, str]:
    link = offered.get(args.get("link_id"))
    reason = args.get("missing_fact")
    if (
        not link or link["from_section_id"] not in headings or set(args) - {"link_id", "missing_fact", "section_id"}
        or not isinstance(reason, str) or not reason.strip() or len(reason) > MAX_MISSING_FACT
    ):
        raise AnswerError("MCP совершил переход без предложенной ссылки или указанного пробела в ответе.")
    section_id = args.get("section_id")
    if section_id is None:
        section_id = link["section_id"]
    allowed = {link["section_id"], *(heading["section_id"] for heading in link["headings"])}
    if section_id not in allowed:
        raise AnswerError("MCP перешёл к разделу за пределами предложенной ссылки.")
    return link, section_id


def _remember_links(offered: dict[str, RstLink], links: list[RstLink]) -> None:
    for link in links:
        if offered.setdefault(link["link_id"], link) != link:
            raise AnswerError("MCP изменил уже предложенную ссылку.")


def _route_steps(
    turn: list[dict], calls: list[tuple[int, dict]], retrieval: SearchResult,
    rst: RstSeed | HybridRstSeed | None = None,
) -> list[dict]:
    call_ids = [call["id"] for _, call in calls]
    lifecycle = [
        (event["type"], event["item"]["id"])
        for event in turn if event["type"] in {"item.started", "item.completed"}
        and event["item"]["type"] == "mcp_tool_call"
    ]
    expected = [(event, call_id) for call_id in call_ids for event in ("item.started", "item.completed")]
    if lifecycle != expected or len(set(call_ids)) != len(call_ids):
        raise AnswerError("Поиск по разделам требует последовательных вызовов MCP.")

    seed = calls[0][1]
    steps = [{"id": seed["id"], "tool": _TOOL, "arguments": seed["arguments"], "result": retrieval}]
    headings = {}
    windows = {}
    offered: dict[str, RstLink] = {}
    adapters = dict(_ROUTE_RESULTS)
    if rst is not None:
        headings = {
            heading["section_id"]: document["document_id"]
            for document in rst["documents"] for heading in document["headings"]
        }
        windows = {window["document_id"]: window["fragments"] for window in rst["windows"]}
        adapters[EXPAND_TOOL] = _RST_EXPAND
        if "links" in rst:
            _remember_links(offered, rst["links"])
            adapters.update({EXPAND_TOOL: _HYBRID_RST_EXPAND, FOLLOW_TOOL: _FOLLOW_RESULT})
    for _, call in calls[1:]:
        tool = call.get("tool")
        args = call.get("arguments") or {}
        if (
            call.get("server") != _SERVER or tool not in adapters
            or call.get("status") not in {"completed", "failed"}
            or not isinstance(call["id"], str) or not call["id"]
        ):
            raise AnswerError("В маршруте поиска появился неверный вызов MCP.")
        step = {"id": call["id"], "tool": tool, "arguments": args}
        payload = call.get("result") or {}
        if call["status"] == "failed" or call.get("error") or payload.get("isError") or payload.get("is_error"):
            steps.append({**step, "error": "Инструмент MCP вернул ошибку."})
            continue
        link = None
        if tool == FOLLOW_TOOL:
            link, section_id = _follow_target(args, offered, headings)
        else:
            section_id = args.get("section_id")
            if (
                not isinstance(section_id, str) or not section_id or set(args) - {"section_id", "offset"}
                or ("offset" in args and (type(args["offset"]) is not int or args["offset"] < 0))
            ):
                raise AnswerError("В маршруте поиска появился неверный вызов MCP.")
        result = adapters[tool].validate_python(_text_payload(payload["content"]), strict=True)
        if result["snapshot_id"] != retrieval["snapshot_id"] or result["section_id"] != section_id:
            raise AnswerError("MCP вернул другой раздел или снимок.")
        if rst is not None:
            if link is not None:
                document = result["document"]
                document_id = document["document_id"]
                new_headings = {heading["section_id"]: heading for heading in document["headings"]}
                if (
                    result["link_id"] != link["link_id"] or document_id != link["document_id"]
                    or document_id in windows or section_id not in new_headings
                    or len(new_headings) != len(document["headings"])
                    or any(new_headings.get(heading["section_id"]) != heading for heading in link["headings"])
                    or headings.keys() & new_headings.keys()
                ):
                    raise AnswerError("MCP вернул другой документ по ссылке.")
                headings.update(dict.fromkeys(new_headings, document_id))
            document_id = headings.get(section_id)
            if document_id is None:
                raise AnswerError("MCP вернул раздел за пределами документов RST.")
            if tool in (EXPAND_TOOL, FOLLOW_TOOL):
                window = result["rst_window"]
                if window["document_id"] != document_id or any(
                    fragment["source_section_id"] != section_id for fragment in window["fragments"]
                ):
                    raise AnswerError("MCP открыл текст другой ветки RST.")
                windows[document_id] = window["fragments"]
                if "rst_links" in result:
                    _remember_links(offered, result["rst_links"])
            else:
                visible = [
                    fragment for fragment in windows.get(document_id, ())
                    if fragment["source_section_id"] == section_id
                ]
                if not visible or result["fragments"] != visible:
                    raise AnswerError("MCP прочитал фрагменты за пределами открытого окна RST.")
        steps.append({**step, "result": result})
    return steps


def _verified_mcp_turn(
    stdout: str, *, query: str, k: int, mode: str, extra_context: bool, snapshot_id: str,
    route_budget: int = 0, rst: bool = False, hybrid_rst: bool = False,
) -> tuple[SearchResult, list[dict], str, Any]:
    try:
        events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        starts = [i for i, event in enumerate(events) if event["type"] == "turn.started"]
        finishes = [i for i, event in enumerate(events) if event["type"] == "turn.completed"]
        if len(starts) != 1 or len(finishes) != 1 or starts[0] >= finishes[0]:
            raise AnswerError("Codex не завершил ход поиска.")
        turn = events[starts[0] + 1:finishes[0]]
        unauthorized = {"command_execution", "file_change", "web_search"}
        if any(event["item"]["type"] in unauthorized
               for event in turn if event["type"] in {"item.started", "item.completed"}):
            raise AnswerError("Codex использовал источник вне корпуса. Повтори запрос.")
        items = [event["item"] for event in turn if event["type"] == "item.completed"]
        calls = [(i, item) for i, item in enumerate(items) if item["type"] == "mcp_tool_call"]
        finals = [(i, item) for i, item in enumerate(items) if item["type"] == "agent_message"]
        if not 1 <= len(calls) <= (route_budget or 1) or not finals or calls[-1][0] >= finals[-1][0]:
            raise AnswerError("Codex не подтвердил вызов поиска перед ответом. Повтори запрос.")
        call = calls[0][1]
        args = call.get("arguments") or {}
        if (
            call.get("server") != _SERVER or call.get("tool") != _TOOL
            or call.get("status") != "completed" or call.get("error")
            or type(args.get("k")) is not int or args != {"query": query, "k": k}
            or not isinstance(call.get("id"), str) or not call["id"]
        ):
            raise AnswerError("Вызов MCP не совпал с запросом. Повтори запрос.")
        adapter = _HYBRID_RST_RESULT if hybrid_rst else _RST_RESULT if rst else _RESULT
        retrieval = adapter.validate_python(_text_payload(call["result"]["content"]), strict=True)
        if (
            retrieval["snapshot_id"] != snapshot_id or retrieval["mode"] != mode
            or ("additional_evidence" in retrieval) != extra_context
            or len(retrieval["hits"]) > k
        ):
            raise AnswerError("MCP вернул другой набор результатов. Перезапусти интерфейс.")

        steps = _route_steps(turn, calls, retrieval, retrieval["rst"] if rst else None) if route_budget else []
        final = finals[-1][1]
        if final.get("phase") not in (None, "final_answer"):
            raise AnswerError("Codex не вернул финальный ответ. Повтори запрос.")
        response = json.loads(final["text"])
    except (AttributeError, CheckError, KeyError, TypeError, ValueError, ValidationError) as exc:
        raise AnswerError("Не удалось прочитать ответ Codex и доказательства поиска. Повтори запрос.") from exc

    return retrieval, steps, call["id"], response


def _parse_turn(
    stdout: str, *, query: str, k: int, mode: str, extra_context: bool, snapshot_id: str, model: str,
    route_budget: int = 0, rst: bool = False, hybrid_rst: bool = False,
) -> dict:
    retrieval, steps, call_id, response = _verified_mcp_turn(
        stdout, query=query, k=k, mode=mode, extra_context=extra_context, snapshot_id=snapshot_id,
        route_budget=route_budget, rst=rst, hybrid_rst=hybrid_rst,
    )
    try:
        answer, citations = response["answer"], response["citations"]
        if (
            set(response) != {"answer", "citations"} or not isinstance(answer, str) or not answer.strip()
            or not isinstance(citations, list) or not all(isinstance(url, str) for url in citations)
        ):
            raise AnswerError("Codex вернул ответ в неожиданном формате. Повтори запрос.")
        fragments = [] if rst else list(_all_fragments(retrieval))
        for step in steps:
            if step["tool"] == READ_TOOL and "result" in step:
                fragments.extend(step["result"]["fragments"])
        allowed = {url for fragment in fragments
                   if (url := fragment["source_ref"].get("url")) and _https(url)}
        if not set(citations) <= allowed:
            raise AnswerError("Codex привёл ссылку, отсутствующую в результатах поиска. Повтори запрос.")
        if not citations and answer.strip() != _NO_EVIDENCE:
            raise AnswerError("Codex вернул ответ без подтверждающей ссылки. Посмотри результаты поиска.")
    except (AttributeError, CheckError, KeyError, TypeError, ValueError, ValidationError) as exc:
        raise AnswerError("Не удалось прочитать ответ Codex и доказательства поиска. Повтори запрос.") from exc

    return {
        "answer": answer.strip(),
        "citations": list(dict.fromkeys(citations)),
        "model": model,
        "tool_call_id": call_id,
        "retrieval": retrieval,
        **({"route_steps": steps} if route_budget else {}),
    }


def _process_error(result: subprocess.CompletedProcess[str]) -> AnswerError:
    diagnostic = (result.stdout + result.stderr).lower()
    if any(word in diagnostic for word in ("not logged in", "unauthorized", "authentication failed", "token expired")):
        return AnswerError("Проверь вход в Codex CLI командой codex login status.")
    if "model_not_in_accessible_catalog" in diagnostic or "unsupported_model" in diagnostic:
        return AnswerError("Модель недоступна для текущего аккаунта Codex. Укажи доступную модель при запуске GUI.")
    if "mcp" in diagnostic and any(word in diagnostic for word in ("startup", "handshake")):
        return AnswerError("Codex не подключился к поиску MCP. Проверь индекс и локальный кэш E5.")
    return AnswerError("Codex завершился с ошибкой. Проверь доступ к сервису или воспользуйся поиском.")


def answer_query(
    index: Path, hf_home: Path, *, query: str, mode: str, k: int, extra_context: bool, model: str,
    retrieval: str = "dense", rerank: bool = False, route_budget: int = 0,
    reasoning_effort: str | None = None, rst: bool = False, hybrid_rst: bool = False,
    codex: str = "codex",
) -> dict:
    """Answer an arbitrary corpus question using the actual search tool response."""
    query = query.strip()
    if not query or len(query) > 2000 or mode not in ("baseline", "structure") or type(k) is not int or not 1 <= k <= 10:
        raise AnswerError("Проверь запрос, режим поиска и количество результатов.")
    if retrieval not in ("dense", "full-text", "hybrid"):
        raise AnswerError("Неизвестный метод поиска.")
    if type(route_budget) is not int or not 0 <= route_budget <= MAX_ROUTE_BUDGET:
        raise AnswerError(f"Допустимый лимит вызовов MCP — от 0 до {MAX_ROUTE_BUDGET}.")
    if hybrid_rst and not rst:
        raise AnswerError("Гибридный поиск требует режима RST.")
    if rst and not route_budget:
        raise AnswerError("RST требует ненулевого лимита вызовов MCP.")
    try:
        index = index.resolve()
        snapshot_id = json.loads((index / "manifest.json").read_text(encoding="utf-8"))["snapshot_id"]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise AnswerError("Не удалось прочитать манифест индекса. Проверь путь к индексу.") from exc

    try:
        with tempfile.TemporaryDirectory(prefix="rag-l6-answer-") as directory:
            schema = Path(directory) / "schema.json"
            schema.write_text(json.dumps(_SCHEMA), encoding="utf-8")
            command = _command(
                index, hf_home.resolve(), mode, extra_context, model, schema,
                retrieval=retrieval, rerank=rerank, route_budget=route_budget,
                reasoning_effort=reasoning_effort, rst=rst, hybrid_rst=hybrid_rst, codex=codex,
            )
            result = subprocess.run(
                [*command, _prompt(query, k, route_budget, rst=rst, hybrid_rst=hybrid_rst)],
                cwd=Path(__file__).resolve().parents[1],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=_TIMEOUT_SECONDS,
            )
    except FileNotFoundError as exc:
        raise AnswerError("Codex CLI не найден. Установи его и проверь codex login status.") from exc
    except subprocess.TimeoutExpired as exc:
        raise AnswerError("Codex не ответил за три минуты. Повтори запрос или воспользуйся поиском.") from exc
    except OSError as exc:
        raise AnswerError("Не удалось запустить Codex CLI.") from exc

    if result.returncode:
        raise _process_error(result)
    return _parse_turn(
        result.stdout, query=query, k=k, mode=mode,
        extra_context=extra_context, snapshot_id=snapshot_id, model=model,
        route_budget=route_budget, rst=rst, hybrid_rst=hybrid_rst,
    )
