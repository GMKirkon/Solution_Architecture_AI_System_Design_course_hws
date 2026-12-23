"""Paired geometry and language-filter experiments on one frozen index."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from .contracts import SearchView
from .search import search_sections

PASSAGE_LANGUAGES = ("en", "zh-Hans", "ja", "ko")
GROUPS = ("shared", "cross_only", "requested")
POLICIES = ("mixed", "query_language", "requested_language")


def _rows(path: Path) -> tuple[list[dict], str]:
    data = path.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No records in {path}")
    return rows, hashlib.sha256(data).hexdigest()


def _margin_stats(pairs: list[dict]) -> dict:
    margins = [pair["margin"] for pair in pairs]
    return {
        "n": len(margins),
        "median_margin": median(margins),
        "positive": sum(margin > 0 for margin in margins),
        "positive_rate": sum(margin > 0 for margin in margins) / len(margins),
    }


def _geometry(passages: list[dict], encoder) -> tuple[dict, list[dict]]:
    lookup = {(row["fact"], row["language"]): index for index, row in enumerate(passages)}
    facts = {row["fact"] for row in passages}
    expected = {(fact, language) for fact in facts for language in PASSAGE_LANGUAGES}
    if len(passages) != 24 or len(facts) != 6 or set(lookup) != expected:
        raise ValueError("Geometry requires six distinct facts in each of four languages")

    for fact in sorted(facts):
        family = [passages[lookup[(fact, language)]] for language in PASSAGE_LANGUAGES]
        if len({(row["topic"], row["negative"]) for row in family}) != 1:
            raise ValueError(f"Different topic or negative across translations of {fact}")
    topics = Counter(passages[lookup[(fact, "en")]]["topic"] for fact in facts)
    if sorted(topics.values()) != [2, 2, 2]:
        raise ValueError("Geometry requires two facts per topic")
    if any(not row["text"].strip() or not row["source"] or
           row["negative"] == row["fact"] or row["negative"] not in facts for row in passages):
        raise ValueError("Missing or invalid text, source, or preselected negative passage")

    # Symmetric comparison uses the query prefix for every passage.
    vectors = np.asarray(encoder.encode_queries([row["text"] for row in passages]), dtype=np.float64)
    if (vectors.shape != (len(passages), encoder.identity["dimensions"])
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5, rtol=0)):
        raise ValueError("Geometry requires one finite unit embedding per passage")
    similarities = np.clip(vectors @ vectors.T, -1.0, 1.0)

    pairs = []
    for index, anchor in enumerate(passages):
        anchor_language = anchor["language"]
        negative = lookup[(anchor["negative"], anchor_language)]
        cosine_negative = float(similarities[index, negative])
        for language in PASSAGE_LANGUAGES:
            if language == anchor_language:
                continue
            positive = lookup[(anchor["fact"], language)]
            cosine_positive = float(similarities[index, positive])
            pairs.append({
                "fact": anchor["fact"],
                "topic": anchor["topic"],
                "negative_fact": anchor["negative"],
                "anchor_language": anchor_language,
                "translation_language": language,
                "anchor_source": anchor["source"],
                "translation_source": passages[positive]["source"],
                "negative_source": passages[negative]["source"],
                "cosine_translation": cosine_positive,
                "cosine_same_language_negative": cosine_negative,
                "margin": cosine_positive - cosine_negative,
            })

    summary = {
        "overall": _margin_stats(pairs),
        "by_anchor_language": {
            language: _margin_stats([pair for pair in pairs if pair["anchor_language"] == language])
            for language in PASSAGE_LANGUAGES
        },
        "by_fact": {
            fact: _margin_stats([pair for pair in pairs if pair["fact"] == fact])
            for fact in sorted(facts)
        },
    }
    return summary, pairs


def _resolve_targets(view: SearchView, case: dict) -> list[dict]:
    targets = []
    for label in case["targets"]:
        try:
            path, line, language = label["path"], label["line"], label["language"]
            matches = {
                section["id"]
                for section in view.sections.values()
                if view.documents[section["document_id"]]["path"] == path
                for block in section["blocks"]
                if block["line_start"] <= line <= block["line_end"] and language in block["languages"]
            }
        except (KeyError, TypeError) as error:
            raise ValueError(f"Invalid target for {case['id']}: {label}") from error
        if len(matches) != 1:
            raise ValueError(f"Expected one section for {case['id']} target {label}, got {sorted(matches)}")
        targets.append({**label, "section_id": next(iter(matches))})
    if not targets or len({(row["section_id"], row["language"]) for row in targets}) != len(targets):
        raise ValueError(f"Expected distinct, nonempty targets for {case['id']}")
    return targets


def _check_case(case: dict, targets: list[dict]) -> None:
    languages = {target["language"] for target in targets}
    query_language = case["language"]
    requested = case["requested_language"]
    group = case["group"]
    if not case["query"].strip() or not query_language or not case["id"]:
        raise ValueError("Each language case requires a query, language, and ID")
    valid = (
        group == "shared" and requested is None and query_language in languages and len(languages) > 1
        or group == "cross_only" and requested is None and query_language not in languages
        or group == "requested" and bool(requested) and languages == {requested}
    )
    if not valid:
        raise ValueError(f"Language labels do not match the group of {case['id']}")


def _check_evidence(view: SearchView, result: dict, language: str | None) -> None:
    for hit in result["hits"]:
        for fragment in hit["fragments"]:
            section = view.sections[fragment["source_section_id"]]
            matching_blocks = [
                block
                for block in section["blocks"]
                if block["start"] <= fragment["start"] < fragment["end"] <= block["end"]
            ]
            if len(matching_blocks) != 1:
                raise ValueError(f"Evidence is outside its source block: {fragment['source_section_id']}")
            tags = matching_blocks[0]["languages"]
            if language is not None and language not in tags:
                raise ValueError(f"Evidence failed the language mask: {fragment['source_section_id']}")
            fragment["languages"] = tags


def _scores(ranks: dict[str, int], sections: set[str]) -> dict:
    first = min((ranks[section] for section in sections if section in ranks), default=None)
    return {
        "rank": first,
        "coverage": first is not None,
        "hit_at_5": int(first is not None and first <= 5),
        "rr_at_10": 1 / first if first is not None and first <= 10 else 0.0,
    }


def _search_cases(view: SearchView, cases: list[dict], encoder) -> list[dict]:
    if view.mode != "section_direct":
        raise ValueError("Language comparisons require the direct structural index")
    if len({case["id"] for case in cases}) != len(cases) or set(map(lambda case: case["group"], cases)) != set(GROUPS):
        raise ValueError("Language cases require distinct IDs and all three groups")

    records = []
    for case in cases:
        targets = _resolve_targets(view, case)
        _check_case(case, targets)
        query = case["query"].strip()
        vector = encoder.encode_query(query)

        def shared_encoder(text: str):
            if text != query:
                raise ValueError("A language policy changed the query")
            return vector

        policies = {"mixed": None, "query_language": case["language"]}
        if case["group"] == "requested":
            policies["requested_language"] = case["requested_language"]

        runs = {}
        gold = {target["section_id"] for target in targets}
        for policy, language in policies.items():
            result = search_sections(view, shared_encoder, query, 10, trace=True, language=language)
            trace = result["trace"]
            if trace["matrix_id"] != view.matrix_id:
                raise ValueError(f"Index matrix changed for {case['id']}")
            if language is not None:
                expected = [
                    chunk for chunk in runs["mixed"]["trace"]["candidates"]
                    if language in chunk["languages"]
                ]
                if trace["candidates"] != expected:
                    raise ValueError(f"Filtered candidates or their cosines differ for {case['id']}")
            _check_evidence(view, result, language)
            runs[policy] = {"language_filter": language, "metrics": _scores(trace["ranks"], gold), **result}

        if not runs["mixed"]["metrics"]["coverage"]:
            raise ValueError(f"Gold section has no structural chunks: {case['id']}")
        same_language_coverage = runs["query_language"]["metrics"]["coverage"]
        if (case["group"] == "shared" and not same_language_coverage
                or case["group"] == "cross_only" and same_language_coverage
                or case["group"] == "requested" and not runs["requested_language"]["metrics"]["coverage"]):
            raise ValueError(f"Fixture coverage conflicts with its language labels: {case['id']}")
        records.append({**case, "query": query, "targets": targets, "runs": runs})
    return records


def _summarize(values: list[dict]) -> dict:
    count = len(values)
    return {
        "n": count,
        "hit_at_5": sum(score["hit_at_5"] for score in values) / count,
        "mrr_at_10": sum(score["rr_at_10"] for score in values) / count,
        "coverage": sum(score["coverage"] for score in values) / count,
    }


def _search_metrics(records: list[dict]) -> tuple[dict, list[dict]]:
    results = {}
    for group in ("overall", *GROUPS):
        results[group] = {}
        for policy in POLICIES:
            # The explicit preference is defined only for the requested-language stratum.
            if policy == "requested_language" and group != "requested":
                continue
            scores = [
                case["runs"][policy]["metrics"]
                for case in records
                if group == "overall" or case["group"] == group
            ]
            results[group][policy] = _summarize(scores)

    cells = {}
    for case in records:
        ranks = case["runs"]["mixed"]["trace"]["ranks"]
        for language in sorted({target["language"] for target in case["targets"]}):
            ids = {target["section_id"] for target in case["targets"] if target["language"] == language}
            key = (case["language"], language)
            cells.setdefault(key, []).append(_scores(ranks, ids))
    heatmap = [
        {"query_language": query, "gold_language": gold, **_summarize(scores)}
        for (query, gold), scores in sorted(cells.items())
    ]
    return results, heatmap


def _geometry_plot(path: Path, pairs: list[dict]) -> None:
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4.2), layout="constrained")
    axis = figure.subplots()
    for position, language in enumerate(PASSAGE_LANGUAGES):
        margins = [pair["margin"] for pair in pairs if pair["anchor_language"] == language]
        x = position + np.linspace(-0.15, 0.15, len(margins))
        axis.scatter(x, margins, alpha=0.7, color="#28708e")
        axis.hlines(median(margins), position - 0.20, position + 0.20, color="#952f38")
    axis.axhline(0, color="0.3", linestyle="--", linewidth=1)
    axis.set_xticks(range(len(PASSAGE_LANGUAGES)), PASSAGE_LANGUAGES)
    axis.set_xlabel("Язык исходного отрывка")
    axis.set_ylabel("Косинус с переводом − косинус с другим тезисом")
    axis.set_title("Языковой пилот · парные разницы (красным медиана)")
    figure.savefig(path, dpi=160)


def _heatmap_plot(path: Path, cells: list[dict]) -> None:
    from matplotlib import colormaps
    from matplotlib.figure import Figure

    queries = sorted({cell["query_language"] for cell in cells})
    sources = sorted({cell["gold_language"] for cell in cells})
    mapped = {(cell["query_language"], cell["gold_language"]): cell for cell in cells}
    values = np.full((len(queries), len(sources)), np.nan)
    figure = Figure(figsize=(7, 4.6), layout="constrained")
    axis = figure.subplots()
    for row, query in enumerate(queries):
        for column, source in enumerate(sources):
            cell = mapped.get((query, source))
            if cell is None:
                axis.text(column, row, "—", ha="center", va="center", color="0.4")
                continue
            value = cell["hit_at_5"]
            values[row, column] = value
            axis.text(column, row, f"{value:.0%}\nn={cell['n']}", ha="center", va="center",
                      color="white" if value >= 0.65 else "#111827")
    image = axis.imshow(np.ma.masked_invalid(values), cmap=colormaps["Blues"].with_extremes(bad="#eeeeee"),
                        vmin=0, vmax=1, aspect="auto")
    figure.colorbar(image, ax=axis, label="Hit@5")
    axis.set_xticks(range(len(sources)), sources)
    axis.set_yticks(range(len(queries)), queries)
    axis.set_xlabel("Язык эталонного источника")
    axis.set_ylabel("Язык вопроса")
    axis.set_title("Смешанный поиск · Hit@5 по парам языков")
    figure.savefig(path, dpi=160)


def _report(metrics: dict) -> str:
    geometry = metrics["geometry"]
    overall = geometry["overall"]
    lines = [
        "# Язык запроса и язык источника",
        "",
        f"Энкодер — `{metrics['encoder']['model_id']}`, ревизия `{metrics['encoder']['model_revision']}`.",
        f"Снимок — `{metrics['snapshot_id']}`. Индекс структурных чанков с прямым ранжированием.",
        "",
        "## 1. Геометрия эмбеддингов",
        "",
        "В наборе 24 отрывка, шесть согласованных фактов на четырёх языках. Оба текста каждой"
        " пары кодировались с префиксом `query: `.",
        f"Перевод получил более высокий косинус в {overall['positive']} из {overall['n']}"
        f" сравнений ({overall['positive_rate']:.1%}). Медиана парной разницы"
        f" составила {overall['median_margin']:+.4f}.",
        "",
        "![Парные разницы косинусов](geometry.png)",
        "",
        "| Разрез | n | Доля положительных | Медиана Δ |",
        "|---|---:|---:|---:|",
    ]
    for key in ("by_anchor_language", "by_fact"):
        for name, row in geometry[key].items():
            lines.append(f"| {name} | {row['n']} | {row['positive_rate']:.1%} | {row['median_margin']:+.4f} |")
    lines += [
        "",
        "Парные сравнения повторно используют отрывки, поэтому число пар не равно числу независимых наблюдений.",
        "",
        "## 2. Смешанный поиск и языковой фильтр",
        "",
        "В каждом вопросе сравнивались те же векторы и исходные косинусы. Проверена точная"
        " идентичность баллов и тегов всех оставленных фильтром кандидатов.",
        "Покрытие — доля вопросов, где хотя бы один золотой раздел остался доступен."
        " Вопросы с исключёнными эталонами сохраняются в знаменателе.",
        "",
        "| Группа | Политика | n | Hit@5 | MRR@10 | Покрытие |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for group, policies in metrics["retrieval"].items():
        for policy, values in policies.items():
            lines.append(
                f"| {group} | {policy} | {values['n']} | {values['hit_at_5']:.3f} | "
                f"{values['mrr_at_10']:.3f} | {values['coverage']:.3f} |"
            )
    mixed = metrics["retrieval"]["cross_only"]["mixed"]
    filtered = metrics["retrieval"]["cross_only"]["query_language"]
    lines += [
        "",
        f"Для группы `cross_only` покрытие изменилось с {mixed['coverage']:.0%} до"
        f" {filtered['coverage']:.0%}, а Hit@5 — с {mixed['hit_at_5']:.0%} до"
        f" {filtered['hit_at_5']:.0%}. Здесь нулевая доступность задана языковым составом"
        " эталонов и политикой допуска.",
        "",
        "![Тепловая карта смешанного поиска](heatmap.png)",
        "",
        "Для каждой пары языков один вопрос учитывается один раз по лучшему эталону"
        " на соответствующем языке. Прочерк означает отсутствие примера в ячейке.",
        "",
        "## Границы проверки",
        "",
        "Результаты описывают небольшой корпус, шесть отобранных фактов и размеченные вопросы."
        " Обычные вопросы с правильным источником исключительно на языке запроса здесь вне выборки."
        " Исходный протокол L6 оценивается отдельно.",
        "",
        "[Численные результаты](metrics.json) · [Пары отрывков](geometry_pairs.jsonl) · "
        "[Трассы поиска](search_traces.jsonl)",
    ]
    return "\n".join(lines) + "\n"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def run_language_study(
    view: SearchView, encoder, passages_path: Path, cases_path: Path, out: Path
) -> dict:
    passages, passage_hash = _rows(passages_path)
    cases, case_hash = _rows(cases_path)
    geometry, pairs = _geometry(passages, encoder)
    records = _search_cases(view, cases, encoder)
    retrieval, cells = _search_metrics(records)
    metrics = {
        "snapshot_id": view.snapshot_id,
        "matrix_id": view.matrix_id,
        "encoder": dict(encoder.identity),
        "input_sha256": {"passages": passage_hash, "cases": case_hash},
        "geometry": geometry,
        "retrieval": retrieval,
        "heatmap": cells,
    }

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".language-study-", dir=out) as directory:
        stage = Path(directory)
        _geometry_plot(stage / "geometry.png", pairs)
        _heatmap_plot(stage / "heatmap.png", cells)
        _write_jsonl(stage / "geometry_pairs.jsonl", pairs)
        _write_jsonl(stage / "search_traces.jsonl", records)
        (stage / "report.md").write_text(_report(metrics), encoding="utf-8")
        (stage / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        for path in stage.iterdir():
            path.replace(out / path.name)
    return metrics
