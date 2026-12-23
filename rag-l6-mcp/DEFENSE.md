# Защита L6 · путь вопроса до источника

## Четыре кадра

1. **Подготовка.** Спрашиваем, как разреженная Дейкстра пропускает устаревшие пары в `priority_queue`. Из документов спортпрога строим дерево разделов и карту исходных строк. Та же E5 кодирует два способа нарезки. [Архитектура в README](README.md#как-это-устроено)
2. **Ранжирование.** A использует фиксированные окна. B и C читают одну структурную матрицу, а B добавляет бонус дерева. На `test-09` целевой раздел про применения DSU поднялся с 29-го места на первое. Это было сравнение на тех же чанках и прямых оценках. На 30 вопросах Hit@5 у B составил 18/30 против 12/30 у A. На перекрёстных ссылках A дал 5/10, B — 4/10. [Отчёт для сдачи](LAB_REPORT.md) · [Трассы L6](results/l6/report.md)
3. **Доказательства.** В вопросе о Дейкстре поисковое ядро уже находило `priority_queue`. В отдельном CLI-прогоне флаг `--extra-context` добавляет к выдаче короткие соседние пояснения и подтверждённую ссылку из другого документа. `hits` оставляет прежние ранги, `additional_evidence` отдельно хранит фактические фрагменты и причины.
4. **MCP.** Показываем завершённый вызов `l6_docs.search_sections` и ответ модели с точным URL из результата. SDK сравнивает те же данные с прямым вызовом. В расширенном примере гибридный RST открывает документ по ссылке и читает нужный раздел. [Сравнение трёх режимов](results/document-route-vs-rst-vs-hybrid-sol-light-astra-max/report.json) · [Трассы Codex и MCP](results/document-route-vs-rst-vs-hybrid-sol-light-astra-max/responses.json)

Межъязыковой пилот можно показать отдельно. При общем наборе кандидатов найдено 5 из 9 правильных источников в первой пятёрке, при фильтрации по языку вопроса — 3 из 9. Это результат выбранных вопросов. [Команда эксперимента](README.md#межъязыковой-эксперимент)

## Повторить запуск

Для короткого показа запусти `python3 demo.py --all` из корня репозитория. Для демонстрации нового запроса перейди в `rag-l6-mcp`. Готовый индекс лежит в `artifacts/index`, а в `rag-l6-corpus` сохранены источники, лицензии и атрибуция.

Для первой установки нужны Python 3.12 и `uv`. Первый прямой поиск загружает закреплённый E5. При наличии пакетов и весов во внешнем кэше можно использовать его и задать `HF_HUB_OFFLINE=1`.

```sh
uv sync --locked
export HF_HOME="$PWD/artifacts/hf"
Q="$(python3 -c 'import json; print(next(x["query"] for x in map(json.loads, open("eval/dev.jsonl", encoding="utf-8")) if x["question_id"] == "dev-05"))')"
uv run --locked python -m rag_lab.cli search --query "$Q" --extra-context
uv run --locked python -m rag_lab.mcp_check --extra-context --output results/defense-sdk
```

Для живого ответа войдите в Codex CLI из `PATH` и проверьте доступ к `gpt-6.2-sol`. На macOS можно добавить встроенный CLI приложения ChatGPT в `PATH`. [Запуск GUI](../README.md#расширение-с-gui-codex-и-mcp) и [настройки парного пилота](README.md#поиск-по-разделам-с-codex) описаны в README.

```sh
# macOS с установленным приложением ChatGPT
export PATH="/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin:$PATH"
uv run --locked python -m rag_lab.mcp_check --extra-context --demo \
  --model gpt-6.2-sol --output results/defense-mcp
```

Готовые доказательства при повторе можно сохранить, указав новый каталог `--output results/defense-replay`. Для просмотра отчётов и сохранённого MCP-вызова сеть не нужна.
