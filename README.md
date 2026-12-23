# HW1. Поиск по структуре документов

Лабораторная № 1 по архитектуре и инженерии ИИ-систем. Сравниваем фиксированные окна и поиск по дереву разделов на одном корпусе, одном энкодере и 30 заранее размеченных вопросах.

## Сценарий защиты

Откройте [презентацию в PDF](docs/algoarchive-defense.pdf) и этот README. Начните с обязательной части на обычном Python. Затем покажите новый вопрос и сравнения в GUI.

### 1. Воспроизвести результаты L6

Для запуска из свежего клона нужен Python 3.10 или новее.

```sh
git clone https://github.com/GMKirkon/Solution_Architecture_AI_System_Design_course_hws.git
cd Solution_Architecture_AI_System_Design_course_hws
python3 demo.py --all
python3 demo.py --question test-09
```

Если проект уже открыт, начните с `demo.py`. Команда с `--all` пересчитывает сходства и ранги для 30 вопросов по сохранённым векторам и выводит Hit@5 и MRR@10 по каждому типу. Покажите корпус и путь от документа до результатов на слайдах 3–5.

В разборе `test-09` откройте слайд 6. В baseline окно `flat:11` отнесено к разделу Linking by index, и эталонный раздел остался без чанка. На структурных чанках он 29-й по прямому баллу C, а дерево B поднимает его на первое место. В терминале видны все три топ‑5. Затем откройте три разбора с причинами и возможными улучшениями. [Разборы](rag-l6-mcp/LAB_REPORT.md#три-разбора)

### 2. Показать новый вопрос и цепочку MCP

Из корня проекта установите зависимости и запустите GUI. Для этой части нужны Python 3.12 и uv. При первом запуске скачиваются веса E5.

```sh
cd rag-l6-mcp
uv sync --locked
uv run --locked python -m rag_lab.gui --port 0 --model gpt-6.2-sol --reasoning-effort low
```

1. Откройте адрес из терминала. В корпусе **Спортивное программирование** выберите пример **Дейкстра и очередь** и нажмите **Найти разделы**. Покажите ранг, фрагмент и переход к исходнику. Используйте слайд 9.
2. Если Codex CLI авторизован и модель доступна, нажмите **Ответ через Codex**. По слайдам 10–11 проследите запрос, вызов `search_sections`, полученные фрагменты и цитату в ответе. Для проверки MCP по stdio без LLM используйте `mcp_check`. [Команды проверки](rag-l6-mcp/DEFENSE.md#повторить-запуск)
3. На слайдах 12–13 сравните обычный обход, RST и гибридный RST. В сохранённой выдаче найдите ключ `hybrid_rst/route-02` и вызов `follow_link`. За ним идёт чтение секции в новом документе. [Трасса вызовов](rag-l6-mcp/results/document-route-vs-rst-vs-hybrid-sol-light-astra-max/responses.json)

### 3. Сравнить корпуса и прочитать метрики

На слайде 14 показан запрос **How do I roll back uncommitted changes?**. В GUI выберите **Сравнить корпуса**, укажите Pro Git и PostgreSQL 17 и нажмите **Найти в обоих**. Откройте по одному источнику. На свежем клоне дополнительные снимки готовятся отдельно, GUI находит их в `artifacts/corpora/<имя>/index`. [Подготовка снимков](rag-l6-mcp/README.md#снимки-документации-для-сравнения)

<details>
<summary>Подготовить Pro Git и PostgreSQL на свежем клоне</summary>

Из `rag-l6-mcp` после установки зависимостей.

```sh
export HF_HOME="$PWD/artifacts/hf"
for corpus in pro-git postgresql; do
  root="artifacts/corpora/$corpus"
  uv run --locked python scripts/prepare_corpora.py "$corpus"
  uv run --locked python -m rag_lab.cli prepare --manifest "$root/sources/manifest.json" --out "$root/corpus.json"
  uv run --locked python -m rag_lab.cli index --prepared "$root/corpus.json" --out "$root/index"
done
```

Перезапустите GUI, чтобы он подхватил собранные индексы.

</details>

На слайдах 15–19 откройте девять поисковых конфигураций на 40 вопросах каждого корпуса, пример BM25/RRF и полноту доказательств. Слайды 20–23 показывают пилот с Codex и прямым поиском на одних и тех же 18 вопросах. Слайды 24–25 показывают эффективность cross-encoder на 240 вопросах. Таблицы доступны в клоне и открываются без запуска модели. [Сравнения и команды пересчёта](rag-l6-mcp/eval/corpora-40/README.md)

### 4. Показать расширенный спортпрог

В меню корпуса выберите **Спортивное программирование · расширенный**, затем пример **Рюкзак 0/1**. Он подставляет вопрос «Как посчитать множество максимальной суммы стоимости, веса не больше W». Покажите фрагменты с переходом динамики и восстановлением выбранных предметов. Исходный корпус **Спортивное программирование** по-прежнему соответствует замерам L6. [Исходники расширения](rag-l6-corpus/expanded) · [Как пересобрать](rag-l6-mcp/README.md#расширенный-спортпрог)

### Код для просмотра

- Подготовка документов, дерево и нарезка. [corpus.py](rag-l6-mcp/rag_lab/corpus.py) · [index.py](rag-l6-mcp/rag_lab/index.py)
- Поиск, агрегация и метрики. [search.py](rag-l6-mcp/rag_lab/search.py) · [evaluation.py](rag-l6-mcp/rag_lab/evaluation.py)
- MCP и последовательный обход. [mcp_server.py](rag-l6-mcp/rag_lab/mcp_server.py) · [document_route.py](rag-l6-mcp/rag_lab/document_route.py)

## Обязательный эксперимент

- Корпус по спортивному программированию содержит 20 открытых документов, 142 раздела и 65 страниц A4 в печатном представлении. [Источники и лицензии](rag-l6-corpus/README.md) · [Манифест](rag-l6-corpus/manifest.json) · [Печатная копия](rag-l6-mcp/results/l6/corpus-print.pdf)
- Тест содержит по 10 вопросов типов local, hierarchical и cross-reference. Для каждого задан точный эталонный `section_id`. Пять вопросов для разработки лежат отдельно. [Тест](rag-l6-mcp/eval/test.jsonl) · [Dev](rag-l6-mcp/eval/dev.jsonl)
- A использует фиксированные окна по документу, B — окна внутри разделов и агрегацию по дереву. Контроль C берёт те же структурные чанки и прямой ранг. Во всех трёх используется `multilingual-e5-small`. [Правила, разбивка по типам и три разбора ошибок](rag-l6-mcp/LAB_REPORT.md)

| Режим | Hit@5 | MRR@10 |
|---|---:|---:|
| A. Фиксированные окна | 40% | 0,2782 |
| B. Поиск с деревом | 60% | 0,3222 |
| C. Структурные чанки и прямой балл | 50% | 0,3694 |

[Полный отчёт](rag-l6-mcp/results/l6/report.md) · [Метрики JSON](rag-l6-mcp/results/l6/metrics.json) · [Ранги и фрагменты по вопросам](rag-l6-mcp/results/l6/traces.jsonl)

## По 40 вопросов на корпус

Отдельный прогон охватывает шесть корпусов и 240 вопросов. Сравниваем A, B и C, а также dense, BM25 и RRF внутри каждого корпуса. [Наборы, метрики и команда запуска](rag-l6-mcp/eval/corpora-40/README.md).

## Новый вопрос и пересборка индекса

Нужны Python 3.12 и `uv`. На первом запуске скачиваются зависимости и закреплённые веса E5. Далее поиск и оценка выполняются локально.

```sh
cd rag-l6-mcp
uv sync --locked
export HF_HOME="$PWD/artifacts/hf"
uv run --locked python -m rag_lab.cli search --query "Как Дейкстра пропускает устаревшие пары?"
```

В репозитории есть готовый индекс. Чтобы проверить сборку с нуля и сохранить результаты в новую папку:

```sh
uv run --locked python -m rag_lab.cli prepare --manifest ../rag-l6-corpus/manifest.json
uv run --locked python -m rag_lab.cli index --out artifacts/rebuilt-index
uv run --locked python -m rag_lab.cli evaluate --index artifacts/rebuilt-index --out artifacts/hw1-verification
uv run --locked pytest
```

## Расширение с GUI, Codex и MCP

Из каталога `rag-l6-mcp` после установки зависимостей:

```sh
uv run --locked python -m rag_lab.gui --port 0
```

**Найти разделы** выполняет поиск через то же ядро. **Ответ через Codex** запускает генерацию по найденным фрагментам с цитатами и требует авторизованный Codex CLI. Инструменты доступны через локальный сервер MCP по `stdio`.

На macOS GUI выбирает Codex CLI из установленного приложения ChatGPT, если он доступен, иначе использует Codex из PATH. Чтобы выбрать другой CLI явно, передайте GUI флаг `--codex` с путём к исполняемому файлу. Флаг `--model` задаёт модель для ответов и обхода.

**Исследовать по разделам**, **Исследовать по RST** и **Гибридный RST** показывают последовательные вызовы MCP. В [статье RDR²](https://aclanthology.org/2025.findings-emnlp.1339/) нашли идею сохранять дерево заголовков и менять открытый текст при раскрытии веток. В проекте Codex выбирает ветку, а гибридный вариант дополнительно может открыть документ по разрешённой ссылке из корпуса.

Пилот сравнивает три режима обхода на четырёх одинаковых вопросах. Отвечает Sol 6.2 Light, оценивает Astra 6.3 Max. [Отчёт пилота](rag-l6-mcp/results/document-route-vs-rst-vs-hybrid-sol-light-astra-max/report.json) · [Трассы MCP](rag-l6-mcp/results/document-route-vs-rst-vs-hybrid-sol-light-astra-max/responses.json) · [Команда повторного прогона](rag-l6-mcp/README.md#поиск-по-разделам-с-codex)
