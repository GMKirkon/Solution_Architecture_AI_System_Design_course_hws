# Лабораторная L6. Поиск по структуре документов

## Корпус и эталоны

Корпус спортивного программирования содержит **20 открытых документов и 142 раздела**. Исходные версии, языки, лицензии и хеши зафиксированы в [манифесте корпуса](../rag-l6-corpus/manifest.json). Печатная копия канонического корпуса занимает **65 страниц A4** при Arial Unicode 9,5 пт, шаге 13,5 пт и полях 42 пт. Это пагинация тех же 111 262 символов, которые передаются нарезке. [Печатная копия](results/l6/corpus-print.pdf) · [Скрипт печати](scripts/print_corpus.py)

В [итоговом тесте](eval/test.jsonl) 30 вопросов, по 10 local, hierarchical и cross-reference. Для каждого заранее записан точный `target_section_id`, а путь и диапазон исходника позволяют его перепроверить. Пять [dev-вопросов](eval/dev.jsonl) лежат отдельно. Восемь добавленных тестовых вопросов размечены по исходникам до просмотра их выдачи. Набор зафиксирован в коммите `8b831a8` исходного рабочего проекта. Индекс, модель и параметры поиска сохранены от предыдущего прогона.

## Методы

- **A · Baseline.** Сплошные окна по документу, 256 токенов с перекрытием 32. Чанк получает ID раздела с наибольшим пересечением по токенам. При равенстве берётся более ранний раздел. Оценка чанка равна `(1 + cosine) / 2`. Прямой балл раздела равен максимуму оценок его чанков.
- **B · Structure-aware.** Окна строятся внутри разделов. Берём до 15 уникальных разделов по прямой оценке и группируем их по непосредственному родителю. Родитель участвует, если у него есть собственные блоки текста, представлены хотя бы два разных ребёнка и не меньше половины всех его непосредственных детей. Оценка группы равна лучшему баллу ребёнка плюс 0,3 суммы остальных. Итоговый балл родителя — максимум прямой и групповой оценок. Дети остаются в выдаче. Для ничьих используется порядок исходников.
- **C · Контроль.** Та же структурная матрица и тот же вектор запроса, что у B, с прямым рангом. Перед бонусом дерева проверяется совпадение ID матрицы, кандидатов и прямых оценок.

У всех режимов один снимок, один `multilingual-e5-small` на ревизии `614241f622f53c4eeff9890bdc4f31cfecc418b3`, одинаковое косинусное сходство и уникальные разделы. Hit@5 измеряет долю попаданий эталона в первую пятёрку. В MRR@10 вклад равен `1 / ранг`, если эталон в первой десятке, и нулю иначе.

## Результаты

| Тип | n | Hit@5 A | MRR@10 A | Hit@5 B | MRR@10 B | Hit@5 C | MRR@10 C |
|---|---:|---:|---:|---:|---:|---:|---:|
| Все | 30 | 40% | 0,2782 | 60% | 0,3222 | 50% | 0,3694 |
| Local | 10 | 60% | 0,4750 | 80% | 0,2817 | 80% | 0,7000 |
| Hierarchical | 10 | 10% | 0,0250 | 60% | 0,5500 | 30% | 0,1133 |
| Cross-reference | 10 | 50% | 0,3347 | 40% | 0,1350 | 40% | 0,2950 |

B чаще находит точный раздел в первой пятёрке и особенно помогает на иерархических вопросах. На cross-reference A сильнее. Контроль C показал лучший общий MRR@10. У десяти вопросов эталонному разделу в A не назначилось ни одного окна. В отдельной группе из 20 достижимых целей B уступил A по Hit@5 на 10 п.п. Поэтому прирост на полном наборе связан также с покрытием нарезки.

## Три разбора

### test-01

In Library Checker Shortest Path, what do I print besides the shortest distance when the destination is reachable?

Эталон — `library-checker:core/library-checker/graph/shortest_path/task.md#output@en`.

- **A**, ранг 20 — `breadth-first-search.md#applications-of-bfs`, `dijkstra.md#practice-problems`, `breadth-first-search.md#practice-problems`, `dijkstra.md#algorithm`, `01_bfs.md#practice-problems`.
- **B**, ранг 16 — `dijkstra.md#dijkstra-algorithm`, `breadth-first-search.md#breadth-first-search`, `shortest_path/task.md#statement@en`, `Shortest_Paths.mdx#implementation_1`, `breadth-first-search.md#applications-of-bfs`.

**Причина.** Нужный `Output@en` достижим в обоих индексах, но занял места 20 и 16. В B описание той же задачи вошло в первую пятёрку, а её секция вывода получила более низкую оценку. Ошибка возникает на ранжировании разделов. **Возможное улучшение.** В отдельном dev-эксперименте проверить сигнал на заголовок `Output` и название задачи для вопросов о формате вывода.

### test-09

Which part of the DSU article covers maintaining connected components, offline repainting, and tracking parity for bipartiteness?

Эталон — `cp-algorithms:core/cp-algorithms/src/data_structures/disjoint_set_union.md#applications-and-various-improvements`.

- **A**, эталон недостижим — `disjoint_set_union.md#support-the-parity-of-the-path-length-checking-bipartiteness-online`, `disjoint_set_union.md#compress-jumps-along-a-segment-painting-subarrays-offline`, `disjoint_set_union.md#connected-components-in-a-graph`, `disjoint_set_union.md#linking-by-index-coin-flip-linking`, `DSU.mdx#implementation_1`.
- **B**, ранг 1 — `disjoint_set_union.md#applications-and-various-improvements`, `disjoint_set_union.md#compress-jumps-along-a-segment-painting-subarrays-offline`, `disjoint_set_union.md#support-the-parity-of-the-path-length-checking-bipartiteness-online`, `disjoint_set_union.md#search-for-connected-components-in-an-image`, `disjoint_set_union.md#storing-the-dsu-by-maintaining-a-clear-tree-structure-online-bridge-finding-in-oalphan-on-average`.

**Причина.** В A ни одно окно не назначено родительскому разделу, поэтому его ранг отсутствует. У структурных чанков целевой родитель стоит 29-м при прямом ранге C. На тех же прямых оценках B использует попадания в дочерние разделы и поднимает родителя на первое место. **Возможное улучшение.** Проверить отдельный вариант, который индексирует заголовок и вводный текст родителя самостоятельным окном. Это сделает такой раздел кандидатом даже при нарезке остального документа фиксированными окнами.

### test-18

Раздел о применениях обычного BFS отсылает к варианту для рёбер 0 и 1. Где в целевом материале объяснено, на какой конец дека добавлять вершину?

Эталон — `cp-algorithms:core/cp-algorithms/src/graph/01_bfs.md#algorithm`.

- **A**, ранг 14 — `itmo-shortest-paths.ru.md#неотрицательные-веса`, `Shortest_Paths.mdx#implementation`, `minimum_spanning_tree/task.md#statement@ja`, `shortest_path/task.md#statement@en`, `oi-wiki-graph.zh-Hans.md#怎样选择最短路算法`.
- **B**, ранг 21 — `itmo-shortest-paths.ru.md#кратчайшие-пути-по-материалам-викиконспектов-итмо`, `Shortest_Paths.mdx#tutorial_1`, `itmo-shortest-paths.ru.md#отрицательные-рёбра`, `itmo-shortest-paths.ru.md#неотрицательные-веса`, `Shortest_Paths.mdx#mathcalomlog-n-implementation`.

**Причина.** Ссылка ведёт к статье о 0–1 BFS, но прямой поиск ставит её целевой подраздел ниже первой десятки уже в A и C. В B дерево поднимает конкурирующий раздел `Shortest_Paths.mdx#tutorial_1` с 27-го места на второе. Прямой балл цели остаётся тем же, и она сдвигается с 20-го на 21-е место. **Возможное улучшение.** В отдельном dev-прогоне проверить добавление подразделов документа, на который ведёт явно упомянутая ссылка, в список кандидатов на ранжирование.

## Воспроизведение

Из каталога `rag-l6-mcp` после установки зависимостей по [корневому README](../README.md). При первом запуске загрузятся веса локального энкодера.

```sh
HF_HOME="$PWD/artifacts/hf" uv run --locked python -m rag_lab.cli evaluate --out artifacts/hw1-verification
```

[README](README.md) описывает подготовку корпуса и индекса с нуля. [Численные результаты](results/l6/metrics.json) и [трассы](results/l6/traces.jsonl) сверяются с SHA-256 тестового файла и снимком. GUI, языковой опыт, генерация и MCP описаны отдельно в [сценарии защиты](DEFENSE.md).
