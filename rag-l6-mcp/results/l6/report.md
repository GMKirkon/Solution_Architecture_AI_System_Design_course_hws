# Оценка поиска L6

Набор `test.jsonl`, SHA-256 `c33ddb340c6cc9e50cee274e7bed803a1ebc81f9726d3581db20c7caa247f213`.
Снимок `7c55e50ef941df4ab149fe33ef5fad6d90ecf493d98c061ac4689f56607e6cd9`, манифест корпуса `98ef884702147f6823bbe219111deff1fe5f685b1644068867cbdb3f8df707f5`.
Модель intfloat/multilingual-e5-small, ревизия 614241f622f53c4eeff9890bdc4f31cfecc418b3. Окна 256 токенов, перекрытие 32.
Объём канонического корпуса — 20 документов, 142 раздела и 111262 символа.
Матрицы и полные результаты — в [metrics.json](metrics.json) и [traces.jsonl](traces.jsonl).

## Итоговые метрики

| Тип | Режим | n | Hit@5 | MRR@10 | AllEvidence@5 |
|---|---|---:|---:|---:|---:|
| all | baseline | 30 | 0.4000 | 0.2782 | 0.1000 |
| all | structure | 30 | 0.6000 | 0.3222 | 0 |
| all | section_direct | 30 | 0.5000 | 0.3694 | 0 |
| local | baseline | 10 | 0.6000 | 0.4750 | — |
| local | structure | 10 | 0.8000 | 0.2817 | — |
| local | section_direct | 10 | 0.8000 | 0.7000 | — |
| hierarchical | baseline | 10 | 0.1000 | 0.0250 | — |
| hierarchical | structure | 10 | 0.6000 | 0.5500 | — |
| hierarchical | section_direct | 10 | 0.3000 | 0.1133 | — |
| cross-reference | baseline | 10 | 0.5000 | 0.3347 | 0.1000 |
| cross-reference | structure | 10 | 0.4000 | 0.1350 | 0 |
| cross-reference | section_direct | 10 | 0.4000 | 0.2950 | 0 |

## Парные изменения

A→B меняет нарезку и агрегацию. A→C меняет нарезку и назначение окон при прямом ранге.
C→B проверяет дерево на тех же чанках, векторе вопроса и прямых оценках.
Строки о достижимости показывают влияние назначения окна в baseline.

| Группа | Сравнение | n | Δ Hit@5 | Δ MRR@10 | Выше | Ниже | Без изменения |
|---|---|---:|---:|---:|---:|---:|---:|
| all | baseline->structure | 30 | 0.2000 | 0.0440 | 13 | 16 | 1 |
| all | baseline->section_direct | 30 | 0.1000 | 0.0912 | 14 | 10 | 6 |
| all | section_direct->structure | 30 | 0.1000 | -0.0472 | 6 | 15 | 9 |
| reachable | baseline->structure | 20 | -0.1000 | -0.2357 | 3 | 16 | 1 |
| reachable | baseline->section_direct | 20 | -0.1000 | 0.0052 | 4 | 10 | 6 |
| reachable | section_direct->structure | 20 | 0.0000 | -0.2408 | 0 | 13 | 7 |
| unreachable | baseline->structure | 10 | 0.8000 | 0.6033 | 10 | 0 | 0 |
| unreachable | baseline->section_direct | 10 | 0.5000 | 0.2633 | 10 | 0 | 0 |
| unreachable | section_direct->structure | 10 | 0.3000 | 0.3400 | 6 | 2 | 2 |

## Разборы запросов

### test-09

Which part of the DSU article covers maintaining connected components, offline repainting, and tracking parity for bipartiteness?

Цель `cp-algorithms:core/cp-algorithms/src/data_structures/disjoint_set_union.md#applications-and-various-improvements`. Достижима в baseline — нет.

- **baseline** · ранг —, лучший чанк цели —, прямая оценка —, оценка по дереву —, выбранная ветвь —, первый раздел `cp-algorithms:core/cp-algorithms/src/data_structures/disjoint_set_union.md#support-the-parity-of-the-path-length-checking-bipartiteness-online`, [фрагмент](https://github.com/cp-algorithms/cp-algorithms/blob/9392ad98aabadd2bc2feab65b91881918dfe560e/src/data_structures/disjoint_set_union.md#L386).
  В первых пяти результатах отсутствуют требуемые диапазоны `core/cp-algorithms/src/data_structures/disjoint_set_union.md:368`.
- **structure** · ранг 1, лучший чанк цели `section:14` (0.7826), прямая оценка 0.8913, оценка по дереву 3.1163, выбранная ветвь tree, первый раздел `cp-algorithms:core/cp-algorithms/src/data_structures/disjoint_set_union.md#applications-and-various-improvements`, [фрагмент](https://github.com/cp-algorithms/cp-algorithms/blob/9392ad98aabadd2bc2feab65b91881918dfe560e/src/data_structures/disjoint_set_union.md#L274).
- **section_direct** · ранг 29, лучший чанк цели `section:14` (0.7826), прямая оценка 0.8913, оценка по дереву —, выбранная ветвь direct, первый раздел `cp-algorithms:core/cp-algorithms/src/data_structures/disjoint_set_union.md#compress-jumps-along-a-segment-painting-subarrays-offline`, [фрагмент](https://github.com/cp-algorithms/cp-algorithms/blob/9392ad98aabadd2bc2feab65b91881918dfe560e/src/data_structures/disjoint_set_union.md#L274).
  В первых пяти результатах отсутствуют требуемые диапазоны `core/cp-algorithms/src/data_structures/disjoint_set_union.md:246`.

### test-01

In Library Checker Shortest Path, what do I print besides the shortest distance when the destination is reachable?

Цель `library-checker:core/library-checker/graph/shortest_path/task.md#output@en`. Достижима в baseline — да.

- **baseline** · ранг 20, лучший чанк цели `flat:169` (0.8427), прямая оценка 0.9214, оценка по дереву —, выбранная ветвь direct, первый раздел `cp-algorithms:core/cp-algorithms/src/graph/breadth-first-search.md#applications-of-bfs`, [фрагмент](https://github.com/cp-algorithms/cp-algorithms/blob/9392ad98aabadd2bc2feab65b91881918dfe560e/src/graph/breadth-first-search.md#L141-L146).
  В первых пяти результатах отсутствуют требуемые диапазоны `core/library-checker/graph/shortest_path/task.md:57`, `core/library-checker/graph/shortest_path/task.md:58`.
- **structure** · ранг 16, лучший чанк цели `section:226` (0.8548), прямая оценка 0.9274, оценка по дереву —, выбранная ветвь direct, первый раздел `cp-algorithms:core/cp-algorithms/src/graph/dijkstra.md#dijkstra-algorithm`, [фрагмент](https://github.com/cp-algorithms/cp-algorithms/blob/9392ad98aabadd2bc2feab65b91881918dfe560e/src/graph/dijkstra.md#L35).
  В первых пяти результатах отсутствуют требуемые диапазоны `core/library-checker/graph/shortest_path/task.md:57`, `core/library-checker/graph/shortest_path/task.md:58`.
- **section_direct** · ранг 15, лучший чанк цели `section:226` (0.8548), прямая оценка 0.9274, оценка по дереву —, выбранная ветвь direct, первый раздел `library-checker:core/library-checker/graph/shortest_path/task.md#statement@en`, [фрагмент](https://github.com/yosupo06/library-checker-problems/blob/6a94d97d96c5857de0c4b2a96ff85b49062ce9d3/graph/shortest_path/task.md#L4-L7).
  В первых пяти результатах отсутствуют требуемые диапазоны `core/library-checker/graph/shortest_path/task.md:57`, `core/library-checker/graph/shortest_path/task.md:58`.

### test-19

The 0–1 BFS introduction points to a solver for general weights. Where does that article explain the dense-graph implementation that scans unmarked vertices?

Цель `cp-algorithms:core/cp-algorithms/src/graph/dijkstra.md#implementation`. Достижима в baseline — да.

- **baseline** · ранг 4, лучший чанк цели `flat:63` (0.8539), прямая оценка 0.9270, оценка по дереву —, выбранная ветвь direct, первый раздел `cp-algorithms:core/cp-algorithms/src/graph/breadth-first-search.md#applications-of-bfs`, [фрагмент](https://github.com/cp-algorithms/cp-algorithms/blob/9392ad98aabadd2bc2feab65b91881918dfe560e/src/graph/breadth-first-search.md#L126-L128).
- **structure** · ранг 4, лучший чанк цели `section:75` (0.8508), прямая оценка 0.9254, оценка по дереву —, выбранная ветвь direct, первый раздел `cp-algorithms:core/cp-algorithms/src/graph/breadth-first-search.md#breadth-first-search`, [фрагмент](https://github.com/cp-algorithms/cp-algorithms/blob/9392ad98aabadd2bc2feab65b91881918dfe560e/src/graph/breadth-first-search.md#L122).
  В первых пяти результатах отсутствуют требуемые диапазоны `core/cp-algorithms/src/graph/dijkstra.md:79`, `core/cp-algorithms/src/graph/dijkstra.md:86`.
- **section_direct** · ранг 3, лучший чанк цели `section:75` (0.8508), прямая оценка 0.9254, оценка по дереву —, выбранная ветвь direct, первый раздел `cp-algorithms:core/cp-algorithms/src/graph/breadth-first-search.md#applications-of-bfs`, [фрагмент](https://github.com/cp-algorithms/cp-algorithms/blob/9392ad98aabadd2bc2feab65b91881918dfe560e/src/graph/breadth-first-search.md#L122).
  В первых пяти результатах отсутствуют требуемые диапазоны `core/cp-algorithms/src/graph/dijkstra.md:79`, `core/cp-algorithms/src/graph/dijkstra.md:86`.

Выводы ограничены версиями корпуса и модели в этом снимке и размеченными вопросами.
