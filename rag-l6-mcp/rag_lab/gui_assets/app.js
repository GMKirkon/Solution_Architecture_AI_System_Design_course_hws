"use strict";

const form = document.querySelector("#query-form");
const field = document.querySelector("#query");
const corpus = document.querySelector("#corpus");
const secondCorpus = document.querySelector("#second-corpus");
const compareToggle = document.querySelector("#compare-toggle");
const compareMethodsToggle = document.querySelector("#compare-methods-toggle");
const compareLanguagesToggle = document.querySelector("#compare-languages-toggle");
const comparisonResults = document.querySelector("#comparison-results");
const mode = document.querySelector("#mode");
const topK = document.querySelector("#top-k");
const context = document.querySelector("#extra-context");
const searchButton = document.querySelector("#search-button");
const answerButton = document.querySelector("#answer-button");
const routeButton = document.querySelector("#route-button");
const rstButton = document.querySelector("#rst-button");
const hybridRstButton = document.querySelector("#hybrid-rst-button");
const panel = document.querySelector("#results-panel");
const heading = document.querySelector("#results-heading");
const empty = document.querySelector("#empty-state");
const pending = document.querySelector("#pending");
const summary = document.querySelector("#result-summary");
const error = document.querySelector("#form-error");
const answerContainer = document.querySelector("#answer-results");
const hitsContainer = document.querySelector("#hits");
const extraContainer = document.querySelector("#additional");
const examples = document.querySelector("#examples");
const exampleLanguage = document.querySelector("#example-language");
const languageHint = document.querySelector("#language-hint");
const corpusStatus = document.querySelector("#corpus-status");
const corpora = new Map();
const lastResults = new Map();
const retrievalMethods = [
  ["dense", "Dense", "Смысловая близость E5"],
  ["full-text", "BM25", "Совпадения слов и токенов"],
  ["hybrid", "RRF", "Объединение рангов Dense и BM25"]
];
const exampleLanguages = [
  ["ru", "Русский"],
  ["en", "English"],
  ["zh-Hans", "中文"]
];

const algorithmsExamples = [
  ["Дейкстра и очередь", {
    ru: "Базовая статья CP-Algorithms о Дейкстре отсылает к разреженному случаю. Где показано, как обойтись без decrease-key и что делать с устаревшей парой в очереди?",
    en: "The main CP-Algorithms article on Dijkstra links to the sparse-graph case. Where does it explain how to avoid decrease-key and what to do with stale pairs in the queue?",
    "zh-Hans": "CP-Algorithms 关于 Dijkstra 的主条目链接到了稀疏图版本。哪里说明了怎样省去 decrease-key 操作，以及如何处理优先队列中已过期的条目？"
  }, true],
  ["Недостижимая вершина", {
    ru: "Что именно выводить, если в задаче Shortest Path на Library Checker путь из s в t отсутствует?",
    en: "In Library Checker’s Shortest Path problem, what exactly should be printed if there is no path from s to t?",
    "zh-Hans": "在 Library Checker 的 Shortest Path 题目中，如果从 s 到 t 没有路径，应该输出什么？"
  }],
  ["Сжатие пути в DSU", {
    ru: "В каком разделе CP-Algorithms собраны сжатие пути, объединение по рангу и итоговая сложность DSU?",
    en: "Which section of CP-Algorithms brings together path compression, union by rank, and the resulting complexity of DSU?",
    "zh-Hans": "CP-Algorithms 的哪个小节把并查集的路径压缩、按秩合并以及两者结合后的时间复杂度联系起来了？"
  }]
];

const sampleQueries = {
  algorithms: algorithmsExamples,
  "algorithms-expanded": [
    ["Рюкзак 0/1", {
      ru: "Как посчитать множество максимальной суммы стоимости, веса не больше W",
      en: "How do I find the subset of maximum total value with total weight at most W?",
      "zh-Hans": "怎样找出总重量不超过 W 且总价值最大的物品集合？"
    }],
    ["Оптимизация DP", {
      ru: "Я знаю оптимальную точку разбиения для среднего столбца строки DP. Когда это знание позволяет ограничить поиск для столбцов слева и справа и какие границы оно даёт?",
      en: "I know where the best split for the middle column of a DP row occurs. When can I use this to bound the candidate splits for columns on either side, and which way do the bounds go?",
      "zh-Hans": "已知动态规划某一行中间一列的最优分割点。什么条件下可以用它缩小左右两侧各列的候选范围？两侧分别得到上界还是下界？"
    }],
    ...algorithmsExamples
  ],
  postgresql: [["Оконные функции", {
    ru: "Чем оконные функции отличаются от обычных агрегатных функций по тому, какие строки они возвращают?",
    en: "How do window functions differ from regular aggregate functions in how they return rows?",
    "zh-Hans": "窗口函数和普通聚合函数在返回结果行方面有什么区别？"
  }]],
  python: [["Список как стек", {
    ru: "Как использовать список Python в качестве стека с порядком «последним вошёл, первым вышел»?",
    en: "How can a Python list be used as a last-in, first-out stack?",
    "zh-Hans": "如何把 Python 列表用作后进先出的栈？"
  }]],
  "pro-git": [["Риски rebase", {
    ru: "Почему следует избегать rebase коммитов, которые я уже отправил и на основе которых другие могли начать работу?",
    en: "Why should I avoid rebasing commits that I have already pushed and others may have based work on?",
    "zh-Hans": "为什么应该避免对已经推送、而且其他人可能已据此开展工作的提交执行 rebase？"
  }]],
  constitution: [["Неприкосновенность жилища", {
    ru: "Когда можно войти в жилище против воли проживающих в нём людей?",
    en: "When is it permitted to enter a home against the will of its residents?",
    "zh-Hans": "在什么情况下可以违背居住者的意愿进入其住宅？"
  }]],
  django: [["Миграции", {
    ru: "Как Django обнаруживает изменения моделей и создаёт файлы миграций перед их применением?",
    en: "How does Django detect model changes and create the migration files before applying them?",
    "zh-Hans": "Django 如何检测模型的变化，并在应用迁移之前生成迁移文件？"
  }]]
};

let busy = false;
let codexAvailable = false;
let comparisonMode = null;
let activeExample = null;

function element(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value !== undefined) node.textContent = String(value);
  return node;
}

function sourceAnchor(url, label) {
  if (typeof url !== "string") return null;
  try {
    const parsed = new URL(url);
    if (parsed.protocol !== "https:" || parsed.username || parsed.password) return null;
    const link = element("a", "source-link", label);
    link.setAttribute("href", url);
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    return link;
  } catch {
    return null;
  }
}

function counted(value, forms) {
  const last = value % 10;
  const tens = value % 100;
  const formIndex = tens >= 11 && tens <= 19 ? 2 : last === 1 ? 0 : last >= 2 && last <= 4 ? 1 : 2;
  return value + " " + forms[formIndex];
}

function fileLabel(path) {
  if (!path) return "Источник";
  const parts = path.split("/");
  return parts.slice(-2).join("/");
}

function coordinates(source) {
  if (Number.isInteger(source.page) && source.page > 0) {
    return fileLabel(source.path) + " · стр. " + source.page;
  }
  if (typeof source.anchor === "string") {
    return fileLabel(source.path) + (source.anchor ? " · #" + source.anchor : "");
  }
  const start = source.line_start;
  const end = source.line_end;
  const lines = start ? " · " + start + (end && end !== start ? "–" + end : "") : "";
  return fileLabel(source.path) + lines;
}

function renderFragment(fragment, kind) {
  const block = element("div", "fragment");
  const source = fragment.source_ref || {};
  if (kind) block.append(element("p", "context-kind", kind));
  const link = sourceAnchor(source.url, coordinates(source));
  if (link) {
    link.title = source.path || "";
    block.append(link);
  } else {
    const local = element("span", "source-coordinate", coordinates(source));
    local.title = source.path || "";
    block.append(local);
  }
  block.append(element("pre", "", fragment.text || ""));
  if (Array.isArray(source.references) && source.references.length) {
    const related = element("div", "references");
    for (const [index, url] of source.references.entries()) {
      const anchor = sourceAnchor(url, "Связанный источник " + (index + 1));
      if (anchor) related.append(anchor);
    }
    if (related.childElementCount) block.append(related);
  }
  return block;
}

function renderHits(container, hits, openFirst, titleTag = "h3") {
  const fragment = document.createDocumentFragment();
  hits.forEach((hit, index) => {
    const card = element("article", "result-card");
    const header = element("header");
    const title = element("div", "hit-title");
    const label = element("div");
    const path = Array.isArray(hit.title_path) ? hit.title_path : [];
    const name = path.at(-1) || hit.section_id || "Раздел";
    if (path.length > 1) label.append(element("p", "hit-origin", path.slice(0, -1).join(" / ")));
    label.append(element(titleTag, "", name));
    title.append(element("span", "rank", index + 1), label);
    header.append(title);
    if (Number.isFinite(hit.score)) {
      header.append(element("span", "score", "Балл " + hit.score.toLocaleString("ru-RU", {
        minimumFractionDigits: 3, maximumFractionDigits: 4
      })));
    }
    card.append(header);
    if (hit.fragments && hit.fragments.length) {
      const details = element("details", "hit-fragments");
      details.open = openFirst && index === 0;
      details.append(element("summary", "", "Фрагменты · " + hit.fragments.length));
      for (const excerpt of hit.fragments) details.append(renderFragment(excerpt));
      card.append(details);
    }
    fragment.append(card);
  });
  container.replaceChildren(fragment);
}

function renderAdditional(container, contexts) {
  container.replaceChildren();
  if (!contexts || !contexts.length) return;
  const card = element("section", "context-card");
  card.append(element("h3", "", "Дополнительный контекст"));
  const labels = {
    preceding_prose: "Пояснение к коду",
    incoming_link: "Входящая ссылка"
  };
  for (const contextItem of contexts) {
    card.append(renderFragment(contextItem, labels[contextItem.context_kind] || "Дополнительный фрагмент"));
  }
  container.append(card);
}

function renderRoute(container, steps) {
  const card = element("section", "context-card route-card");
  card.append(element("h3", "", "Ход исследования через MCP"));
  const list = element("ol", "route-steps");
  for (const step of steps) {
    const {arguments: args, result, tool} = step;
    const stepRow = element("li");
    const details = element("details", "hit-fragments");
    const target = args.query ?? result?.title_path.join(" / ") ?? args.section_id;
    const summary = element("summary");
    summary.append(element("code", "", tool));
    if (target) summary.append(document.createTextNode(" · " + target));
    details.append(summary);
    if (step.error) {
      details.append(element("p", "muted", step.error));
    } else if (result.fragments) {
      for (const excerpt of result.fragments) details.append(renderFragment(excerpt));
    } else {
      const sections = result.hits ?? [result.parent, ...result.children, ...result.links].filter(Boolean);
      if (sections.length) {
        const titles = element("ul", "route-targets");
        for (const section of sections) {
          const label = section.title ?? section.title_path.join(" / ");
          titles.append(element("li", "", label));
        }
        details.append(titles);
      } else {
        details.append(element("p", "muted", "Подходящих разделов нет."));
      }
    }
    stepRow.append(details);
    list.append(stepRow);
  }
  card.append(list);
  container.append(card);
}

function renderRst(container, rst, steps) {
  const card = element("section", "context-card rst-card");
  card.append(element("h3", "", "Состояние RST"));
  const controls = element("div", "rst-controls");
  const previous = element("button", "button button-secondary", "Назад");
  const next = element("button", "button button-secondary", "Дальше");
  previous.type = next.type = "button";
  const select = element("select");
  select.setAttribute("aria-label", "Шаг исследования");
  const actions = {
    search_sections: "Поиск",
    expand_section: "Раскрытие раздела",
    read_section: "Чтение раздела",
    follow_link: "Переход по ссылке"
  };
  const headings = new Map();
  for (const doc of rst.documents) {
    for (const entry of doc.headings) headings.set(entry.section_id, entry.title);
  }
  let documents = rst.documents;
  let windows = new Map(rst.windows.map(window => [window.document_id, window.fragments]));
  const links = new Map((rst.links ?? []).map(link => [link.link_id, link]));
  const snapshots = steps.map((step, index) => {
    const linkedDocument = step.result?.document;
    const link = links.get(step.arguments.link_id);
    if (linkedDocument) {
      documents = [...documents, linkedDocument];
      for (const entry of linkedDocument.headings) headings.set(entry.section_id, entry.title);
    }
    const window = step.result?.rst_window;
    if (window) {
      windows = new Map(windows);
      windows.set(window.document_id, window.fragments);
    }
    for (const offered of step.result?.rst_links ?? []) links.set(offered.link_id, offered);
    const target = linkedDocument?.title ?? headings.get(step.arguments.section_id) ?? link?.title;
    select.add(new Option((index + 1) + ". " + actions[step.tool] + (target ? " · " + target : ""), index));
    return {documents, windows, linkedDocument, link};
  });
  controls.append(previous, select, next);
  const status = element("p", "muted rst-status");
  status.setAttribute("role", "status");
  const reason = element("p", "muted rst-link-reason");
  const view = element("div", "rst-view");
  const tree = element("div", "rst-pane");
  const opened = element("div", "rst-pane");
  for (const [pane, label] of [[tree, "Дерево заголовков"], [opened, "Открытые фрагменты"]]) {
    pane.tabIndex = 0;
    pane.setAttribute("role", "region");
    pane.setAttribute("aria-label", label);
  }
  view.append(tree, opened);
  card.append(controls, status, reason, view);
  container.append(card);

  const key = fragment => JSON.stringify([fragment.source_section_id, fragment.start, fragment.end]);
  function showStep(index) {
    const step = steps[index];
    const current = snapshots[index];
    const prior = snapshots[index - 1]?.windows ?? new Map();
    const fragments = [...current.windows.values()].flat();
    const previousFragments = [...prior.values()].flat();
    const activeIds = new Set(fragments.map(fragment => fragment.source_section_id));
    const priorIds = new Set(previousFragments.map(fragment => fragment.source_section_id));
    const readId = step.tool === "read_section" ? step.result?.section_id : undefined;
    const activeSpans = new Set(fragments.map(key));
    const oldSpans = new Set(previousFragments.map(key));
    const added = fragments.filter(fragment => !oldSpans.has(key(fragment))).length;
    const closed = previousFragments.filter(fragment => !activeSpans.has(key(fragment))).length;
    const destination = current.linkedDocument?.title;
    const from = headings.get(current.link?.from_section_id);
    const direction = current.link?.direction === "incoming" ? "входящая ссылка" : "исходящая ссылка";
    const transition = destination
      ? from ? "Переход из «" + from + "» в «" + destination + "» (" + direction + "). "
        : "Открыт документ «" + destination + "». "
      : "";
    status.textContent = step.error ?? (
      transition + "Открыто " + fragments.length + ". Добавилось " + added + ". Свернулось " + closed + "."
    );
    const missingFact = step.tool === "follow_link" ? step.arguments.missing_fact : "";
    reason.hidden = !missingFact;
    reason.replaceChildren();
    if (missingFact) {
      reason.append(element("strong", "", "Искомый факт"), document.createTextNode(" " + missingFact));
    }
    tree.replaceChildren(element("h4", "", "Дерево заголовков"));
    opened.replaceChildren(element("h4", "", "Открытые фрагменты"));
    for (const doc of current.documents) {
      const children = new Map();
      for (const entry of doc.headings) {
        if (!children.has(entry.parent_id)) children.set(entry.parent_id, []);
        children.get(entry.parent_id).push(entry);
      }
      const branch = parentId => {
        const list = element("ul", "rst-tree");
        for (const entry of children.get(parentId) ?? []) {
          const row = element("li");
          const active = activeIds.has(entry.section_id);
          const title = element("div", "rst-heading" + (active ? " rst-heading-open" : ""), entry.title);
          const state = active ? (readId === entry.section_id ? "Прочитан" : "Открыт")
            : priorIds.has(entry.section_id) ? "Свёрнут" : "";
          if (state) title.append(element("span", "rst-heading-state", state));
          row.append(title);
          if (children.has(entry.section_id)) row.append(branch(entry.section_id));
          list.append(row);
        }
        return list;
      };
      const roots = children.get(null) ?? [];
      if (roots.length !== 1 || roots[0].title !== doc.title) tree.append(element("h5", "", doc.title));
      if (doc.document_id === current.linkedDocument?.document_id) {
        tree.append(element("span", "rst-document-added", "Документ по ссылке"));
      }
      tree.append(branch(null));
      const excerpts = current.windows.get(doc.document_id) ?? [];
      if (!excerpts.length) continue;
      opened.append(element("h5", "", doc.title));
      for (const excerpt of excerpts) {
        opened.append(renderFragment(excerpt, headings.get(excerpt.source_section_id)));
      }
    }
    if (!current.documents.length) tree.append(element("p", "muted", "Поиск не нашёл документов."));
    if (!fragments.length) opened.append(element("p", "muted", "На этом шаге текст не открыт."));
    opened.scrollTop = 0;
    select.selectedIndex = index;
    previous.disabled = index === 0;
    next.disabled = index === steps.length - 1;
  }
  select.addEventListener("change", () => showStep(select.selectedIndex));
  previous.addEventListener("click", () => showStep(select.selectedIndex - 1));
  next.addEventListener("click", () => showStep(select.selectedIndex + 1));
  showStep(0);
}

function renderAnswer(container, result, retrieval, language) {
  container.replaceChildren();
  if (typeof result.answer !== "string" || !result.answer.trim()) return;

  const card = element("article", "answer-card");
  const header = element("header");
  header.append(element("h3", "", "Ответ Codex"));
  if (result.tool_call_id) {
    const chip = element("span", "answer-proof", "MCP вызван · " + result.tool_call_id);
    chip.title = result.model ? result.model + " · " + result.tool_call_id : result.tool_call_id;
    header.append(chip);
  }
  const answerText = element("p");
  if (language && result.citations?.length) answerText.lang = language;
  result.answer.split(/(`[^`\n]+`)/g).forEach((part, index) => {
    answerText.append(index % 2 ? element("code", "", part.slice(1, -1)) : document.createTextNode(part));
  });
  card.append(header, answerText);

  const steps = result.route_steps || [];
  const excerpts = (retrieval.hits || []).flatMap(hit => hit.fragments || [])
    .concat(retrieval.additional_evidence || [], steps.flatMap(step => step.result?.fragments || []));
  const sources = new Map(excerpts.map(item => [item.source_ref?.url, item.source_ref]));
  const citations = Array.isArray(result.citations) ? result.citations : [];
  const linked = element("div", "answer-sources");
  for (const [index, url] of citations.entries()) {
    const source = sources.get(url);
    const anchor = sourceAnchor(url, source ? coordinates(source) : "Источник " + (index + 1));
    if (anchor) linked.append(anchor);
  }
  if (linked.childElementCount) {
    linked.prepend(element("h4", "", "Источники ответа"));
    card.append(linked);
  }
  container.append(card);
  if (steps.length) {
    if (retrieval.rst) renderRst(container, retrieval.rst, steps);
    else renderRoute(container, steps);
  }
}

function setBusy(running, answering, documentRoute = false) {
  busy = running;
  field.readOnly = running;
  form.setAttribute("aria-busy", String(running));
  panel.setAttribute("aria-busy", String(running));
  for (const control of [
    mode, topK, context, compareToggle, compareMethodsToggle, compareLanguagesToggle, exampleLanguage,
    ...examples.querySelectorAll("button")
  ]) {
    control.disabled = running;
  }
  corpus.disabled = running || corpora.size <= 1;
  secondCorpus.disabled = running || comparisonMode !== "corpora";
  searchButton.disabled = running || !corpora.has(corpus.value);
  answerButton.disabled = running || comparisonMode === "corpora" || !codexAvailable;
  routeButton.disabled = answerButton.disabled || comparisonMode !== null;
  rstButton.disabled = routeButton.disabled;
  hybridRstButton.disabled = routeButton.disabled;
  pending.hidden = !running;
  if (running) {
    document.querySelector("#pending-message").textContent = documentRoute
      ? "Codex исследует связанные разделы через MCP…"
      : answering ? "Codex обращается к корпусу через MCP…"
      : comparisonMode === "methods" ? "Сравниваем Dense, BM25 и RRF…"
      : comparisonMode === "languages" ? "Ищем по трём формулировкам вопроса…"
      : comparisonMode === "corpora" ? "Ищем разделы в обоих корпусах…" : "Ищем разделы в корпусе…";
  }
}

function resetResults() {
  error.hidden = true;
  empty.hidden = false;
  summary.hidden = true;
  answerContainer.replaceChildren();
  hitsContainer.replaceChildren();
  extraContainer.replaceChildren();
  comparisonResults.replaceChildren();
}

function showError(message) {
  error.textContent = message;
  error.hidden = false;
}

function duration(milliseconds) {
  if (!Number.isFinite(milliseconds)) return "";
  return milliseconds < 1000 ? " · " + Math.round(milliseconds) + " мс"
    : " · " + (milliseconds / 1000).toLocaleString("ru-RU", {maximumFractionDigits: 1}) + " с";
}

function queryOptions() {
  return {
    query: field.value.trim(),
    corpus: corpus.value,
    mode: mode.value,
    k: Number(topK.value),
    extra_context: context.checked
  };
}

function validatedRetrieval(retrieval, selected) {
  if (!retrieval || !Array.isArray(retrieval.hits)) {
    throw new Error("Сервер не вернул выдачу.");
  }
  if (retrieval.snapshot_id !== selected.snapshot_id) {
    throw new Error("Сервер вернул выдачу для другого снимка. Обнови страницу.");
  }
  return retrieval;
}

function resultCount(hits) {
  return hits.length ? counted(hits.length, ["раздел", "раздела", "разделов"]) : "Разделы не найдены";
}

function showResult(result, answering, selected) {
  const retrieval = validatedRetrieval(answering ? result.retrieval : result, selected);
  empty.hidden = true;
  if (answering) renderAnswer(answerContainer, result, retrieval);
  renderAdditional(extraContainer, retrieval.additional_evidence);
  renderHits(hitsContainer, retrieval.hits, !retrieval.additional_evidence?.length);
  summary.textContent = selected.label + " · " + resultCount(retrieval.hits) + duration(result.elapsed_ms);
  summary.hidden = false;
}

function failureMessage(failure) {
  return failure instanceof TypeError ? "Сервер недоступен. Проверь, что локальный интерфейс запущен."
    : failure.message;
}

function showComparison(selections, outcomes, answering) {
  for (const [index, selected] of selections.entries()) {
    const column = element("section", "comparison-column");
    const header = element("header");
    const title = element("h3", "", selected.label);
    title.id = "comparison-heading-" + index;
    column.setAttribute("aria-labelledby", title.id);
    header.append(title);
    if (selected.description) header.append(element("p", "muted comparison-method", selected.description));
    if (selected.language) {
      const question = element("p", "comparison-query", selected.query);
      question.lang = selected.language;
      header.append(question);
    }
    column.append(header);
    const outcome = outcomes[index];
    if (outcome.status === "fulfilled") {
      const {result, retrieval} = outcome.value;
      const {hits, additional_evidence: evidence} = retrieval;
      header.append(element("p", "result-summary", resultCount(hits) + duration(result.elapsed_ms)));
      if (answering) {
        const answer = element("div", "comparison-answer");
        renderAnswer(answer, result, retrieval, selected.language);
        column.append(answer);
      }
      const sections = element("div", "hits");
      renderHits(sections, hits, !selected.retrieval, "h4");
      column.append(sections);
      if (evidence?.length) {
        const extra = element("div");
        renderAdditional(extra, evidence);
        column.append(extra);
      }
    } else {
      const alert = element("p", "form-error", failureMessage(outcome.reason));
      alert.setAttribute("role", "alert");
      column.append(alert);
    }
    comparisonResults.append(column);
  }
}

function markActiveExample() {
  const presets = sampleQueries[corpus.value] || [];
  for (const [index, button] of examples.querySelectorAll("button").entries()) {
    button.setAttribute("aria-pressed", String(presets[index] === activeExample));
  }
  languageHint.hidden = comparisonMode !== "languages" || activeExample !== null;
  languageHint.textContent = presets.length
    ? "Выбери готовый пример для сравнения на русском, английском и китайском."
    : "Выбери корпус с готовыми примерами.";
}

function fillExample() {
  field.value = activeExample[1][exampleLanguage.value];
  field.lang = exampleLanguage.value;
}

function selectCorpus() {
  const selected = corpora.get(corpus.value);
  corpusStatus.lastElementChild.textContent = counted(selected.documents, ["документ", "документа", "документов"])
    + " · " + counted(selected.sections, ["раздел", "раздела", "разделов"]);
  corpusStatus.title = "Снимок " + selected.snapshot_id;

  const presets = sampleQueries[selected.id] || [];
  if (!presets.includes(activeExample)) {
    activeExample = null;
    field.removeAttribute("lang");
  }
  const exampleLabel = comparisonMode === "corpora" ? "Примеры · " + selected.label : "Примеры";
  examples.replaceChildren(element("span", "muted examples-label", exampleLabel));
  document.querySelector("#example-controls").hidden = !presets.length;
  for (const preset of presets) {
    const example = element("button", "example", preset[0]);
    example.type = "button";
    example.addEventListener("click", () => {
      activeExample = preset;
      fillExample();
      markActiveExample();
      context.checked = preset[2] ?? false;
      form.requestSubmit(searchButton);
    });
    examples.append(example);
  }
  markActiveExample();

  resetResults();
  const last = lastResults.get(selected.id);
  if (!comparisonMode && last && last.options === JSON.stringify(queryOptions())) {
    showResult(last.result, last.answering, selected);
  }
}

async function fetchResult(endpoint, request) {
  const response = await fetch(endpoint, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(request)
  });
  let result;
  try {
    result = await response.json();
  } catch {
    throw new Error("Сервер вернул непонятный ответ. Попробуй ещё раз.");
  }
  if (!response.ok) throw new Error(result.error || "Запрос не выполнен.");
  return result;
}

async function compareResults(request, selected, other, answering) {
  let selections;
  if (comparisonMode === "corpora") {
    selections = [selected, other].map(entry => ({label: entry.label, entry}));
  } else if (comparisonMode === "methods") {
    selections = retrievalMethods.map(([retrieval, label, description]) => ({label, retrieval, description, entry: selected}));
  } else {
    selections = exampleLanguages.map(([language, label]) => ({
      label, language, query: activeExample[1][language], entry: selected
    }));
  }
  const run = async ({entry, retrieval = "dense", query = request.query}) => {
    const result = await fetchResult(answering ? "/api/answer" : "/api/search", {
      ...request, corpus: entry.id, retrieval, query
    });
    return {result, retrieval: validatedRetrieval(answering ? result.retrieval : result, entry)};
  };
  let outcomes;
  if (answering) {
    outcomes = [];
    for (const [index, selection] of selections.entries()) {
      document.querySelector("#pending-message").textContent =
        "Codex · " + selection.label + " · ответ " + (index + 1) + " из " + selections.length + "…";
      const [outcome] = await Promise.allSettled([run(selection)]);
      outcomes.push(outcome);
    }
  } else {
    outcomes = await Promise.allSettled(selections.map(run));
  }
  showComparison(selections, outcomes, answering);
  if (comparisonMode !== "corpora") {
    summary.textContent = selected.label;
    summary.hidden = false;
  }
}

async function submitQuery(event) {
  event.preventDefault();
  const request = queryOptions();
  const selected = corpora.get(request.corpus);
  if (busy || !selected) return;

  if (comparisonMode === "languages" && !activeExample) {
    showError(languageHint.textContent);
    examples.querySelector("button")?.focus();
    return;
  }
  if (!request.query) {
    showError("Введи вопрос для поиска.");
    field.focus();
    return;
  }
  const other = corpora.get(secondCorpus.value);
  if (comparisonMode === "corpora" && (!other || other.id === selected.id)) {
    showError("Выбери два разных корпуса.");
    secondCorpus.focus();
    return;
  }
  const action = comparisonMode === "corpora" ? "search" : event.submitter?.value;
  const documentRoute = action === "route" || action === "rst" || action === "hybrid-rst";
  const answering = documentRoute || action === "answer";
  if (answering && !codexAvailable) return;
  resetResults();
  empty.hidden = true;
  setBusy(true, answering, documentRoute);
  let succeeded = false;

  try {
    if (comparisonMode) {
      await compareResults(request, selected, other, answering);
    } else {
      const body = action === "hybrid-rst" ? {...request, hybrid_rst: true}
        : action === "rst" ? {...request, rst: true}
        : action === "route" ? {...request, document_route: true} : request;
      const result = await fetchResult(answering ? "/api/answer" : "/api/search", body);
      showResult(result, answering, selected);
      lastResults.set(selected.id, {options: JSON.stringify(request), result, answering});
    }
    succeeded = true;
  } catch (failure) {
    showError(failureMessage(failure));
  } finally {
    setBusy(false, false);
    if (succeeded) {
      heading.focus({preventScroll: true});
      const firstCitation = comparisonResults.querySelector("details[open] .source-link");
      const preview = firstCitation || heading;
      if ((comparisonMode || window.matchMedia("(max-width: 720px)").matches) &&
          preview.getBoundingClientRect().bottom > window.innerHeight) {
        heading.scrollIntoView({block: "start"});
      }
    }
  }
}

form.addEventListener("submit", submitQuery);
corpus.addEventListener("change", selectCorpus);
secondCorpus.addEventListener("change", resetResults);
function toggleComparison(nextMode) {
  comparisonMode = comparisonMode === nextMode ? null : nextMode;
  const comparingCorpora = comparisonMode === "corpora";
  const comparingMethods = comparisonMode === "methods";
  const comparingLanguages = comparisonMode === "languages";
  compareToggle.setAttribute("aria-pressed", String(comparingCorpora));
  compareMethodsToggle.setAttribute("aria-pressed", String(comparingMethods));
  compareLanguagesToggle.setAttribute("aria-pressed", String(comparingLanguages));
  field.required = !comparingLanguages;
  document.querySelector("#second-corpus-picker").hidden = !comparingCorpora;
  document.querySelector("#corpus-label").textContent = comparingCorpora ? "Первый корпус" : "Корпус";
  document.querySelector("#search-label").textContent =
    comparingCorpora ? "Найти в обоих" : comparingMethods ? "Найти тремя методами"
      : comparingLanguages ? "Найти на трёх языках" : "Найти разделы";
  document.querySelector("#work-grid").classList.toggle("is-comparing", comparisonMode !== null);
  comparisonResults.classList.toggle("is-method-comparison", comparingMethods);
  comparisonResults.classList.toggle("is-language-comparison", comparingLanguages);
  document.querySelector("#codex-status").hidden = comparingCorpora;
  answerButton.hidden = comparingCorpora;
  answerButton.textContent = comparingMethods || comparingLanguages ? "Получить 3 ответа Codex" : "Ответ через Codex";
  routeButton.hidden = comparisonMode !== null;
  rstButton.hidden = comparisonMode !== null;
  hybridRstButton.hidden = comparisonMode !== null;
  corpusStatus.hidden = comparingCorpora;
  if (comparingCorpora && secondCorpus.value === corpus.value) {
    secondCorpus.value = [...corpora.keys()].find(id => id !== corpus.value);
  }
  selectCorpus();
  setBusy(false, false);
  if (comparingCorpora) secondCorpus.focus();
}
compareToggle.addEventListener("click", () => toggleComparison("corpora"));
compareMethodsToggle.addEventListener("click", () => toggleComparison("methods"));
compareLanguagesToggle.addEventListener("click", () => toggleComparison("languages"));
exampleLanguage.addEventListener("change", () => {
  if (!activeExample) return;
  fillExample();
  resetResults();
});
field.addEventListener("input", () => {
  activeExample = null;
  field.removeAttribute("lang");
  markActiveExample();
  resetResults();
});
for (const control of [mode, topK, context]) control.addEventListener("change", resetResults);

field.addEventListener("keydown", event => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey) && !event.isComposing && !busy) {
    event.preventDefault();
    form.requestSubmit(searchButton);
  }
});

async function loadStatus() {
  const codexStatus = document.querySelector("#codex-status");
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error();
    const data = await response.json();
    for (const entry of data.corpora) {
      corpora.set(entry.id, entry);
      corpus.add(new Option(entry.label, entry.id));
      secondCorpus.add(new Option(entry.label, entry.id));
    }
    corpus.value = data.default_corpus;
    compareToggle.hidden = corpora.size < 2;
    compareMethodsToggle.hidden = corpora.size === 0;
    compareLanguagesToggle.hidden = ![...corpora.keys()].some(id => sampleQueries[id]?.length);
    selectCorpus();
    corpusStatus.classList.add("is-ready");
    codexAvailable = data.codex_available === true;
    setBusy(false, false);
    codexStatus.textContent = codexAvailable
      ? "Модель Codex · " + (data.answer_model || "по умолчанию")
        + (data.answer_effort ? " · " + data.answer_effort : "")
      : "Для ответа модели нужен локальный Codex CLI.";
  } catch {
    corpusStatus.lastElementChild.textContent = "Корпус недоступен";
    codexStatus.textContent = "Статус Codex недоступен.";
  }
}

loadStatus();
