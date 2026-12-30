import { api, loginUrl, query } from "./api.js";
import { h, $, put, icon, num, ago, pages, purgeText, empty, pager, roam } from "./dom.js";
import { spots, STATE } from "./books.js";
import { matchTitles, search, strong, titlesOf } from "./find.js";
import { keepButton } from "./tray.js";
import { heading } from "./markdown.js";
import { book as bookIcon, layers, pile, slice, tints } from "./glass.js";
import { recents, store } from "./prefs.js";

export const readUrl = (doc, section, chunk) =>
  `/read/${encodeURIComponent(doc)}${query({ section, chunk })}`;

const bookUrl = (id) => `/library${query({ book: id })}`;

// 整个文件夹就是一本书时，各处都用书名代替文件夹名
export const folderName = (f) => f.book?.title || f.name;
const folderIcon = (f, colour) => (f.book ? bookIcon(colour.get(f.id)) : pile(colour.get(f.id), 3));
const amount = (books, docs, unit = "份") => [books > 0 && `${num(books)} 本书`, (docs > 0 || !books) && `${num(docs)} ${unit}`].filter(Boolean).join("，");

export function searchBox(ctx, { folder = () => "", keywordOnly = false } = {}) {
  const input = h("input", {
    type: "search", name: "q", "aria-label": "搜索知识库", placeholder: "输入问题或关键词", maxlength: "1024", autocomplete: "off", enterkeyhint: "search",
  });
  const ranking = ctx.admin ? h("input", { type: "checkbox" }) : null;
  return h("form", { class: "home-search", role: "search", onsubmit: (e) => {
    e.preventDefault();
    if (input.value.trim()) ctx.go(`/${query({ q: input.value.trim(), folder: folder(), ranking: ranking?.checked ? 1 : undefined })}`);
    else input.focus(); // 还没写内容就点搜索，把光标放进去
  } },
    h("div", { class: "big-search" }, icon("search"), input, h("kbd", { "aria-hidden": "true" }, "/"),
      h("button", { class: "btn primary" }, "搜索")),
    (ranking || keywordOnly) && h("div", { class: "search-options meta" },
      ranking && h("label", { class: "rank-option" }, ranking, "显示检索排名"),
      keywordOnly && h("span", { class: "search-mode", title: "语义索引尚未建立，暂时只按关键词搜索，图中不显示相近关系。" }, "仅关键词搜索")));
}

const deletedTag = (item) => (item.deleted || item.status === "deleted")
  && h("span", { class: "tag warn" }, `源文件已删除，${purgeText(item.purge_at)}`);

/* 一本书在列表里只占一条。筛选命中章节时，下面列出是哪几章 */
function bookRow(book, colour) {
  return h("li", { class: "doc-row" },
    h("a", { href: bookUrl(book.book_id) }, bookIcon(colour.get(book.folder.id) ?? 0, book),
      h("span", { class: "text" }, h("strong", {}, book.title),
        h("span", { class: "meta" }, [!book.whole_folder && book.folder.name, `共 ${num(book.chapters)} 章`, book.sections > 1 && `${num(book.sections)} 节`]
          .filter(Boolean).map((t) => h("span", {}, t)),
        STATE[book.status] && h("span", { class: `tag${book.status === "failed" ? " bad" : ""}` }, STATE[book.status]),
        book.status !== "failed" && book.failed > 0 && h("span", { class: "tag bad" }, `${num(book.failed)} 章失败`))),
      h("time", {}, ago(book.updated_at))),
    book.matches?.length > 0 && h("p", { class: "matches" }, "符合的章节：", book.matches.map((m) => h("a", { href: readUrl(m.doc_id) }, m.title))));
}

function docRow(doc, colour) {
  if (doc.kind === "book") return bookRow(doc, colour);
  const state = { processing: "正在处理", failed: "处理失败" }[doc.status];
  return h("li", { class: "doc-row" },
    h("a", { href: readUrl(doc.doc_id) }, pile(colour.get(doc.folder?.id) ?? 0, layers(doc.sections)),
      h("span", { class: "text" }, h("strong", {}, doc.title),
        h("span", { class: "meta" }, [
          doc.folder?.name, (doc.format || "").toUpperCase(), doc.pages && `${num(doc.pages)} 页`, doc.sections > 1 && `${num(doc.sections)} 节`,
        ].filter(Boolean).map((t) => h("span", {}, t)),
        state && h("span", { class: `tag${doc.status === "failed" ? " bad" : ""}` }, state), deletedTag(doc))),
      h("time", {}, ago(doc.updated_at))));
}

/* 列表式首页。notice 用来说明为什么没有显示网状图，card 在手机上给出网状图的卡片 */
export async function home(ctx, notice, card) {
  document.title = "知识库";
  const data = await api("/library/home");
  if (!ctx.current()) return;
  const history = recents().slice(0, 4);
  const hasDocs = data.totals.documents + data.totals.books > 0;
  const colour = tints(data.folders);
  const solo = data.folders.length === 1 && !data.folders[0].book; // 只有一个文件夹时直接列文档，不多隔一层
  const all = h("ul", { class: "doc-list plain" });
  const map = h("section", { class: "home-map", hidden: true });
  const matches = h("section", { class: "home-matches", hidden: true });
  put(ctx.main, h("div", { class: "home" },
    h("section", { class: "hero" },
      h("div", { class: "row" }, h("h1", {}, "想查点什么？"),
        hasDocs && !notice && !card && h("button", { class: "btn", onclick: () => { store("kb.home", "graph"); ctx.go("/"); } }, icon("net"), "网状图")),
      hasDocs && h("p", { class: "meta" }, `可以搜索 ${amount(data.totals.books, data.totals.documents, "份文档")}，共 ${num(data.totals.sections)} 个章节`),
      searchBox(ctx, { keywordOnly: hasDocs && !data.index_ready }),
      notice && h("p", { class: "notice" }, notice)),
    matches,
    !hasDocs && (ctx.guest
      ? empty("暂时没有对访客开放的内容", "登录后可以查看完整的知识库。", h("a", { class: "btn primary", href: loginUrl() }, "登录"))
      : data.folders.length
      ? empty("还没有文档", ctx.admin ? "上传一份文件，或者直接把文件放进已添加的文件夹。" : "文件夹里还没有可以阅读的文档。",
        ctx.admin && h("button", { class: "btn primary", onclick: () => ctx.upload() }, "上传文件"))
      : empty("还没有文档", "在管理页面添加一个文件夹，里面的文档会自动收录进来。",
        h("a", { class: "btn primary", href: "/manager/folders" }, "添加文件夹"))),
    hasDocs && history.length > 0 && h("section", { class: "resume" }, h("h2", {}, "继续阅读"),
      h("ul", { class: "continue" }, history.map((r, i) => h("li", {},
        h("a", { class: "cut", href: readUrl(r.doc, r.section), title: [r.book?.title, r.title, r.heading].filter(Boolean).join(" / ") }, r.book ? bookIcon(i) : pile(i, 3),
          h("span", {}, h("strong", {}, r.heading), h("span", {}, [r.book?.title, r.title !== r.heading && r.title].filter(Boolean).join("，")))))))),
    map,
    solo && hasDocs && h("section", { class: "home-folders" }, h("h2", {}, "全部文档"), all,
      h("a", { class: "more", href: "/library" }, `查看全部 ${amount(data.totals.books, data.totals.documents)}`)),
    data.folders.length > 0 && !(solo && hasDocs) && h("section", { class: "home-folders" }, h("h2", {}, "文件夹"),
      h("ul", { class: "folders" }, data.folders.map((f) => h("li", {},
        h("a", { href: f.book ? bookUrl(f.book.book_id) : `/library${query({ folder: f.id })}` }, folderIcon(f, colour), h("strong", {}, folderName(f)),
          f.added_today > 0 && h("span", { class: "tag" }, `今天 +${num(f.added_today)}`),
          h("span", { class: "count" }, f.book ? `${num(f.book.chapters)} 章` : amount(f.books, f.documents))))))),
    data.recent.length > 0 && h("section", { class: "home-recent" }, h("h2", {}, "最近更新"),
      h("ul", { class: "doc-list" }, data.recent.map((d) => docRow(d, colour))))));
  const input = $("input[type=search]", ctx.main);
  if (matchMedia("(hover: hover)").matches) input.focus();
  if (!hasDocs) return;

  // 全部标题晚一步到。有了它才能边输入边对标题，也才画得出网状图的卡片
  const graph = await api("/library/graph").catch(() => null);
  if (!ctx.current() || !graph) return;
  const entries = titlesOf(graph);
  const line = (e, title) => h("li", {}, h("a", { href: e.page ? readUrl(e.page.doc_id) : e.book ? bookUrl(e.book.book_id) : readUrl(e.doc.doc_id) },
    e.book ? bookIcon(colour.get(e.book.folder.id) ?? 0, e.book) : pile(colour.get(e.doc.folder_id) ?? 0, layers(e.doc.sections)),
    h("span", { class: "text" }, h("strong", {}, title), e.page && h("span", { class: "meta" }, e.book.title))));
  put(all, entries.filter((e) => !e.page).sort((a, b) => a.title.localeCompare(b.title, "zh-CN")).slice(0, 12).map((e) => line(e, e.title)));
  const page = $(".home", ctx.main);
  const suggest = () => {
    const found = input.value.trim() ? matchTitles(entries, input.value).slice(0, 6) : [];
    matches.hidden = !found.length;
    page.classList.toggle("typing", !!found.length);
    put(matches, h("h2", {}, "标题相符"), h("ul", { class: "doc-list plain" }, found.map((e) => line(e, strong(e.title, e.spans)))));
  };
  input.addEventListener("input", (e) => { if (!e.isComposing) suggest(); });
  input.addEventListener("compositionend", suggest);
  roam(page, input, matches);
  if (!card) return;
  const mini = card(graph);
  put(map, mini.el);
  map.hidden = false;
  if (mini.start()) ctx.onCleanup(mini.dispose); else map.hidden = true;
}

export function snippet(item) {
  const chars = Array.from(item.snippet || "");
  const out = [];
  let at = 0;
  for (const [start, end] of item.highlights || []) {
    if (start < at || end > chars.length) continue;
    out.push(chars.slice(at, start).join(""), h("mark", {}, chars.slice(start, end).join("")));
    at = end;
  }
  out.push(chars.slice(at).join(""));
  return h("p", { class: "snippet" }, out);
}

const channels = { vector: "向量", bm25: "关键词", joint: "多词共现", heading: "章节", document: "文档", phrase: "短语", pairs: "相邻字" };
export const intents = { fact: "具体事实", concept: "概念", compare: "比较", navigate: "查找文档", procedure: "操作步骤", troubleshoot: "故障排查" };

export function hitRanking(row) {
  const ranks = Object.entries(row.ranks).map(([key, rank]) => {
    const name = channels[key] || (key.startsWith("semantic_") ? "扩展向量" : "扩展关键词");
    return h("span", {}, `${name} #${rank}`);
  });
  return h("div", { class: "hit-ranking meta" }, ranks,
    h("span", {}, `融合分数 ${row.fusion.toFixed(4)}`),
    h("span", {}, row.rerank == null ? "未重排" : `重排分数 ${row.rerank.toFixed(4)}`));
}

// 整张结果卡片都能点。正在选文字或点在链接上时不管
function openHit(e) {
  const link = !e.target.closest("a, button") && !String(getSelection()) && e.target.closest(".hit-item")?.querySelector("h2 a");
  if (!link) return;
  if (e.metaKey || e.ctrlKey) open(link.href, "_blank", "noopener");
  else link.click();
}

export async function results(ctx) {
  const q = ctx.params.get("q").trim();
  const folder = ctx.params.get("folder") || "";
  const ranking = ctx.admin && ctx.params.get("ranking") === "1" ? 1 : undefined;
  document.title = `${q} - 知识库`;
  const list = h("div", { class: "results-body", "aria-busy": "true" }, h("p", { class: "loading" }, "正在搜索"));
  const select = h("select", { "aria-label": "搜索范围", disabled: true, onchange: () => ctx.go(`/${query({ q, folder: select.value, ranking })}`) },
    h("option", { value: "" }, "全部文件夹"));
  const summary = h("div", { class: "meta", "aria-live": "polite" });
  put(ctx.main, h("div", { class: "results" },
    h("div", { class: "results-head" }, h("h1", {}, q), select, summary), list));

  const abort = new AbortController();
  ctx.onCleanup(() => abort.abort());
  // 文件夹名单只用来筛选和上色，读不到也不影响结果
  const colours = api("/library/home", { signal: abort.signal }).then((data) => {
    select.append(...data.folders.map((f) => h("option", { value: f.id }, folderName(f))));
    select.value = folder;
    select.disabled = false;
    return tints(data.folders);
  }).catch(() => { select.hidden = true; });

  // 排名和正文来自同一次检索，保留当前文件夹范围，也只写入一条搜索记录。
  const data = await search(q, { folder, ranking, signal: abort.signal });
  if (!ctx.current()) return;
  const info = data.diagnostics;
  put(summary, h("span", {}, `找到 ${num(data.count)} 个知识点`),
    info && h("span", {}, `${intents[info.intent]} · ${num(data.latency_ms)} ms`),
    info?.expansions.length > 0 && h("span", {}, `扩展查询　${info.expansions.join("、")}`));
  list.removeAttribute("aria-busy");
  if (!data.items.length) {
    put(list, data.notice && h("p", { class: "notice" }, data.notice),
      empty("没有找到相关内容", "换一种说法，或者减少关键词再试。", h("a", { class: "btn", href: "/library" }, "浏览全部文档")));
    return;
  }
  // 先显示命中项，文件夹数据返回后只替换图标，保留键盘焦点。
  // 最相关的一条点亮其中一片，和应用图标一样
  const glyph = (item, tint, i) => (item.book ? bookIcon(tint) : pile(tint, 3, i ? -1 : 1));
  const icons = data.items.map((item, i) => glyph(item, 0, i));
  const trail = (item) => (item.book ? [item.title !== item.doc_title && item.doc_title, ...(item.path || []).slice(1, -1)] : (item.path || []).slice(0, -1)).filter(Boolean).flatMap((t, i) => (i ? [" › ", heading(t)] : [heading(t)]));
  put(list, data.notice && h("p", { class: "notice" }, data.notice),
    h("ol", { class: "hits", onclick: openHit }, data.items.map((item, i) => h("li", { class: "hit-item cut" },
      icons[i],
      h("div", {},
        h("h2", {}, h("a", { href: readUrl(item.doc_id, item.section_id, item.chunk_id) }, heading(item.title || item.doc_title))),
        snippet(item),
        h("div", { class: "meta" }, h("span", { class: "source" }, item.book?.title || item.doc_title),
          trail(item).length > 0 && h("span", {}, trail(item)),
          item.page_start && h("span", {}, pages(item.page_start)), deletedTag(item)),
        info && hitRanking(info.ranking[i]), keepButton(item, data.words, true))))));
  const colour = await colours;
  if (ctx.current() && colour) icons.forEach((icon, i) => icon.replaceWith(glyph(data.items[i], colour.get(data.items[i].folder.id) ?? 0, i)));
}

export async function library(ctx) {
  document.title = "全部文档 - 知识库";
  const limit = 50;
  const get = (k) => ctx.params.get(k) || "";
  const state = { folder: get("folder"), q: get("filter"), sort: get("sort") || "recent", offset: Number(get("offset")) || 0 };
  const update = (changes) => {
    const next = { ...state, offset: 0, ...changes };
    ctx.go(`/library${query({ folder: next.folder, filter: next.q, sort: next.sort === "recent" ? "" : next.sort, offset: next.offset || "" })}`);
  };
  const [homeData, data] = await Promise.all([api("/library/home"),
    get("book") ? api(`/library/books/${encodeURIComponent(get("book"))}`) : api(`/library/documents${query({ ...state, limit })}`)]);
  if (!ctx.current()) return;
  const open = get("book") ? data : null;
  const folder = homeData.folders.find((f) => f.id === (open ? open.folder.id : state.folder));
  const colour = tints(homeData.folders);
  const filter = h("input", { type: "search", name: "filter", value: state.q, placeholder: "按标题筛选", "aria-label": "按标题筛选" });
  const link = (f, glyph, name, count) => h("li", {}, h("a", {
    href: f?.book && !state.q ? bookUrl(f.book.book_id) : `/library${query({ folder: f?.id, filter: state.q, sort: state.sort === "recent" ? "" : state.sort })}`,
    "aria-current": f?.id === folder?.id ? "page" : null, class: f?.book ? "book" : null,
  }, glyph, h("span", { class: "name" }, name), h("span", { class: "count" }, count)));
  const rail = h("nav", { class: "rail", "aria-label": "文件夹" }, h("ul", {},
    link(null, icon("library"), "全部文档", num(homeData.totals.documents + homeData.totals.books)),
    homeData.folders.map((f) => link(f, folderIcon(f, colour), folderName(f), f.book ? `${num(f.book.chapters)} 章` : num(f.documents + f.books)))));
  if (open) {
    document.title = `${open.title} - 知识库`;
    put(ctx.main, h("div", { class: "library" }, rail, bookPage(open, colour.get(open.folder.id) ?? 0)));
    return;
  }
  const size = data.items.some((d) => d.kind === "book") ? `${num(data.total)} 项` : `${num(data.total)} 份`; // 书和文档混在一起时不能都叫“份”
  put(ctx.main, h("div", { class: "library" }, rail,
    h("div", {},
      h("div", { class: "library-head" }, h("h1", {}, folder ? folderName(folder) : "全部文档"),
        h("span", { class: "meta" }, state.q ? `找到 ${size}` : size)),
      h("form", { class: "filters", onsubmit: (e) => { e.preventDefault(); update({ q: filter.value.trim() }); } },
        h("select", { class: "rail-select", "aria-label": "文件夹", onchange: (e) => update({ folder: e.target.value }) },
          h("option", { value: "" }, "全部文件夹"),
          homeData.folders.map((f) => h("option", { value: f.id, selected: f.id === state.folder }, folderName(f)))),
        filter,
        h("select", { "aria-label": "排序", onchange: (e) => update({ sort: e.target.value }) },
          h("option", { value: "recent", selected: state.sort === "recent" }, "最近更新在前"),
          h("option", { value: "title", selected: state.sort === "title" }, "按标题排序"))),
      data.items.length ? h("ul", { class: "doc-list" }, data.items.map((d) => docRow(d, colour)))
        : empty("没有符合条件的文档", state.q ? "换个标题关键词试试。" : "这里还没有文档。"),
      pager({ total: data.total, limit, offset: state.offset, go: (offset) => { scrollTo(0, 0); update({ offset }); } }))));
}

/* 一本书的目录页：书名、章节和上次读到的位置 */
function bookPage(book, tint) {
  const spot = spots(book);
  const first = book.pages.find((p) => p.doc_id && p.status !== "failed");
  const last = recents().find((r) => book.pages.some((p) => p.doc_id === r.doc));
  return h("div", {},
    h("div", { class: "book-head" }, bookIcon(tint, book), h("div", {},
      h("h1", {}, book.title),
      h("div", { class: "meta" }, h("span", {}, `共 ${num(book.chapters)} 章`), h("span", {}, `${num(book.sections)} 节`),
        !book.whole_folder && h("a", { href: `/library${query({ folder: book.folder.id })}` }, book.folder.name),
        h("span", {}, `${ago(book.updated_at)}更新`),
        book.failed > 0 && h("span", { class: "tag bad" }, `${num(book.failed)} 章没有处理成功`)),
      first && h("div", { class: "book-tools" },
        h("a", { class: "btn primary", href: last ? readUrl(last.doc, last.section) : readUrl(first.doc_id) }, last ? `继续读：${last.heading}` : "从头开始读"),
        h("a", { class: "btn", href: `/${query({ folder: book.folder.id, book: book.whole_folder ? "" : book.book_id })}` }, icon("net"), "在网状图里看")))),
    h("ol", { class: "book-pages" }, book.pages.map((p) => (p.doc_id
      ? h("li", { class: `d${Math.min(3, p.depth)}` }, h("a", { href: readUrl(p.doc_id) }, slice(tint, spot.get(p.doc_id)), h("span", { class: "name" }, p.title),
        STATE[p.status] ? h("span", { class: `tag${p.status === "failed" ? " bad" : ""}` }, STATE[p.status]) : p.sections > 1 && h("span", { class: "count" }, `${num(p.sections)} 节`)))
      : h("li", { class: `part d${Math.min(3, p.depth)}` }, p.title)))));
}
