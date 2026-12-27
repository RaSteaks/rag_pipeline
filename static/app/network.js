import { api, query } from "./api.js";
import { h, $, put, icon, ago, num, pages, purgeText, empty, toast } from "./dom.js";
import { recents, store } from "./prefs.js";
import { createGraph } from "./graph.js";
import { createFinder } from "./find.js";
import { createMarks } from "./marks.js";
import { contents, spots, STATE } from "./books.js";
import { heading, plain } from "./markdown.js";
import { book as bookIcon, layers, pile, slice, tints } from "./glass.js";
import { home, readUrl, results, searchBox } from "./browse.js";
import { buildTree, chapters, drawer, from, remember, renderToc, sectionContent } from "./read.js";

const homeUrl = (folder, doc, section, book, rest) => `/${query({ folder, book, doc, section, ...rest })}`;
const LISTED = 200; // 左侧目录最多列出的文档数
let mounted = null;

/* 屏幕够大、能画网状图时，搜索结果直接留在首页上。小屏和列表模式用单独的结果页 */
const ROOMY = matchMedia("(min-width: 56.01rem) and (min-height: 30rem)");
let drawable = null;
function canDraw() {
  if (drawable === null) {
    const gl = document.createElement("canvas").getContext("webgl2");
    drawable = !!gl;
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
  }
  return drawable;
}
export const searchInPlace = () => store("kb.home") !== "list" && ROOMY.matches && canDraw();
export const onResize = (change) => ROOMY.addEventListener("change", change);

function leave() {
  mounted?.dispose();
  mounted = null;
}

// 刚上传的文档：网状图开着时直接加进去，返回 false 表示需要调用者自己刷新页面
export function added(saved) {
  if (!mounted?.root.isConnected) return false;
  mounted.added(saved);
  return true;
}

const empties = (data) => !data.documents.length && !data.books.length;

/* 首页：默认是网状图，也可以换成列表。范围和正在读的文档都写在地址里，可以后退和分享 */
export async function network(ctx) {
  const at = Object.fromEntries(["folder", "book", "doc", "section", "chunk", "q", "ranking"].map((k) => [k, ctx.params.get(k)?.trim() || null]));
  if (store("kb.home") === "list" && !at.doc && !at.folder && !at.book) { leave(); return home(ctx); }
  ctx.onCleanup(() => { if (location.pathname !== "/" || (new URLSearchParams(location.search).get("q") && !searchInPlace())) leave(); });
  if (!mounted || !ctx.main.contains(mounted.root)) {
    leave();
    document.title = "知识库";
    put(ctx.main, h("p", { class: "loading" }, "正在打开知识库"));
    const [summary, data] = await Promise.all([api("/library/home"), api("/library/graph")]);
    if (!ctx.current()) return;
    if (!empties(data)) mounted = mount(ctx, summary, data);
    if (!mounted) { // 浏览器或显卡不支持 WebGL，改用列表和阅读页，功能不受影响
      if (at.q) return results(ctx);
      if (at.doc) return ctx.go(readUrl(at.doc, at.section), { replace: true });
      const book = at.book || data.folders.find((f) => f.id === at.folder)?.book?.book_id;
      if (book || at.folder) return ctx.go(`/library${query({ book, folder: book ? "" : at.folder })}`, { replace: true });
      return home(ctx, !empties(data) ? "这个浏览器不能显示网状图，已换成列表。" : "");
    }
  }
  await mounted.show(ctx, at);
}

function mount(ctx, summary, first) {
  let data = first;
  let at = {};
  let colour = tints(data.folders);
  const glass = h("canvas", { class: "net-glass", "aria-hidden": "true" });
  const canvas = h("canvas", { class: "net-marks", tabindex: "0", role: "application", "aria-label": "知识网状图。用方向键选择文档或书，按回车打开，按 Tab 进入目录预览。打开一本书后，方向键在章节之间移动。也可以切换到列表。" });
  const title = h("h1");
  const where = h("p", { class: "meta" });
  const headingRow = h("div", { class: "net-heading", "aria-live": "polite" }, title, where);
  const index = h("nav", { class: "net-index", "aria-label": "文件夹和文档" });
  const panel = h("section", { class: "net-panel" },
    h("div", { class: "net-ask" }, headingRow, searchBox(ctx, { folder: () => at.folder, keywordOnly: !summary.index_ready })),
    index);
  const input = $("input[type=search]", panel);
  // 用 aria-disabled 而不是 disabled：连按到头时焦点还留在按钮上
  const tool = (run, attrs, ...content) => h("button", { class: "btn", ...attrs, onclick: (e) => { if (e.currentTarget.getAttribute("aria-disabled") !== "true") run(); } }, ...content);
  const closer = tool(() => graph.zoom(1.5), { "aria-label": "放大", dataset: { tip: "放大　+", side: "up" } }, icon("plus"));
  const farther = tool(() => graph.zoom(1 / 1.5), { "aria-label": "缩小", dataset: { tip: "缩小　−", side: "up" } }, icon("minus"));
  const whole = tool(() => graph.fit(), { dataset: { tip: "回到全览　0", side: "up" } }, icon("fit"), "全部显示");
  const tools = h("div", { class: "net-tools" },
    h("div", { class: "group" }, closer, farther, whole),
    h("button", { class: "btn", onclick: () => { store("kb.home", "list"); ctx.go("/"); } }, icon("list"), "列表"));
  const sample = colour.get(data.folders[0]?.id) ?? 0; // 图例和图中第一个文件夹同色
  const bookLegend = h("li", { hidden: !data.books.length }, bookIcon(sample), "一本书收着整组 Markdown，一片是一章");
  const arcLegend = h("li", { hidden: !data.links.length }, arcMark(), "弧线连接内容相近的文档");
  const legend = h("ul", { class: "net-legend" },
    h("li", {}, pile(sample, 4), "一摞是一份文档，一层是一章"),
    bookLegend, arcLegend,
    h("li", { class: "found" }, pile(sample, 4, 1), "抽出来的是命中的章节，数字是名次"));
  const dropHint = h("p", { class: "net-drop", role: "status", hidden: true });
  // 书占满整个文件夹时，地址里只写文件夹
  const shelf = () => data.books.find((b) => b.book_id === at.book);
  // 正在搜索时地址里一直带着搜索词，看完正文还能回到同一组结果
  const url = (doc, section, chunk) => homeUrl(at.folder, doc, section, shelf()?.whole_folder ? null : at.book, { chunk, q: at.q, ranking: at.q && at.ranking });
  const clearUrl = () => homeUrl(at.folder, null, null, shelf()?.whole_folder ? null : at.book);
  const searchUrl = (folder, ranking = at.ranking) => homeUrl(folder, null, null, null, { q: at.q, ranking });
  const bookUrl = (b) => homeUrl(b.folder.id, null, null, b.whole_folder ? null : b.book_id);
  // 只有一个普通文件夹时，首页不再多隔一层，直接列出文档
  const solo = () => data.folders.length === 1 && !data.folders[0].book;
  const outlines = new Map();
  const outline = (id) => {
    if (!outlines.has(id)) outlines.set(id, api(`/library/documents/${encodeURIComponent(id)}`).then((doc) => doc.outline).catch((e) => { outlines.delete(id); throw e; }));
    return outlines.get(id);
  };
  // 文档在图中的位置。章节算在它的书上
  const locate = (id) => {
    const doc = data.documents.find((d) => d.doc_id === id);
    if (doc) return { folder: doc.folder_id, doc };
    const book = data.books.find((b) => b.pages.some((p) => p.doc_id === id));
    return book && { folder: book.folder.id, book, page: book.pages.find((p) => p.doc_id === id) };
  };
  const up = () => ctx.go(url(), { replace: true });
  const sheet = createSheet({
    close: up, url, bookOf: (id) => locate(id)?.book,
    part: (i, names) => graph.part(i, names), page: (id, name) => graph.page(id, name),
    words: () => (at.q ? finder.words() : []), hits: (id) => (at.q ? finder.hits(id) : null),
  });
  const peek = createPeek({
    url, blur: () => graph.blur(), back: () => canvas.focus({ preventScroll: true }),
    point: (i) => graph.peek(i), outline, forget: (id) => outlines.delete(id), hits: (id) => (finder.done() ? finder.hits(id) : null),
  });
  const root = h("div", { class: "net" }, glass, panel, canvas, peek.el, legend, tools, dropHint, sheet.el);
  put(ctx.main, root);

  const graph = createGraph(glass, canvas, data, {
    open: (doc) => { peek.hide(); ctx.go(hitUrl(doc) || url(doc)); },
    // 搜索时点文件夹是只看这个文件夹里的结果
    enter: (folder, book) => { peek.hide(); ctx.go((book ? hitUrl(book) : at.q && searchUrl(folder)) || homeUrl(folder, null, null, data.books.find((b) => b.book_id === book)?.whole_folder ? null : book)); },
    part: (i, doc) => { const id = !doc && sheet.chapter(i); if (doc || id) ctx.go(doc ? url(doc) : url(at.doc, id)); },
    finger: (doc) => { if (!sheet.isOpen()) mark(doc, true); },
    hover(node, place, quiet) {
      mark(node?.id);
      if (place && !quiet && !sheet.isOpen()) peek.over(node, place); else peek.away();
    },
    choose: (nodes, place) => peek.choose(nodes, place),
    pan: () => peek.hide(),
    view(now) {
      closer.setAttribute("aria-disabled", !now.closer);
      farther.setAttribute("aria-disabled", !now.farther);
      whole.setAttribute("aria-disabled", !now.moved);
    },
    leave: (e) => { if (!peek.el.contains(e.relatedTarget)) { peek.away(); graph.blur(); } },
  }, () => {
    // 画布铺到顶栏后面。直接读取目录和工具栏实际占用的位置，
    // 横屏手机的侧栏、底部安全区和换行后的图例都要留在视野外。
    const bar = $("#topbar").offsetHeight;
    if (sheet.isOpen()) return { top: bar, right: 0, bottom: sheet.el.offsetHeight, left: 0 };
    const bottom = root.clientHeight - Math.min(tools.offsetTop, legend.offsetTop || tools.offsetTop) + 8;
    if (getComputedStyle(panel).position === "absolute") {
      return { top: bar + 8, right: 20, bottom, left: panel.offsetLeft + panel.offsetWidth + 16 };
    }
    return { top: panel.offsetHeight + 8, right: 12, bottom, left: 12 };
  });
  if (!graph) { put(ctx.main); return null; }

  const finder = createFinder({
    graph, index, title, where, url, clearUrl, bookUrl, outline,
    docUrl: (doc) => homeUrl(at.folder, doc), wideUrl: () => searchUrl(null),
    data: () => data, colour: () => colour, folder: () => data.folders.find((f) => f.id === at.folder),
    describe: () => describe(), again: () => finder.set(at.q, at.folder, at.ranking),
  });
  // 搜索时点图上的一摞，直接打开它最相关的那一处
  const hitUrl = (id) => { const hit = finder.best(id); return hit && url(hit.doc_id, hit.section_id, hit.chunk_id); };
  const typed = () => { if (!input.value.trim() && at.q) ctx.go(clearUrl()); else finder.type(input.value); };
  input.addEventListener("input", (e) => { if (!e.isComposing) typed(); });
  input.addEventListener("compositionend", typed); // 输入法选定之后再匹配
  // 正看着结果时，勾选或取消“显示检索排名”马上生效
  const ranks = $(".rank-option input", panel);
  ranks?.addEventListener("change", () => { if (at.q) ctx.go(searchUrl(at.folder, ranks.checked ? 1 : null), { replace: true }); });
  // 在输入框里按下键进入左侧列表，到最上面再按就回到输入框
  panel.addEventListener("keydown", (e) => {
    if ((e.key !== "ArrowDown" && e.key !== "ArrowUp") || e.isComposing || e.keyCode === 229) return; // 输入法选字时也用上下键
    const rows = [...index.querySelectorAll("a[href]")].filter((a) => a.offsetParent);
    const now = rows.indexOf(document.activeElement);
    if (now < 0 && document.activeElement !== input) return;
    e.preventDefault();
    const next = now + (e.key === "ArrowDown" ? 1 : -1);
    if (next < rows.length) (next < 0 ? input : rows[next]).focus();
  });

  /* 左侧目录和网状图互相对应：指着一行，图中的那一摞就亮起来，反过来也一样 */
  let marked = null;
  function mark(id, reveal) {
    marked?.forEach((a) => a.classList.remove("on"));
    marked = id ? [...index.querySelectorAll("a[data-id]")].filter((a) => a.dataset.id === id) : [];
    marked.forEach((a) => a.classList.add("on"));
    if (reveal) marked[0]?.scrollIntoView({ block: "nearest" });
  }
  const row = (id, href, glyph, name, note, cls) => h("li", { class: cls },
    h("a", { href, dataset: { id } }, glyph, h("span", { class: "name" }, name), note != null && h("span", { class: "count" }, note)));
  // 书在目录里始终只占一行，写全书名
  const bookRow = (b, cls = "") => row(b.book_id, bookUrl(b), bookIcon(colour.get(b.folder.id), b), b.title,
    STATE[b.status] || `${num(b.chapters)} 章`, `book ${cls}`);
  const by = (a, b) => a.title.localeCompare(b.title, "zh-CN");
  for (const [on, off] of [["pointerover", "pointerleave"], ["focusin", "focusout"]]) {
    index.addEventListener(on, (e) => { const a = e.target.closest("a[data-id]"); if (e.pointerType !== "touch") graph.point(a?.dataset.id); });
    index.addEventListener(off, () => graph.point(null));
  }

  function describe() {
    const folder = data.folders.find((f) => f.id === at.folder);
    const book = shelf();
    const counts = (books, docs) => [books > 0 && `${num(books)} 本书`, (docs > 0 || !books) && `${num(docs)} 份文档`].filter(Boolean).join("，");
    colour = tints(data.folders);
    input.placeholder = folder && !solo() ? `在“${book?.whole_folder ? book.title : folder.name}”里搜索` : "输入问题或关键词";
    const found = finder.draw(); // 正在输入或搜索时，左侧列表由它画
    legend.classList.toggle("searching", finder.done());
    if (found && !finder.typing()) return;
    title.textContent = book ? book.title : folder ? folder.name : "想查点什么？";
    headingRow.classList.toggle("root", !folder);
    title.classList.toggle("long", !!book);
    title.title = title.textContent;
    const back = (href, text) => h("a", { href, class: "back" }, icon("back"), text);
    const shelves = data.folders.filter((f) => !f.book).length;
    put(where, book ? [book.whole_folder || solo() ? back("/", solo() ? "全部文档" : "全部文件夹") : back(homeUrl(folder.id), folder.name),
      h("span", {}, `共 ${num(book.chapters)} 章`), book.failed > 0 && h("span", {}, `${num(book.failed)} 章没有处理成功`)]
      : folder ? [back("/", "全部文件夹"), h("span", {}, counts(folder.books, folder.documents))]
        : [h("span", {}, [counts(data.books.length, data.total), shelves > 1 && `${num(shelves)} 个文件夹`].filter(Boolean).join("，")),
          data.total > data.documents.length && h("span", {}, `图中是最近更新的 ${num(data.documents.length)} 份`)]);
    if (found) return;
    const seen = new Set();
    const last = recents().map((r) => ({ ...r, at: locate(r.doc) })).filter((r) => {
      const key = r.at?.book?.book_id || r.doc; // 一本书只留最近读的一章
      if (!r.at || (folder && r.at.folder !== folder.id) || (book && r.at.book !== book) || seen.has(key)) return false;
      return seen.add(key);
    }).slice(0, folder ? 1 : 3);
    const recent = last.length > 0 && h("section", { class: "net-recent" }, h("h2", {}, "继续阅读"), h("ul", {}, last.map((r) => {
      const { doc, book: from, page } = r.at;
      const under = from ? [!book && from.title, page.title !== r.heading && page.title].filter(Boolean).join("，") : r.title;
      return h("li", {}, h("a", { href: url(r.doc, r.section), dataset: { id: book ? r.doc : from?.book_id || r.doc } },
        from ? (book ? slice(colour.get(r.at.folder), spots(from).get(r.doc)) : bookIcon(colour.get(r.at.folder), from)) : pile(colour.get(doc.folder_id), layers(doc.sections)),
        h("span", { class: "name" }, h("strong", {}, r.heading), under && h("span", {}, under))));
    })));
    let list;
    if (book) {
      const spot = spots(book);
      list = h("section", {}, h("h2", {}, "目录"), h("ul", { class: "pages" }, book.pages.map((p) => (p.doc_id
        ? row(p.doc_id, url(p.doc_id), slice(colour.get(folder.id), spot.get(p.doc_id)), p.title, STATE[p.status], `d${Math.min(3, p.depth)}`)
        : h("li", { class: `part d${Math.min(3, p.depth)}` }, p.title)))));
    } else if (folder) {
      const docs = data.documents.filter((d) => d.folder_id === folder.id).sort(by);
      const books = data.books.filter((b) => b.folder.id === folder.id).sort(by);
      list = [books.length > 0 && h("section", {}, h("h2", {}, "书"), h("ul", {}, books.map((b) => bookRow(b)))),
        (docs.length > 0 || !books.length) && h("section", {}, h("h2", {}, "文档"), h("ul", {}, docs.slice(0, LISTED).map((d) => row(d.doc_id, homeUrl(folder.id, d.doc_id), pile(colour.get(folder.id), layers(d.sections)), d.title, STATE[d.status]))),
          folder.documents > Math.min(docs.length, LISTED) && h("a", { class: "more", href: `/library${query({ folder: folder.id, sort: "title" })}` }, `查看全部 ${num(folder.documents)} 份`))];
    } else if (solo()) {
      list = everything(new Set(last.map((r) => r.at.book?.book_id || r.doc)));
    } else {
      list = h("section", {}, h("h2", {}, "文件夹"), h("ul", {}, data.folders.map((f) => {
        const books = data.books.filter((b) => b.folder.id === f.id).sort(by);
        const whole = books.find((b) => b.whole_folder);
        if (whole) return bookRow(whole);
        const some = books.length > 12 ? books.slice(0, 8) : books;
        return [row(f.id, homeUrl(f.id), pile(colour.get(f.id), 3), f.name, num(f.documents + books.length)), some.map((b) => bookRow(b, "inner")),
          some.length < books.length && h("li", { class: "inner" }, h("a", { href: homeUrl(f.id) }, `还有 ${num(books.length - some.length)} 本`))];
      })));
    }
    put(index, book || solo() ? [recent, list] : [list, recent]);
  }

  /* 只有一个文件夹时的首页：最近更新的几份，然后是全部文档。读过的已经列在“继续阅读”里，不重复 */
  function everything(read) {
    const tint = colour.get(data.folders[0].id);
    const when = new Map(summary.recent.map((d) => [d.doc_id, d.updated_at]));
    const line = (d, note) => row(d.doc_id, url(d.doc_id), pile(tint, layers(d.sections)), d.title, STATE[d.status] || note);
    const fresh = data.documents.filter((d) => d.status === "ready" && !read.has(d.doc_id)).slice(0, 5); // 后端按更新时间排好了
    const recent = store("kb.sort") === "recent";
    const docs = recent ? data.documents : [...data.documents].sort(by);
    const sorter = (value, text) => h("button", { type: "button", "aria-pressed": String(recent === (value === "recent")), onclick: () => { store("kb.sort", value); describe(); } }, text);
    return [
      fresh.length > 0 && docs.length > 12 && h("section", { class: "net-fresh" }, h("h2", {}, "最近更新"), h("ul", {}, fresh.map((d) => line(d, ago(when.get(d.doc_id)) || null)))),
      data.books.length > 0 && h("section", {}, h("h2", {}, "书"), h("ul", {}, [...data.books].sort(by).map((b) => bookRow(b)))),
      docs.length > 0 && h("section", {}, h("div", { class: "net-all" }, h("h2", {}, "全部文档"), h("div", { class: "sorts", role: "group", "aria-label": "排序" }, sorter("title", "按名称"), sorter("recent", "按更新"))),
        h("ul", {}, docs.slice(0, LISTED).map((d) => line(d, null))),
        data.total > Math.min(docs.length, LISTED) && h("a", { class: "more", href: "/library" }, `查看全部 ${num(data.total)} 份`)),
    ];
  }

  /* 有文档在处理，或相近关系还没读完时，定时刷新 */
  const waiting = new Set(); // 本次上传、还没处理完的文档
  let refreshing = false;
  let timer = null;
  let gone = false;
  const states = (from) => new Map([...from.documents.map((d) => [d.doc_id, d]), ...from.books.flatMap((b) => b.pages.filter((p) => p.doc_id).map((p) => [p.doc_id, p]))]);
  const watch = () => {
    clearTimeout(timer);
    if (!gone && (!data.links_complete || waiting.size || [...states(data).values()].some((d) => d.status === "processing"))) timer = setTimeout(refresh, 2500);
  };
  async function refresh() {
    if (refreshing || gone) return;
    refreshing = true;
    try {
      const next = await api("/library/graph");
      if (gone) return;
      const opened = at.doc && states(data).get(at.doc);
      const now = states(next);
      const same = JSON.stringify([next.documents, next.folders, next.books]) === JSON.stringify([data.documents, data.folders, data.books]);
      data = next;
      arcLegend.hidden = !next.links.length;
      if (same) graph.links(next.links);
      else {
        bookLegend.hidden = !next.books.length;
        peek.hide();
        finder.stale();
        if (at.book && !shelf()) { ctx.go(homeUrl(at.folder, at.doc, at.section), { replace: true }); at.book = null; } // 这本书已经不在了
        graph.load(next);
        describe();
        // 打开处理中的文档时没有目录，完成后补载正文，不能一直停在“正在处理”。
        if (opened?.status === "processing" && now.has(at.doc) && now.get(at.doc).status !== "processing") {
          ctx.go(location.pathname + location.search);
        }
      }
      for (const d of now.values()) {
        if (!waiting.has(d.doc_id) || d.status === "processing") continue;
        waiting.delete(d.doc_id);
        peek.forget(d.doc_id);
        if (d.status === "failed") toast(`“${d.title}”没有处理成功，可以在管理页面的“文件”里查看原因。`, "error");
        else { toast(`“${d.title}”可以阅读了`); if (!waiting.size && !sheet.isOpen()) graph.visit(locate(d.doc_id)?.book?.book_id || d.doc_id); }
      }
    } catch { /* 服务暂时没有响应，下次再取 */ }
    finally { refreshing = false; watch(); }
  }
  watch();

  /* 拖入文件：放在哪个文件夹上，就默认保存到哪个文件夹 */
  const point = (e) => { const box = canvas.getBoundingClientRect(); return [e.clientX - box.left, e.clientY - box.top]; };
  const hasFiles = (e) => ctx.admin && e.dataTransfer?.types.includes("Files");
  const target = (e) => {
    // 左侧目录覆盖画布，拖到目录时以用户看见的文件夹为准。
    if (!sheet.isOpen() && !panel.contains(e.target)) {
      const folder = graph.dropAt(...point(e));
      if (folder) return folder;
    }
    graph.dropAt();
    const id = e.target.closest(".net-index a[data-id]")?.dataset.id;
    const book = data.books.find((b) => b.book_id === id);
    return data.folders.find((f) => f.id === (book?.folder.id || id)) || data.folders.find((f) => f.id === at.folder);
  };
  // 章节顺序写在目录文件里的书不能靠上传增加章节
  const bound = (folder) => data.books.find((b) => b.whole_folder && b.source && b.folder.id === folder?.id);
  const endDrop = () => { graph.dropAt(); dropHint.hidden = true; };
  root.addEventListener("dragover", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    peek.hide();
    const folder = target(e);
    const text = bound(folder) ? `“${bound(folder).title}”是一本书，松开后选择其他文件夹` : folder ? `松开后上传到“${folder.name}”` : "松开后再选择文件夹";
    if (dropHint.textContent !== text) dropHint.textContent = text;
    dropHint.hidden = false;
  });
  root.addEventListener("dragleave", (e) => { if (!root.contains(e.relatedTarget)) endDrop(); });
  root.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    const folder = target(e);
    endDrop();
    ctx.upload([...e.dataTransfer.files], bound(folder) ? null : folder?.id || null);
  });

  const onKey = (e) => {
    if (document.querySelector("dialog[open]")) return;
    // Safari 的默认 Tab 顺序可能跳过链接，图中的目录仍应能从键盘进入。
    if (e.key === "Tab" && !e.shiftKey && e.target === canvas && peek.isOpen()) {
      const first = $("a", peek.el);
      if (first) { e.preventDefault(); first.focus({ preventScroll: true }); }
      return;
    }
    const typing = e.target.closest?.("input, textarea, select") || e.altKey || e.metaKey || e.ctrlKey;
    const zoom = !typing && !sheet.isOpen() && { "+": closer, "=": closer, "-": farther, 0: whole }[e.key];
    if (zoom) { e.preventDefault(); zoom.click(); return; }
    if (e.key !== "Escape") return;
    if (peek.isOpen()) peek.hide(true);
    else if (sheet.isOpen()) up();
    else if (finder.typing()) { input.value = at.q || ""; finder.type(input.value); }
    else if (at.q) ctx.go(clearUrl());
    else if (at.book && !shelf()?.whole_folder) ctx.go(homeUrl(at.folder));
    else if (at.folder) ctx.go("/");
    else return;
    e.preventDefault();
  };
  document.addEventListener("keydown", onKey);

  return {
    root,
    added(saved) { for (const s of saved) waiting.add(s.doc_id); refresh(); },
    async show(now, next) {
      const book = data.books.find((b) => (next.book ? b.book_id === next.book : b.whole_folder && b.folder.id === next.folder));
      const from = at.doc && url(at.doc, at.section, at.chunk);
      at = { ...next, folder: book?.folder.id || (!solo() && data.folders.some((f) => f.id === next.folder) ? next.folder : null), book: book?.book_id || null };
      peek.hide();
      if (input.value.trim() !== (at.q || "")) input.value = at.q || "";
      if (ranks && at.q) ranks.checked = !!at.ranking;
      finder.set(at.q, at.folder, at.ranking);
      describe();
      const opening = !sheet.isOpen();
      if (at.doc) sheet.show();
      root.classList.toggle("reading", !!at.doc);
      if (!at.doc && !opening) { // 关掉正文，回到打开它的那一行
        sheet.hide();
        (from && at.q && [...index.querySelectorAll("a[href]")].find((a) => a.getAttribute("href") === from && a.offsetParent) || canvas).focus({ preventScroll: true });
      }
      graph.scope(at.folder, at.doc ? locate(at.doc)?.book?.book_id || at.doc : at.book, !!at.doc);
      if (at.doc) await sheet.load(now, at.doc, at.section, opening, at.chunk);
      else document.title = at.q ? `${at.q} - 知识库` : book ? `${book.title} - 知识库` : "知识库";
    },
    dispose() { gone = true; clearTimeout(timer); finder.dispose(); sheet.dispose(); peek.hide(); document.removeEventListener("keydown", onKey); graph.dispose(); },
  };
}

// 图例里的弧线
function arcMark() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 28 28");
  svg.setAttribute("class", "arc");
  svg.setAttribute("aria-hidden", "true");
  for (const [tag, attrs] of [["path", { d: "M4 20C8 6 20 6 24 20" }], ["circle", { cx: 4, cy: 20, r: 2.4 }], ["circle", { cx: 24, cy: 20, r: 2.4 }]]) {
    const el = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    svg.append(el);
  }
  return svg;
}

/* 指着节点时出现的卡片：文档显示目录，几份文档挤在一起时列出名称 */
function createPeek({ url, blur, back, point, outline, forget, hits }) {
  const el = h("div", { class: "peek cut", hidden: true });
  let timer = null;
  let turn = 0;
  let shown = null;

  // 优先放在文档的右边或左边，不挡住它和它的邻居；两边都放不下时放在下方或上方
  function place(at) {
    const box = el.parentElement.getBoundingClientRect();
    const top = $("#topbar").offsetHeight;
    const wide = el.offsetWidth + at.side + 22;
    const right = at.x + wide <= box.width - 8;
    const beside = right || at.x - wide >= 8;
    const label = shown ? 18 : 0; // 切片下方是文档名称
    const below = box.height - at.y - at.r - label - 14;
    const above = at.y - at.r - top - 6;
    el.style.maxHeight = "";
    const height = el.offsetHeight;
    const under = height <= below || below >= above;
    const most = beside ? box.height - top - 16 : Math.max(120, under ? below : above);
    el.style.maxHeight = `${most}px`;
    const tall = Math.min(height, most);
    const x = beside ? (right ? at.x + at.side + 22 : at.x - wide) : at.x - el.offsetWidth / 2;
    const y = beside ? at.y - tall / 2 : under ? at.y + at.r + label + 6 : at.y - at.r - tall - 6;
    const left = Math.max(8, Math.min(box.width - el.offsetWidth - 8, x));
    const upper = Math.max(top + 4, Math.min(box.height - tall - 8, y));
    el.style.left = `${left}px`;
    el.style.top = `${upper}px`;
    el.style.transformOrigin = `${at.x - left}px ${at.y - upper}px`; // 从那一摞的位置长出来
  }
  function hide(refocus) {
    clearTimeout(timer);
    turn += 1;
    if (refocus === true && el.contains(document.activeElement)) back();
    el.hidden = true;
    shown = null;
  }
  const away = () => { clearTimeout(timer); timer = setTimeout(() => { if (!el.matches(":hover, :focus-within")) hide(); }, 220); };

  function showBook(book, title) {
    const toc = h("nav", { class: "toc peek-toc", "aria-label": `“${book.title}”的目录` });
    const tree = contents(book);
    put(el, title, h("span", { class: "meta" }, [!book.whole_folder && book.folder.name, `${num(book.chapters)} 章`, book.failed > 0 && `${num(book.failed)} 章没有处理成功`]
      .filter(Boolean).map((t) => h("span", {}, t))), toc);
    const found = hits(null); // 搜索时，命中的章节点上金点，点进去直接到命中的那一段
    renderToc({ tree, open: new Set(tree.nodes.keys()), bars: true, hits: found, page: (id) => url(...(found?.docs.get(id) || [id])) }, toc);
    const over = (e) => point($("[data-doc]", e.target.closest(".toc-row") || toc)?.dataset.doc || -1);
    toc.addEventListener("pointerover", over);
    toc.addEventListener("focusin", over);
    toc.addEventListener("pointerleave", () => point(-1));
    el.hidden = false;
  }

  async function show(node, at) {
    const mine = (turn += 1);
    shown = node;
    const title = h("strong", {}, node.label);
    if (node.kind === "book") { showBook(node.book, title); place(at); return; }
    const { doc } = node;
    const facts = [node.folder.label, doc.pages ? `${num(doc.pages)} 页` : (doc.format || "").toUpperCase(),
      { processing: "正在处理", failed: "处理失败", deleted: `源文件已删除，${purgeText(doc.purge_at)}` }[doc.status]].filter(Boolean);
    const toc = h("nav", { class: "toc peek-toc", "aria-label": `“${doc.title}”的目录` });
    put(el, title, h("span", { class: "meta" }, facts.map((t) => h("span", {}, t))), toc);
    const sections = await outline(doc.doc_id).catch(() => []);
    if (mine !== turn) return;
    const tree = buildTree(sections);
    if (tree.nodes.size > 1) {
      const roots = chapters(tree);
      const found = hits(doc.doc_id);
      renderToc({ tree, roots, open: new Set(), bars: true, hits: found, url: (id) => url(doc.doc_id, id, found?.sections.get(id)) }, toc);
      // 指着某一章，图中对应的那一片就抽出来
      const over = (e) => {
        const top = [...(toc.firstChild?.children || [])].findIndex((li) => li.contains(e.target));
        point(doc.ring.length > 1 ? top : -1);
      };
      toc.addEventListener("pointerover", over);
      toc.addEventListener("focusin", over);
      toc.addEventListener("pointerleave", () => point(-1));
    } else toc.remove();
    if (!tree.nodes.size) forget(doc.doc_id);
    el.hidden = false;
    place(at);
  }

  el.addEventListener("pointerenter", () => clearTimeout(timer));
  el.addEventListener("pointerleave", () => { away(); blur(); });
  el.addEventListener("focusout", (e) => { if (!el.contains(e.relatedTarget) && e.relatedTarget) away(); });
  return {
    el, hide, away,
    isOpen: () => !el.hidden,
    forget,
    over(node, at) {
      clearTimeout(timer);
      if (node === shown && !el.hidden) return;
      turn += 1; // 上一个悬停请求可能还没返回，不让旧目录覆盖新的目标。
      timer = setTimeout(() => show(node, at), el.hidden ? 250 : 80); // 已经在看预览时，换一份不必再等
    },
    choose(nodes, at) {
      hide();
      put(el, h("strong", {}, "打开哪一份？"), h("ul", { class: "peek-list" },
        nodes.map((n) => h("li", {}, h("a", { href: n.kind === "book" ? homeUrl(n.folder.id, null, null, n.id) : url(n.id) }, n.label)))));
      el.hidden = false;
      place(at);
    },
  };
}

/* 从下方弹出的正文 */
function createSheet({ close, url, part, page, bookOf, words, hits }) {
  const title = h("p", { class: "doc-title" });
  const meta = h("div", { class: "meta" });
  const toc = h("nav", { class: "toc", "aria-label": "目录" });
  const outline = h("button", { class: "btn to-outline", onclick: () => drawer("目录", toc) }, icon("outline"), "目录");
  const full = h("a", { class: "btn" }, icon("expand"), "完整阅读");
  const article = h("article", { class: "article" });
  const related = h("section", { class: "related", hidden: true });
  const body = h("div", { class: "sheet-body", tabindex: "-1" }, h("div", { class: "sheet-column" }, article, related));
  let muted = null; // 用户关掉了这次搜索的标记
  const marks = createMarks(article, { scroller: body, ondismiss: () => { muted = words(); } });
  body.append(marks.el);
  const side = h("div", { class: "sheet-side" }, toc);
  const grip = h("div", { class: "sheet-head" }, h("span", { class: "grip", "aria-hidden": "true" }),
    h("div", { class: "sheet-title" }, title, meta),
    h("div", { class: "sheet-actions" }, outline, full,
      h("button", { class: "btn quiet", "aria-label": "关闭正文", dataset: { tip: "关闭　Esc" }, onclick: close }, icon("close"))));
  const el = h("section", { class: "sheet", role: "dialog", "aria-label": "正文", inert: true }, grip, h("div", { class: "sheet-main" }, side, body));
  let shown = false;
  let cached = null;

  // 向下拖动标题栏可以收起，轻轻一甩也行。往上拖有阻力
  let from = null;
  let trail = [];
  grip.addEventListener("pointerdown", (e) => {
    if (e.button || e.target.closest("a, button")) return;
    if (e.target === title && title.scrollHeight > title.clientHeight) return;
    from = e.clientY;
    trail = [];
    grip.setPointerCapture(e.pointerId);
    el.classList.add("dragging");
  });
  grip.addEventListener("pointermove", (e) => {
    if (from === null) return;
    const y = e.clientY - from;
    trail.push([y, e.timeStamp]);
    if (trail.length > 6) trail.shift();
    el.style.translate = `0 ${y > 0 ? y : (y * 66) / (120 - 0.55 * y)}px`;
  });
  const drop = (e) => {
    if (from === null) return;
    from = null;
    const [first, last] = [trail[0], trail.at(-1)];
    const y = last?.[0] ?? 0;
    const speed = last && last[1] > first[1] && e.timeStamp - last[1] < 60 ? (y - first[0]) / (last[1] - first[1]) : 0; // 每毫秒多少像素
    const far = e.type === "pointerup" && speed > -0.2 && (y > 110 || (y > 16 && speed > 0.5));
    // 收起的速度接上松手时的速度
    el.style.transitionDuration = far && speed > 0.5 ? `${Math.round(Math.max(160, Math.min(400, (el.offsetHeight - y) / speed)))}ms` : "";
    el.classList.remove("dragging");
    el.style.translate = "";
    if (far) close();
  };
  grip.addEventListener("pointerup", drop);
  grip.addEventListener("pointercancel", drop);

  const parents = (tree, node) => {
    const out = [];
    for (let p = tree.nodes.get(node.parent_id); p; p = tree.nodes.get(p.parent_id)) out.push(p);
    return out;
  };

  return {
    el,
    isOpen: () => shown,
    chapter: (i) => cached && chapters(cached.tree)[i]?.section_id,
    show() { shown = true; el.inert = false; el.style.transitionDuration = ""; el.classList.add("open"); },
    hide() { shown = false; cached = null; el.inert = true; el.classList.remove("open"); marks.clear(); }, // 文档可能已更新，下次打开重新读取
    dispose: () => marks.dispose(),
    // chunkId 是搜索命中的切片，打开后滚到那一段
    async load(ctx, docId, sectionId, opening, chunkId) {
      article.setAttribute("aria-busy", "true");
      marks.clear();
      const book = bookOf(docId);
      const same = book && cached?.book?.book_id === book.book_id ? cached : null; // 在同一本书里换一章，标题和目录不动
      if (cached?.doc.doc_id !== docId) cached = null;
      if (!cached && !same) {
        put(title, "正在打开文档");
        put(meta);
        put(article);
        put(toc);
        side.hidden = outline.hidden = full.hidden = related.hidden = true;
      }
      try {
        const base = `/library/documents/${encodeURIComponent(docId)}`;
        if (!cached) {
          const doc = await api(base);
          if (!ctx.current()) return;
          const tree = buildTree(doc.outline);
          cached = { doc, tree, book, all: book ? contents(book, doc, tree) : tree, open: same?.open || new Set(), url: (id, other) => url(other || docId, id, hits(other || docId)?.sections.get(id)) };
          put(title, book ? book.title : doc.title);
          title.classList.toggle("long", !!book);
          if (book) page(docId, doc.title);
          put(meta, (book ? [doc.title] : [doc.folder.name, doc.pages && `${num(doc.pages)} 页`]).filter(Boolean).map((t) => h("span", {}, t)),
            doc.status === "deleted" && h("span", { class: "tag warn" }, `源文件已删除，${purgeText(doc.purge_at)}`));
          side.hidden = outline.hidden = cached.all.nodes.size < 2;
        }
        const { doc, tree, all } = cached;
        const mark = (node) => {
          const here = node ? (all.find ? all.find(node.section_id) : node) : all.nodes.get(`doc:${docId}`);
          cached.current = here?.section_id;
          for (let p = here; p; p = all.nodes.get(p.parent_id)) if (p.children.length) cached.open.add(p.section_id);
          const found = hits(docId);
          renderToc({ ...cached, tree: all, hits: found, page: (id) => url(...(found?.docs.get(id) || [id])) }, toc);
          $("[aria-current]", toc)?.scrollIntoView({ block: "nearest" });
        };
        if (!doc.outline.length) {
          mark(null);
          full.hidden = related.hidden = true;
          put(article, empty(doc.status === "failed" ? "这份文档没有解析成功" : "正文还没有准备好",
            doc.status === "failed" ? "可以在管理页面的“文件”里查看原因并重试。" : "文档正在处理，稍后再打开。"));
          cached = null; // 处理完成后重新读取
          return;
        }
        // 没有指定章节时，回到上次读到的地方
        const last = recents().find((r) => r.doc === docId)?.section;
        const node = tree.nodes.get(sectionId) || tree.nodes.get(last) || tree.nodes.get(doc.outline[0].section_id);
        if (!book) {
          const line = [node, ...parents(tree, node)];
          const tops = chapters(tree);
          part(tops.findIndex((c) => line.includes(c)), tops.map((c) => plain(c.title)));
        }
        mark(node);
        const path = `${base}/sections/${encodeURIComponent(node.section_id)}`;
        const section = await api(path);
        if (!ctx.current()) return;
        document.title = `${plain(section.title)} - ${book?.title || doc.title}`;
        remember(doc, section);
        const { content, firstHit } = sectionContent(doc, tree, node, section, chunkId, cached.url);
        full.href = readUrl(docId, node.section_id, firstHit && chunkId);
        full.hidden = false;
        put(article, content);
        related.hidden = true;
        body.scrollTop = 0;
        $("h1", article)?.focus({ preventScroll: true });
        if (!marks.show(words() === muted ? [] : words(), firstHit)) firstHit?.scrollIntoView({ block: "center" });
        api(`${path}/related?limit=5`).then((data) => {
          if (!ctx.current() || !data.items.length) return;
          related.hidden = false;
          put(related, h("h2", {}, "相关章节"), h("ul", {}, data.items.map((r) => h("li", {},
            h("a", { href: url(r.doc_id, r.section_id) }, heading(r.title)),
            h("span", { class: "meta" }, from(r, doc), r.page_start && `，${pages(r.page_start)}`)))));
        }).catch(() => { /* 相关章节是附加信息，失败时不打扰阅读 */ });
      } catch (e) {
        if (e.name === "AbortError" || !ctx.current()) return;
        if (!cached) put(title, "没有打开");
        put(article, e.status === 404 ? ctx.missing() : empty("内容没有加载出来", e.message,
          h("button", { class: "btn", onclick: () => ctx.go(location.pathname + location.search) }, "重试")));
        if (opening) body.focus({ preventScroll: true });
      } finally {
        if (ctx.current()) article.removeAttribute("aria-busy");
      }
    },
  };
}
