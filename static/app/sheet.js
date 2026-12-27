// 从首页下方弹出的正文。平时一栏，也可以把另一份放到右边，两份并排读。

import { api } from "./api.js";
import { appPath, sitePath } from "./paths.js";
import { h, $, put, icon, num, pages, purgeText, empty, roam } from "./dom.js";
import { recents, store } from "./prefs.js";
import { contents } from "./books.js";
import { heading, plain } from "./markdown.js";
import { readUrl } from "./browse.js";
import { buildTree, chapters, drawer, from, remember, renderToc, sectionContent } from "./read.js";
import { matchTitles } from "./find.js";
import { createMarks } from "./marks.js";
import { createBubble } from "./quote.js";
import { keep } from "./tray.js";
import { dwell } from "./progress.js";

/* 一栏：标题、目录和正文。place 在知道读到第几章时调用，done 在正文换好之后调用 */
function createColumn({ url, bookOf, hits, place, done }) {
  const title = h("p", { class: "doc-title" });
  const meta = h("div", { class: "meta" });
  const toc = h("nav", { class: "toc", "aria-label": "目录" });
  const outline = h("button", { class: "btn to-outline", "aria-label": "目录", "aria-haspopup": "dialog", onclick: () => drawer("目录", toc) }, icon("outline"), h("span", {}, "目录"));
  const full = h("a", { class: "btn", "aria-label": "完整阅读" }, icon("expand"), h("span", {}, "完整阅读"));
  const article = h("article", { class: "article" });
  const column = h("div", { class: "sheet-column" }, article);
  const body = h("div", { class: "sheet-body", tabindex: "-1" }, column);
  const side = h("div", { class: "sheet-side" }, toc);
  let cached = null;
  let loaded = ""; // 现在显示的是哪一处。只换另一栏时，这一栏不动
  let leave = null; // 停止计算这一节读了多久
  const picked = createBubble(article, { scroller: body, now: () => cached?.section && { doc: cached.doc, section: cached.section }, keep });

  const parents = (tree, node) => {
    const out = [];
    for (let p = tree.nodes.get(node.parent_id); p; p = tree.nodes.get(p.parent_id)) out.push(p);
    return out;
  };

  return {
    title, titles: h("div", { class: "sheet-title" }, title, meta), outline, full, article, column, body, side,
    chapter: (i) => cached && chapters(cached.tree)[i]?.section_id,
    at: () => (cached?.section ? { doc: cached.doc.doc_id, section: cached.section.section_id, title: cached.book?.title || cached.doc.title } : null),
    is: ({ doc, section, chunk }) => JSON.stringify([doc, section, chunk]) === loaded,
    clear() { cached = null; loaded = ""; picked.hide(); leave?.(); },
    dispose() { picked.dispose(); leave?.(); },
    // chunkId 是命中的切片，打开后滚到那一段。返回 false 表示已经在这一处，没有重新载入
    async load(ctx, docId, sectionId, chunkId, { opening, focus } = {}) {
      const key = JSON.stringify([docId, sectionId, chunkId]);
      if (key === loaded) return false;
      loaded = "";
      leave?.();
      article.setAttribute("aria-busy", "true");
      done(null);
      const book = bookOf(docId);
      const same = book && cached?.book?.book_id === book.book_id ? cached : null; // 在同一本书里换一章，标题和目录不动
      if (cached?.doc.doc_id !== docId) cached = null;
      if (!cached && !same) {
        put(title, "正在打开文档");
        put(meta);
        put(article);
        put(toc);
        side.hidden = outline.hidden = full.hidden = true;
      }
      try {
        const base = `/library/documents/${encodeURIComponent(docId)}`;
        if (!cached) {
          const doc = await api(base);
          if (!ctx.current()) return true;
          const tree = buildTree(doc.outline);
          cached = { doc, tree, book, all: book ? contents(book, doc, tree) : tree, open: same?.open || new Set(), url: (id, other) => url(other || docId, id, hits(other || docId)?.sections.get(id)) };
          put(title, book ? book.title : doc.title);
          title.classList.toggle("long", !!book);
          title.title = title.textContent;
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
          full.hidden = true;
          put(article, empty(doc.status === "failed" ? "这份文档没有解析成功" : "正文还没有准备好",
            doc.status === "failed" ? "可以在管理页面的“文件”里查看原因并重试。" : "文档正在处理，稍后再打开。"));
          cached = null; // 处理完成后重新读取
          return true;
        }
        // 没有指定章节时，回到上次读到的地方
        const last = recents().find((r) => r.doc === docId)?.section;
        const node = tree.nodes.get(sectionId) || tree.nodes.get(last) || tree.nodes.get(doc.outline[0].section_id);
        const line = [node, ...parents(tree, node)];
        const tops = chapters(tree);
        place?.({ doc, book, index: tops.findIndex((c) => line.includes(c)), names: tops.map((c) => plain(c.title)) });
        mark(node);
        const path = `${base}/sections/${encodeURIComponent(node.section_id)}`;
        const section = await api(path);
        if (!ctx.current()) return true;
        remember(doc, section);
        cached.section = section;
        const { content, firstHit } = sectionContent(doc, tree, node, section, chunkId, cached.url);
        full.href = sitePath(readUrl(docId, node.section_id, firstHit && chunkId));
        full.hidden = false;
        put(article, content);
        body.scrollTop = 0;
        if (focus) $("h1", article)?.focus({ preventScroll: true });
        loaded = key;
        leave = dwell(doc, tree, section, article);
        done({ doc, book, section, path, firstHit });
      } catch (e) {
        if (e.name === "AbortError" || !ctx.current()) return true;
        if (!cached) put(title, "没有打开");
        const again = empty("内容没有加载出来", e.message, h("button", { class: "btn", onclick: () => ctx.go(appPath() + location.search) }, "重试"));
        put(article, e.status === 404 ? ctx.missing?.() ?? empty("找不到这份文档", "它可能已被清理，或者链接有误。") : again);
        if (opening) body.focus({ preventScroll: true });
      } finally {
        if (ctx.current()) article.removeAttribute("aria-busy");
      }
      return true;
    },
  };
}

/* host 提供：close()、go(地址)、几种地址（url 换左边那份，sideUrl 换右边那份，single 只留左边，alone 只留右边，swapped 对调）、
   bookOf(文档)、part() 和 page()（图上抽出哪一片）、words()、hits(文档)、titles()（可以按标题找的文档）、glyph(标题)、resized() */
export function createSheet(host) {
  const NARROW = matchMedia("(max-width: 56rem)");
  let muted = null; // 用户关掉了这次搜索的标记
  let nearby = []; // 正在读的这一节的相关章节，也是选右边那份时的候选
  let shown = false;
  let choosing = false;

  const related = h("section", { class: "related", hidden: true });
  const main = createColumn({
    url: host.url, bookOf: host.bookOf, hits: host.hits,
    place: ({ doc, book, index, names }) => (book ? host.page(doc.doc_id, doc.title) : host.part(index, names)),
    async done(now) {
      marks.clear();
      related.hidden = true;
      nearby = [];
      if (!now) return;
      const { doc, book, section, path, firstHit } = now;
      document.title = `${plain(section.title)} - ${book?.title || doc.title}`;
      if (!marks.show(host.words() === muted ? [] : host.words(), firstHit)) firstHit?.scrollIntoView({ block: "center" });
      // 相关章节是附加信息，读不到时不打扰阅读
      const { items } = await api(`${path}/related?limit=5`).catch(() => ({ items: [] }));
      if (main.at()?.section !== section.section_id || !items.length) return;
      nearby = items.map((r) => ({ ...r, under: from(r, doc) }));
      related.hidden = false;
      put(related, h("h2", {}, "相关章节"), h("ul", {}, nearby.map((r) => h("li", {},
        h("a", { href: host.url(r.doc_id, r.section_id) }, heading(r.title)),
        h("span", { class: "meta" }, r.under, r.page_start && `，${pages(r.page_start)}`),
        h("a", { class: "btn quiet beside", href: host.sideUrl(r.doc_id, r.section_id), "aria-label": `把“${plain(r.title)}”放到右边`, dataset: { tip: "放到右边并排读", side: "left" } }, icon("columns"))))));
      if (choosing) suggest();
    },
  });
  main.column.append(related);
  const marks = createMarks(main.article, { scroller: main.body, ondismiss: () => { muted = host.words(); } });
  main.body.append(marks.el);

  const right = createColumn({
    url: host.sideUrl, bookOf: host.bookOf, hits: host.hits,
    done(now) { if (now) now.firstHit?.scrollIntoView({ block: "center" }); },
  });
  right.body.classList.add("right");

  /* 选哪一份放到右边：先给相关的和最近读过的，也可以按标题找 */
  const search = h("input", { type: "search", placeholder: "按标题找一份", "aria-label": "按标题找一份放到右边", autocomplete: "off" });
  const options = h("ul", { class: "options" });
  const chooser = h("div", { class: "chooser" }, h("h2", {}, "右边放哪一份？"), search, options);
  right.body.append(chooser);
  roam(chooser, search, options);
  search.addEventListener("input", (e) => { if (!e.isComposing) suggest(); });
  search.addEventListener("compositionend", () => suggest());
  function suggest() {
    const typed = search.value.trim();
    const here = main.at()?.doc;
    const seen = new Set([here]);
    const row = (href, name, under, art) => h("li", {}, h("a", { href }, art, h("span", {}, h("strong", {}, name), under && h("span", {}, under))));
    if (typed) {
      const found = matchTitles(host.titles(), typed).filter((e) => !e.book || e.page).slice(0, 10);
      put(options, found.length ? found.map((e) => row(host.sideUrl((e.page || e.doc).doc_id), e.title, e.book?.title, host.glyph(e))) : h("li", { class: "meta" }, "没有标题相符的文档"));
      return;
    }
    const near = nearby.filter((r) => r.doc_id !== here);
    const last = recents().filter((r) => !seen.has(r.doc) && !near.some((n) => n.doc_id === r.doc)).slice(0, 5);
    put(options,
      near.length > 0 && h("li", { class: "part" }, "内容相近"), near.map((r) => row(host.sideUrl(r.doc_id, r.section_id), heading(r.title), r.under, host.glyph({ doc: { doc_id: r.doc_id } }))),
      last.length > 0 && h("li", { class: "part" }, "最近读过"), last.map((r) => row(host.sideUrl(r.doc, r.section), r.heading, [r.book?.title, r.title !== r.heading && r.title].filter(Boolean).join("，"), host.glyph({ doc: { doc_id: r.doc } }))),
      !near.length && !last.length && h("li", { class: "meta" }, "输入标题里的几个字"));
  }

  const button = (name, label, run, attrs = {}) => h("button", { type: "button", class: "btn quiet", "aria-label": label, dataset: { tip: label }, onclick: run, ...attrs }, icon(name));
  const beside = h("button", { type: "button", class: "btn to-beside", onclick: () => choose(true) }, icon("columns"), h("span", {}, "并排"));
  const shut = button("close", "关闭　Esc", () => (el.classList.contains("split") && !choosing ? host.go(host.alone()) : host.close()));
  const sync = button("sync", "同步滚动", () => { synced = !synced; sync.setAttribute("aria-pressed", String(synced)); }, { "aria-pressed": "false" });
  const swap = button("swap", "左右对调", () => host.go(host.swapped()));
  const drop = button("close", "关闭右边这份", () => (choosing ? choose(false) : host.go(host.single())));
  const tabs = [["main", main], ["side", right]].map(([name, col]) => h("button", { type: "button", role: "tab", onclick: () => face(name) }, h("span")));
  const face = (name) => { el.dataset.show = name; tabs.forEach((t, i) => t.setAttribute("aria-selected", String((i ? "side" : "main") === name))); };

  const grip = h("div", { class: "sheet-head" }, h("span", { class: "grip", "aria-hidden": "true" }),
    h("div", { class: "head" }, main.titles, h("div", { class: "sheet-actions" }, main.outline, beside, main.full, shut)),
    h("div", { class: "head right" }, right.titles, h("div", { class: "sheet-actions" }, right.outline, sync, swap, drop)));
  const divider = h("div", { class: "divider", role: "separator", tabindex: "0", "aria-orientation": "vertical", "aria-label": "调整两栏的宽度", "aria-valuemin": "28", "aria-valuemax": "72" });
  const area = h("div", { class: "sheet-main" }, main.side, main.body, divider, right.body);
  const el = h("section", { class: "sheet", role: "dialog", "aria-label": "正文", inert: true, dataset: { show: "main" } }, grip, h("div", { class: "sheet-tabs", role: "tablist", "aria-label": "两份正文" }, tabs), area);
  face("main");

  /* ---------- 分隔条和同步滚动 ---------- */

  let split = 50;
  const setSplit = (v, save) => {
    split = Math.min(72, Math.max(28, v));
    el.style.setProperty("--split", `${split}%`);
    divider.setAttribute("aria-valuenow", String(Math.round(split)));
    if (save) store("kb.split", Math.round(split));
  };
  setSplit(Number(store("kb.split")) || 50);
  divider.addEventListener("pointerdown", (e) => {
    if (e.button) return;
    e.preventDefault();
    divider.setPointerCapture(e.pointerId);
    el.classList.add("sizing");
    const move = (ev) => { const box = area.getBoundingClientRect(); setSplit(((ev.clientX - box.left) / box.width) * 100); };
    const end = () => { el.classList.remove("sizing"); divider.removeEventListener("pointermove", move); setSplit(split, true); };
    divider.addEventListener("pointermove", move);
    divider.addEventListener("pointerup", end, { once: true });
    divider.addEventListener("pointercancel", end, { once: true });
  });
  divider.addEventListener("dblclick", () => setSplit(50, true));
  divider.addEventListener("keydown", (e) => {
    const to = { ArrowLeft: split - 4, ArrowRight: split + 4, Home: 28, End: 72 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    setSplit(to, true);
  });

  // 只有手正在滚的那一栏带着另一栏走，不会来回推
  let synced = false;
  let driver = null;
  for (const [a, b] of [[main.body, right.body], [right.body, main.body]]) {
    let last = 0;
    for (const name of ["pointerenter", "wheel", "touchstart", "keydown"]) a.addEventListener(name, () => { driver = a; }, { passive: true });
    a.addEventListener("scroll", () => {
      const by = a.scrollTop - last;
      last = a.scrollTop;
      if (synced && driver === a && el.classList.contains("split")) b.scrollTop += by;
    }, { passive: true });
  }

  // 向下拖动标题栏可以收起，轻轻一甩也行。往上拖有阻力
  let pressed = null;
  let trail = [];
  grip.addEventListener("pointerdown", (e) => {
    if (e.button || e.target.closest("a, button")) return;
    const name = e.target.closest(".doc-title");
    if (name && name.scrollHeight > name.clientHeight) return;
    pressed = e.clientY;
    trail = [];
    grip.setPointerCapture(e.pointerId);
    el.classList.add("dragging");
  });
  grip.addEventListener("pointermove", (e) => {
    if (pressed === null) return;
    const y = e.clientY - pressed;
    trail.push([y, e.timeStamp]);
    if (trail.length > 6) trail.shift();
    el.style.translate = `0 ${y > 0 ? y : (y * 66) / (120 - 0.55 * y)}px`;
  });
  const release = (e) => {
    if (pressed === null) return;
    pressed = null;
    const [first, last] = [trail[0], trail.at(-1)];
    const y = last?.[0] ?? 0;
    const speed = last && last[1] > first[1] && e.timeStamp - last[1] < 60 ? (y - first[0]) / (last[1] - first[1]) : 0; // 每毫秒多少像素
    const far = e.type === "pointerup" && speed > -0.2 && (y > 110 || (y > 16 && speed > 0.5));
    // 收起的速度接上松手时的速度
    el.style.transitionDuration = far && speed > 0.5 ? `${Math.round(Math.max(160, Math.min(400, (el.offsetHeight - y) / speed)))}ms` : "";
    el.classList.remove("dragging");
    el.style.translate = "";
    if (far) host.close();
  };
  grip.addEventListener("pointerup", release);
  grip.addEventListener("pointercancel", release);

  function choose(on) {
    choosing = on;
    el.classList.toggle("split", on);
    el.classList.toggle("choosing", on);
    if (on) { right.clear(); put(right.title, "并排读"); search.value = ""; suggest(); face(NARROW.matches ? "side" : "main"); search.focus({ preventScroll: true }); }
    else { face("main"); beside.focus({ preventScroll: true }); }
    host.resized();
  }
  // 选文档的时候按 Esc 只退出选择
  chooser.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.stopPropagation(); e.preventDefault(); choose(false); } });

  return {
    el,
    isOpen: () => shown,
    chapter: main.chapter,
    at: main.at,
    show() { shown = true; el.inert = false; el.style.transitionDuration = ""; el.classList.add("open"); },
    hide() { // 文档可能已更新，下次打开重新读取
      shown = choosing = false;
      el.inert = true;
      el.classList.remove("open", "split", "choosing");
      marks.clear(); main.clear(); right.clear(); face("main");
    },
    dispose() { marks.dispose(); main.dispose(); right.dispose(); },
    async load(ctx, a, b, opening) {
      driver = null;
      choosing = false;
      const was = el.classList.contains("split") && !el.classList.contains("choosing");
      el.classList.toggle("split", !!b.doc);
      el.classList.remove("choosing");
      shut.dataset.tip = b.doc ? "关闭左边这份" : "关闭　Esc";
      shut.setAttribute("aria-label", b.doc ? "关闭左边这份" : "关闭正文");
      if (!b.doc) { right.clear(); face("main"); } else if (!was && !opening) face(NARROW.matches ? "side" : "main");
      // 焦点跟着换了内容的那一栏。两栏都换（对调）时不动
      const [still, fixed] = [main.is(a), !b.doc || right.is(b)];
      const [left, other] = await Promise.all([
        main.load(ctx, a.doc, a.section, a.chunk, { opening, focus: opening || fixed }),
        b.doc && right.load(ctx, b.doc, b.section, b.chunk, { focus: still }),
      ]);
      [main, right].forEach((col, i) => { tabs[i].firstChild.textContent = col.title.textContent; });
      if (!left && !other && ctx.current()) main.body.scrollTo({ top: 0, behavior: "smooth" }); // 又点了正在读的这一节，回到开头
    },
  };
}
