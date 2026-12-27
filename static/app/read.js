import { api, query } from "./api.js";
import { appPath, sitePath } from "./paths.js";
import { h, $, put, icon, num, pages, present, purgeText, empty, toast } from "./dom.js";
import { contents, spots, STATE, trail } from "./books.js";
import { css as tintOf } from "./glass.js";
import { heading, plain, renderMarkdown } from "./markdown.js";
import { personal, recents } from "./prefs.js";
import { readUrl } from "./browse.js";
import { createMarks } from "./marks.js";
import { createBubble } from "./quote.js";
import { keep } from "./tray.js";
import { dwell } from "./progress.js";

export function buildTree(outline) {
  const nodes = new Map(outline.map((s, i) => [s.section_id, { ...s, index: i, children: [] }]));
  const roots = [];
  for (const node of nodes.values()) {
    const parent = nodes.get(node.parent_id);
    (parent ? parent.children : roots).push(node);
  }
  return { nodes, roots };
}

/* 一级章节。只有一个顶层标题时，那是文档名，改用它的下级。与后端 ring 的规则一致 */
export function chapters(tree) {
  const [only, ...rest] = tree.roots;
  return only && !rest.length && only.children.length > 1 ? only.children : tree.roots;
}

function savedHits(docId) {
  try {
    const saved = JSON.parse(sessionStorage.getItem(personal("kb.hits")) || "null");
    if (!saved) return null;
    return {
      q: saved.q, folder: saved.folder, ranking: saved.ranking, words: saved.words || [],
      sections: new Map(saved.items.filter((i) => i[0] === docId).map((i) => [i[1], i[2]])),
      docs: new Map(saved.items.map((i) => [i[0], i])), // 同一本书里其他章节的命中
    };
  } catch { return null; }
}

export function remember(doc, section) {
  // 停在一章开头时记章名，不记正文里的写法（“第 8 章 色适应”和目录里的“8. 色适应”是同一章）
  const opening = doc.book && section.path.length < 2 && (section.synthetic || doc.outline.filter((s) => !s.parent_id).length === 1);
  const list = recents().filter((r) => r.doc !== doc.doc_id);
  list.unshift({ doc: doc.doc_id, section: section.section_id, title: doc.title, heading: plain(opening ? doc.title : section.title), book: doc.book || undefined });
  recents(list.slice(0, 8));
}

let cached = null;

export async function read(ctx, docId) {
  if (!cached || cached.doc.doc_id !== docId || !ctx.main.contains(cached.view.root)) {
    // 在同一本书里翻到另一章时，目录和版面留在原处，只换正文
    const old = cached?.book?.pages.some((p) => p.doc_id === docId) && ctx.main.contains(cached.view.root) ? cached : null;
    cached?.dispose?.();
    cached = null;
    if (old) old.view.article.setAttribute("aria-busy", "true");
    else put(ctx.main, h("p", { class: "loading" }, "正在打开文档"));
    const doc = await api(`/library/documents/${encodeURIComponent(docId)}`);
    // 读不到整本书的目录时，这一章仍然可以单独阅读
    const book = doc.book && (old?.book.book_id === doc.book.book_id && old.book.status !== "processing" ? old.book
      : await api(`/library/books/${encodeURIComponent(doc.book.book_id)}`).catch(() => null));
    if (!ctx.current()) return;
    const tree = buildTree(doc.outline);
    cached = { doc, tree, book, open: old?.open || new Set(), marking: old?.marking, view: null, url: (id, other) => readUrl(other || doc.doc_id, id) };
    cached.all = book ? contents(book, doc, tree) : tree;
    cached.view = layout(ctx, cached);
    const at = old?.view.toc.scrollTop;
    put(ctx.main, cached.view.root);
    if (at) cached.view.toc.scrollTop = at;
  }
  const { doc, tree, view } = cached;
  if (!doc.outline.length) {
    put(view.article, empty(doc.status === "failed" ? "这份文档没有解析成功" : "正文还没有准备好",
      doc.status === "failed" ? "可以在管理页面的“文件”里查看原因并重试。" : "文档正在处理，稍后刷新即可阅读。"));
    showToc(cached, null);
    document.title = `${doc.title} - 知识库`;
    return;
  }
  const wanted = ctx.params.get("section");
  const node = tree.nodes.get(wanted) || tree.nodes.get(doc.outline[0].section_id);
  if (wanted && node.section_id !== wanted) toast("这个章节已随文档更新而变化，已打开文档开头。");
  await showSection(ctx, cached, node, ctx.params.get("chunk"));
}

function layout(ctx, state) {
  const { doc, tree, book } = state;
  const hits = savedHits(doc.doc_id);
  state.hits = hits;
  const found = hits && (hits.sections.size > 0 || book?.pages.some((p) => hits.docs.has(p.doc_id)));
  const toc = h("nav", { class: "toc", id: "toc", "aria-label": "目录" });
  const article = h("article", { class: "article" });
  const marks = createMarks(article, { ondismiss: () => { state.marking = false; } });
  const bubble = { now: () => state.section && { doc, section: state.section }, keep };
  const side = h("aside", { class: "side", id: "side", "aria-label": "原页和相关内容" });
  const edge = book ? bookEdge(book, hits, doc) : foreEdge(tree, hits, doc);
  const sideButton = h("button", { class: "btn", hidden: !doc.has_page_images, "aria-haspopup": "dialog",
    onclick: () => drawer(doc.has_page_images ? "原页和相关内容" : "相关内容", side) }, icon("page"), doc.has_page_images ? "原页" : "相关内容");
  const root = h("div", { class: "read-layout" }, edge.el, toc, h("div", { class: "column" },
    h("div", { class: "doc-head" },
      found && h("a", { class: "back", href: `/${query({ q: hits.q, folder: hits.folder, ranking: hits.ranking })}` }, icon("back"), `返回“${hits.q}”的搜索结果`),
      h("p", { class: "doc-title" }, book ? book.title : doc.title),
      h("div", { class: "meta" },
        book && h("a", { href: `/library${query({ book: book.book_id })}` }, `共 ${num(book.chapters)} 章`),
        !book?.whole_folder && h("a", { href: `/library${query({ folder: doc.folder.id })}` }, doc.folder.name),
        doc.pages && h("span", {}, `${num(doc.pages)} 页`),
        doc.has_original && h("a", { href: `/api/v1/library/documents/${encodeURIComponent(doc.doc_id)}/original`, download: "" }, "下载原文件")),
      doc.status === "deleted" && h("p", { class: "notice warn" },
        `源文件已被删除。这份内容仍可阅读和搜索，${purgeText(doc.purge_at)}。`)),
    h("div", { class: "mobile-tools" },
      h("button", { class: "btn", "aria-haspopup": "dialog", onclick: () => drawer("目录", toc) }, icon("outline"), "目录"),
      sideButton),
    article, marks.el), side);
  showToc(state, null);
  const picked = createBubble(article, bubble);

  const onKey = (event) => {
    if (!document.contains(root) || event.target.closest("input, textarea, select, dialog, .table-scroll")) return;
    if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
    const link = { ArrowLeft: ".turn .prev", ArrowRight: ".turn .next" }[event.key];
    const target = link && $(link, article);
    if (target) { event.preventDefault(); target.click(); }
  };
  document.addEventListener("keydown", onKey);
  state.dispose = () => { document.removeEventListener("keydown", onKey); marks.dispose(); picked.dispose(); };
  return { root, toc, article, side, sideButton, edge, marks };
}

// 窄屏时把侧栏内容借到抽屉里，关闭后放回原处
export function drawer(title, content) {
  content.back?.(); // 上一次还没滑完就又打开时，先放回原处
  const home = document.createComment("");
  content.replaceWith(home);
  const back = () => { if (content.back === back) { home.replaceWith(content); content.back = null; } };
  content.back = back;
  const el = h("dialog", { class: "drawer", "aria-label": title },
    h("div", { class: "drawer-head" }, h("strong", {}, title),
      h("button", { class: "btn quiet", "aria-label": "关闭", onclick: () => el.close() }, icon("close"))), content);
  el.addEventListener("click", (e) => { if (e.target.closest("a")) el.close(); });
  present(el, true).then(back); // 先滑出去，再把内容放回原处，抽屉不会空着离开
  $("[aria-current]", el)?.scrollIntoView({ block: "center" });
}

/* 画出目录并标出正在读的位置。书的目录包括全部章节，正在读的那一章展开自己的小节 */
function showToc(state, node) {
  const { all, doc, book, view } = state;
  const here = node ? (all.find ? all.find(node.section_id) : node) : all.nodes.get(`doc:${doc.doc_id}`);
  state.current = here?.section_id;
  for (let p = here && all.nodes.get(here.parent_id); p; p = all.nodes.get(p.parent_id)) state.open.add(p.section_id);
  if (here?.children.length) state.open.add(here.section_id);
  if (!view) return;
  renderToc({ ...state, tree: all, page: book && ((id) => readUrl(id)) }, view.toc);
  $("[aria-current]", view.toc)?.scrollIntoView({ block: "nearest" });
}

// 目录树。阅读页、首页的目录预览和弹出的正文共用；bars 为真时附上各章长度。书里的章节用 page 给出地址
export function renderToc(state, box) {
  const { tree, hits, bars } = state;
  const top = state.roots || tree.roots;
  const longest = Math.max(1, ...top.map((n) => n.size || 0));
  const bar = (node) => {
    const el = h("i", { class: "bar", "aria-hidden": "true" }, h("i"));
    el.firstChild.style.width = `${Math.max(2, ((node.size || 0) / longest) * 100)}%`;
    return el;
  };
  const row = (node) => {
    const open = state.open.has(node.section_id);
    const kids = node.children.length > 0;
    const item = h("li", {},
      h("div", { class: "toc-row" },
        kids ? h("button", {
          class: "toggle", "aria-expanded": String(open), "aria-label": `${open ? "收起" : "展开"}${plain(node.title)}`,
          onclick: () => {
            open ? state.open.delete(node.section_id) : state.open.add(node.section_id);
            renderToc(state, box);
            $(`[data-section="${CSS.escape(node.section_id)}"]`, box)?.focus();
          },
          "data-section": node.section_id,
        }) : h("span", { class: "toggle-space" }),
        node.group ? h("span", { class: "toc-group" }, heading(node.title))
          : h("a", { href: node.doc_id ? state.page(node.doc_id) : state.url(node.section_id), "aria-current": state.current === node.section_id ? "true" : null,
            class: node.synthetic ? "synthetic" : null, dataset: node.doc_id ? { doc: node.doc_id } : {} }, heading(node.title)),
        node.doc_id && STATE[node.status] && h("span", { class: `tag${node.status === "failed" ? " bad" : ""}` }, STATE[node.status]),
        (hits?.sections.has(node.section_id) || (node.doc_id && hits?.docs?.has(node.doc_id))) && h("span", { class: "hit-dot", title: "搜索命中" }),
        bars && bar(node)));
    if (kids && open) item.append(h("ul", {}, node.children.map(row)));
    return item;
  };
  put(box, h("ul", {}, top.map(row)));
}

/* 书口：按页码比例画出全书章节，标出当前位置和搜索命中。颜色从珊瑚到紫，和首页的切片一样 */
function foreEdge(tree, hits, doc) {
  const total = doc.pages || tree.nodes.size;
  const at = (node) => (doc.pages ? (node.page_start || 1) - 1 : node.index);
  const el = h("nav", { class: "fore-edge", "aria-label": "全书位置" });
  if (tree.nodes.size < 3) { el.hidden = true; return { el, move() {} }; }
  const pct = (v) => `${Math.min(100, Math.max(0, (v / total) * 100))}%`;
  const leaves = new Map();
  const tops = chapters(tree);
  for (const [i, node] of tops.entries()) {
    const next = tops[i + 1];
    const a = h("a", { class: "leaf", href: readUrl(doc.doc_id, node.section_id), dataset: { tip: [plain(node.title), pages(node.page_start)].filter(Boolean).join("，"), side: "right" }, "aria-label": plain(node.title) });
    a.style.top = pct(at(node));
    a.style.height = `max(4px, calc(${pct((next ? at(next) : total) - at(node))} - 2px))`;
    a.style.setProperty("--tint", tintOf(0, i / Math.max(1, tops.length - 1)));
    leaves.set(node.section_id, a);
    el.append(a);
  }
  for (const [section, chunk] of hits?.sections || []) {
    const node = tree.nodes.get(section);
    if (!node) continue;
    const a = h("a", { class: "edge-hit", href: readUrl(doc.doc_id, section, chunk), dataset: { tip: `命中：${plain(node.title)}`, side: "right" }, "aria-label": `搜索命中：${plain(node.title)}` });
    a.style.top = pct(at(node));
    el.append(a);
  }
  const here = h("span", { class: "here", "aria-hidden": "true" });
  el.append(here);
  return { el, move(node) {
    here.style.top = pct(at(node));
    let top = node;
    while (top && !leaves.has(top.section_id)) top = tree.nodes.get(top.parent_id);
    for (const [id, a] of leaves) a.classList.toggle("on", id === top?.section_id);
  } };
}

/* 整本书的书口：每一章是一片，高度按正文长短，正在读的那章抽出来 */
function bookEdge(book, hits, doc) {
  const el = h("nav", { class: "fore-edge", "aria-label": "全书位置" });
  const all = book.pages.filter((p) => p.doc_id);
  if (all.length < 2) { el.hidden = true; return { el, move() {} }; }
  const spot = spots(book);
  const roots = all.map((p) => Math.sqrt(Math.max(1, p.size || 0)));
  const least = roots.reduce((a, b) => a + b, 0) * 0.4 / all.length;
  const sizes = roots.map((v) => Math.max(v, least));
  const total = sizes.reduce((a, b) => a + b, 0);
  let top = 0;
  all.forEach((p, i) => {
    const hit = hits?.docs.get(p.doc_id);
    const a = h("a", { class: `leaf${p.doc_id === doc.doc_id ? " on" : ""}`, href: readUrl(p.doc_id), dataset: { tip: p.title, side: "right" }, "aria-label": p.title });
    a.style.top = `${(top / total) * 100}%`;
    a.style.height = `max(3px, calc(${(sizes[i] / total) * 100}% - 2px))`;
    a.style.setProperty("--tint", tintOf(0, 0.9 * spot.get(p.doc_id)));
    el.append(a);
    if (hit) {
      const dot = h("a", { class: "edge-hit", href: readUrl(p.doc_id, hit[1], hit[2]), dataset: { tip: `命中：${p.title}`, side: "right" }, "aria-label": `搜索命中：${p.title}` });
      dot.style.top = `${((top + sizes[i] / 2) / total) * 100}%`;
      el.append(dot);
    }
    top += sizes[i];
  });
  return { el, move() {} };
}

// 阅读页和首页弹出的正文共用。url(章节, 文档) 决定链接指向哪里，文档省略时是当前这份
export function sectionContent(doc, tree, node, section, chunkId, url) {
  let blocks = section.blocks;
  if (blocks[0]?.type === "heading") blocks = blocks.slice(1); // 标题已单独显示
  let page = section.page_start;
  let firstHit = null;
  const body = [];
  for (const block of blocks) {
    if (doc.pages && block.page && block.page !== page) {
      page = block.page;
      body.push(h("div", { class: "page-mark" }, `第 ${page} 页`));
    }
    const el = h("div", { class: `block ${block.type}`, dataset: { page: block.page || page || "", chunk: block.chunk_ids?.[0] || "" } }, renderMarkdown(block.markdown));
    // 正文里指向其他文档的链接，在首页弹出的正文里点开时也留在首页
    for (const a of el.querySelectorAll('a[href^="/"]:not([target])')) {
      const path = appPath(a.pathname);
      if (!path?.startsWith("/read/")) continue;
      const sectionId = new URLSearchParams(a.search).get("section");
      a.href = sitePath(url(sectionId, decodeURIComponent(path.slice(6))));
    }
    const hit = chunkId && block.chunk_ids?.includes(chunkId);
    const hitPage = hit && block.chunk_pages?.[chunkId];
    if (block.row_pages) {
      // 跨页表格在正文里是一张表。按实际页码跟踪各行，避免表头覆盖后续页的命中。
      const rows = el.querySelectorAll("tr");
      if (rows.length === block.row_pages.length) {
        delete el.dataset.page;
        rows.forEach((row, i) => {
          row.dataset.page = block.row_pages[i];
          if (block.row_pages[i] === hitPage) {
            row.classList.add("hit");
            firstHit ||= row;
          }
        });
      } else if (hitPage) {
        el.dataset.page = hitPage;
      }
    }
    if (hit && el.dataset.page !== undefined) {
      el.classList.add("hit");
      firstHit ||= el;
    }
    body.push(el);
  }
  // 一章读完接着是下一章，按钮上写章名
  const turn = (target, cls, way) => {
    if (!target) return null;
    const other = target.doc_id && target.doc_id !== doc.doc_id;
    return h("a", { class: cls, href: url(target.section_id, target.doc_id) },
      h("span", {}, cls === "prev" && icon("back"), `${way}一${other ? "章" : "节"}`, cls === "next" && icon("back")), h("strong", {}, heading(other ? target.doc_title : target.title)));
  };
  const crumbs = trail(doc, tree, section);
  const opening = section.synthetic && doc.book; // 章首没有标题的正文，标题就是章名
  const content = [
    crumbs.length > 0 && h("p", { class: "crumbs" }, crumbs.flatMap((t, i) => (i ? [" › ", heading(t)] : [heading(t)]))),
    h("h1", { class: section.synthetic && !opening ? "synthetic" : null, tabindex: "-1" }, heading(opening ? doc.title : section.title)),
    body,
    node.children.length > 0 && h("section", { class: "children" }, h("h2", {}, "本节包含"),
      h("ul", {}, node.children.map((c) => h("li", {}, h("a", { href: url(c.section_id) }, heading(c.title)),
        c.page_start && h("span", { class: "meta" }, pages(c.page_start)))))),
    !blocks.length && !node.children.length && h("p", { class: "meta" }, "这一节只有标题，没有正文。"),
    h("nav", { class: "turn", "aria-label": "翻到相邻章节" },
      turn(section.prev, "prev", "上"), turn(section.next, "next", "下")),
  ];
  return { content, firstHit };
}

async function showSection(ctx, state, node, chunkId) {
  const { doc, tree, view } = state;
  ctx.onCleanup(() => { if (!document.contains(view.root) || !appPath().startsWith("/read/")) { state.dispose(); cached = null; } });
  showToc(state, node);
  view.edge.move(node);
  view.article.setAttribute("aria-busy", "true");

  const base = `/library/documents/${encodeURIComponent(doc.doc_id)}`;
  const section = await api(`${base}/sections/${encodeURIComponent(node.section_id)}`);
  if (!ctx.current()) return;
  document.title = `${plain(section.title)} - ${doc.book?.title || doc.title}`;
  remember(doc, section);
  state.section = section;

  const { content, firstHit } = sectionContent(doc, tree, node, section, chunkId, state.url);
  put(view.article, content);
  view.article.removeAttribute("aria-busy");
  ctx.onCleanup(dwell(doc, tree, section, view.article));

  const preview = sidePanel(ctx, state, section, base);
  if (!firstHit) scrollTo(0, 0);
  // 从搜索结果打开后开始标，翻到别的小节也接着标，直到用户关掉
  if (chunkId) state.marking = true;
  if (!view.marks.show((state.marking && state.hits?.words) || [], firstHit)) firstHit?.scrollIntoView({ block: "center" });
  if (!doc.has_page_images) return;

  // 原页随正文滚动而切换
  const initialY = scrollY;
  const visible = new Set();
  const observer = new IntersectionObserver((entries) => {
    for (const e of entries) e.isIntersecting ? visible.add(e.target) : visible.delete(e.target);
    // 命中处居中后，上方仍可能露出上一页。第一次回调要保持命中页。
    if (firstHit && (scrollY === initialY || visible.has(firstHit))) {
      preview.show(Number(firstHit.dataset.page));
      return;
    }
    const top = [...visible].sort((a, b) => a.getBoundingClientRect().top - b.getBoundingClientRect().top)[0];
    if (top?.dataset.page) preview.show(Number(top.dataset.page));
  }, { rootMargin: "-15% 0px -45% 0px" });
  view.article.querySelectorAll("[data-page]").forEach((el) => observer.observe(el));
  ctx.onCleanup(() => observer.disconnect());
  preview.show(Number(firstHit?.dataset.page) || section.page_start || 1);
}

/* 相关内容出自哪里。同一本书里的写章名，别的书写书名和章名 */
export const from = (item, doc) => (item.doc_id === doc.doc_id ? (doc.book ? "本章" : "本文档")
  : item.book && item.book.book_id !== doc.book?.book_id ? `${item.book.title}，${item.doc_title}` : item.doc_title);

function sidePanel(ctx, state, section, base) {
  const { doc, view } = state;
  const related = h("section", { class: "related", hidden: true });
  let current = 0;
  let timer = null;
  const src = (page, width) => sitePath(`/api/v1${base}/pages/${page}?width=${width}`);
  const label = h("span");
  const img = h("img", { alt: "", decoding: "async" });
  const failed = h("p", { class: "meta", hidden: true }, "这一页的原图无法显示。");
  const open = h("button", { class: "page-open", onclick: () => zoom(current, doc, src), "aria-label": "放大查看原页" }, img);
  img.addEventListener("error", () => { open.hidden = true; failed.hidden = false; });
  img.addEventListener("load", () => { open.hidden = false; failed.hidden = true; });
  put(view.side, doc.has_page_images && h("section", { class: "page-view" },
    h("div", { class: "row" }, h("h2", {}, "原页"), label), open, failed), related);
  // 相关章节按节异步加载，未命中时不显示会打开空抽屉的按钮。
  view.sideButton.hidden = !doc.has_page_images;

  api(`${base}/sections/${encodeURIComponent(section.section_id)}/related?limit=5`).then((data) => {
    if (!ctx.current() || !data.items.length) return;
    related.hidden = false;
    view.sideButton.hidden = false;
    put(related, h("h2", {}, "相关章节"), h("ul", {}, data.items.map((r) => h("li", {},
      h("a", { href: readUrl(r.doc_id, r.section_id) }, heading(r.title)),
      h("span", { class: "meta" }, from(r, doc), r.page_start && `，${pages(r.page_start)}`),
      h("a", { class: "btn quiet beside", href: `/${query({ doc: doc.doc_id, section: section.section_id, doc2: r.doc_id, section2: r.section_id })}`, "aria-label": `和“${plain(r.title)}”并排读`, dataset: { tip: "并排读", side: "left" } }, icon("columns"))))));
  }).catch(() => { /* 相关章节是附加信息，失败时不打扰阅读 */ });

  ctx.onCleanup(() => clearTimeout(timer));
  return {
    show(page) {
      if (!page || page === current) return;
      current = page;
      label.textContent = `第 ${page} 页`;
      clearTimeout(timer);
      timer = setTimeout(() => { img.src = src(page, 640); img.alt = `${doc.title}第 ${page} 页`; }, 150);
    },
  };
}

function zoom(start, doc, src) {
  let page = start;
  const img = h("img");
  const label = h("span", { "aria-live": "polite" });
  const prev = h("button", { class: "btn", "aria-label": "上一页", onclick: () => move(-1) }, icon("back"), h("span", {}, "上一页"));
  const next = h("button", { class: "btn forward", "aria-label": "下一页", onclick: () => move(1) }, h("span", {}, "下一页"), icon("back"));
  const image = h("button", { class: "zoom-image", "aria-label": "按原图大小查看", "aria-pressed": "false", title: "点按切换原图大小" }, img);
  const viewport = h("div", { class: "zoom-page", tabindex: "0" }, image);
  image.addEventListener("click", (event) => {
    // 放大前后保留点按处在视口内的位置，键盘激活则以可见区域中心为准。
    const bounds = img.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    const area = viewport.getBoundingClientRect();
    const x = event.detail ? event.clientX : area.left + area.width / 2;
    const y = event.detail ? event.clientY : area.top + Math.min(area.height, bounds.height) / 2;
    image.setAttribute("aria-pressed", String(image.getAttribute("aria-pressed") !== "true"));
    const scaled = img.getBoundingClientRect();
    viewport.scrollLeft = (x - bounds.left) * scaled.width / bounds.width - (x - area.left);
    viewport.scrollTop = (y - bounds.top) * scaled.height / bounds.height - (y - area.top);
  });
  const el = h("dialog", { class: "zoom", "aria-label": "原页" },
    h("div", { class: "zoom-bar" }, prev, label, next, h("span", { class: "spacer" }),
      h("button", { class: "btn", onclick: () => el.close() }, "关闭")),
    viewport);
  const move = (step) => {
    page = Math.min(doc.pages, Math.max(1, page + step));
    img.src = src(page, 1600);
    viewport.scrollTo(0, 0);
    img.alt = `${doc.title}第 ${page} 页`;
    label.textContent = `第 ${page} / ${doc.pages} 页`;
    prev.disabled = page <= 1;
    next.disabled = page >= doc.pages;
  };
  el.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") move(-1);
    if (e.key === "ArrowRight") move(1);
    e.stopPropagation();
  });
  move(0);
  present(el, true);
}
