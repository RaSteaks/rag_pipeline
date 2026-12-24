import { api, query } from "./api.js";
import { h, $, put, icon, num, pages, purgeText, empty, toast } from "./dom.js";
import { css as tintOf } from "./glass.js";
import { renderMarkdown } from "./markdown.js";
import { store } from "./prefs.js";
import { readUrl } from "./browse.js";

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
    const saved = JSON.parse(sessionStorage.getItem("kb.hits") || "null");
    if (!saved) return null;
    return { q: saved.q, folder: saved.folder, sections: new Map(saved.items.filter((i) => i[0] === docId).map((i) => [i[1], i[2]])) };
  } catch { return null; }
}

export function remember(doc, section) {
  const list = (store("kb.recent") || []).filter((r) => r.doc !== doc.doc_id);
  list.unshift({ doc: doc.doc_id, section: section.section_id, title: doc.title, heading: section.title });
  store("kb.recent", list.slice(0, 8));
}

let cached = null;

export async function read(ctx, docId) {
  if (!cached || cached.doc.doc_id !== docId || !ctx.main.contains(cached.view.root)) {
    cached?.dispose?.();
    cached = null;
    put(ctx.main, h("p", { class: "loading" }, "正在打开文档"));
    const doc = await api(`/library/documents/${encodeURIComponent(docId)}`);
    if (!ctx.current()) return;
    const tree = buildTree(doc.outline);
    cached = { doc, tree, open: new Set(), view: null, url: (id) => readUrl(doc.doc_id, id) };
    cached.view = layout(ctx, cached);
    put(ctx.main, cached.view.root);
  }
  const { doc, tree, view } = cached;
  if (!doc.outline.length) {
    put(view.article, empty(doc.status === "failed" ? "这份文档没有解析成功" : "正文还没有准备好",
      doc.status === "failed" ? "可以在管理页面的“文件”里查看原因并重试。" : "文档正在处理，稍后刷新即可阅读。"));
    document.title = `${doc.title} - 知识库`;
    return;
  }
  const wanted = ctx.params.get("section");
  const node = tree.nodes.get(wanted) || tree.nodes.get(doc.outline[0].section_id);
  if (wanted && node.section_id !== wanted) toast("这个章节已随文档更新而变化，已打开文档开头。");
  await showSection(ctx, cached, node, ctx.params.get("chunk"));
}

function layout(ctx, state) {
  const { doc, tree } = state;
  const hits = savedHits(doc.doc_id);
  state.hits = hits;
  const toc = h("nav", { class: "toc", id: "toc", "aria-label": "目录" });
  const article = h("article", { class: "article" });
  const side = h("aside", { class: "side", id: "side", "aria-label": "原页和相关内容" });
  const edge = foreEdge(tree, hits, doc);
  const root = h("div", { class: "read-layout" }, edge.el, toc, h("div", { class: "column" },
    h("div", { class: "doc-head" },
      hits?.sections.size > 0 && h("a", { class: "back", href: `/${query({ q: hits.q, folder: hits.folder })}` }, `返回“${hits.q}”的搜索结果`),
      h("p", { class: "doc-title" }, doc.title),
      h("div", { class: "meta" },
        h("a", { href: `/library${query({ folder: doc.folder.id })}` }, doc.folder.name),
        doc.pages && h("span", {}, `${num(doc.pages)} 页`),
        doc.has_original && h("a", { href: `/api/v1/library/documents/${encodeURIComponent(doc.doc_id)}/original`, download: "" }, "下载原文件")),
      h("div", { class: "mobile-tools" },
        h("button", { class: "btn", onclick: () => drawer("目录", toc) }, icon("list"), "目录"),
        h("button", { class: "btn", onclick: () => drawer("原页和相关内容", side) }, icon("page"), "原页")),
      doc.status === "deleted" && h("p", { class: "notice warn" },
        `源文件已被删除。这份内容仍可阅读和搜索，${purgeText(doc.purge_at)}。`)),
    article), side);
  renderToc(state, toc);

  const onKey = (event) => {
    if (!document.contains(root) || event.target.closest("input, textarea, select, dialog, .table-scroll")) return;
    if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
    const link = { ArrowLeft: ".turn .prev", ArrowRight: ".turn .next" }[event.key];
    const target = link && $(link, article);
    if (target) { event.preventDefault(); target.click(); }
  };
  document.addEventListener("keydown", onKey);
  state.dispose = () => document.removeEventListener("keydown", onKey);
  return { root, toc, article, side, edge };
}

// 窄屏时把侧栏内容借到抽屉里，关闭后放回原处
export function drawer(title, content) {
  const home = document.createComment("");
  content.replaceWith(home);
  const el = h("dialog", { class: "drawer", "aria-label": title },
    h("div", { class: "drawer-head" }, h("strong", {}, title),
      h("button", { class: "btn quiet", "aria-label": "关闭", onclick: () => el.close() }, icon("close"))), content);
  el.addEventListener("close", () => { home.replaceWith(content); el.remove(); });
  el.addEventListener("click", (e) => { if (e.target === el || e.target.closest("a")) el.close(); });
  document.body.append(el);
  el.showModal();
  $("[aria-current]", el)?.scrollIntoView({ block: "center" });
}

// 目录树。阅读页、首页的目录预览和弹出的正文共用；bars 为真时附上各章长度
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
          class: "toggle", "aria-expanded": String(open), "aria-label": `${open ? "收起" : "展开"}${node.title}`,
          onclick: () => {
            open ? state.open.delete(node.section_id) : state.open.add(node.section_id);
            renderToc(state, box);
            $(`[data-section="${CSS.escape(node.section_id)}"]`, box)?.focus();
          },
          "data-section": node.section_id,
        }) : h("span", { class: "toggle-space" }),
        h("a", { href: state.url(node.section_id), "aria-current": state.current === node.section_id ? "true" : null,
          class: node.synthetic ? "synthetic" : null }, node.title),
        hits?.sections.has(node.section_id) && h("span", { class: "hit-dot", title: "搜索命中" }),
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
    const a = h("a", { class: "leaf", href: readUrl(doc.doc_id, node.section_id), title: [node.title, pages(node.page_start)].filter(Boolean).join("，"), "aria-label": node.title });
    a.style.top = pct(at(node));
    a.style.height = `max(4px, calc(${pct((next ? at(next) : total) - at(node))} - 2px))`;
    a.style.setProperty("--tint", tintOf(0, i / Math.max(1, tops.length - 1)));
    leaves.set(node.section_id, a);
    el.append(a);
  }
  for (const [section, chunk] of hits?.sections || []) {
    const node = tree.nodes.get(section);
    if (!node) continue;
    const a = h("a", { class: "edge-hit", href: readUrl(doc.doc_id, section, chunk), title: `命中：${node.title}`, "aria-label": `搜索命中：${node.title}` });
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

// 阅读页和首页弹出的正文共用。url 决定章节之间的链接指向哪里
export function sectionContent(doc, node, section, chunkId, url) {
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
    const el = h("div", { class: `block ${block.type}`, dataset: { page: block.page || page || "" } }, renderMarkdown(block.markdown));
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
  const turn = (target, cls, label) => target && h("a", { class: cls, href: url(target.section_id) },
    h("span", {}, label), h("strong", {}, target.title));
  const content = [
    section.path.length > 1 && h("p", { class: "crumbs" }, section.path.slice(0, -1).join(" › ")),
    h("h1", { class: section.synthetic ? "synthetic" : null, tabindex: "-1" }, section.title),
    body,
    node.children.length > 0 && h("section", { class: "children" }, h("h2", {}, "本节包含"),
      h("ul", {}, node.children.map((c) => h("li", {}, h("a", { href: url(c.section_id) }, c.title),
        c.page_start && h("span", { class: "meta" }, pages(c.page_start)))))),
    !blocks.length && !node.children.length && h("p", { class: "meta" }, "这一节只有标题，没有正文。"),
    h("nav", { class: "turn", "aria-label": "翻到相邻章节" },
      turn(section.prev, "prev", "上一节"), turn(section.next, "next", "下一节")),
  ];
  return { content, firstHit };
}

async function showSection(ctx, state, node, chunkId) {
  const { doc, tree, view } = state;
  ctx.onCleanup(() => { if (!document.contains(view.root) || !location.pathname.startsWith("/read/")) { state.dispose(); cached = null; } });
  state.current = node.section_id;
  for (let p = tree.nodes.get(node.parent_id); p; p = tree.nodes.get(p.parent_id)) state.open.add(p.section_id);
  if (node.children.length) state.open.add(node.section_id);
  renderToc(state, view.toc);
  $("[aria-current]", view.toc)?.scrollIntoView({ block: "nearest" });
  view.edge.move(node);
  view.article.setAttribute("aria-busy", "true");

  const base = `/library/documents/${encodeURIComponent(doc.doc_id)}`;
  const section = await api(`${base}/sections/${encodeURIComponent(node.section_id)}`);
  if (!ctx.current()) return;
  document.title = `${section.title} - ${doc.title}`;
  remember(doc, section);

  const { content, firstHit } = sectionContent(doc, node, section, chunkId, (id) => readUrl(doc.doc_id, id));
  put(view.article, content);
  view.article.removeAttribute("aria-busy");

  const preview = sidePanel(ctx, state, section, base);
  if (firstHit) firstHit.scrollIntoView({ block: "center" });
  else scrollTo(0, 0);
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

function sidePanel(ctx, state, section, base) {
  const { doc, view } = state;
  const related = h("section", { class: "related", hidden: true });
  let current = 0;
  let timer = null;
  const src = (page, width) => `/api/v1${base}/pages/${page}?width=${width}`;
  const label = h("span");
  const img = h("img", { alt: "", decoding: "async" });
  const failed = h("p", { class: "meta", hidden: true }, "这一页的原图无法显示。");
  const open = h("button", { class: "page-open", onclick: () => zoom(current, doc, src), "aria-label": "放大查看原页" }, img);
  img.addEventListener("error", () => { open.hidden = true; failed.hidden = false; });
  img.addEventListener("load", () => { open.hidden = false; failed.hidden = true; });
  put(view.side, doc.has_page_images && h("section", { class: "page-view" },
    h("div", { class: "row" }, h("h2", {}, "原页"), label), open, failed), related);

  api(`${base}/sections/${encodeURIComponent(section.section_id)}/related?limit=5`).then((data) => {
    if (!ctx.current() || !data.items.length) return;
    related.hidden = false;
    put(related, h("h2", {}, "相关章节"), h("ul", {}, data.items.map((r) => h("li", {},
      h("a", { href: readUrl(r.doc_id, r.section_id) }, r.title),
      h("span", { class: "meta" }, r.doc_id === doc.doc_id ? "本文档" : r.doc_title, r.page_start && `，${pages(r.page_start)}`)))));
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
  const prev = h("button", { class: "btn", onclick: () => move(-1) }, "上一页");
  const next = h("button", { class: "btn", onclick: () => move(1) }, "下一页");
  const el = h("dialog", { class: "zoom", "aria-label": "原页" },
    h("div", { class: "zoom-bar" }, prev, label, next, h("span", { class: "spacer" }),
      h("button", { class: "btn", onclick: () => el.close() }, "关闭")),
    h("div", { class: "zoom-page", tabindex: "0" }, img));
  const move = (step) => {
    page = Math.min(doc.pages, Math.max(1, page + step));
    img.src = src(page, 1600);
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
  el.addEventListener("close", () => el.remove());
  move(0);
  document.body.append(el);
  el.showModal();
}
