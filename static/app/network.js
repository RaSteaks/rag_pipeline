import { api, query } from "./api.js";
import { h, $, put, icon, num, pages, purgeText, empty, toast } from "./dom.js";
import { store } from "./prefs.js";
import { createGraph } from "./graph.js";
import { home, readUrl, searchBox } from "./browse.js";
import { buildTree, chapters, drawer, remember, renderToc, sectionContent } from "./read.js";

const homeUrl = (folder, doc, section) => `/${query({ folder, doc, section })}`;
let mounted = null;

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

/* 首页：默认是网状图，也可以换成列表。范围和正在读的文档都写在地址里，可以后退和分享 */
export async function network(ctx) {
  const at = Object.fromEntries(["folder", "doc", "section"].map((k) => [k, ctx.params.get(k)]));
  if (store("kb.home") === "list" && !at.doc && !at.folder) { leave(); return home(ctx); }
  ctx.onCleanup(() => { if (location.pathname !== "/" || new URLSearchParams(location.search).get("q")) leave(); });
  if (!mounted || !ctx.main.contains(mounted.root)) {
    leave();
    document.title = "知识库";
    put(ctx.main, h("p", { class: "loading" }, "正在打开知识库"));
    const [summary, data] = await Promise.all([api("/library/home"), api("/library/graph")]);
    if (!ctx.current()) return;
    if (!data.documents.length) return home(ctx);
    mounted = mount(ctx, summary, data);
  }
  await mounted.show(ctx, at);
}

function mount(ctx, summary, first) {
  let data = first;
  let at = {};
  const canvas = h("canvas", { tabindex: "0", role: "application", "aria-label": "知识网状图。用方向键选择文档，按回车打开，按 Tab 进入目录预览。也可以切换到列表。" });
  const where = h("p", { class: "meta" });
  const head = h("div", { class: "net-head" }, h("h1", { class: "sr" }, "知识库"),
    searchBox(ctx, "", () => at.folder), where,
    !summary.index_ready && h("p", { class: "notice" }, "语义索引还没有建好，现在只按关键词搜索，图中也没有相近关系。"));
  const tools = h("div", { class: "net-tools" },
    h("button", { class: "btn", "aria-label": "放大", title: "放大", onclick: () => graph.zoom(1.4) }, icon("plus")),
    h("button", { class: "btn", "aria-label": "缩小", title: "缩小", onclick: () => graph.zoom(1 / 1.4) }, icon("minus")),
    h("button", { class: "btn", onclick: () => graph.fit() }, "全部显示"),
    h("button", { class: "btn", onclick: () => { store("kb.home", "list"); ctx.go("/"); } }, icon("list"), "列表"));
  const legend = h("p", { class: "net-legend meta" }, "文档外圈的每一段是一章，弧线连接内容相近的文档");
  const dropHint = h("p", { class: "net-drop", role: "status", hidden: true });
  const up = () => ctx.go(homeUrl(at.folder), { replace: true });
  const sheet = createSheet({ close: up, url: (doc, section) => homeUrl(at.folder, doc, section), part: (i) => graph.part(i) });
  const peek = createPeek({ url: (doc, section) => homeUrl(at.folder, doc, section), blur: () => graph.blur(), back: () => canvas.focus({ preventScroll: true }) });
  const root = h("div", { class: "net" }, canvas, peek.el, head, legend, tools, dropHint, sheet.el);
  put(ctx.main, root);

  const graph = createGraph(canvas, data, {
    open: (doc) => { peek.hide(); ctx.go(homeUrl(at.folder, doc)); },
    enter: (folder) => { peek.hide(); ctx.go(homeUrl(folder)); },
    hover: (node, place) => { if (node && !sheet.isOpen()) peek.over(node, place); else peek.away(); },
    choose: (nodes, place) => peek.choose(nodes, place),
    pan: () => peek.hide(),
    leave: (e) => { if (!peek.el.contains(e.relatedTarget)) { peek.away(); graph.blur(); } },
  }, () => (sheet.isOpen()
    // 节点要避开搜索框、按钮和弹出的正文
    ? { top: 12, right: 0, bottom: sheet.el.offsetHeight, left: 0 }
    : { top: head.offsetHeight + 28, right: 16, bottom: tools.offsetHeight + 28, left: 16 }));

  function describe() {
    const folder = data.folders.find((f) => f.id === at.folder);
    const last = !folder && (store("kb.recent") || []).find((r) => data.documents.some((d) => d.doc_id === r.doc));
    $("input", head).placeholder = folder ? `在“${folder.name}”里搜索` : "输入问题或关键词";
    put(where, folder
      ? [h("span", {}, `${folder.name}，${num(folder.documents)} 份文档`), h("a", { href: "/" }, "返回整个知识库")]
      : [h("span", {}, `${num(data.total)} 份文档，${num(data.folders.length)} 个文件夹`),
        data.total > data.documents.length && h("span", {}, `图中是最近更新的 ${num(data.documents.length)} 份`),
        last && h("span", {}, "继续阅读：", h("a", { href: homeUrl(null, last.doc, last.section) }, last.heading))]);
  }

  /* 有文档在处理，或相近关系还没读完时，定时刷新 */
  const waiting = new Set(); // 本次上传、还没处理完的文档
  let timer = null;
  let gone = false;
  const watch = () => {
    clearTimeout(timer);
    if (!gone && (!data.links_complete || waiting.size || data.documents.some((d) => d.status === "processing"))) timer = setTimeout(refresh, 2500);
  };
  async function refresh() {
    try {
      const next = await api("/library/graph");
      if (gone) return;
      const same = JSON.stringify([next.documents, next.folders]) === JSON.stringify([data.documents, data.folders]);
      data = next;
      if (same) graph.links(next.links); else { graph.load(next); describe(); }
      for (const d of next.documents) {
        if (!waiting.has(d.doc_id) || d.status === "processing") continue;
        waiting.delete(d.doc_id);
        peek.forget(d.doc_id);
        if (d.status === "failed") toast(`“${d.title}”没有处理成功，可以在管理页面的“文件”里查看原因。`, "error");
        else { toast(`“${d.title}”可以阅读了`); if (!waiting.size && !sheet.isOpen()) graph.visit(d.doc_id); }
      }
    } catch { /* 服务暂时没有响应，下次再取 */ }
    watch();
  }
  watch();

  /* 拖入文件：放在哪个文件夹上，就默认保存到哪个文件夹 */
  const point = (e) => { const box = canvas.getBoundingClientRect(); return [e.clientX - box.left, e.clientY - box.top]; };
  const hasFiles = (e) => ctx.admin && e.dataTransfer?.types.includes("Files");
  const target = (e) => (sheet.isOpen() ? null : graph.dropAt(...point(e))) || data.folders.find((f) => f.id === at.folder);
  const endDrop = () => { graph.dropAt(); dropHint.hidden = true; };
  root.addEventListener("dragover", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    peek.hide();
    const folder = target(e);
    const text = folder ? `松开后上传到“${folder.name}”` : "松开后再选择文件夹";
    if (dropHint.textContent !== text) dropHint.textContent = text;
    dropHint.hidden = false;
  });
  root.addEventListener("dragleave", (e) => { if (!root.contains(e.relatedTarget)) endDrop(); });
  root.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    const folder = target(e);
    endDrop();
    ctx.upload([...e.dataTransfer.files], folder?.id || null);
  });

  const onKey = (e) => {
    if (e.key !== "Escape" || document.querySelector("dialog[open]")) return;
    if (peek.isOpen()) peek.hide(true);
    else if (sheet.isOpen()) up();
    else if (at.folder) ctx.go("/");
    else return;
    e.preventDefault();
  };
  document.addEventListener("keydown", onKey);

  return {
    root,
    added(saved) { for (const s of saved) waiting.add(s.doc_id); refresh(); },
    async show(now, next) {
      at = { ...next, folder: data.folders.some((f) => f.id === next.folder) ? next.folder : null };
      peek.hide();
      describe();
      const opening = !sheet.isOpen();
      if (at.doc) sheet.show();
      else if (!opening) { sheet.hide(); canvas.focus({ preventScroll: true }); }
      root.classList.toggle("reading", !!at.doc);
      graph.scope(at.folder, at.doc);
      if (at.doc) await sheet.load(now, at.doc, at.section, opening);
      else document.title = "知识库";
    },
    dispose() { gone = true; clearTimeout(timer); peek.hide(); document.removeEventListener("keydown", onKey); graph.dispose(); },
  };
}

/* 指着节点时出现的卡片：文档显示目录，几份文档挤在一起时列出名称 */
function createPeek({ url, blur, back }) {
  const el = h("div", { class: "peek", hidden: true });
  const outlines = new Map();
  let timer = null;
  let turn = 0;
  let shown = null;

  function place(at) {
    const box = el.parentElement.getBoundingClientRect();
    const gap = at.r + 8;
    const label = shown?.kind === "doc" ? 20 : 0; // 节点下方是它的名称
    const below = box.height - at.y - gap - label - 8;
    const above = at.y - gap - 8;
    el.style.maxHeight = "";
    const height = el.offsetHeight;
    const under = height <= below || below >= above;
    el.style.maxHeight = `${Math.max(120, under ? below : above)}px`;
    el.style.left = `${Math.min(box.width - el.offsetWidth - 8, Math.max(8, at.x - el.offsetWidth / 2))}px`;
    el.style.top = `${under ? at.y + gap + label : at.y - gap - el.offsetHeight}px`;
  }
  function hide(refocus) {
    clearTimeout(timer);
    turn += 1;
    if (refocus === true && el.contains(document.activeElement)) back();
    el.hidden = true;
    shown = null;
  }
  const away = () => { clearTimeout(timer); timer = setTimeout(() => { if (!el.matches(":hover, :focus-within")) hide(); }, 220); };

  async function show(node, at) {
    const mine = (turn += 1);
    shown = node;
    const title = h("strong", {}, node.label);
    if (node.kind !== "doc") {
      put(el, title, h("span", { class: "meta" }, `${num(node.count)} 份文档`));
      el.hidden = false;
      place(at);
      return;
    }
    const { doc } = node;
    const facts = [node.folder.label, doc.pages ? `${num(doc.pages)} 页` : (doc.format || "").toUpperCase(),
      { processing: "正在处理", failed: "处理失败", deleted: `源文件已删除，${purgeText(doc.purge_at)}` }[doc.status]].filter(Boolean);
    const toc = h("nav", { class: "toc peek-toc", "aria-label": `“${doc.title}”的目录` });
    put(el, title, h("span", { class: "meta" }, facts.map((t) => h("span", {}, t))), toc);
    try {
      if (!outlines.has(doc.doc_id)) outlines.set(doc.doc_id, (await api(`/library/documents/${encodeURIComponent(doc.doc_id)}`)).outline);
    } catch { outlines.delete(doc.doc_id); }
    if (mine !== turn) return;
    const tree = buildTree(outlines.get(doc.doc_id) || []);
    if (tree.nodes.size > 1) renderToc({ tree, roots: chapters(tree), open: new Set(), bars: true, url: (id) => url(doc.doc_id, id) }, toc);
    else toc.remove();
    if (!tree.nodes.size) outlines.delete(doc.doc_id);
    el.hidden = false;
    place(at);
  }

  el.addEventListener("pointerenter", () => clearTimeout(timer));
  el.addEventListener("pointerleave", () => { away(); blur(); });
  el.addEventListener("focusout", (e) => { if (!el.contains(e.relatedTarget) && e.relatedTarget) away(); });
  return {
    el, hide, away,
    isOpen: () => !el.hidden,
    forget: (doc) => outlines.delete(doc),
    over(node, at) {
      clearTimeout(timer);
      if (node === shown && !el.hidden) return;
      timer = setTimeout(() => show(node, at), 250);
    },
    choose(nodes, at) {
      hide();
      put(el, h("strong", {}, "打开哪一份？"), h("ul", { class: "peek-list" },
        nodes.map((n) => h("li", {}, h("a", { href: url(n.id) }, n.label)))));
      el.hidden = false;
      place(at);
    },
  };
}

/* 从下方弹出的正文 */
function createSheet({ close, url, part }) {
  const title = h("p", { class: "doc-title" });
  const meta = h("div", { class: "meta" });
  const toc = h("nav", { class: "toc", "aria-label": "目录" });
  const outline = h("button", { class: "btn to-outline", onclick: () => drawer("目录", toc) }, icon("list"), "目录");
  const full = h("a", { class: "btn" }, icon("page"), "完整阅读");
  const article = h("article", { class: "article" });
  const related = h("section", { class: "related", hidden: true });
  const body = h("div", { class: "sheet-body", tabindex: "-1" }, h("div", { class: "sheet-column" }, article, related));
  const side = h("div", { class: "sheet-side" }, toc);
  const grip = h("div", { class: "sheet-head" }, h("span", { class: "grip", "aria-hidden": "true" }),
    h("div", { class: "sheet-title" }, title, meta),
    h("div", { class: "sheet-actions" }, outline, full,
      h("button", { class: "btn quiet", "aria-label": "关闭正文", title: "关闭", onclick: close }, icon("close"))));
  const el = h("section", { class: "sheet", role: "dialog", "aria-label": "正文", inert: true }, grip, h("div", { class: "sheet-main" }, side, body));
  let shown = false;
  let cached = null;

  // 向下拖动标题栏可以收起
  let from = null;
  grip.addEventListener("pointerdown", (e) => {
    if (e.button || e.target.closest("a, button")) return;
    from = e.clientY;
    grip.setPointerCapture(e.pointerId);
    el.classList.add("dragging");
  });
  grip.addEventListener("pointermove", (e) => { if (from !== null) el.style.translate = `0 ${Math.max(0, e.clientY - from)}px`; });
  const drop = (e) => {
    if (from === null) return;
    const far = e.type === "pointerup" && e.clientY - from > 110;
    from = null;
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
    show() { shown = true; el.inert = false; el.classList.add("open"); },
    hide() { shown = false; cached = null; el.inert = true; el.classList.remove("open"); }, // 文档可能已更新，下次打开重新读取
    async load(ctx, docId, sectionId, opening) {
      article.setAttribute("aria-busy", "true");
      if (cached?.doc.doc_id !== docId) {
        cached = null;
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
          cached = { doc, tree: buildTree(doc.outline), open: new Set(), url: (id) => url(docId, id) };
          put(title, doc.title);
          put(meta, [doc.folder.name, doc.pages && `${num(doc.pages)} 页`].filter(Boolean).map((t) => h("span", {}, t)),
            doc.status === "deleted" && h("span", { class: "tag warn" }, `源文件已删除，${purgeText(doc.purge_at)}`));
          side.hidden = outline.hidden = doc.outline.length < 2;
        }
        const { doc, tree } = cached;
        if (!doc.outline.length) {
          put(article, empty(doc.status === "failed" ? "这份文档没有解析成功" : "正文还没有准备好",
            doc.status === "failed" ? "可以在管理页面的“文件”里查看原因并重试。" : "文档正在处理，稍后再打开。"));
          cached = null; // 处理完成后重新读取
          return;
        }
        // 没有指定章节时，回到上次读到的地方
        const last = (store("kb.recent") || []).find((r) => r.doc === docId)?.section;
        const node = tree.nodes.get(sectionId) || tree.nodes.get(last) || tree.nodes.get(doc.outline[0].section_id);
        const line = [node, ...parents(tree, node)];
        part(chapters(tree).findIndex((c) => line.includes(c)));
        cached.current = node.section_id;
        for (const n of line) if (n.children.length) cached.open.add(n.section_id);
        renderToc(cached, toc);
        $("[aria-current]", toc)?.scrollIntoView({ block: "nearest" });
        const path = `${base}/sections/${encodeURIComponent(node.section_id)}`;
        const section = await api(path);
        if (!ctx.current()) return;
        document.title = `${section.title} - ${doc.title}`;
        remember(doc, section);
        full.href = readUrl(docId, node.section_id);
        full.hidden = false;
        put(article, sectionContent(doc, node, section, null, cached.url).content);
        related.hidden = true;
        body.scrollTop = 0;
        $("h1", article)?.focus({ preventScroll: true });
        api(`${path}/related?limit=5`).then((data) => {
          if (!ctx.current() || !data.items.length) return;
          related.hidden = false;
          put(related, h("h2", {}, "相关章节"), h("ul", {}, data.items.map((r) => h("li", {},
            h("a", { href: url(r.doc_id, r.section_id) }, r.title),
            h("span", { class: "meta" }, r.doc_id === docId ? "本文档" : r.doc_title, r.page_start && `，${pages(r.page_start)}`)))));
        }).catch(() => { /* 相关章节是附加信息，失败时不打扰阅读 */ });
      } catch (e) {
        if (e.name === "AbortError" || !ctx.current()) return;
        if (!cached) put(title, "没有打开");
        put(article, empty(e.status === 404 ? "找不到这份文档" : "内容没有加载出来",
          e.status === 404 ? "它可能已被清理，或者链接有误。" : e.message,
          e.status !== 404 && h("button", { class: "btn", onclick: () => ctx.go(location.pathname + location.search) }, "重试")));
        if (opening) body.focus({ preventScroll: true });
      } finally {
        if (ctx.current()) article.removeAttribute("aria-busy");
      }
    },
  };
}
