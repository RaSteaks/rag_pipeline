import { api, query } from "./api.js";
import { h, $, put, icon, num, ago, pages, purgeText, empty, pager } from "./dom.js";
import { layers, pile, tints } from "./glass.js";
import { store } from "./prefs.js";

export const readUrl = (doc, section, chunk) =>
  `/read/${encodeURIComponent(doc)}${query({ section, chunk })}`;

export function searchBox(ctx, value = "", folder = () => "") {
  const input = h("input", {
    type: "search", name: "q", value, "aria-label": "搜索知识库", placeholder: "输入问题或关键词", maxlength: "500", autocomplete: "off",
  });
  return h("form", { class: "big-search", role: "search", onsubmit: (e) => {
    e.preventDefault();
    if (input.value.trim()) ctx.go(`/${query({ q: input.value.trim(), folder: folder() })}`);
  } }, icon("search"), input, h("button", { class: "btn primary" }, "搜索"));
}

const deletedTag = (item) => (item.deleted || item.status === "deleted")
  && h("span", { class: "tag warn" }, `源文件已删除，${purgeText(item.purge_at)}`);

function docRow(doc, colour) {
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

/* 列表式首页。notice 用来说明为什么没有显示网状图 */
export async function home(ctx, notice) {
  document.title = "知识库";
  const data = await api("/library/home");
  if (!ctx.current()) return;
  const history = (store("kb.recent") || []).slice(0, 4);
  const hasDocs = data.totals.documents > 0;
  const colour = tints(data.folders);
  put(ctx.main, h("div", { class: "home" },
    h("section", { class: "hero" },
      h("h1", {}, "想查点什么？"),
      searchBox(ctx),
      hasDocs && h("div", { class: "hero-foot" },
        h("p", { class: "meta" }, `可以搜索 ${num(data.totals.documents)} 份文档里的 ${num(data.totals.sections)} 个章节`),
        !notice && h("button", { class: "btn", onclick: () => { store("kb.home", "graph"); ctx.go("/"); } }, icon("net"), "网状图")),
      notice && h("p", { class: "notice" }, notice),
      hasDocs && !data.index_ready && h("p", { class: "notice" }, "语义索引还没有建好，现在只按关键词搜索。")),
    !hasDocs && (data.folders.length
      ? empty("还没有文档", ctx.admin ? "上传一份文件，或者直接把文件放进已添加的文件夹。" : "文件夹里还没有可以阅读的文档。",
        ctx.admin && h("button", { class: "btn primary", onclick: () => ctx.upload() }, "上传文件"))
      : empty("还没有文档", "在管理页面添加一个文件夹，里面的文档会自动收录进来。",
        h("a", { class: "btn primary", href: "/manager/folders" }, "添加文件夹"))),
    history.length > 0 && h("section", {}, h("h2", {}, "继续阅读"),
      h("ul", { class: "continue" }, history.map((r, i) => h("li", {},
        h("a", { class: "cut", href: readUrl(r.doc, r.section) }, pile(i, 3), h("span", {}, h("strong", {}, r.heading), h("span", {}, r.title))))))),
    data.folders.length > 0 && h("section", {}, h("h2", {}, "文件夹"),
      h("ul", { class: "folders" }, data.folders.map((f) => h("li", {},
        h("a", { href: `/library${query({ folder: f.id })}` }, pile(colour.get(f.id), 3), h("strong", {}, f.name),
          f.added_today > 0 && h("span", { class: "tag" }, `今天 +${num(f.added_today)}`),
          h("span", { class: "count" }, `${num(f.documents)} 份`)))))),
    data.recent.length > 0 && h("section", {}, h("h2", {}, "最近更新"),
      h("ul", { class: "doc-list" }, data.recent.map((d) => docRow(d, colour))))));
  if (matchMedia("(hover: hover)").matches) $("input", ctx.main).focus();
}

function snippet(item) {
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

export async function results(ctx) {
  const q = ctx.params.get("q").trim();
  const folder = ctx.params.get("folder") || "";
  document.title = `${q} - 知识库`;
  const list = h("div", { class: "results-body", "aria-busy": "true" }, h("p", { class: "loading" }, "正在搜索"));
  const select = h("select", { "aria-label": "搜索范围", disabled: true, onchange: () => ctx.go(`/${query({ q, folder: select.value })}`) },
    h("option", { value: "" }, "全部文件夹"));
  const summary = h("p", { class: "meta", "aria-live": "polite" });
  put(ctx.main, h("div", { class: "results" },
    h("div", { class: "results-head" }, h("h1", {}, q), h("div", { class: "row" }, summary, select)), list));

  const abort = new AbortController();
  ctx.onCleanup(() => abort.abort());
  // 文件夹名单只用来筛选和上色，读不到也不影响结果
  const colours = api("/library/home", { signal: abort.signal }).then((data) => {
    select.append(...data.folders.map((f) => h("option", { value: f.id }, f.name)));
    select.value = folder;
    select.disabled = false;
    return tints(data.folders);
  }).catch(() => { select.hidden = true; });

  const data = await api("/search", { method: "POST", body: { query: q, top_k: 20, folder_id: folder || undefined }, signal: abort.signal });
  if (!ctx.current()) return;
  // 供阅读页在章节刻度上标出同一份文档的其他命中
  try { sessionStorage.setItem("kb.hits", JSON.stringify({ q, folder, items: data.items.map((i) => [i.doc_id, i.section_id, i.chunk_id]) })); } catch { /* 忽略 */ }
  list.removeAttribute("aria-busy");
  if (!data.items.length) {
    summary.textContent = "";
    put(list, data.notice && h("p", { class: "notice" }, data.notice),
      empty("没有找到相关内容", "换一种说法，或者减少关键词再试。", h("a", { class: "btn", href: "/library" }, "浏览全部文档")));
    return;
  }
  // 先显示命中项，文件夹数据返回后只替换图标，保留键盘焦点。
  const icons = data.items.map(() => pile(0));
  summary.textContent = `最相关的 ${num(data.count)} 个知识点`;
  put(list, data.notice && h("p", { class: "notice" }, data.notice),
    h("ol", { class: "hits" }, data.items.map((item, i) => h("li", { class: "hit-item cut" },
      icons[i],
      h("div", {},
        h("h2", {}, h("a", { href: readUrl(item.doc_id, item.section_id, item.chunk_id) }, item.title || item.doc_title)),
        snippet(item),
        h("div", { class: "meta" }, h("span", { class: "source" }, item.doc_title),
          item.path?.length > 1 && h("span", {}, item.path.slice(0, -1).join(" › ")),
          item.page_start && h("span", {}, pages(item.page_start)), deletedTag(item)))))));
  const colour = await colours;
  if (ctx.current() && colour) icons.forEach((icon, i) => icon.replaceWith(pile(colour.get(data.items[i].folder.id) ?? 0)));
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
  const [homeData, data] = await Promise.all([api("/library/home"), api(`/library/documents${query({ ...state, limit })}`)]);
  if (!ctx.current()) return;
  const folder = homeData.folders.find((f) => f.id === state.folder);
  const colour = tints(homeData.folders);
  const filter = h("input", { type: "search", name: "filter", value: state.q, placeholder: "按标题筛选", "aria-label": "按标题筛选" });
  const link = (id, glyph, name, count) => h("li", {}, h("a", {
    href: `/library${query({ folder: id, filter: state.q, sort: state.sort === "recent" ? "" : state.sort })}`, "aria-current": id === state.folder ? "page" : null,
  }, glyph, h("span", { class: "name" }, name), h("span", { class: "count" }, num(count))));
  put(ctx.main, h("div", { class: "library" },
    h("nav", { class: "rail", "aria-label": "文件夹" }, h("ul", {},
      link("", icon("list"), "全部文档", homeData.totals.documents),
      homeData.folders.map((f) => link(f.id, pile(colour.get(f.id), 3), f.name, f.documents)))),
    h("div", {},
      h("div", { class: "library-head" }, h("h1", {}, folder ? folder.name : "全部文档"),
        h("span", { class: "meta" }, state.q ? `找到 ${num(data.total)} 份` : `${num(data.total)} 份`)),
      h("form", { class: "filters", onsubmit: (e) => { e.preventDefault(); update({ q: filter.value.trim() }); } },
        h("select", { class: "rail-select", "aria-label": "文件夹", onchange: (e) => update({ folder: e.target.value }) },
          h("option", { value: "" }, "全部文件夹"),
          homeData.folders.map((f) => h("option", { value: f.id, selected: f.id === state.folder }, f.name))),
        filter,
        h("select", { "aria-label": "排序", onchange: (e) => update({ sort: e.target.value }) },
          h("option", { value: "recent", selected: state.sort === "recent" }, "最近更新在前"),
          h("option", { value: "title", selected: state.sort === "title" }, "按标题排序"))),
      data.items.length ? h("ul", { class: "doc-list" }, data.items.map((d) => docRow(d, colour)))
        : empty("没有符合条件的文档", state.q ? "换个标题关键词试试。" : "这里还没有文档。"),
      pager({ total: data.total, limit, offset: state.offset, go: (offset) => { scrollTo(0, 0); update({ offset }); } }))));
}
