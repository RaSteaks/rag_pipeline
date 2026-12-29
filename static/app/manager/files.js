import { api, isOffline, query } from "../api.js";
import { h, put, num, ago, purgeText, empty, pager, toast } from "../dom.js";
import { heading, action, post, confirm, renameBook, table, cell, jobActive, jobStatus } from "./common.js";

const STATUS = {
  queued: "排队中", parsing: "正在解析", chunking: "正在切片", embedding: "正在生成向量", ready: "可以搜索", failed: "失败", deleted: "源文件已删除",
};

export default async function files(ctx) {
  const limit = 50;
  const get = (k) => ctx.params.get(k) || "";
  const retrying = new Set();
  if (get("book")) return bookFiles(ctx, get("book"), retrying);
  const state = { folder: get("folder"), status: get("status"), q: get("q"), offset: Number(get("offset")) || 0 };
  const update = (c) => ctx.go(`/manager/files${query({ ...state, offset: 0, ...c, ...(c.offset ? {} : { offset: "" }) })}`);
  const search = h("input", { type: "search", value: state.q, placeholder: "按文件名筛选", "aria-label": "按文件名筛选" });
  const folderSelect = h("select", { "aria-label": "文件夹", onchange: (e) => update({ folder: e.target.value }) }, h("option", { value: "" }, "全部文件夹"));
  const count = h("span", { class: "meta" });
  const box = h("div");
  put(ctx.main, heading("文件"),
    h("form", { class: "filters", onsubmit: (e) => { e.preventDefault(); update({ q: search.value.trim() }); } }, folderSelect,
      h("select", { "aria-label": "状态", onchange: (e) => update({ status: e.target.value }) }, h("option", { value: "" }, "全部状态"),
        Object.entries(STATUS).map(([v, t]) => h("option", { value: v, selected: v === state.status }, t))), search, count), box);
  const { items: folders } = await ctx.get("/manager/folders?limit=500");
  folderSelect.append(...folders.map((f) => h("option", { value: f.id, selected: f.id === state.folder }, f.books.find((b) => b.whole_folder)?.title || f.name)));

  async function refresh() {
    const data = await ctx.get(`/manager/files${query({ ...state, limit })}`);
    if (!ctx.currentPage(data.total, limit)) return;
    count.textContent = data.items.some((f) => f.kind === "book") ? `${num(data.total)} 项` : `${num(data.total)} 份`;
    if (!data.items.length) { put(box, empty("没有符合条件的文件")); return; }
    put(box, table(COLUMNS, data.items.map((f) => (f.kind === "book" ? bookRow(f, refresh) : fileRow(ctx, f, refresh, retrying))), "文件列表"),
    pager({ total: data.total, limit, offset: state.offset, go: (offset) => update({ offset }) }));
  }
  await ctx.poll(refresh, 4000);
}

const COLUMNS = ["文件", "状态", "内容", "更新", "操作"];

/* 一本书合成一行，点进去才看到各章 */
function bookRow(b, refresh) {
  const href = `/manager/files${query({ book: b.book_id })}`;
  return h("tr", {},
    cell("文件", h("a", { href }, b.title), h("span", { class: "hint path" }, [b.folder.name, b.relative_path].filter(Boolean).join(" / "))),
    cell("状态", h("span", { class: `tag${b.status === "failed" ? " bad" : b.status === "ready" ? " good" : ""}` }, b.status === "processing" ? "正在处理" : STATUS[b.status]),
      b.failed > 0 && h("a", { class: "hint error", href }, `${num(b.failed)} 章失败`)),
    cell("内容", h("span", { class: "nowrap" }, `${num(b.chapters)} 章 `), h("span", { class: "nowrap" }, `${num(b.chunks)} 片`)),
    cell("更新", h("span", { class: "nowrap" }, ago(b.updated_at))),
    cell("操作", bookActions(b, refresh)));
}

const bookActions = (b, refresh) => h("div", { class: "actions" },
  action("改书名", async () => { if (!await renameBook(b)) return null; await refresh(); return true; }, { success: "书名已保存" }),
  action("重新解析", async () => { await post(`/books/${encodeURIComponent(b.book_id)}/reparse`); await refresh(); }, { success: "整本书已重新加入处理队列" }));

/* 一本书的全部文件，按目录顺序 */
async function bookFiles(ctx, id, retrying) {
  const top = h("div");
  const box = h("div");
  put(ctx.main, top, box);
  let shown = "";
  async function refresh() {
    const [book, data] = await Promise.all([ctx.get(`/library/books/${encodeURIComponent(id)}`), ctx.get(`/manager/files${query({ book: id, limit: 500 })}`)]);
    if (!ctx.current()) return;
    if (shown !== book.title) { // 标题里有按钮，内容没变时不重画，免得打断操作
      shown = book.title;
      put(top, heading(book.title, ...bookActions(book, refresh).childNodes),
        h("p", { class: "lead" }, h("a", { href: "/manager/files" }, "全部文件"), `，${book.source ? `章节顺序来自 ${book.source}` : "章节按文件名排列"}`));
    }
    put(box, table(COLUMNS, data.items.map((f) => fileRow(ctx, f, refresh, retrying, false)), `“${book.title}”的文件`));
  }
  await ctx.poll(refresh, 4000);
}

/* 单个文件。of 为真时注明它属于哪本书 */
function fileRow(ctx, f, refresh, retrying, of = true) {
  async function retry() {
    if (retrying.has(f.doc_id)) return;
    // 代理响应可能慢于列表刷新。按钮重建后也要挡住同一文件的重复提交。
    retrying.add(f.doc_id);
    let job;
    try {
      job = await post(`/files/${f.doc_id}/retry`);
      if (!job.job_id) throw new Error("未收到重试任务编号，请检查反向代理是否正确转发了 API 请求。");
    } catch (e) {
      retrying.delete(f.doc_id);
      throw e;
    }
    if (!ctx.current()) return;
    // 扫描件可能在列表第一次刷新前就再次失败，按任务结果区分入队和处理成功。
    let waiting = false;
    let failures = 0;
    let delay = 2500;
    await ctx.poll(async (stop) => {
      let result;
      try {
        result = await jobStatus(ctx, job.job_id);
        delay = result.state === "queued" ? 10000 : 2500;
        failures = 0;
      } catch (e) {
        if (!ctx.current() || e.name === "AbortError") return;
        // 任务已提交，只重查状态。单个任务接口一直被代理拦截时不要无限轮询。
        if (isOffline(e) && ++failures < 3) throw e;
        stop();
        retrying.delete(f.doc_id);
        toast(`“${f.title}”已提交重试，暂时无法读取结果，请到任务列表确认。`, "error");
        return;
      }
      if (!ctx.current()) return;
      if (jobActive(result)) {
        if (waiting) return;
        waiting = true;
        toast(`“${f.title}”已加入重试队列`);
      } else {
        stop();
        retrying.delete(f.doc_id);
        if (result.state === "succeeded") toast(`“${f.title}”重试成功`);
        else if (result.state === "cancelled") toast(`“${f.title}”已取消重试`);
        else if (result.state === "failed") toast(`“${f.title}”重试失败。${result.error}`, "error");
        else toast("未能读取重试结果，请查看任务列表。", "error");
      }
      await refresh();
    }, () => delay, { optional: true });
  }
  return h("tr", {},
    cell("文件", ["ready", "deleted"].includes(f.status) ? h("a", { href: `/read/${encodeURIComponent(f.doc_id)}` }, f.title) : h("strong", {}, f.title),
      of && f.book && h("a", { class: "hint", href: `/manager/files${query({ book: f.book.book_id })}` }, f.book.title),
      h("span", { class: "hint path" }, `${f.folder.name} / ${f.relative_path}`)),
    cell("状态", h("span", { class: `tag${f.status === "failed" ? " bad" : f.status === "deleted" ? " warn" : f.status === "ready" ? " good" : ""}` }, STATUS[f.status]),
      f.status === "deleted" && h("span", { class: "hint" }, purgeText(f.purge_at)), f.error && h("span", { class: f.status === "failed" ? "hint error" : "hint" }, f.error)),
    cell("内容", f.pages && h("span", { class: "nowrap" }, `${num(f.pages)} 页 `), h("span", { class: "nowrap" }, `${num(f.chunks)} 片`), f.engine && h("span", { class: "hint" }, f.engine)),
    cell("更新", h("span", { class: "nowrap" }, ago(f.updated_at))),
    cell("操作", h("div", { class: "actions" },
      f.status === "failed" && action("重试", retry),
      f.status === "ready" && action("重新解析", async () => { await post(`/files/${f.doc_id}/reparse`); await refresh(); }, { success: "已重新加入处理队列" }),
      f.status === "deleted" && action("立即清理", async () => {
        const ok = await confirm(`清理“${f.title}”？`, "它的内容会立即从知识库中移除，无法恢复。", "清理", () => api(`/manager/files/${f.doc_id}`, { method: "DELETE" }));
        if (ok) await refresh();
      }))));
}
