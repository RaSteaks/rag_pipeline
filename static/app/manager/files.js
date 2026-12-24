import { api, query } from "../api.js";
import { h, put, num, ago, purgeText, empty, pager } from "../dom.js";
import { heading, action, post, confirm, table, cell } from "./common.js";

const STATUS = {
  queued: "排队中", parsing: "正在解析", chunking: "正在切片", embedding: "正在生成向量", ready: "可以搜索", failed: "失败", deleted: "源文件已删除",
};

export default async function files(ctx) {
  const limit = 50;
  const get = (k) => ctx.params.get(k) || "";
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
  folderSelect.append(...folders.map((f) => h("option", { value: f.id, selected: f.id === state.folder }, f.name)));

  async function refresh() {
    const data = await ctx.get(`/manager/files${query({ ...state, limit })}`);
    if (!ctx.current()) return;
    count.textContent = `${num(data.total)} 份`;
    if (!data.items.length) { put(box, empty("没有符合条件的文件")); return; }
    put(box, table(["文件", "状态", "内容", "更新", "操作"], data.items.map((f) => h("tr", {},
      cell("文件", ["ready", "deleted"].includes(f.status) ? h("a", { href: `/read/${encodeURIComponent(f.doc_id)}` }, f.title) : h("strong", {}, f.title),
        h("span", { class: "hint path" }, `${f.folder.name} / ${f.relative_path}`)),
      cell("状态", h("span", { class: `tag${f.status === "failed" ? " bad" : f.status === "deleted" ? " warn" : f.status === "ready" ? " good" : ""}` }, STATUS[f.status]),
        f.status === "deleted" && h("span", { class: "hint" }, purgeText(f.purge_at)), f.error && h("span", { class: f.status === "failed" ? "hint error" : "hint" }, f.error)),
      cell("内容", f.pages && h("span", { class: "nowrap" }, `${num(f.pages)} 页 `), h("span", { class: "nowrap" }, `${num(f.chunks)} 片`), f.engine && h("span", { class: "hint" }, f.engine)),
      cell("更新", h("span", { class: "nowrap" }, ago(f.updated_at))),
      cell("操作", h("div", { class: "actions" },
        f.status === "failed" && action("重试", async () => { await post(`/files/${f.doc_id}/retry`); await refresh(); }, { success: "已重新加入处理队列" }),
        f.status === "ready" && action("重新解析", async () => { await post(`/files/${f.doc_id}/reparse`); await refresh(); }, { success: "已重新加入处理队列" }),
        f.status === "deleted" && action("立即清理", async () => {
          const ok = await confirm(`清理“${f.title}”？`, "它的内容会立即从知识库中移除，无法恢复。", "清理", () => api(`/manager/files/${f.doc_id}`, { method: "DELETE" }));
          if (ok) await refresh();
        }))))), "文件列表"),
    pager({ total: data.total, limit, offset: state.offset, go: (offset) => update({ offset }) }));
  }
  await ctx.poll(refresh, 4000);
}
