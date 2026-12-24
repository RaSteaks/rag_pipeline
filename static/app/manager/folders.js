import { api, query } from "../api.js";
import { h, put, num, ago, dialog, field, check, empty, toast } from "../dom.js";
import { heading, action, post, confirm, table, cell } from "./common.js";

const TYPES = [".md", ".pdf", ".docx", ".html", ".htm", ".txt", ".ipynb", ".py", ".json", ".yaml", ".yml"];
const STATUS = { ok: "正常", offline: "找不到文件夹", scanning: "正在检查" };

// 浏览服务所在电脑的文件夹
function browser(input) {
  const list = h("ul", { class: "fs-list" });
  const box = h("div", { class: "fs", hidden: true }, list);
  async function open(path) {
    try {
      const data = await api(`/manager/fs${query({ path })}`);
      if (data.path) input.value = data.path;
      put(list,
        data.path && h("li", {}, h("button", { type: "button", onclick: () => open(data.parent || "") }, "上一级")),
        data.entries.map((e) => h("li", {}, h("button", { type: "button", disabled: !e.readable, onclick: () => open(e.path) }, e.name))),
        !data.entries.length && h("li", { class: "meta" }, "里面没有子文件夹"));
      list.scrollTop = 0;
    } catch (e) { put(list, h("li", { class: "form-error" }, e.message)); }
  }
  return h("div", { class: "field" },
    h("div", { class: "input-row" }, input, h("button", { type: "button", class: "btn", onclick: () => { box.hidden = !box.hidden; if (!box.hidden) open(input.value.trim()); } }, "浏览")),
    h("span", { class: "hint" }, "这是运行服务的电脑上的位置，不是你正在使用的设备。"), box);
}

function form(folder) {
  const path = h("input", { name: "path", required: true, spellcheck: "false", value: folder?.path || "", "aria-label": "位置" });
  const types = new Set(folder?.file_types || [".md", ".pdf", ".docx", ".html", ".txt"]);
  return [
    folder ? field("位置", h("input", { value: folder.path, disabled: true })) : h("div", { class: "field" }, h("span", { class: "field-label" }, "位置"), browser(path)),
    field("名称", h("input", { name: "name", value: folder?.name || "", maxlength: "80", required: !!folder }), folder ? null : "留空时使用文件夹名"),
    check("auto_index", "自动收录新文件", folder ? folder.auto_index : true, "关闭后，只有手动检查时才更新。"),
    check("recursive", "包含子文件夹", folder ? folder.recursive : true),
    h("details", {}, h("summary", {}, "更多选项"), h("div", { class: "stack" },
      h("fieldset", {}, h("legend", {}, "文件类型"), h("div", { class: "types" },
        [...new Set([...TYPES, ...types])].map((t) => h("label", {}, h("input", { type: "checkbox", name: "types", value: t, checked: types.has(t) }), t)))),
      field("搜索权重", h("input", { name: "weight", type: "number", step: "0.05", min: "0.1", max: "5", value: String(folder?.weight ?? 1) }), "大于 1 时更容易排在前面，小于 1 时靠后。"))),
  ];
}

function values(data) {
  const file_types = data.getAll("types");
  if (!file_types.length) throw new Error("至少选择一种文件类型。");
  const body = { auto_index: data.has("auto_index"), recursive: data.has("recursive"), weight: Number(data.get("weight")), file_types };
  if (data.get("name").trim()) body.name = data.get("name").trim();
  if (data.has("path")) body.path = data.get("path").trim();
  return body;
}

export default async function folders(ctx) {
  const box = h("div");
  const add = async () => {
    const folder = await dialog({ title: "添加文件夹", submitText: "添加", body: form(), submit: (d) => post("/folders", values(d)) });
    if (folder) { toast(`已添加“${folder.name}”，正在检查里面的文件`); await refresh(); }
  };
  put(ctx.main, heading("文件夹",
    action("重新排列首页", () => confirm("重新排列首页网状图？", "按内容重新安排每份文档的位置，相近的挨在一起。大家熟悉的位置会改变，文件和索引不受影响。", "重新排列", () => post("/graph/arrange"), false)
      .then((done) => done || null), { success: "已重新排列" }),
    h("button", { class: "btn primary", onclick: () => add().catch((e) => toast(e.message, "error")) }, "添加文件夹")), box);

  async function refresh() {
    const { items } = await ctx.get("/manager/folders?limit=500");
    if (!ctx.current() || box.contains(document.activeElement) && document.activeElement.closest("details")) return;
    if (!items.length) { put(box, empty("还没有文件夹", "添加后，里面的文档会自动进入知识库；以后放进去的新文件也会自动收录。")); return; }
    put(box, table(["文件夹", "状态", "文档", "收录方式", "操作"], items.map((f) => h("tr", {},
      cell("文件夹", h("strong", {}, f.name), h("span", { class: "hint path" }, f.path)),
      cell("状态", h("span", { class: `tag${f.status === "offline" ? " bad" : ""}` }, f.enabled ? STATUS[f.status] : "已停用"),
        f.last_scan_at && h("span", { class: "hint nowrap" }, `${ago(f.last_scan_at)}检查过`)),
      cell("文档", h("a", { class: "nowrap", href: `/manager/files${query({ folder: f.id })}` }, `${num(f.documents)} 份`),
        f.failed > 0 && h("a", { class: "hint", href: `/manager/files${query({ folder: f.id, status: "failed" })}` }, `${num(f.failed)} 份失败`),
        f.deleted > 0 && h("a", { class: "hint", href: `/manager/files${query({ folder: f.id, status: "deleted" })}` }, `${num(f.deleted)} 份源文件已删除`)),
      cell("收录方式", f.auto_index ? "自动" : "手动"),
      cell("操作", h("div", { class: "actions" },
        action("检查", async () => { await post(`/folders/${f.id}/scan`); await refresh(); }, { success: `正在检查“${f.name}”` }),
        action("编辑", async () => {
          const saved = await dialog({ title: `编辑“${f.name}”`, submitText: "保存", body: [check("enabled", "启用", f.enabled, "停用后不再更新，也不参与搜索。"), ...form(f)],
            submit: (d) => api(`/manager/folders/${f.id}`, { method: "PATCH", body: { ...values(d), enabled: d.has("enabled") } }) });
          if (saved) { toast("文件夹设置已保存"); await refresh(); }
        }),
        action("移除", async () => {
          const ok = await confirm(`移除“${f.name}”？`, `会从知识库中移除这个文件夹的 ${num(f.documents)} 份文档。电脑上的原文件不受影响。`, "移除",
            () => api(`/manager/folders/${f.id}`, { method: "DELETE" }));
          if (ok) { toast(`已移除“${f.name}”`); await refresh(); }
        }))))), "文件夹列表"));
  }
  await ctx.poll(refresh, 5000);
}
