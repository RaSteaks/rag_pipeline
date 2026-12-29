import { api, query } from "../api.js";
import { h, put, num, ago, dialog, field, check, empty, toast } from "../dom.js";
import { heading, action, post, confirm, table, cell, follow } from "./common.js";

/* 文件夹里认出来的书。每本一行：书名、章数和没有收录的文件 */
function shelf(books) {
  return books.map((b) => h("div", { class: "hint shelf" },
    h("a", { href: `/manager/files${query({ book: b.book_id })}` }, b.whole_folder ? `${num(b.chapters)} 章` : b.title),
    h("span", {}, [!b.whole_folder && `${num(b.chapters)} 章`, b.source ? `目录来自 ${b.source}` : "按文件名排列",
      b.failed > 0 && `${num(b.failed)} 章失败`, b.skipped > 0 && `另有 ${num(b.skipped)} 个文件不属于正文，没有收录`].filter(Boolean).join("，"))));
}

const TYPES = [".md", ".pdf", ".docx", ".html", ".htm", ".txt", ".ipynb", ".py", ".json", ".yaml", ".yml", ".csv", ".srt", ".vtt", ".png", ".jpg", ".jpeg", ".mp4", ".mov"];
const MODES = { auto: "自动识别", book: "整个文件夹是一本书", files: "每个文件单独收录" };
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
    field("名称", h("input", { name: "name", value: folder?.name || "", maxlength: "80", required: !!folder }), !folder ? "留空时使用文件夹名" : folder.books.some((b) => b.whole_folder) ? "这个文件夹在知识库里显示为书名。改书名请到“文件”页面。" : null),
    field("Markdown 收录方式", h("select", { name: "book_mode" }, Object.entries(MODES).map(([v, t]) => h("option", { value: v, selected: v === (folder?.book_mode || "auto") }, t))),
      "自动识别：里面有 mkdocs.yml、SUMMARY.md 或 _sidebar.md 这样的目录文件时，合成一本书，章节按目录排列。没有目录文件也想合成一本书时，选第二项，章节按文件名排列。"),
    check("auto_index", "自动收录新文件", folder ? folder.auto_index : true, "开启后，添加文件夹或扩大收录范围会立即建立索引。关闭后，只有手动检查时才更新。"),
    check("guest_access", "对访客开放", folder?.guest_access, "访客不用登录就能阅读和搜索这个文件夹。需要先在“设置”里开启访客模式。"),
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
  const body = { auto_index: data.has("auto_index"), recursive: data.has("recursive"), guest_access: data.has("guest_access"), weight: Number(data.get("weight")), file_types, book_mode: data.get("book_mode") };
  if (data.get("name").trim()) body.name = data.get("name").trim();
  if (data.has("path")) body.path = data.get("path").trim();
  return body;
}

export default async function folders(ctx) {
  const box = h("div");
  const message = h("p", { class: "loading", role: "status" }, "正在读取文件夹");
  const legacy = h("div", { class: "notice", hidden: true });
  const running = h("div");
  const following = new Set();
  // 连续的几次改动可能并入同一个任务，只跟踪一次
  function track(id) {
    if (!id || following.has(id)) return;
    following.add(id);
    const slot = h("div", { class: "job-box" });
    running.append(slot);
    follow(ctx, id, slot, (job) => {
      following.delete(id);
      if (job.state !== "failed") slot.remove();
      return refresh();
    });
  }
  const add = async () => {
    const folder = await dialog({ title: "添加文件夹", submitText: "添加", body: form(), submit: (d) => post("/folders", values(d)) });
    if (!folder) return;
    if (folder.job_id) toast(`已添加“${folder.name}”，已安排收录`);
    else if (folder.auto_index) toast(`已添加“${folder.name}”，自动扫描未能启动，请稍后点“检查”`, "error");
    else toast(`已添加“${folder.name}”，点“检查”后才会收录`);
    track(folder.job_id);
    await refresh();
  };
  put(ctx.main, heading("文件夹",
    action("重新排列首页", () => confirm("重新排列首页网状图？", "按内容重新安排每份文档和每本书的位置，相近的挨在一起。大家熟悉的位置会改变，文件和索引不受影响。", "重新排列", () => post("/graph/arrange"), false)
      .then((done) => done || null), { success: "已重新排列" }),
    h("button", { class: "btn primary", onclick: () => add().catch((e) => toast(e.message, "error")) }, "添加文件夹")), legacy, running, message, box);

  // 旧版索引提示独立刷新，代理超时或拦截该请求时仍能管理文件夹。
  ctx.poll(async () => {
    const old = await ctx.get("/manager/indexes/legacy");
    if (!ctx.current()) return;
    legacy.hidden = !old.items.length;
    if (legacy.dataset.n !== String(old.items.length)) {
      legacy.dataset.n = old.items.length;
      put(legacy, `发现 ${num(old.items.length)} 处旧版索引文件，新版不再使用。 `, h("a", { href: "/manager/indexes" }, "查看位置"));
    }
  }, 5000, { optional: true });

  async function refresh() {
    try {
      const { items } = await ctx.get("/manager/folders?limit=500");
      if (!ctx.current()) return;
      if (!Array.isArray(items)) throw new Error("返回格式异常，请检查反向代理是否正确转发了 API 请求。");
      render(items);
      message.hidden = true;
    } catch (e) {
      if (e.name === "AbortError") return;
      message.className = "form-error";
      message.textContent = `文件夹列表读取失败，稍后自动重试。${e.message}`;
      message.hidden = false;
      throw e;
    }
  }

  function render(items) {
    if (box.contains(document.activeElement) && document.activeElement.closest("details")) return;
    if (!items.length) { put(box, empty("还没有文件夹", "添加后，里面的文档会自动进入知识库；以后放进去的新文件也会自动收录。")); return; }
    put(box, table(["文件夹", "状态", "文档", "收录方式", "操作"], items.map((f) => { const whole = f.books.find((b) => b.whole_folder); const name = whole?.title || f.name; return h("tr", {},
      cell("文件夹", h("strong", {}, name), h("span", { class: "hint path" }, f.path), shelf(f.books)),
      cell("状态", h("span", { class: `tag${f.status === "offline" ? " bad" : ""}` }, f.enabled ? STATUS[f.status] : "已停用"),
        f.guest_access && h("span", { class: "hint nowrap" }, "对访客开放"),
        f.last_scan_at && h("span", { class: "hint nowrap" }, `${ago(f.last_scan_at)}检查过`)),
      cell("文档", h("a", { class: "nowrap", href: `/manager/files${query(whole ? { book: whole.book_id } : { folder: f.id })}` }, whole ? "1 本书" : `${num(f.documents)} 份`),
        !whole && f.books.length > 0 && h("span", { class: "hint nowrap" }, `含 ${num(f.books.length)} 本书`),
        f.failed > 0 && h("a", { class: "hint", href: `/manager/files${query({ folder: f.id, status: "failed" })}` }, `${num(f.failed)} 份失败`),
        f.deleted > 0 && h("a", { class: "hint", href: `/manager/files${query({ folder: f.id, status: "deleted" })}` }, `${num(f.deleted)} 份源文件已删除`)),
      cell("收录方式", f.auto_index ? "自动" : "手动"),
      cell("操作", h("div", { class: "actions" },
        action("检查", async () => { await post(`/folders/${f.id}/scan`); await refresh(); }, { success: `正在检查“${name}”` }),
        action("编辑", async () => {
          const saved = await dialog({ title: `编辑“${name}”`, submitText: "保存", body: [check("enabled", "启用", f.enabled, "停用后不再更新，也不参与搜索。"), ...form(f)],
            submit: (d) => api(`/manager/folders/${f.id}`, { method: "PATCH", body: { ...values(d), enabled: d.has("enabled") } }) });
          if (saved) { toast(saved.job_id ? "设置已保存，正在更新索引" : "文件夹设置已保存"); track(saved.job_id); await refresh(); }
        }),
        action("移除", async () => {
          const ok = await confirm(`移除“${name}”？`, `会从知识库中移除这个文件夹的 ${num(f.documents)} 份文档。电脑上的原文件不受影响。`, "移除",
            () => api(`/manager/folders/${f.id}`, { method: "DELETE" }));
          if (ok) { toast(`已移除“${name}”`); await refresh(); }
        })))); }), "文件夹列表"));
  }
  await ctx.poll(refresh, 5000);
}
