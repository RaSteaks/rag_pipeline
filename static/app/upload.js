import { api, upload, query } from "./api.js";
import { h, put, icon, bytes, dialog, toast } from "./dom.js";

const MOST = 20;
let queue = Promise.resolve(); // 逐个上传，避免同时占满暂存区
const extension = (name) => (name.match(/\.[^.]+$/)?.[0] || "").toLowerCase();

/* 上传对话框。文件先暂存在服务端，管理员确认文件夹后才写进去。返回已保存的 [{doc_id, folder_id, title}] */
export async function uploadFiles(files, folderId) {
  let options;
  try { options = await api("/manager/uploads"); } catch (e) { toast(e.message, "error"); return []; }
  const { folders, types, max_bytes: limit } = options;
  if (!folders.some((f) => f.writable)) {
    await dialog({
      title: "还不能上传",
      cancelText: "关闭",
      body: [h("p", {}, folders.length ? "已添加的文件夹都不能写入：" : "先添加一个文件夹，上传的文件会保存在里面。"),
        folders.length > 0 && h("ul", {}, folders.map((f) => h("li", {}, `${f.name}：${f.reason || "不能写入"}`))),
        h("p", {}, h("a", { href: "/manager/folders" }, "管理文件夹"))],
    });
    return [];
  }

  const rows = [];
  const saved = [];
  const list = h("ul", { class: "up-list" });
  const input = h("input", { type: "file", multiple: true, accept: types.join(","), class: "sr", id: "up-input", onchange: () => { add(input.files); input.value = ""; } });
  const pick = h("label", { class: "up-pick", for: "up-input" }, icon("upload"),
    h("span", {}, h("strong", {}, "选择文件"), "，或者拖到这里"),
    h("span", { class: "hint" }, `支持 ${types.join("、")}，单个不超过 ${bytes(limit)}`));
  const body = h("div", { class: "up" }, input, pick, list);
  const over = (on) => (e) => { e.preventDefault(); e.stopPropagation(); body.classList.toggle("over", on); };
  body.addEventListener("dragover", over(true));
  body.addEventListener("dragleave", over(false));
  body.addEventListener("drop", (e) => { over(false)(e); add(e.dataTransfer.files); });

  function add(chosen) {
    const all = [...chosen];
    if (rows.length + all.length > MOST) toast(`一次最多上传 ${MOST} 个文件，多出的没有加入。`, "error");
    for (const file of all.slice(0, MOST - rows.length)) {
      const row = createRow(file, { folders, folderId, types, limit, remove: () => { rows.splice(rows.indexOf(row), 1); row.el.remove(); update(); } });
      rows.push(row);
      list.append(row.el);
    }
    update();
  }
  function update() {
    body.classList.toggle("has-files", rows.length > 0);
    const button = body.closest("form")?.querySelector("[type=submit]");
    if (button) button.hidden = !rows.length;
  }

  const closed = dialog({
    title: "上传文件", submitText: "保存", wide: true, body,
    async submit() {
      const waiting = rows.filter((r) => !r.failed);
      if (!waiting.length) throw new Error("没有可以保存的文件。");
      if (waiting.some((r) => !r.staged)) throw new Error("文件还在上传，传完后再保存。");
      const open = waiting.find((r) => !r.folder());
      if (open) throw new Error(`请为“${open.name}”选择文件夹。`);
      for (const row of waiting) {
        const done = await row.save();
        if (!done) continue;
        saved.push(done);
        rows.splice(rows.indexOf(row), 1);
        row.el.remove();
      }
      update();
      return rows.every((r) => r.failed);
    },
  });
  add(files);
  if (!files.length) input.focus();
  await closed;
  for (const row of rows) row.discard();
  if (saved.length) toast(saved.length === 1 ? `已保存“${saved[0].title}”，正在处理` : `已保存 ${saved.length} 个文件，正在处理`);
  return saved;
}

function createRow(file, { folders, folderId, types, limit, remove }) {
  const type = extension(file.name);
  const abort = new AbortController();
  const state = h("div", { class: "up-state", "aria-live": "polite" });
  const row = { name: file.name, el: null, staged: null, failed: false, folder: () => select.value };
  const usable = (f) => f.writable && f.file_types.includes(type);
  const select = h("select", { "aria-label": `“${file.name}”保存到` }, h("option", { value: "" }, "选择文件夹"),
    folders.map((f) => h("option", { value: f.id, disabled: !usable(f) },
      usable(f) ? f.name : `${f.name}（${f.writable ? `不收录 ${type} 文件` : f.reason || "不能写入"}）`)));
  if (folders.some((f) => f.id === folderId && usable(f))) select.value = folderId;
  const rename = h("input", { "aria-label": "新文件名", maxlength: "200", spellcheck: "false" });
  const clash = h("div", { class: "up-clash", hidden: true }, h("p", {}), rename);
  const near = h("p", { class: "meta" });
  const place = h("div", { class: "up-place", hidden: true }, h("label", {}, h("span", {}, "保存到"), select), near);
  select.addEventListener("change", () => { clash.hidden = true; });
  row.el = h("li", {}, h("div", { class: "up-file" }, h("strong", {}, file.name), h("span", { class: "meta" }, bytes(file.size)),
    h("button", { type: "button", class: "btn quiet", "aria-label": `移除“${file.name}”`, title: "移除", onclick: () => { row.discard(); remove(); } }, icon("close"))),
  state, place, clash);

  const fail = (message) => { row.failed = true; put(state, h("p", { class: "form-error" }, message)); };
  row.discard = () => {
    abort.abort();
    if (row.staged) api(`/manager/uploads/${row.staged.upload_id}`, { method: "DELETE" }).catch(() => { /* 服务端会定时清理 */ });
  };
  row.save = async () => {
    const path = `/manager/uploads/${row.staged.upload_id}/save`;
    const name = clash.hidden ? undefined : rename.value.trim() || undefined;
    try {
      const done = await api(path, { method: "POST", body: { folder_id: select.value, name } });
      return { doc_id: done.doc_id, folder_id: select.value, title: name || file.name };
    } catch (e) {
      if (e.code !== "file_exists") { put(state, h("p", { class: "form-error" }, e.message)); return null; }
      put(state);
      clash.firstChild.textContent = `“${select.selectedOptions[0].textContent}”里已经有同名文件。换个名字再保存，或者移除这个文件。`;
      rename.value = e.details.suggested_name || "";
      clash.hidden = false;
      rename.focus();
      return null;
    }
  };

  async function start() {
    if (!types.includes(type)) return fail(`不支持 ${type || "没有扩展名的"} 文件。`);
    if (file.size > limit) return fail(`超过了 ${bytes(limit)} 的上限。`);
    if (!file.size) return fail("这是一个空文件。");
    const bar = h("progress", { max: 1, value: 0, "aria-label": `正在上传“${file.name}”` });
    put(state, bar);
    const before = queue;
    let next;
    queue = new Promise((resolve) => { next = resolve; });
    await before;
    try {
      if (abort.signal.aborted) return undefined;
      row.staged = await upload(`/manager/uploads${query({ name: file.name })}`, file, { signal: abort.signal, onprogress: (v) => { bar.value = v; } });
    } catch (e) { if (e.name !== "AbortError") fail(e.message); return undefined; } finally { next(); }
    const same = row.staged.duplicate;
    put(state, same && h("p", { class: "notice warn" }, `“${same.folder.name}”里已有内容完全相同的文档“${same.title}”。仍然可以保存。`));
    place.hidden = false;
    near.textContent = "正在查找内容相近的文档";
    try {
      const hint = await api(`/manager/uploads/${row.staged.upload_id}/suggestion`, { signal: abort.signal });
      const best = folders.find((f) => f.id === hint.folder_id && usable(f));
      if (best && !select.value) select.value = best.id;
      near.textContent = hint.similar.length
        ? `${best ? `推荐“${best.name}”。` : hint.reason || ""}内容相近的文档：${hint.similar.map((d) => `${d.title}（${d.folder.name}）`).join("，")}`
        : hint.reason || "没有找到内容相近的文档。";
    } catch (e) { if (e.name !== "AbortError") near.textContent = "暂时不能推荐文件夹，请自己选择。"; }
    return undefined;
  }
  start();
  return row;
}
