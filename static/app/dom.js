// DOM 辅助。所有文本都通过 textContent 写入，不拼接 HTML。

export function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value == null || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "dataset") Object.assign(el.dataset, value);
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key in el && typeof value !== "string") el[key] = value;
    else el.setAttribute(key, value === true ? "" : value);
  }
  append(el, children);
  return el;
}

export function append(el, children) {
  for (const child of children.flat(Infinity)) {
    if (child == null || child === false) continue;
    el.append(child instanceof Node ? child : String(child));
  }
  return el;
}

export function put(el, ...children) {
  el.replaceChildren();
  return append(el, children);
}

export const $ = (selector, root = document) => root.querySelector(selector);

const number = new Intl.NumberFormat("zh-CN");
export const num = (v) => (Number.isFinite(v) ? number.format(v) : "未知");

export function bytes(v) {
  if (!Number.isFinite(v)) return "未知";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i += 1; }
  return `${v >= 100 || i === 0 ? Math.round(v) : v.toFixed(1)} ${units[i]}`;
}

export function params(v) {
  if (!Number.isFinite(v)) return "未知";
  if (v >= 1e9) return `${(v / 1e9).toFixed(1)} B`;
  return `${Math.round(v / 1e6)} M`;
}

export function dateTime(ts) {
  if (!Number.isFinite(ts)) return "";
  return new Date(ts * 1000).toLocaleString("zh-CN", {
    year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
  });
}

export function ago(ts) {
  if (!Number.isFinite(ts)) return "";
  const s = Date.now() / 1000 - ts;
  if (s < 60) return "刚刚";
  if (s < 3600) return `${Math.floor(s / 60)} 分钟前`;
  if (s < 86400) return `${Math.floor(s / 3600)} 小时前`;
  if (s < 86400 * 30) return `${Math.floor(s / 86400)} 天前`;
  return new Date(ts * 1000).toLocaleDateString("zh-CN");
}

export function duration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "";
  if (seconds < 60) return `${Math.round(seconds)} 秒`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)} 分钟`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} 小时 ${Math.floor((seconds % 3600) / 60)} 分钟`;
  return `${Math.floor(seconds / 86400)} 天 ${Math.floor((seconds % 86400) / 3600)} 小时`;
}

// 距离清理还有多久
export function purgeText(ts) {
  if (!Number.isFinite(ts)) return "即将清理";
  const left = ts - Date.now() / 1000;
  if (left <= 0) return "即将清理";
  if (left < 3600) return "不到 1 小时后清理";
  if (left < 86400) return `约 ${Math.ceil(left / 3600)} 小时后清理`;
  return `约 ${Math.ceil(left / 86400)} 天后清理`;
}

export function pages(start, end) {
  if (!start) return "";
  return end && end !== start ? `第 ${start}–${end} 页` : `第 ${start} 页`;
}

/* 提示条 */
export function toast(message, kind = "info") {
  let box = $("#toasts");
  if (!box) {
    box = h("div", { id: "toasts", role: "status", "aria-live": "polite" });
    document.body.append(box);
  }
  const item = h("div", { class: `toast ${kind}` }, message);
  box.append(item);
  setTimeout(() => item.remove(), kind === "error" ? 7000 : 3500);
}

/* 对话框。submit 返回 false 或抛错时保持打开。 */
export function dialog({ title, body, submitText, cancelText = "取消", danger = false, wide = false, lockWhileSubmitting = false, submit }) {
  return new Promise((resolve) => {
    const error = h("p", { class: "form-error", role: "alert", hidden: true });
    const ok = submitText && h("button", { type: "submit", class: `btn ${danger ? "danger" : "primary"}` }, submitText);
    const cancel = h("button", { type: "button", class: "btn", onclick: () => el.close() }, cancelText);
    const form = h("form", { method: "dialog", class: "dialog-form" },
      h("h2", { id: "dialog-title" }, title),
      h("div", { class: "dialog-body" }, body),
      error,
      h("div", { class: "dialog-actions" }, cancel, ok));
    const el = h("dialog", { class: `dialog${wide ? " wide" : ""}`, "aria-labelledby": "dialog-title" }, form);
    // Esc 触发原生 cancel 事件，禁用按钮本身无法阻止它关闭对话框。
    el.addEventListener("cancel", (event) => { if (cancel.disabled) event.preventDefault(); });
    let result = null;
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (!ok || ok.disabled) return;
      error.hidden = true;
      ok.disabled = true;
      cancel.disabled = lockWhileSubmitting;
      try {
        const value = submit ? await submit(new FormData(form)) : true;
        if (value === false) return;
        result = value === undefined ? true : value;
        el.close();
      } catch (e) {
        error.textContent = e.message;
        error.hidden = false;
      } finally {
        ok.disabled = false;
        cancel.disabled = false;
      }
    });
    el.addEventListener("close", () => { el.remove(); resolve(result); });
    document.body.append(el);
    el.showModal();
  });
}

// 窄屏共用原生对话框的焦点与 Esc 行为，链接仍交给各自页面的路由。
export function navigation(title, items) {
  const body = h("nav", { class: "compact-links", "aria-label": title, onclick: (event) => {
    if (event.target.closest("a, button")) body.closest("dialog").close();
  } }, items);
  return dialog({ title, body, cancelText: "关闭" });
}

export function field(label, control, hint) {
  return h("label", { class: "field" }, h("span", { class: "field-label" }, label), control,
    hint && h("span", { class: "hint" }, hint));
}

export function check(name, label, checked, hint) {
  return h("label", { class: "check" },
    h("input", { type: "checkbox", name, checked: !!checked }),
    h("span", {}, label, hint && h("span", { class: "hint" }, hint)));
}

export function empty(title, text, action) {
  return h("div", { class: "empty" }, h("h2", {}, title), text && h("p", {}, text), action);
}

/* 简单的分页 */
export function pager({ total, limit, offset, go }) {
  if (total <= limit) return null;
  const page = Math.floor(offset / limit) + 1;
  const last = Math.ceil(total / limit);
  return h("nav", { class: "pager", "aria-label": "分页" },
    h("button", { class: "btn", disabled: page <= 1, onclick: () => go(offset - limit) }, "上一页"),
    h("span", {}, `${page} / ${last}`),
    h("button", { class: "btn", disabled: page >= last, onclick: () => go(offset + limit) }, "下一页"));
}

const ICONS = {
  search: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM16 16l5 5",
  list: "M4 6h16M4 12h10M4 18h13",
  page: "M6 3h9l4 4v14H6zM15 3v4h4",
  type: "M4 20 10 5l6 15M6.2 15h7.6M16 11h5M18.5 11v9",
  upload: "M12 16V4M7 9l5-5 5 5M4 20h16",
  close: "M5 5l14 14M19 5 5 19",
  back: "M14 6l-6 6 6 6",
  plus: "M12 5v14M5 12h14",
  minus: "M5 12h14",
  net: "M12 9a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM5 21a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM19 21a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM10.5 8.6 6.5 15.4M13.5 8.6l4 6.8M8 18h8",
  menu: "M4 7h16M4 12h16M4 17h16",
  // 管理页栏目
  overview: "M4 4h7v9H4zM13 4h7v5h-7zM13 12h7v8h-7zM4 16h7v4H4z",
  models: "M12 3 3 7.5l9 4.5 9-4.5zM3 12l9 4.5 9-4.5M3 16.5 12 21l9-4.5",
  folders: "M3 6h6l2 2.5h10V19H3z",
  files: "M6 3h8l4 4v14H6zM14 3v4h4M9 12h6M9 16h4",
  jobs: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 7.5V12l3 2",
  indexes: "M5 5c0-1.5 3-2.5 7-2.5S19 3.5 19 5v14c0 1.5-3 2.5-7 2.500S5 20.5 5 19zM5 5c0 1.5 3 2.5 7 2.500S19 6.5 19 5M5 12c0 1.5 3 2.5 7 2.500s7-1 7-2.5",
  dependencies: "M9 3v5M15 3v5M6 8h12v3a6 6 0 0 1-12 0zM12 17v4",
  update: "M20 11a8 8 0 1 0-2.3 6.300M20 5v6h-6",
  settings: "M4 7h9M17 7h3M4 17h3M11 17h9M15 4.500v5M9 14.500v5",
  logs: "M4 5h16v14H4zM7.5 9.500l2.5 2.5-2.5 2.500M13 15h4",
};
export function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", ICONS[name] || ICONS.list);
  svg.append(path);
  return svg;
}
