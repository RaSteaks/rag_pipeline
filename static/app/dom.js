// DOM 辅助。所有文本都通过 textContent 写入，不拼接 HTML。
import { sitePath } from "./paths.js";

export function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value == null || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "href" || key === "src") el.setAttribute(key, sitePath(value));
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

// 等离场动画放完再从页面里拿掉。动画被打断或没有动画时也不会一直留着
export function retire(el) {
  const done = Promise.allSettled(el.getAnimations({ subtree: true }).map((a) => a.finished));
  return Promise.race([done, new Promise((resolve) => { setTimeout(resolve, 600); })]).then(() => el.remove());
}

/* 提示条。同一句话连着出现时只留一条，重新计时。action 是 { text, run }，用来撤销刚才的操作 */
export function toast(message, kind = "info", action) {
  let box = $("#toasts");
  if (!box) {
    box = h("div", { id: "toasts", role: "status", "aria-live": "polite", popover: "manual" });
    document.body.append(box);
  }
  // 放到最上层，否则对话框打开时提示会被压在遮罩下面
  if (box.showPopover) { if (box.matches(":popover-open")) box.hidePopover(); box.showPopover(); }
  const last = box.lastElementChild;
  const again = last && !last.hidden && last.textContent === message;
  const item = again ? last : h("div", { class: `toast ${kind}` }, message,
    action && h("button", { type: "button", onclick: () => { item.hidden = true; retire(item); action.run(); } }, action.text));
  if (!again) box.append(item);
  clearTimeout(item.timer);
  item.timer = setTimeout(() => { item.hidden = true; retire(item); }, kind === "error" || action ? 7000 : 3500);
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
      ok.ariaBusy = "true";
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
        ok.ariaBusy = null;
        cancel.disabled = false;
      }
    });
    el.addEventListener("close", () => resolve(result));
    // 没有要提交的内容时，点外面就能关。有表单的不行，免得误触丢掉已填的内容
    present(el, !submitText);
  });
}

/* 打开对话框，并管它怎么收起。light 为真时点外面也能关 */
export function present(el, light) {
  const shut = el.close.bind(el);
  let leaving = null;
  // Safari 一关闭就把对话框藏起来，写在样式里的离场过渡放不出来。所以关闭后让它以普通元素的样子留在原处，
  // 放完动画再拿掉。这时它已经不挡操作
  el.close = () => {
    if (!el.open) return;
    shut();
    el.classList.add("leaving");
    leaving = retire(el);
  };
  el.addEventListener("cancel", (e) => { if (!e.defaultPrevented) { e.preventDefault(); el.close(); } });
  if (light) {
    let down = false; // 按下和松手都要在外面，从里面拖选文字到外面不算
    el.addEventListener("pointerdown", (e) => { down = e.target === el; });
    el.addEventListener("click", (e) => { if (down && e.target === el) el.close(); });
  }
  document.body.append(el);
  el.showModal();
  // 完全离开页面之后
  return new Promise((resolve) => { el.addEventListener("close", () => (leaving || retire(el)).then(resolve)); });
}

// 窄屏共用原生对话框的焦点与 Esc 行为，链接仍交给各自页面的路由。
export function navigation(title, items) {
  const body = h("nav", { class: "compact-links", "aria-label": title, onclick: (event) => {
    if (event.target.closest("a, button")) body.closest("dialog").close();
  } }, items);
  return dialog({ title, body, cancelText: "关闭" });
}

/* 在输入框里按下键进入下面的列表，上下键在各行之间走，到最上面再按就回到输入框 */
export function roam(box, input, list) {
  box.addEventListener("keydown", (e) => {
    if ((e.key !== "ArrowDown" && e.key !== "ArrowUp") || e.isComposing || e.keyCode === 229) return; // 输入法选字时也用上下键
    const rows = [...list.querySelectorAll("a[href]")].filter((a) => a.offsetParent);
    const now = rows.indexOf(document.activeElement);
    if (now < 0 && document.activeElement !== input) return;
    e.preventDefault();
    const next = now + (e.key === "ArrowDown" ? 1 : -1);
    if (next < rows.length) (next < 0 ? input : rows[next]).focus();
  });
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
    h("button", { class: "btn", disabled: page <= 1, onclick: () => go(offset - limit) }, icon("back"), "上一页"),
    h("span", {}, `${page} / ${last}`),
    h("button", { class: "btn forward", disabled: page >= last, onclick: () => go(offset + limit) }, "下一页", icon("back")));
}

// 同一套画法：24 的格子，四周留 3.5，线端和转角都是圆的，文档的右上角切掉一块。粗细在 .icon 里统一设
const ICONS = {
  search: "M10.5 4a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zM15.2 15.2 20 20",
  library: "M4.5 4v16M8.5 7v13M12.5 4v16M16.2 5.5l3.8 14.3",
  list: "M9 6.5h11M9 12h11M9 17.5h11M4.5 6.5h.01M4.5 12h.01M4.5 17.5h.01",
  outline: "M4 6.5h12M8 12h12M8 17.5h8",
  page: "M7 3.5h5.5l6 6V19a1.5 1.5 0 0 1-1.5 1.5H7A1.5 1.5 0 0 1 5.5 19V5A1.5 1.5 0 0 1 7 3.5zM12.5 3.5V8A1.5 1.5 0 0 0 14 9.5h4.5",
  expand: "M14 4.5h5.5V10M19.5 4.5 13 11M10 19.5H4.5V14M4.5 19.5 11 13",
  type: "M2.75 18.5 7 5.5l4.25 13M4.25 14h5.5M20.5 12v6.5M20.5 15.25a3 3.25 0 1 1-6 0 3 3.25 0 0 1 6 0z",
  upload: "M12 15.5v-11M7.5 9 12 4.5 16.5 9M4.5 15.5V18a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-2.5",
  close: "M6.5 6.5l11 11M17.5 6.5l-11 11",
  back: "M14.5 6l-6 6 6 6",
  plus: "M12 5.5v13M5.5 12h13",
  minus: "M5.5 12h13",
  check: "M5 12.75l4.5 4.5L19 7.5",
  copy: "M10.5 7.5h4.75L19.5 11.75V18a1.5 1.5 0 0 1-1.5 1.5h-7.5A1.5 1.5 0 0 1 9 18V9a1.5 1.5 0 0 1 1.5-1.5zM6 16.5a1.5 1.5 0 0 1-1.5-1.5V6A1.5 1.5 0 0 1 6 4.5h6.5",
  quote: "M10 7.25c-3 .9-4.5 3-4.5 6.25v3h4.75v-4.75H7.5M19 7.25c-3 .9-4.5 3-4.5 6.25v3h4.75v-4.75H16.5",
  link: "M10 13.75a3.75 3.75 0 0 0 5.3 0l3.1-3.1a3.75 3.75 0 0 0-5.3-5.3l-1 1M14 10.25a3.75 3.75 0 0 0-5.3 0l-3.1 3.1a3.75 3.75 0 0 0 5.3 5.3l1-1",
  download: "M12 4.5v11M7.5 11l4.5 4.5 4.5-4.5M4.5 15.5V18a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-2.5",
  trash: "M4.5 7h15M9.5 7V5.5a1 1 0 0 1 1-1h3a1 1 0 0 1 1 1V7M6.5 7l.8 11.1a1.5 1.5 0 0 0 1.5 1.4h6.4a1.5 1.5 0 0 0 1.5-1.4L17.5 7M10.25 10.5v5.5M13.75 10.5v5.5",
  columns: "M5.5 4.5h13A1.5 1.5 0 0 1 20 6v12a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 18V6a1.5 1.5 0 0 1 1.5-1.5zM12 4.5v15",
  swap: "M5.5 8.5h13M15 5l3.5 3.5L15 12M18.5 15.5h-13M9 12l-3.5 3.5L9 19",
  sync: "M12 4.25v15.5M8.5 7.75 12 4.25l3.5 3.5M8.5 16.25l3.5 3.5 3.5-3.5",
  fit: "M4.5 9V6.5a2 2 0 0 1 2-2H9M15 4.5h2.5a2 2 0 0 1 2 2V9M19.5 15v2.5a2 2 0 0 1-2 2H15M9 19.5H6.5a2 2 0 0 1-2-2V15",
  net: "M12 8a2.5 2.5 0 1 0 0-5 2.5 2.5 0 0 0 0 5zM5.5 20a2.5 2.5 0 1 0 0-5 2.5 2.5 0 0 0 0 5zM18.5 20a2.5 2.5 0 1 0 0-5 2.5 2.5 0 0 0 0 5zM10.8 7.7l-4.1 7.6M13.2 7.7l4.1 7.6M8 17.5h8",
  user: "M12 4a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM4.5 20c.6-3.4 3.6-5 7.5-5s6.9 1.6 7.5 5",
  menu: "M4.5 7h15M4.5 12h15M4.5 17h15",
  // 管理页栏目
  overview: "M5.5 4H9a1 1 0 0 1 1 1v6a1 1 0 0 1-1 1H5.5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1zM15 4h3.5a1 1 0 0 1 1 1v2.5a1 1 0 0 1-1 1H15a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1zM15 12h3.5a1 1 0 0 1 1 1v6a1 1 0 0 1-1 1H15a1 1 0 0 1-1-1v-6a1 1 0 0 1 1-1zM5.5 15.5H9a1 1 0 0 1 1 1V19a1 1 0 0 1-1 1H5.5a1 1 0 0 1-1-1v-2.5a1 1 0 0 1 1-1z",
  models: "M12 3.5 3.5 8l8.5 4.5L20.5 8zM3.5 12.25l8.5 4.5 8.5-4.5M3.5 16.25l8.5 4.5 8.5-4.5",
  folders: "M3.5 7a2 2 0 0 1 2-2h3.6a2 2 0 0 1 1.5.7L12 7.25h6.5a2 2 0 0 1 2 2V17a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z",
  files: "M7 3.5h5.5l6 6V19a1.5 1.5 0 0 1-1.5 1.5H7A1.5 1.5 0 0 1 5.5 19V5A1.5 1.5 0 0 1 7 3.5zM12.5 3.5V8A1.5 1.5 0 0 0 14 9.5h4.5M9 13.5h6M9 17h3.5",
  knowledge: "M3 5c3-1 6-1 9 1 3-2 6-2 9-1v14c-3-1-6-1-9 1-3-2-6-2-9-1V5Zm9 1v14M6 9h3m-3 4h3m6-2 1.5 1.5 2.5-3",
  scheduler: "M3 13a9 9 0 0 1 18 0v3a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-3ZM12 14l4-5M7 11h.2M12 8h.2M17 13h.2",
  jobs: "M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM12 7.5V12l3 2",
  indexes: "M12 3.5c-4.1 0-7.5 1.3-7.5 3s3.4 3 7.5 3 7.5-1.3 7.5-3-3.4-3-7.5-3zM4.5 6.5v11c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3v-11M4.5 12c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3",
  dependencies: "M9 3.5V8M15 3.5V8M6 8h12v3a6 6 0 0 1-12 0zM12 17v3.5",
  update: "M19.5 12a7.5 7.5 0 1 1-2.2-5.3L19.5 9M19.5 4.5V9H15",
  settings: "M4.5 7.5h6.75M16.75 7.5h2.75M14 10a2.5 2.5 0 1 0 0-5 2.5 2.5 0 0 0 0 5zM4.5 16.5h2.75M12.75 16.5h6.75M10 19a2.5 2.5 0 1 0 0-5 2.5 2.5 0 0 0 0 5z",
  logs: "M5.5 4.5h13a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2v-11a2 2 0 0 1 2-2zM7.5 9.5 10 12l-2.5 2.5M12.5 14.5H16",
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
