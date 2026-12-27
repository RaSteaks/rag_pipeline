import { h, dialog, num } from "./dom.js";

export function store(key, value) {
  try {
    if (value === undefined) return JSON.parse(localStorage.getItem(key) || "null");
    localStorage.setItem(key, JSON.stringify(value));
  } catch { /* 隐私模式下存储不可用，功能照常 */ }
  return null;
}

// 访客和管理员的阅读记录分开存。同一个浏览器退出登录后，不能露出读过的未开放文档
let recentKey = "kb.recent";
export const browseAsGuest = () => { recentKey = "kb.recent.guest"; };
export const recents = (list) => store(recentKey, list) || [];

// 搜索、收集和读过的章节也是个人记录，同样分开。访客用另一套键名
let suffix = "";
export const separate = (guest) => { suffix = guest ? ".guest" : ""; };
export const personal = (key) => key + suffix;

function apply(prefs) {
  const root = document.documentElement;
  const set = (key, value) => { if (value) root.dataset[key] = value; else delete root.dataset[key]; };
  set("theme", prefs.theme);
  set("face", prefs.face);
  set("size", prefs.size);
}

function choices(name, label, options, current, onchange) {
  return h("fieldset", { class: "choices" }, h("legend", {}, label),
    h("div", { class: "segmented" }, options.map(([value, text]) =>
      h("label", {}, h("input", {
        type: "radio", name, value, checked: value === (current || ""), onchange: () => onchange(value),
      }), h("span", {}, text)))));
}

/* 读过的章节只存在这个浏览器里，可以清掉 */
function traces() {
  const read = store(personal("kb.read")) || {};
  const count = Object.values(read).reduce((n, r) => n + r.s.length, 0);
  const last = recents();
  const now = count ? `在这个浏览器里读过 ${num(Object.keys(read).length)} 份文档的 ${num(count)} 节，网状图里这些章节的边会亮一些。` : "还没有读过的章节。停留一会儿的章节会在网状图里亮起边来。";
  const text = h("p", { class: "hint", "aria-live": "polite" }, now);
  const put = (list, records) => { recents(list); store(personal("kb.read"), records); dispatchEvent(new Event("progress")); };
  let gone = false;
  // 对话框开着时外面的提示条点不到，所以在原地撤销
  const wipe = h("button", { type: "button", class: "btn", disabled: !count && !last.length, onclick: () => {
    gone = !gone;
    if (gone) put([], {}); else put(last, read);
    wipe.textContent = gone ? "撤销" : "清除阅读记录";
    text.textContent = gone ? "已清除，包括“继续阅读”。" : now;
  } }, "清除阅读记录");
  return h("div", { class: "traces" }, h("span", { class: "field-label" }, "阅读记录"), text, wipe);
}

export function openPrefs() {
  const prefs = store("kb.prefs") || {};
  const change = (key) => (value) => {
    prefs[key] = value;
    store("kb.prefs", prefs);
    // 换颜色时整页淡过去，不突然跳亮或跳暗
    if (key === "theme" && document.startViewTransition && !matchMedia("(prefers-reduced-motion: reduce)").matches) document.startViewTransition(() => apply(prefs));
    else apply(prefs);
  };
  return dialog({
    title: "阅读显示",
    cancelText: "完成",
    body: [
      choices("theme", "颜色", [["", "跟随系统"], ["light", "浅色"], ["dark", "深色"]], prefs.theme, change("theme")),
      choices("size", "字号", [["s", "小"], ["", "标准"], ["l", "大"], ["xl", "特大"]], prefs.size, change("size")),
      choices("face", "正文字体", [["", "黑体"], ["song", "宋体"]], prefs.face, change("face")),
      traces(),
    ],
  });
}
