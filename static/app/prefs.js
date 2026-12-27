import { h, dialog } from "./dom.js";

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
    ],
  });
}
