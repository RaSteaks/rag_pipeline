import { api, query, toLogin } from "./api.js";
import { h, $, put, icon, empty, navigation } from "./dom.js";
import { openPrefs } from "./prefs.js";
import { results, library } from "./browse.js";
import { network, added } from "./network.js";
import { uploadFiles } from "./upload.js";
import { read } from "./read.js";

const main = $("#main");
let cleanup = null;
let token = 0;

export function go(url, { replace = false } = {}) {
  if (url !== location.pathname + location.search) history[replace ? "replaceState" : "pushState"]({}, "", url);
  return route();
}

function topbar(session, showSearch) {
  const params = new URLSearchParams(location.search);
  const input = h("input", {
    type: "search", name: "q", value: params.get("q") || "", placeholder: "搜索知识库", "aria-label": "搜索知识库", maxlength: "1024", enterkeyhint: "search",
  });
  const shortcuts = () => navigation("快捷操作", [
    h("a", { href: "/library" }, icon("library"), "全部文档"),
    isAdmin() && h("button", { type: "button", onclick: () => upload() }, icon("upload"), "上传文件"),
    h("a", { href: "/manager" }, icon("settings"), "管理"),
  ]);
  put($("#topbar"),
    h("a", { class: "brand", href: "/", "aria-label": "知识库" }, h("img", { src: "/static/art/reader.webp", alt: "", width: "30", height: "30" }), h("span", {}, "知识库")),
    h("a", { href: "/library", class: "nav", "aria-current": location.pathname === "/library" ? "page" : null }, "全部文档"),
    showSearch && h("form", { class: "top-search", role: "search", onsubmit: (e) => {
      e.preventDefault();
      const ranking = isAdmin() && params.get("ranking") === "1" ? 1 : undefined;
      if (!input.value.trim()) return;
      scrollTo(0, 0);
      go(`/${query({ q: input.value.trim(), folder: params.get("folder"), ranking })}`);
    } }, icon("search"), input),
    h("span", { class: "spacer" }),
    isAdmin() && h("button", { class: "btn quiet upload-button", onclick: () => upload(), "aria-label": "上传文件" }, icon("upload"), h("span", { class: "wide" }, "上传")),
    h("button", { class: "btn quiet", onclick: openPrefs, "aria-label": "阅读显示", dataset: { tip: "颜色和字号" } }, icon("type")),
    h("a", { href: "/manager", class: "nav" }, icon("settings"), "管理"),
    showSearch && h("button", { class: "btn quiet compact-nav", "aria-label": "快捷操作", "aria-haspopup": "dialog", onclick: shortcuts }, icon("menu")));
}

let session = null;
const isAdmin = () => session?.role === "admin";

// folder 为空时使用正在浏览的文件夹；都没有就由系统推荐，管理员确认后才保存
async function upload(files = [], folder = new URLSearchParams(location.search).get("folder")) {
  const saved = await uploadFiles(files, folder);
  if (saved.length && !added(saved)) route();
}

async function route() {
  const mine = (token += 1);
  cleanup?.();
  cleanup = null;
  const url = new URL(location.href);
  const params = url.searchParams;
  const match = url.pathname.match(/^\/read\/([^/]+)$/);
  const isHome = !match && url.pathname !== "/library" && !params.get("q");
  topbar(session, !isHome);
  document.body.dataset.view = match ? "read" : isHome ? "home" : "browse";
  const ctx = {
    main, params, go, upload,
    admin: isAdmin(),
    current: () => mine === token,
    onCleanup: (fn) => { const old = cleanup; cleanup = () => { old?.(); fn(); }; },
  };
  try {
    if (match) await read(ctx, decodeURIComponent(match[1]));
    else if (url.pathname === "/library") await library(ctx);
    else if (params.get("q")) await results(ctx);
    else await network(ctx);
  } catch (e) {
    if (e.name === "AbortError" || !ctx.current()) return;
    document.title = "知识库";
    put(main, empty(e.status === 404 ? "找不到这份文档" : "内容没有加载出来",
      e.status === 404 ? "它可能已被清理，或者链接有误。" : e.message,
      e.status === 404 ? h("a", { class: "btn", href: "/library" }, "查看全部文档")
        : h("button", { class: "btn", onclick: route }, "重试")));
  }
}

document.addEventListener("click", (event) => {
  const a = event.target.closest("a[href]");
  if (!a || event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  if (a.target === "_blank" || a.hasAttribute("download") || a.origin !== location.origin) return;
  if (!(a.pathname === "/" || a.pathname === "/library" || a.pathname.startsWith("/read/"))) return;
  if (a.hash && a.pathname === location.pathname && a.search === location.search) return;
  event.preventDefault();
  scrollTo(0, 0);
  go(a.pathname + a.search);
});
addEventListener("popstate", route);
document.addEventListener("keydown", (event) => {
  if (event.key !== "/" || event.target.closest("input, textarea, select, dialog")) return;
  const input = $("input[type=search]");
  if (input) { event.preventDefault(); input.focus(); input.select(); }
});

try {
  session = await api("/auth/session", { redirect: false });
  if (!session.can_read) toLogin();
  else await route();
} catch (e) {
  put(main, empty("知识库暂时打不开", e.message, h("button", { class: "btn", onclick: () => location.reload() }, "重试")));
}
