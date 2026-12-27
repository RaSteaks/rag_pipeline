import { api, loginUrl, query, toLogin } from "./api.js";
import { appPath, sitePath } from "./paths.js";
import { h, $, put, icon, empty, navigation } from "./dom.js";
import { openPrefs, separate } from "./prefs.js";
import { results, library } from "./browse.js";
import { network, added, onResize, searchInPlace } from "./network.js";
import { uploadFiles } from "./upload.js";
import { read } from "./read.js";
import { mountTray } from "./tray.js";

const main = $("#main");
let cleanup = null;
let token = 0;

export function go(url, { replace = false } = {}) {
  const target = sitePath(url);
  if (target !== location.pathname + location.search) history[replace ? "replaceState" : "pushState"]({}, "", target);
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
    session.guest ? h("a", { href: loginUrl() }, icon("user"), "登录") : h("a", { href: "/manager" }, icon("settings"), "管理"),
  ]);
  put($("#topbar"),
    h("a", { class: "brand", href: "/", "aria-label": "知识库" }, h("img", { src: "/static/art/reader.webp", alt: "", width: "30", height: "30" }), h("span", {}, "知识库")),
    h("a", { href: "/library", class: "nav", "aria-current": appPath() === "/library" ? "page" : null }, "全部文档"),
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
    // 访客进不了管理页，这个位置改成登录
    session.guest ? h("a", { href: loginUrl(), class: "nav", "aria-label": "登录，当前以访客身份浏览" }, icon("user"), "登录")
      : h("a", { href: "/manager", class: "nav" }, icon("settings"), "管理"),
    showSearch && h("button", { class: "btn quiet compact-nav", "aria-label": "快捷操作", "aria-haspopup": "dialog", onclick: shortcuts }, icon("menu")));
}

let session = null;
const isAdmin = () => session?.role === "admin";

// folder 为空时使用正在浏览的文件夹；都没有就由系统推荐，管理员确认后才保存
async function upload(files = [], folder = new URLSearchParams(location.search).get("folder")) {
  const saved = await uploadFiles(files, folder);
  if (saved.length && !added(saved)) route();
}

/* 找不到文档。不区分“不存在”和“没有对访客开放”，服务端对这两种情况的回答也是一样的 */
function missing() {
  return empty("找不到这份文档", session.guest ? "它可能已被清理、链接有误，或者需要登录后查看。" : "它可能已被清理，或者链接有误。",
    h("div", { class: "book-tools" }, session.guest && h("a", { class: "btn primary", href: loginUrl() }, "登录"),
      h("a", { class: "btn", href: "/library" }, "查看全部文档")));
}

async function route() {
  const mine = (token += 1);
  cleanup?.();
  cleanup = null;
  const path = appPath();
  const params = new URLSearchParams(location.search);
  const match = path.match(/^\/read\/([^/]+)$/);
  const isHome = !match && path !== "/library" && (!params.get("q")?.trim() || searchInPlace());
  topbar(session, !isHome);
  document.body.dataset.view = match ? "read" : isHome ? "home" : "browse";
  const ctx = {
    main, params, go, upload, missing,
    admin: isAdmin(),
    guest: session.guest,
    current: () => mine === token,
    onCleanup: (fn) => { const old = cleanup; cleanup = () => { old?.(); fn(); }; },
  };
  try {
    if (match) await read(ctx, decodeURIComponent(match[1]));
    else if (path === "/library") await library(ctx);
    else if (!isHome) await results(ctx);
    else await network(ctx);
  } catch (e) {
    if (e.name === "AbortError" || !ctx.current()) return;
    document.title = "知识库";
    put(main, e.status === 404 ? missing() : empty("内容没有加载出来", e.message, h("button", { class: "btn", onclick: route }, "重试")));
  }
}

document.addEventListener("click", (event) => {
  const a = event.target.closest("a[href]");
  if (!a || event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  if (a.target === "_blank" || a.hasAttribute("download") || a.origin !== location.origin) return;
  const path = appPath(a.pathname);
  if (!(path === "/" || path === "/library" || path?.startsWith("/read/"))) return;
  if (a.hash && a.pathname === location.pathname && a.search === location.search) return;
  event.preventDefault();
  scrollTo(0, 0);
  go(path + a.search);
});
addEventListener("popstate", route);
onResize(() => { if (appPath() === "/" && new URLSearchParams(location.search).get("q")) route(); }); // 结果留在首页，还是用单独的结果页
document.addEventListener("keydown", (event) => {
  if (event.key !== "/" || event.target.closest("input, textarea, select, dialog")) return;
  const input = $("input[type=search]");
  if (input) { event.preventDefault(); input.focus(); input.select(); }
});

try {
  session = await api("/auth/session", { redirect: false });
  separate(session.guest);
  if (session.can_read) mountTray();
  if (!session.can_read) toLogin();
  else await route();
} catch (e) {
  put(main, empty("知识库暂时打不开", e.message, h("button", { class: "btn", onclick: () => location.reload() }, "重试")));
}
