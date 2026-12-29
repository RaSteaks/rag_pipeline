import { api, isOffline, toLogin } from "./api.js";
import { appPath, sitePath } from "./paths.js";
import { h, $, put, icon, empty, dialog, field, toast, navigation } from "./dom.js";
import overview from "./manager/overview.js";
import models from "./manager/models.js";
import folders from "./manager/folders.js";
import files from "./manager/files.js";
import knowledge from "./manager/knowledge.js";
import jobs from "./manager/jobs.js";
import scheduler from "./manager/scheduler.js";
import indexes from "./manager/indexes.js";
import dependencies from "./manager/dependencies.js";
import update from "./manager/update.js";
import settings from "./manager/settings.js";
import logs from "./manager/logs.js";

const SECTIONS = [
  ["", "概览", overview], ["models", "模型与切片", models], ["folders", "文件夹", folders], ["files", "文件", files],
  ["knowledge", "知识治理", knowledge], ["jobs", "任务", jobs], ["scheduler", "调度与负载", scheduler], ["indexes", "索引版本", indexes], ["dependencies", "服务依赖", dependencies], ["update", "代码更新", update],
  ["settings", "设置", settings], ["logs", "日志", logs],
];

const main = $("#main");
let cleanups = [];
let token = 0;

const url = (id) => (id ? `/manager/${id}` : "/manager");

export function go(target) {
  const path = sitePath(target);
  if (path !== location.pathname + location.search) history.pushState({}, "", path);
  scrollTo(0, 0);
  return route();
}

function nav(active) {
  put($("#sections"), h("ul", {}, SECTIONS.map(([id, label]) => h("li", {},
    h("a", { href: url(id), "aria-current": id === active ? "page" : null }, icon(id || "overview"), label)))));
  $("[aria-current]", $("#sections"))?.scrollIntoView({ block: "nearest" });
}

// 同一栏目可能同时刷新模型和任务。各自恢复后才能撤掉离线提示。
const disconnected = new Set();
let offline = null;
function connection(source, ok) {
  if (ok) disconnected.delete(source);
  else disconnected.add(source);
  if (!disconnected.size) { offline?.remove(); offline = null; } else if (!offline) {
    offline = h("p", { class: "offline", role: "status" }, "与服务的连接中断，正在重试。更新或重启期间这是正常现象。");
    $("#topbar").after(offline);
  }
}

// 首次读取会话或栏目时，常规轮询尚未启动。只重试这条 GET，不重放表单或任务。
async function initialGet(path, options) {
  const source = Symbol();
  let delay = 1500;
  try {
    for (;;) {
      try {
        return await api(path, options);
      } catch (e) {
        if (!isOffline(e)) throw e;
        connection(source, false);
        await new Promise((resolve) => {
          const timer = setTimeout(done, delay);
          function done() {
            clearTimeout(timer);
            options.signal?.removeEventListener("abort", done);
            resolve();
          }
          options.signal?.addEventListener("abort", done, { once: true });
        });
        options.signal?.throwIfAborted();
        delay = Math.min(30000, delay * 2);
      }
    }
  } finally { connection(source, true); }
}

async function route() {
  const mine = (token += 1);
  cleanups.forEach((fn) => fn());
  cleanups = [];
  const path = appPath();
  const id = path.replace(/^\/manager\/?/, "").replace(/\/$/, "");
  const section = SECTIONS.find((s) => s[0] === id);
  nav(id);
  if (!section && path === "/manager/overview") { location.replace(sitePath("/manager")); return; }
  if (!section) { put(main, empty("没有这个栏目", "", h("a", { class: "btn", href: "/manager" }, "回到概览"))); return; }
  document.title = `${section[1]} - 管理`;
  const abort = new AbortController();
  cleanups.push(() => abort.abort());
  let initializing = true;
  const ctx = {
    main, go, params: new URLSearchParams(location.search), signal: abort.signal,
    current: () => mine === token,
    currentPage(total, limit) {
      if (!ctx.current()) return false;
      const offset = Number(ctx.params.get("offset"));
      if (offset > 0 && offset >= total) {
        // 筛选结果缩减时回到有效的末页，避免后退按钮再次打开空页。
        const last = Math.max(0, Math.ceil(total / limit) - 1) * limit;
        const target = new URL(location.href);
        if (last) target.searchParams.set("offset", last);
        else target.searchParams.delete("offset");
        history.replaceState({}, "", target);
        route();
        return false;
      }
      return true;
    },
    onCleanup: (fn) => cleanups.push(fn),
    get: (path) => initializing ? initialGet(path, { signal: abort.signal }) : api(path, { signal: abort.signal }),
    // 页面隐藏时暂停。单个任务可以在结束时停止轮询，无需等到切换栏目。
    poll(fn, ms, { optional = false } = {}) {
      if (abort.signal.aborted) return;
      initializing = false;
      let timer = null;
      const interval = () => typeof ms === "function" ? ms() : ms;
      let delay = interval();
      let running = false;
      let stopped = false;
      const run = async () => {
        clearTimeout(timer);
        if (stopped || running) return;
        if (!document.hidden) {
          running = true;
          try {
            await fn(stop);
            delay = interval();
            if (!optional) connection(stop, true);
          } catch (e) {
            if (stopped || e.name === "AbortError") return;
            if (!optional) connection(stop, !isOffline(e));
            if (!optional && e.code === "invalid_response" && delay === interval()) toast(e.message, "error");
            if (!isOffline(e) && e.code !== "invalid_response") console.warn(e);
            delay = Math.min(30000, delay * 2);
          } finally { running = false; }
        }
        if (!stopped) timer = setTimeout(run, delay);
      };
      const wake = () => { if (!document.hidden) run(); };
      const stop = () => {
        stopped = true;
        if (!optional) connection(stop, true);
        clearTimeout(timer);
        document.removeEventListener("visibilitychange", wake);
        abort.signal.removeEventListener("abort", stop);
      };
      document.addEventListener("visibilitychange", wake);
      abort.signal.addEventListener("abort", stop);
      return run();
    },
  };
  put(main, h("h1", {}, section[1]), h("p", { class: "loading" }, "正在读取"));
  try {
    await section[2](ctx);
  } catch (e) {
    if (e.name === "AbortError" || !ctx.current()) return;
    abort.abort();
    put(main, h("h1", {}, section[1]), empty("没有读取到数据", e.message, h("button", { class: "btn", onclick: route }, "重试")));
  } finally { initializing = false; }
}

async function logout() {
  try {
    const session = await api("/auth/logout", { method: "POST", redirect: false });
    if (session.role !== "anonymous") throw new Error("服务没有确认退出，请重试。");
  } catch (e) {
    toast(`退出登录失败，${e.message}`, "error");
    return;
  }
  location.assign(sitePath("/"));
}

function account(session) {
  return dialog({
    title: "账户", submitText: "保存修改",
    body: [
      field("用户名", h("input", { name: "username", value: session.username || "", autocomplete: "username", required: true })),
      field("新密码", h("input", { name: "new_password", type: "password", autocomplete: "new-password", minlength: "10" }), "至少 10 位；不修改请留空。修改后其他设备需要重新登录。"),
      field("当前密码", h("input", { name: "current_password", type: "password", autocomplete: "current-password", required: true })),
    ],
    submit: async (data) => {
      const body = { current_password: data.get("current_password") };
      if (data.get("username").trim() !== session.username) body.username = data.get("username").trim();
      if (data.get("new_password")) body.new_password = data.get("new_password");
      if (!body.username && !body.new_password) throw new Error("没有需要保存的修改。");
      await api("/manager/account", { method: "POST", body });
      toast("账户已更新");
      location.reload();
    },
  });
}

document.addEventListener("click", (event) => {
  const a = event.target.closest("a[href]");
  if (!a || event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  const path = appPath(a.pathname);
  if (a.origin !== location.origin || !/^\/manager(\/|$)/.test(path) || a.target === "_blank" || a.hasAttribute("download")) return;
  if (a.hash && a.pathname === location.pathname && a.search === location.search) return;
  event.preventDefault();
  go(path + a.search);
});
addEventListener("popstate", route);

try {
  const session = await initialGet("/auth/session", { redirect: false });
  if (session.role !== "admin") toLogin();
  else {
    put($("#topbar"), h("a", { class: "brand", href: "/manager", "aria-label": "管理" }, h("img", { src: "/static/art/manager.webp", alt: "", width: "30", height: "30" }), h("span", {}, "管理")),
      h("button", { class: "btn quiet compact-nav", "aria-label": "管理栏目", "aria-haspopup": "dialog",
        onclick: () => navigation("管理栏目", $("#sections ul").cloneNode(true)) }, icon("menu"), "栏目"),
      h("a", { class: "nav", href: "/", "aria-label": "返回知识库" }, h("span", { class: "wide" }, "返回"), "知识库"), h("span", { class: "spacer" }),
      h("button", { class: "btn quiet account", title: session.username, onclick: () => account(session) }, session.username || "账户"),
      h("button", { class: "btn quiet", onclick: logout }, "退出登录"));
    await route();
  }
} catch (e) {
  put(main, empty("管理页面暂时打不开", e.message, h("button", { class: "btn", onclick: () => location.reload() }, "重试")));
}
