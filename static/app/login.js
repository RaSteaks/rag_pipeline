import { api } from "./api.js";
import { appPath, sitePath } from "./paths.js";
import { h, $, put, field } from "./dom.js";

const main = $("#main");

// 只允许跳回本站页面
function nextUrl() {
  const raw = new URLSearchParams(location.search).get("next");
  if (!raw) return sitePath("/manager");
  try {
    const url = new URL(raw, location.origin);
    // 规范化后再次确认没有跳出挂载目录，也不会回到登录页。
    const path = appPath(url.pathname);
    if (url.origin === location.origin && path && !path.startsWith("/login") && !path.startsWith("//")) return url.href;
  } catch { /* 地址无效时用默认页 */ }
  return sitePath("/manager");
}

const art = () => h("div", { class: "login-art" }, h("img", { src: "/static/art/login.webp", alt: "", width: "706", height: "792" }));

function render(session) {
  const setup = session.setup_required;
  const error = h("p", { class: "form-error", role: "alert", hidden: true });
  const button = h("button", { class: "btn primary", type: "submit" }, setup ? "创建管理员" : "登录");
  const form = h("form", { class: "login-form" },
    h("h1", {}, setup ? "创建管理员账户" : "登录"),
    setup && h("p", { class: "lead" }, "先在运行服务的电脑上取得设置码：它会显示在启动窗口里，也可以运行 ",
      h("code", {}, "python cli.py setup-code"), " 查看。"),
    setup && field("设置码", h("input", { name: "setup_code", required: true, autocomplete: "one-time-code", spellcheck: "false" })),
    field("用户名", h("input", { name: "username", required: true, autocomplete: "username", autocapitalize: "none", spellcheck: "false" })),
    field("密码", h("input", {
      name: "password", type: "password", required: true, minlength: setup ? "10" : null,
      autocomplete: setup ? "new-password" : "current-password",
    }), setup && "至少 10 位"),
    setup && field("再输入一次密码", h("input", { name: "repeat", type: "password", required: true, autocomplete: "new-password" })),
    error, button,
    session.guest
      ? h("a", { href: "/", class: "btn" }, "以访客身份浏览")
      : session.can_read && h("a", { href: "/", class: "back" }, "返回知识库"));

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const data = Object.fromEntries(new FormData(form));
    error.hidden = true;
    try {
      if (setup && data.password !== data.repeat) throw new Error("两次输入的密码不一致。");
      delete data.repeat;
      button.disabled = true;
      button.ariaBusy = "true";
      await api(setup ? "/auth/setup" : "/auth/login", { method: "POST", body: data, redirect: false });
      location.replace(nextUrl());
    } catch (e) {
      error.textContent = e.message;
      error.hidden = false;
      button.disabled = false;
      button.ariaBusy = null;
    }
  });
  put(main, art(), form);
  $("input", form).focus();
}

try {
  const session = await api("/auth/session", { redirect: false });
  if (session.role === "admin") location.replace(nextUrl());
  else render(session);
} catch (e) {
  put(main, art(), h("div", { class: "login-form" }, h("h1", {}, "无法登录"), h("p", {}, e.message),
    h("button", { class: "btn", onclick: () => location.reload() }, "重试")));
}
