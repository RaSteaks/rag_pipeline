import { api, isOffline } from "../api.js";
import { h, put, num, dateTime, ago, dialog, toast } from "../dom.js";
import { heading, panel, facts, action, post, confirm, passwordField, updateLabel } from "./common.js";

const PHASES = [["fetching", "获取远端提交"], ["unloading_models", "卸载模型"], ["stopping", "停止服务"], ["updating", "更新代码"], ["dependencies", "安装依赖"], ["restarting", "启动服务"], ["checking_models", "依次加载模型"]];
const ACTIVE = PHASES.map((p) => p[0]);
// 只支持 origin/main 的旧服务不返回 ahead。不能把它的结果当作其他分支的检查结果。
const mainOnly = (d) => d.ahead === undefined && d.branch !== "main";
const MODES = {
  auto: ["自动", "沿用已有的 Git 和环境变量设置，缺少代理时读取系统代理。"],
  system: ["系统代理", "优先使用服务所在电脑的系统代理，覆盖 Git 中保存的代理。没有系统代理时使用代理环境变量。"],
  tun: ["TUN / 系统路由", "忽略应用层代理，交给系统路由。请先在代理客户端开启 TUN，否则会直接连接。"],
};

export default async function update(ctx) {
  const box = h("div", { class: "stack" });
  let wasActive = false;
  let status;
  let pending = false;
  const network = action("下载代理", async () => {
    const settings = await ctx.get("/manager/settings");
    if (!ctx.current()) return;
    const saved = await dialog({
      title: "下载代理", submitText: "保存", lockWhileSubmitting: true,
      body: [
        h("p", {}, "用于 GitHub 代码更新、依赖安装和 MinerU 下载。不会修改系统或 Git 的全局设置。"),
        h("div", { class: "options" }, Object.entries(MODES).map(([value, [label, hint]]) =>
          h("label", { class: "option" },
            h("input", { type: "radio", name: "mode", value, checked: settings.download_proxy === value }),
            h("span", {}, h("strong", {}, label), h("span", { class: "hint" }, hint))))),
        h("p", { class: "hint" }, "Git 的代理设置适用于 HTTP / HTTPS 仓库。保存后可点“获取远端”验证连接。"),
      ],
      submit: (form) => api("/manager/settings", { method: "PATCH", body: { download_proxy: form.get("mode") } }),
    });
    if (saved && ctx.current()) { toast("下载代理已保存，下次连接时生效"); await refresh(); }
  });
  const fetchButton = h("button", { class: "btn", disabled: true, onclick: () => synchronize(false) }, "获取远端（Fetch）");
  const pullButton = h("button", { class: "btn primary", disabled: true, onclick: () => synchronize(true) }, "拉取并重启（Pull）");
  put(ctx.main, heading("代码更新", network, h("div", { class: "actions" }, fetchButton, pullButton)), box);

  async function synchronize(pull) {
    // 两个按钮共用一次操作，轮询期间也不能重复提交。
    const button = pull ? pullButton : fetchButton;
    button.ariaBusy = "true";
    pending = true;
    enableActions();
    try {
      // 静态文件可能先于 Python 服务更新。兼容已支持分支跟踪的旧接口。
      const path = status.supervised === undefined ? "/update/check" : "/update/fetch";
      // 对已展示的版本直接确认，提交密码时服务端还会再 fetch 一次。
      const d = pull && status.can_update ? status : await post(path);
      if (!ctx.current()) return;
      render(d);
      if (pull && d.can_update) {
        button.ariaBusy = null;
        await apply(d);
      } else if (d.target_commit) toast(`已获取 ${d.target}，${updateLabel(d, d.commit)}`);
    } catch (e) {
      if (ctx.current() && e.name !== "AbortError") toast(e.message, "error");
    } finally {
      button.ariaBusy = null;
      pending = false;
      if (ctx.current()) enableActions();
    }
  }

  function enableActions() {
    fetchButton.disabled = pending || wasActive || status.progress.phase === "fetching" || mainOnly(status);
    pullButton.disabled = fetchButton.disabled || status.supervised === false || Boolean(status.block_reason && status.target_commit);
  }

  async function refresh() {
    const d = await ctx.get("/manager/update");
    if (ctx.current()) render(d);
  }

  function render(d) {
    status = d;
    const p = d.progress;
    const running = ACTIVE.includes(p.phase);
    const oldService = mainOnly(d);
    // 旧父进程的失败记录会保留到下一次获取，完整重启后也可能读到。
    const oldSupervisor = p.phase === "failed" && p.error === "请切换到 main 分支后再更新。";
    // 更新完成后页面脚本也可能变了，重新载入一次
    if (wasActive && p.phase === "done") { location.reload(); return; }
    // 单独检查远端也会经历 fetching → done，此时服务没有重启。
    wasActive = running && p.phase !== "fetching";
    enableActions();
    // 连接超时时仍允许提前切换代理，当前检查沿用发起时的设置。
    network.disabled = wasActive;
    const checking = p.phase === "fetching";
    const steps = p.to ? PHASES : PHASES.filter(([id]) => ["stopping", "restarting", "checking_models"].includes(id));
    const currentStep = steps.findIndex(([id]) => id === p.phase);
    const opened = box.querySelector("details.log")?.open;
    const log = p.log?.some((line) => line !== p.error) && h("details", { class: "log", open: opened || p.phase === "failed" }, h("summary", {}, "更新记录"), h("pre", { tabindex: "0" }, p.log.join("\n")));
    put(box,
      checking && panel("正在获取远端提交", h("p", {}, "只刷新远端分支，工作区保持不变。")),
      wasActive && panel(p.to ? "正在更新" : "正在重启", h("p", {}, "期间页面会短暂断开，请不要关闭运行服务的电脑。"),
        h("ol", { class: "phases" }, steps.map(([id, label], i) => {
          const current = i === currentStep;
          const text = current && id === "checking_models" ? p.log?.at(-1) || label : label;
          return h("li", { class: i < currentStep ? "done" : current ? "now" : null, "aria-current": current ? "step" : null }, text);
        })), log),
      p.phase === "rolled_back" && h("div", { class: "notice warn" }, h("strong", {}, "上次更新没有成功，已恢复到原来的版本"), h("p", {}, p.error), log),
      p.phase === "failed" && !oldSupervisor && h("div", { class: "notice error" }, h("strong", {}, p.to ? "上次代码更新未完成" : "上次操作没有成功"), h("p", {}, p.error), log),
      p.phase === "done" && p.to && h("div", { class: "notice" }, `${dateTime(p.finished_at)} 已更新到 ${p.to.slice(0, 7)}，服务和模型运行正常。`, log),
      panel("当前版本", h("p", { class: "meta" }, "获取只刷新远端提交。确认拉取后，服务会先卸载模型，再更新代码并自动重启。"), facts([
        ["本地分支", d.branch || "未检出分支"], ["本地提交", h("code", {}, d.commit?.slice(0, 7) || "未知")],
        d.started_commit && d.started_commit !== d.commit && ["启动时提交", [h("code", {}, d.started_commit.slice(0, 7)), "（本地代码已变化）"]],
        !oldService && ["远端分支", d.target || "未确定"],
        !oldService && d.checked_at && d.target_commit && !checking && ["远端提交", h("code", {}, d.target_commit.slice(0, 7))],
        ["下载代理", MODES[d.download_proxy || "auto"][0]],
        ["状态", checking ? "正在获取远端提交" : updateLabel(d, d.commit)],
        d.checked_at && ["上次检查", ago(d.checked_at)],
      ])),
      (oldService || oldSupervisor) && h("div", { class: "notice warn" },
        h("strong", {}, oldService ? "当前服务的旧版更新程序只支持 main。" : "上次拉取使用的旧版更新程序只支持 main。"),
        h("p", {}, "请在服务所在电脑上停止旧的 supervisor.py，再用 python supervisor.py 启动。网页上的“重启服务”只重启子进程。"),
        !oldService && h("p", {}, "如果已完整重启，请点“获取远端”重新检查。")),
      !oldService && !checking && d.block_reason && d.block_reason !== p.error && h("p", { class: "notice warn" }, d.block_reason),
      !oldService && !checking && d.checked_at && d.behind > 0 && panel("远端新提交",
        d.files_changed != null && h("p", { class: "meta" }, `共改动 ${num(d.files_changed)} 个文件`),
        h("ul", { class: "commits" }, d.commits.map((c) => h("li", {}, h("code", {}, c.commit.slice(0, 7)), h("span", {}, c.subject),
          h("span", { class: "meta" }, [c.author, c.at && ago(c.at)].filter(Boolean).join("，")))))),
      panel("服务", h("p", { class: "meta" }, "重启后依次加载已选择的 Embedding、Reranker 和候选 Embedding 模型。"), h("div", { class: "actions" },
        action("重启服务", async () => { await confirm("重启服务？", "搜索和阅读会中断一小会儿。", "重启", () => post("/service/restart"), false); }),
        action("关闭服务", async () => { await confirm("关闭服务？", "关闭后无法在网页上重新启动，需要到运行服务的电脑上操作。", "关闭", () => post("/service/shutdown")); }, { kind: "danger" }))));
  }

  async function apply(d) {
    const ok = await dialog({
      title: "拉取并重启", submitText: "确认拉取", lockWhileSubmitting: true,
      body: [facts([
        ["本地", [d.branch, " ", h("code", {}, d.commit.slice(0, 7))]],
        ["远端", [d.target, " ", h("code", {}, d.target_commit.slice(0, 7))]],
        ["变更", `${num(d.behind)} 个新提交，${num(d.files_changed)} 个文件`],
      ]), h("p", {}, "核对远端提交后，服务会先卸载模型，再更新代码、安装依赖并自动重启。重启后按顺序恢复模型。服务启动失败或原先就绪的模型未恢复时，会尝试回滚。"), passwordField()],
      submit: async (form) => {
        try {
          return await post(d.supervised === undefined ? "/update/apply" : "/update/pull", {
            password: form.get("password"), expected_commit: d.target_commit, checked_at: d.checked_at,
          });
        } catch (e) {
          // 版本冲突后旧确认不能重试，回到最新的分支和提交列表。
          if (e.status !== 409) throw e;
          await refresh();
          if (status.progress.error !== e.message) toast(e.message, "error");
          return null;
        }
      },
    });
    if (!ok) return;
    wasActive = true;
    try {
      await refresh();
    } catch (e) {
      // 重启时可能已经断线，后续轮询会在服务就绪后重新载入页面。
      if (!isOffline(e)) throw e;
    }
  }
  await ctx.poll(refresh, 2500);
}
