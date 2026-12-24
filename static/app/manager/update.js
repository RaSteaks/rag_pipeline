import { api } from "../api.js";
import { h, put, num, dateTime, ago, dialog, toast } from "../dom.js";
import { heading, panel, facts, action, post, confirm, passwordField, updateLabel } from "./common.js";

const PHASES = [["fetching", "获取新代码"], ["stopping", "停止服务"], ["updating", "更新代码"], ["dependencies", "安装依赖"], ["restarting", "启动服务"], ["checking_models", "检查模型加载"]];
const ACTIVE = PHASES.map((p) => p[0]);
const MODES = {
  auto: ["自动", "沿用已有的 Git 和环境变量设置，缺少代理时读取系统代理。"],
  system: ["系统代理", "优先使用服务所在电脑的系统代理，覆盖 Git 中保存的代理。没有系统代理时使用代理环境变量。"],
  tun: ["TUN / 系统路由", "忽略应用层代理，交给系统路由。请先在代理客户端开启 TUN，否则会直接连接。"],
};

export default async function update(ctx) {
  const box = h("div", { class: "stack" });
  let wasActive = false;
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
        h("p", { class: "hint" }, "Git 的代理设置适用于 HTTP / HTTPS 仓库。保存后可点“检查更新”验证连接。"),
      ],
      submit: (form) => api("/manager/settings", { method: "PATCH", body: { download_proxy: form.get("mode") } }),
    });
    if (saved && ctx.current()) { toast("下载代理已保存，下次连接时生效"); await refresh(); }
  });
  put(ctx.main, heading("代码更新", network, action("检查更新", async () => { await post("/update/check"); await refresh(); })), box);

  async function refresh() {
    const d = await ctx.get("/manager/update");
    if (!ctx.current()) return;
    const p = d.progress;
    const running = ACTIVE.includes(p.phase);
    // 更新完成后页面脚本也可能变了，重新载入一次
    if (wasActive && p.phase === "done") { location.reload(); return; }
    // 单独检查远端也会经历 fetching → done，此时服务没有重启。
    wasActive = running && p.phase !== "fetching";
    // 连接超时时仍允许提前切换代理，当前检查沿用发起时的设置。
    network.disabled = wasActive;
    const checking = p.phase === "fetching";
    const opened = box.querySelector("details.log")?.open;
    const log = p.log?.length > 0 && h("details", { class: "log", open: opened || p.phase === "failed" }, h("summary", {}, "更新记录"), h("pre", { tabindex: "0" }, p.log.join("\n")));
    put(box,
      checking && panel("正在检查更新", h("p", {}, "正在获取远端分支的最新提交，请稍候。")),
      wasActive && panel("正在更新", h("p", {}, "期间页面会短暂断开，请不要关闭运行服务的电脑。"),
        h("ol", { class: "phases" }, PHASES.map(([id, label], i) => h("li", {
          class: i < ACTIVE.indexOf(p.phase) ? "done" : id === p.phase ? "now" : null, "aria-current": id === p.phase ? "step" : null }, label))), log),
      p.phase === "rolled_back" && h("div", { class: "notice warn" }, h("strong", {}, "上次更新没有成功，已恢复到原来的版本"), h("p", {}, p.error), log),
      p.phase === "failed" && h("div", { class: "notice error" }, h("strong", {}, p.to ? "更新失败，需要手动处理" : "上次操作没有成功"), h("p", {}, p.error), log),
      p.phase === "done" && p.to && h("div", { class: "notice" }, `${dateTime(p.finished_at)} 已更新到 ${p.to.slice(0, 7)}，服务和模型运行正常。`, log),
      panel("当前版本", facts([
        ["本地分支", d.branch || "未检出分支"], ["本地提交", h("code", {}, d.commit?.slice(0, 7) || "未知")],
        ["远端分支", d.target || "未确定"],
        d.checked_at && d.target_commit && !checking && ["远端提交", h("code", {}, d.target_commit.slice(0, 7))],
        ["下载代理", MODES[d.download_proxy][0]],
        ["状态", checking ? "正在检查" : updateLabel(d, d.commit)],
        d.checked_at && ["上次检查", ago(d.checked_at)],
      ])),
      !checking && d.block_reason && d.block_reason !== p.error && h("p", { class: "notice warn" }, d.block_reason),
      !checking && d.checked_at && d.behind > 0 && panel("远端新提交",
        d.files_changed != null && h("p", { class: "meta" }, `共改动 ${num(d.files_changed)} 个文件`),
        h("ul", { class: "commits" }, d.commits.map((c) => h("li", {}, h("code", {}, c.commit.slice(0, 7)), h("span", {}, c.subject),
          h("span", { class: "meta" }, [c.author, c.at && ago(c.at)].filter(Boolean).join("，"))))),
        h("div", { class: "actions" }, h("button", { class: "btn primary", disabled: !d.can_update || running, onclick: () => apply(d) }, "更新并重启"))),
      panel("服务", h("p", { class: "meta" }, "重启后会重新加载已选择的模型。"), h("div", { class: "actions" },
        action("重启服务", async () => { await confirm("重启服务？", "搜索和阅读会中断一小会儿。", "重启", () => post("/service/restart"), false); }),
        action("关闭服务", async () => { await confirm("关闭服务？", "关闭后无法在网页上重新启动，需要到运行服务的电脑上操作。", "关闭", () => post("/service/shutdown")); }, { kind: "danger" }))));
  }

  async function apply(d) {
    const ok = await dialog({
      title: "更新并重启", submitText: "开始更新", lockWhileSubmitting: true,
      body: [h("p", {}, `将本地分支 ${d.branch} 快进到 ${d.target} 的 ${d.target_commit.slice(0, 7)}，安装依赖后重启服务，并检查模型能否加载。如果出现问题，会自动恢复到当前版本。`), passwordField()],
      submit: (form) => post("/update/apply", { password: form.get("password"), expected_commit: d.target_commit, checked_at: d.checked_at }),
    });
    if (ok) { wasActive = true; await refresh().catch(() => {}); }
  }
  await ctx.poll(refresh, 2500);
}
