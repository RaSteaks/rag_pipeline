import { h, put, num, dateTime, ago, dialog } from "../dom.js";
import { heading, panel, facts, action, post, confirm, passwordField } from "./common.js";

const PHASES = [["fetching", "获取新代码"], ["stopping", "停止服务"], ["updating", "更新代码"], ["dependencies", "安装依赖"], ["restarting", "启动服务"], ["checking_models", "检查模型加载"]];
const ACTIVE = PHASES.map((p) => p[0]);

export default async function update(ctx) {
  const box = h("div", { class: "stack" });
  let wasActive = false;
  put(ctx.main, heading("代码更新", action("检查更新", async () => { await post("/update/check"); await refresh(); })), box);

  async function refresh() {
    const d = await ctx.get("/manager/update");
    if (!ctx.current()) return;
    const p = d.progress;
    const running = ACTIVE.includes(p.phase);
    // 更新完成后页面脚本也可能变了，重新载入一次
    if (wasActive && p.phase === "done") { location.reload(); return; }
    wasActive = running;
    const opened = box.querySelector("details.log")?.open;
    const log = p.log?.length > 0 && h("details", { class: "log", open: opened || p.phase === "failed" }, h("summary", {}, "更新记录"), h("pre", { tabindex: "0" }, p.log.join("\n")));
    put(box,
      running && panel("正在更新", h("p", {}, "期间页面会短暂断开，请不要关闭运行服务的电脑。"),
        h("ol", { class: "phases" }, PHASES.map(([id, label], i) => h("li", {
          class: i < ACTIVE.indexOf(p.phase) ? "done" : id === p.phase ? "now" : null, "aria-current": id === p.phase ? "step" : null }, label))), log),
      p.phase === "rolled_back" && h("div", { class: "notice warn" }, h("strong", {}, "上次更新没有成功，已恢复到原来的版本"), h("p", {}, p.error), log),
      p.phase === "failed" && h("div", { class: "notice error" }, h("strong", {}, p.to ? "更新失败，需要手动处理" : "上次操作没有成功"), h("p", {}, p.error), log),
      p.phase === "done" && p.to && h("div", { class: "notice" }, `${dateTime(p.finished_at)} 已更新到 ${p.to.slice(0, 7)}，服务和模型运行正常。`, log),
      panel("当前版本", facts([
        ["提交", h("code", {}, d.commit?.slice(0, 7) || "未知")], ["分支", d.branch || "未知"], ["跟踪", d.target],
        ["状态", d.behind ? `有 ${num(d.behind)} 个新提交` : d.checked_at && d.behind === 0 ? "已是最新" : "尚未检查"],
        d.checked_at && ["上次检查", ago(d.checked_at)],
      ])),
      d.block_reason && d.behind !== 0 && h("p", { class: "notice warn" }, d.block_reason),
      d.behind > 0 && panel(`可以更新的内容`,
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
      title: "更新并重启", submitText: "开始更新",
      body: [h("p", {}, `将更新到 ${d.target_commit.slice(0, 7)}，安装依赖后重启服务，并检查模型能否加载。如果出现问题，会自动恢复到当前版本。`), passwordField()],
      submit: (form) => post("/update/apply", { password: form.get("password"), expected_commit: d.target_commit }),
    });
    if (ok) { wasActive = true; await refresh().catch(() => {}); }
  }
  await ctx.poll(refresh, 2500);
}
