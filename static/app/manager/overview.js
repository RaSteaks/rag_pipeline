import { h, put, num, duration } from "../dom.js";
import { heading, panel, facts, jobProgress, modelTag, action, post } from "./common.js";

export default async function overview(ctx) {
  const box = h("div", { class: "stack" });
  put(ctx.main, heading("概览"), box);
  await ctx.poll(async () => {
    const [d, jobs] = await Promise.all([ctx.get("/manager/overview"), ctx.get("/manager/jobs?state=running&limit=5")]);
    if (!ctx.current()) return;
    const steps = [];
    const waiting = d.alerts.some((a) => a.code === "index_outdated");
    if (d.models.embedding.state === "not_selected" && !waiting) steps.push(["选择 Embedding 模型", "/manager/models", "选好并构建索引后，才能按意思搜索。现在只能按关键词搜索。"]);
    if (!d.watcher.folders) steps.push(["添加文档文件夹", "/manager/folders", "里面的文档会自动收录。"]);
    if (!d.index.active_version && !steps.length && !d.index.building_job_id) steps.push(["构建索引", "/manager/models", "构建完成后就能按意思搜索。"]);
    put(box,
      d.alerts.length > 0 && h("ul", { class: "alerts" }, d.alerts.map((a) => h("li", { class: `notice ${a.level === "error" ? "error" : a.level === "warning" ? "warn" : ""}` },
        h("span", {}, a.message), a.section && h("a", { href: `/manager/${a.section}` }, "去处理")))),
      steps.length > 0 && panel("开始使用", h("ol", { class: "steps" }, steps.map(([t, href, text]) => h("li", {}, h("a", { href }, t), h("span", { class: "meta" }, text))))),
      d.watcher.activity && panel("正在收录文件", h("p", {}, `${d.watcher.activity.folder}：第 ${num(d.watcher.activity.done + 1)} / ${num(d.watcher.activity.total)} 份`),
        h("p", { class: "hint path" }, d.watcher.activity.current)),
      jobs.items.length > 0 && panel("正在处理", jobs.items.map(jobProgress),
        jobs.total + d.jobs.queued > jobs.items.length && h("a", { href: "/manager/jobs" }, `还有 ${num(jobs.total + d.jobs.queued - jobs.items.length)} 个任务`)),
      h("div", { class: "columns" },
        panel("知识库", facts([
          ["文档", num(d.index.documents)], ["切片", num(d.index.chunks)],
          ["监听", d.watcher.running ? `正在监听 ${num(d.watcher.folders)} 个文件夹` : "未运行"],
          d.jobs.failed > 0 && ["失败任务", h("a", { href: "/manager/jobs?state=failed" }, `${num(d.jobs.failed)} 个`)],
        ])),
        panel("模型", facts([
          ["Embedding", [modelTag(d.models.embedding), " ", d.models.embedding.name]],
          ["Reranker", [modelTag(d.models.reranker), " ", d.models.reranker.name]],
        ]), h("a", { href: "/manager/models" }, "查看模型与切片")),
        panel("服务", facts([
          ["版本", [d.service.version, d.service.commit && ` (${d.service.commit.slice(0, 7)})`]],
          ["已运行", duration(Date.now() / 1000 - d.service.started_at)],
          ["代码更新", d.update.behind ? h("a", { href: "/manager/update" }, `有 ${num(d.update.behind)} 个新提交`) : d.update.checked_at ? "已是最新" : "尚未检查"],
        ]))),
      h("div", { class: "actions" }, action("检查文件变化", () => post("/scan"), { success: "已开始检查全部文件夹" })));
  }, 4000);
}
