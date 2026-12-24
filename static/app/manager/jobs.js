import { query } from "../api.js";
import { h, put, dateTime, duration, empty, pager } from "../dom.js";
import { heading, action, post, jobActive, jobProgress, jobTag } from "./common.js";

export default async function jobs(ctx) {
  const limit = 30;
  const state = ctx.params.get("state") || "";
  const offset = Number(ctx.params.get("offset")) || 0;
  const box = h("div");
  put(ctx.main, heading("任务"),
    h("div", { class: "filters" }, h("select", { "aria-label": "状态", onchange: (e) => ctx.go(`/manager/jobs${query({ state: e.target.value })}`) },
      [["", "全部任务"], ["running", "进行中"], ["queued", "排队中"], ["failed", "失败"], ["succeeded", "已完成"], ["cancelled", "已取消"]]
        .map(([v, t]) => h("option", { value: v, selected: v === state }, t)))), box);
  async function refresh() {
    const data = await ctx.get(`/manager/jobs${query({ state, limit, offset: offset || "" })}`);
    if (!ctx.current()) return;
    if (!data.items.length) { put(box, empty("没有任务", "解析文档、构建索引和加载模型时，进度会显示在这里。")); return; }
    put(box, h("ul", { class: "job-list" }, data.items.map((j) => h("li", {},
      h("div", { class: "job-main" }, jobProgress(j), h("div", { class: "meta" }, jobTag(j), h("span", {}, dateTime(j.created_at)),
        j.finished_at && j.started_at && h("span", {}, `用时 ${duration(j.finished_at - j.started_at)}`))),
      h("div", { class: "actions" },
        jobActive(j) && j.cancellable && action("取消", async () => { await post(`/jobs/${j.job_id}/cancel`); await refresh(); }),
        ["failed", "cancelled"].includes(j.state) && action("重试", async () => { await post(`/jobs/${j.job_id}/retry`); await refresh(); }))))),
    pager({ total: data.total, limit, offset, go: (o) => ctx.go(`/manager/jobs${query({ state, offset: o || "" })}`) }));
  }
  await ctx.poll(refresh, 2500);
}
