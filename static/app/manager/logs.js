import { api, query } from "../api.js";
import { h, put, num, dateTime, empty, pager } from "../dom.js";
import { heading, action, confirm, table, cell } from "./common.js";
import retrieval from "./retrieval.js";
import { agentCalls } from "./agents.js";

export default async function logs(ctx) {
  const view = ctx.params.get("view") || "logs";
  const tabs = h("nav", { class: "tabs", "aria-label": "日志类型" },
    h("a", { href: "/manager/logs", "aria-current": view === "logs" ? "page" : null }, "运行日志"),
    h("a", { href: "/manager/logs?view=history", "aria-current": view === "history" ? "page" : null }, "搜索记录"),
    h("a", { href: "/manager/logs?view=agents", "aria-current": view === "agents" ? "page" : null }, "Agent 调用"),
    h("a", { href: "/manager/logs?view=retrieval", "aria-current": view === "retrieval" ? "page" : null }, "检索诊断"));
  const box = h("div");
  if (view === "retrieval" || view === "agents") {
    put(ctx.main, heading("日志"), tabs, box);
    return view === "agents" ? agentCalls(ctx, box) : retrieval(ctx, box);
  }
  if (view !== "history") {
    let refresh = null;
    const level = h("select", { "aria-label": "级别", onchange: () => refresh() },
      [["INFO", "全部"], ["WARNING", "警告和错误"], ["ERROR", "只看错误"], ["DEBUG", "包含调试信息"]].map(([v, t]) => h("option", { value: v }, t)));
    const pre = h("div", { class: "log-lines", tabindex: "0", role: "log", "aria-label": "运行日志" });
    put(box, h("div", { class: "filters" }, level), pre);
    let last = "";
    refresh = async () => {
      const data = await ctx.get(`/manager/logs${query({ limit: 400, min_level: level.value })}`);
      if (!ctx.current()) return;
      const key = `${level.value}:${data.items.length}:${data.items.at(-1)?.id ?? data.items.at(-1)?.ts}`;
      if (key === last) return;
      last = key;
      const bottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
      put(pre, data.items.length ? data.items.map((l) => h("p", { class: l.level.toLowerCase() },
        h("time", {}, new Date(l.ts * 1000).toLocaleTimeString("zh-CN", { hour12: false })), l.message)) : h("p", {}, "没有日志"));
      if (bottom) pre.scrollTop = pre.scrollHeight;
    };
    put(ctx.main, heading("日志"), tabs, box);
    await ctx.poll(refresh, 3000);
    return;
  }
  const limit = 50;
  const offset = Number(ctx.params.get("offset")) || 0;
  const keyword = ctx.params.get("keyword") || "";
  const input = h("input", { type: "search", value: keyword, placeholder: "按搜索内容筛选", "aria-label": "按搜索内容筛选" });
  const data = await ctx.get(`/manager/history${query({ limit, offset: offset || "", keyword })}`);
  if (!ctx.currentPage(data.total, limit)) return;
  put(box, h("form", { class: "filters", onsubmit: (e) => { e.preventDefault(); ctx.go(`/manager/logs${query({ view: "history", keyword: input.value.trim() })}`); } }, input,
    data.total > 0 && action("清空记录", async () => {
      if (await confirm("清空搜索记录？", "全部搜索记录会被删除，无法恢复。", "清空", () => api("/manager/history", { method: "DELETE" }))) ctx.go("/manager/logs?view=history");
    }, { kind: "danger" })),
  data.items.length ? table(["时间", "搜索内容", "结果", "用时"], data.items.map((r) => h("tr", {},
    cell("时间", h("span", { class: "nowrap" }, dateTime(r.created_at))), cell("搜索内容", h("a", { href: `/${query({ q: r.query })}` }, r.query)),
    cell("结果", `${num(r.count)} 条`),
    cell("用时", r.latency_ms != null && h("span", { class: "nowrap" }, `${num(Math.round(r.latency_ms))} 毫秒`)))), "搜索记录")
    : empty(keyword ? "没有匹配的记录" : "还没有搜索记录"),
  pager({ total: data.total, limit, offset, go: (o) => ctx.go(`/manager/logs${query({ view: "history", keyword, offset: o || "" })}`) }));
  put(ctx.main, heading("日志"), tabs, box);
}
