import { api } from "../api.js";
import { h, put, field, check, dialog, num, toast } from "../dom.js";
import { heading, panel, action, facts, table, cell, confirm, post } from "./common.js";

const names = ["网页交互", "实时查询", "批量研究", "后台任务"];
const levels = ["正常运行", "繁忙", "高负载", "过载", "内存紧张"];
const causes = { queue: "队列积压", models: "模型等待", failures: "推理异常", wait: "排队延迟",
  sqlite: "目录库等待", cpu: "CPU", memory: "系统内存", gpu: "显存" };

function edit(config) {
  const number = (key, label, min, max, value = config[key]) => field(label,
    h("input", { type: "number", required: true, min, max, name: key, value: String(value) }));
  const groups = [
    ["全局限额", [
      number("concurrent", "检索并发", 1, 32), number("read_concurrent", "阅读并发", 1, 32),
      number("per_minute", "每分钟总请求", 1, 60000), number("read_queue", "阅读等待上限", 0, 256),
      number("agent_queue", "单调用方等待上限", 1, 128), number("task_queue", "单任务等待上限", 1, 64),
      number("batch_ms", "向量批处理窗口（毫秒）", 0, 50),
    ]],
    ["查询队列", names.flatMap((name, i) => [
      number(`weights.${i}`, `P${i} ${name}权重`, 1, 100, config.weights[i]),
      i < 3 && number(`queue_sizes.${i}`, `P${i} 等待上限`, 0, 256, config.queue_sizes[i]),
      i < 3 && number(`wait_ms.${i}`, `P${i} 超时（毫秒）`, 1, 60000, config.wait_ms[i]),
    ])],
    ["单个 Agent 任务", [
      number("task_concurrent", "最大并发", 1, 32), number("task_queries", "查询次数", 1, 500),
      number("task_bytes", "累计上下文字节", 64, 8388608), number("task_model_calls", "模型调用次数", 1, 1000),
      number("task_seconds", "预算窗口（秒）", 1, 86400), number("repeat_limit", "连续相同查询", 1, 100),
      number("no_progress", "连续无新证据", 1, 100),
    ]],
    ["自动降级与恢复", [
      number("busy_percent", "繁忙阈值（%）", 1, 98), number("high_percent", "高负载阈值（%）", 2, 99),
      number("overload_percent", "过载阈值（%）", 3, 100), number("recovery_seconds", "恢复观察期（秒）", 1, 120),
    ]],
  ];
  return dialog({ title: "调整调度", wide: true, submitText: "保存并应用",
    body: [
      h("p", { class: "hint" }, "保存后对新请求生效。调低并发不会中断正在执行的请求。等待上限设为 0 时，没有空位就立即返回繁忙。"),
      groups.map(([title, inputs]) => h("fieldset", {}, h("legend", {}, title),
        h("div", { class: "grid-3" }, inputs))),
      check("auto_degrade", "自动降级", config.auto_degrade, "繁忙时减少扩展，高负载时暂停重排和批量查询，过载时仅执行关键词检索。"),
    ],
    submit: (form) => {
      const body = { auto_degrade: form.has("auto_degrade") };
      for (const [key, value] of form) {
        if (key === "auto_degrade") continue;
        const parts = key.split(".");
        if (parts.length === 1) body[key] = Number(value);
        else (body[parts[0]] ??= [])[Number(parts[1])] = Number(value);
      }
      if (!(body.busy_percent < body.high_percent && body.high_percent < body.overload_percent)) {
        throw new Error("繁忙、高负载、过载的阈值应依次升高。");
      }
      return api("/manager/scheduler", { method: "PUT", body });
    } });
}

function plot(points, key, label, unit) {
  const values = Array(60).fill(0);
  for (const sample of points) if (sample.age < 60) values[59 - sample.age] = sample[key];
  const peak = Math.max(...values);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 600 90");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  for (const [i, value] of values.entries()) {
    const height = peak ? 84 * value / peak : 0;
    const bar = document.createElementNS(svg.namespaceURI, "rect");
    bar.setAttribute("x", i * 10 + 1);
    bar.setAttribute("y", 88 - height);
    bar.setAttribute("width", 8);
    bar.setAttribute("height", height || 1);
    const title = document.createElementNS(svg.namespaceURI, "title");
    title.textContent = `${59 - i} 秒前 · ${value} ${unit}`;
    bar.append(title);
    svg.append(bar);
  }
  return h("div", { class: "schedule-chart" }, h("div", { class: "row" }, h("strong", {}, label),
    h("span", { class: "meta" }, `峰值 ${num(peak)} ${unit}`)), svg,
    h("div", { class: "row meta" }, "60 秒前", h("span", {}, "现在")));
}

function metrics(data, refresh) {
  const cfg = data.config;
  const counts = data.counts;
  const percent = (n) => `${num(n)}%`;
  const rejected = (counts.rejected || 0) + (counts.queue_timeout || 0);
  const stat = (label, value) => h("div", {}, h("span", { class: "meta" }, label), h("strong", {}, value));
  const namesByRole = { embedding: "向量模型", reranker: "重排模型", candidate: "候选模型" };
  return [
    panel(null, h("div", { class: "row" },
      h("div", { class: "actions" }, h("span", { class: `tag ${["good","warn","warn","bad","bad"][data.level]}` }, levels[data.level]),
        h("span", { class: "meta" }, data.reasons.map((reason) => causes[reason]).join(" · ") || (cfg.auto_degrade ? "自动降级已开启" : "自动降级已关闭"))),
      h("span", { class: "meta" }, "每 3 秒刷新")),
    h("div", { class: "schedule-stats" },
      stat("检索次数 / 秒", num(data.qps)), stat("检索执行中", `${data.active} / ${cfg.concurrent}`),
      stat("检索排队中", num(data.waiting)), stat("检索拒绝率", percent(counts.arrivals ? Math.round(1000 * rejected / counts.arrivals) / 10 : 0))),
    h("div", { class: "columns two" }, plot(data.trend, "count", "检索完成量", "次 / 秒"),
      plot(data.trend, "wait", "平均排队时间", "ms"))),
    panel("队列分配", h("div", { class: "schedule-queues" }, data.queues.map((row, i) =>
      h("div", {}, h("strong", {}, `${row.priority} · ${names[i]}`),
        h("progress", { value: row.waiting, max: row.capacity || 1, "aria-label": names[i] }),
        h("span", { class: "meta" }, `${row.active} 执行 · ${row.waiting} 等待 · 权重 ${cfg.weights[i]}`),
        h("span", { class: "hint" }, i === 3 ? "最多 64 个未完成任务" : `可等待 ${row.capacity} 个，最多 ${cfg.wait_ms[i] / 1000} 秒`)))),
      h("p", { class: "meta" }, `轻量阅读 · ${data.read_active} / ${cfg.read_concurrent} 执行，${data.read_waiting} / ${cfg.read_queue} 等待`)),
    h("div", { class: "columns two" }, panel("检索表现", facts([
      ["等待 P95 / P99", `${data.queue_ms.p95} / ${data.queue_ms.p99} ms`],
      ["执行 P95 / P99", `${data.execution_ms.p95} / ${data.execution_ms.p99} ms`],
      ["复用计算", `${counts.merged || 0} 次合并 · ${counts.cache_hits || 0} 次缓存命中`],
      ["降级 / 超时", `${counts.degraded || 0} / ${counts.queue_timeout || 0} 次`],
      ["向量批处理", `${data.inference.counts.embedding_requests || 0} 个请求 · ${data.inference.counts.embedding_batches || 0} 批`],
    ])), panel("推理资源", facts([
      ["主机 CPU / 内存", `${percent(data.cpu_percent)} / ${percent(data.memory_percent)}`],
      data.gpu_percent != null && ["独立显存占用", percent(data.gpu_percent)],
      ["目录库等待 P95", `${data.catalog_p95_ms} ms`],
      ...Object.entries(data.inference.workers).map(([role, w]) =>
        [namesByRole[role] || role, `${w.active} / ${w.limit} 执行 · ${w.waiting} 等待`]),
    ]), h("a", { href: "/manager/logs?view=retrieval" }, "查看检索诊断"))),
    panel("Agent 资源占用", data.agents.length ? table(["名称", "运行", "等待", "调度成本", "近一分钟调用", "重复率", "模型调用"], data.agents.map((agent) =>
      h("tr", {}, cell("名称", h("a", { href: `/manager/logs?view=agents&agent_id=${agent.agent_id}` }, agent.name)),
        cell("运行", agent.running), cell("等待", agent.queued), cell("调度成本", agent.cost),
        cell("近一分钟调用", agent.requests), cell("重复率", agent.requests ? percent(Math.round(agent.repeated * 100 / agent.requests)) : "—"),
        cell("模型调用", agent.models))), "Agent 资源占用")
      : h("p", { class: "meta" }, "当前没有 Agent 查询。"),
    h("div", { class: "actions" }, h("a", { href: "/manager/logs?view=agents" }, "查看调用记录"),
      h("a", { href: "/manager/settings?section=agents" }, "调整 Agent 优先级和限额"))),
    data.requests.length > 0 && panel("当前检索", table(["调用方", "任务 ID", "队列", "状态", "已用时间", "操作"], data.requests.map((r) =>
      h("tr", {}, cell("调用方", r.name), cell("任务 ID", r.task_id || "—"), cell("队列", r.priority),
        cell("状态", r.state === "running" ? "执行中" : "等待中"), cell("已用时间", `${num(r.elapsed_ms)} ms`),
        cell("操作", action("取消", async () => {
          const ok = await confirm("取消检索？", `此操作影响共享这次检索的 ${r.callers} 个请求。正在执行的模型调用会在返回后停止后续处理。`, "取消检索",
            () => post(`/scheduler/${r.id}/cancel`));
          if (ok && refresh) await refresh();
        }, { kind: "danger" })))), "当前检索")),
  ];
}

export default async function scheduler(ctx) {
  const box = h("div", { class: "stack" });
  let latest;
  const refresh = async () => {
    const data = await ctx.get("/manager/scheduler");
    if (!ctx.current()) return;
    latest = data.config;
    put(box, metrics(data, refresh));
  };
  put(ctx.main, heading("调度与负载", action("调整调度", async () => {
    if (!latest) return;
    if (await edit(latest)) { toast("调度设置已应用"); await refresh(); }
  }, { kind: "primary" })), box);
  await ctx.poll(refresh, 3000);
}
