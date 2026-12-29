import { query } from "../api.js";
import { h, put, bytes, num, dateTime, dialog, empty, pager, toast } from "../dom.js";
import { action, heading, facts, table, cell, post, confirm } from "./common.js";

const operations = {
  knowledge_changes: "变更影响", knowledge_events: "订阅来源变更",
  knowledge_share_evidence: "共享证据", knowledge_workspace: "协作工作区", knowledge_record_decision: "记录决策",
  knowledge_context: "获取上下文", knowledge_search: "搜索摘要", knowledge_list_folders: "文件夹列表",
  knowledge_list_documents: "文档列表", knowledge_get_outline: "读取目录", knowledge_read_section: "阅读章节",
  task_status: "查询任务状态", task_events: "订阅任务状态",
  knowledge_propose_memory: "提交记忆", knowledge_memory_status: "查询审核状态", other: "其他请求",
};

export async function agentCalls(ctx, box) {
  const limit = 30;
  const offset = Number(ctx.params.get("offset")) || 0;
  const agent = ctx.params.get("agent_id") || "";
  const task = ctx.params.get("task_id") || "";
  const url = (agent_id, task_id, start) => `/manager/logs${query({ view: "agents", agent_id, task_id, offset: start })}`;
  const data = await ctx.get(`/manager/agent-calls${query({ limit, offset, agent_id: agent, task_id: task })}`);
  if (!ctx.currentPage(data.total, limit)) return;
  const details = (row) => dialog({ title: operations[row.operation], cancelText: "关闭", body: [
    facts([["Agent", row.name], ["调用 ID", h("span", { class: "path" }, row.call_id)],
      ["任务 ID", row.task_id || "未提供"], ["HTTP 状态", row.status], ["用时", `${row.latency_ms} 毫秒`],
      ["模型调用", row.model_calls], ["返回大小", bytes(row.response_bytes)],
      row.details.scheduler && ["调度", `${row.details.scheduler.priority} · 等待 ${row.details.scheduler.queue_wait_ms} ms · 执行 ${row.details.scheduler.execution_ms} ms`],
      row.details.scheduler?.merged && ["合并请求", "是"],
      row.details.scheduler?.cached && ["复用完整结果", "是"],
      row.details.mode && ["检索", row.details.mode === "hybrid" ? "混合检索" : "关键词"],
      row.details.budget && ["上下文", `${row.details.budget.used} / ${row.details.budget.limit} 字节`],
      row.details.error && ["错误", row.details.error]]),
    row.details.sources?.map((source, i) => h("a", {
      href: `/read/${source.doc_id}?section=${source.section_id}` },
    `查看来源 ${source.citation || i + 1}${source.page_start ? " · 第 " + source.page_start + " 页" : ""}`)),
  ] });
  const input = h("input", { placeholder: "按任务 ID 筛选", "aria-label": "任务 ID", value: task });
  put(box, h("div", { class: "stack" },
    h("form", { class: "filters", onsubmit: (event) => { event.preventDefault(); ctx.go(url(agent, input.value.trim())); } },
      input, h("button", { class: "btn" }, "筛选"), (agent || task) && h("a", { href: url() }, "全部调用"),
      action("刷新", () => agentCalls(ctx, box))),
    h("p", { class: "meta" }, `共 ${num(data.total)} 次 · 失败 ${num(data.errors)} 次 · 重复检索 ${num(data.repeated)} 次 · 模型调用 ${num(data.model_calls)} 次 · 返回 ${bytes(data.response_bytes)}`),
    data.items.length ? table(["时间", "Agent", "操作", "状态", "用时", "返回", "详情"], data.items.map((row) =>
      h("tr", {}, cell("时间", dateTime(row.created_at)), cell("Agent", h("a", { href: url(row.agent_id, task) }, row.name)),
        cell("操作", operations[row.operation], row.repeated && h("span", { class: "tag" }, "重复")),
        cell("状态", h("span", { class: row.status >= 400 ? "tag bad" : "tag" }, row.status)),
        cell("用时", `${row.latency_ms} ms`), cell("返回", bytes(row.response_bytes)),
        cell("详情", action("详情", () => details(row))))), "Agent 调用") : empty("没有匹配的调用"),
    pager({ total: data.total, limit, offset, go: (start) => ctx.go(url(agent, task, start)) })));
}

export async function agentMemories(ctx) {
  const states = { pending: "待审核", approved: "已批准", rejected: "已驳回" };
  const state = ctx.params.get("state") || "pending";
  const offset = Number(ctx.params.get("offset")) || 0;
  const limit = 20;
  const url = (value, start) => `/manager/settings${query({ section: "memories", state: value, offset: start })}`;
  const data = await ctx.get(`/manager/agent-memories${query({ state, offset, limit })}`);
  if (!ctx.currentPage(data.total, limit)) return;
  const refresh = () => ctx.go(url(state, offset));
  const review = async (item) => {
    const note = await ctx.get(`/manager/agent-memories/${item.id}`);
    if (!ctx.current()) return;
    // Keep unreviewed Markdown inert and show the exact destination before publishing.
    const saved = await dialog({ title: note.title, wide: true, lockWhileSubmitting: true,
      body: [h("p", {}, `${note.agent} 提交到“${note.folder}”`),
        h("p", {class: "meta"}, [note.metadata?.memory_kind || "semantic", note.metadata?.project_id,
          note.metadata?.expires_on && "有效至 " + note.metadata.expires_on].filter(Boolean).join(" · ")),
        Object.keys(note.metadata?.revisions || {}).map((id) => h("a", {href: `/read/${id}`, target: "_blank", rel: "noopener"}, "将替代的记忆 " + id.slice(0,8))),
        Object.keys(note.metadata?.dependencies || {}).map((id) => h("a", {href: `/read/${id}`}, "查看依据 " + id.slice(0,8))),
        !!note.guest_access && h("p", { class: "notice warn" }, "此文件夹允许访客阅读。"),
        h("textarea", { class: "code", readonly: true, rows: "12", "aria-label": "记忆内容" }, note.content),
        h("p", { class: "hint" }, "批准后将在此文件夹新建 Markdown 文件并加入索引队列。请先核实内容和授权范围。")],
      submitText: "批准入库", submit: () => post(`/agent-memories/${item.id}/approve`) });
    if (saved) { toast("已加入入库队列"); refresh(); }
  };
  const reject = async (item) => {
    if (await confirm("驳回这条记忆？", `“${item.title}”的待审核正文将被清除。`, "驳回",
      () => post(`/agent-memories/${item.id}/reject`))) refresh();
  };
  put(ctx.main, heading("Agent 记忆", h("a", { href: "/manager/settings" }, "返回设置")),
    h("nav", { class: "tabs", "aria-label": "审核状态" }, Object.entries(states).map(([id, label]) =>
      h("a", { href: url(id), "aria-current": state === id ? "page" : null }, label))),
    data.items.length ? table(["标题", "Agent", "目标文件夹", "提交时间", "处理"], data.items.map((item) =>
      h("tr", {}, cell("标题", item.title), cell("Agent", item.agent), cell("目标文件夹", item.folder),
        cell("提交时间", dateTime(item.created_at)), cell("处理", state === "pending"
          ? h("div", { class: "actions" }, action("审核", () => review(item)), action("驳回", () => reject(item), { kind: "danger" }))
          : reviewed(item)))), "Agent 记忆") : empty("没有符合条件的记忆"),
    pager({ total: data.total, limit, offset, go: (start) => ctx.go(url(state, start)) }));
}

function reviewed(item) {
  if (item.state === "rejected") return "已驳回";
  if (item.document_status === "ready") return h("a", { href: `/read/${item.doc_id}` }, "查看原文");
  if (item.document_status === "failed") return h("a", { href: "/manager/files" }, "入库失败");
  if (!item.document_status || item.document_status === "deleted") return "文档已移除";
  return h("a", { href: "/manager/jobs" }, "入库中");
}
