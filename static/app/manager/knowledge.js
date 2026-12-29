import { api, query } from "../api.js";
import { h, put, field, check, dateTime, dialog, empty, pager, toast } from "../dom.js";
import { heading, panel, action, table, cell, post, confirm, follow } from "./common.js";

const base = "/manager/knowledge";
const pageSize = 30;
const tabs = { sources: "来源与版本", verify: "证据核验", changes: "依赖变更", boards: "工作区", gaps: "知识缺口", snapshots: "快照回放" };
const types = {
  document: "普通文档",
  specification: "正式规范",
  manual: "技术手册",
  procedure: "操作流程",
  research: "研究资料",
  memory: "记忆",
  external: "外部资料",
};
const states = { unverified: "未核验", draft: "草稿", approved: "已审批", retired: "已停用" };
const stateNames = {
  ...states,
  sufficient: "证据充足",
  insufficient: "证据不足",
  needs_review: "待复核",
  outdated: "已失效",
  superseded: "已替代",
  deleted: "已删除",
  not_yet_effective: "未生效",
  partial: "不完整",
  supported: "有依据",
  missing: "缺失",
  explicitly_unknown: "尚未确定",
  conflicting: "冲突",
  contradicted: "明确否定",
  out_of_scope: "对象不符",
  covered: "已覆盖",
  counterevidence: "发现反例",
  none_found: "未发现反例",
  skipped: "已跳过",
};
const term = { audio_sample_rate: "音频采样率", video_codec: "视频编码", frame_rate: "帧率", bit_rate: "码率", resolution: "分辨率", bit_depth: "位深" };
const url = (view, params = {}) => base + query({ view, ...params });
const link = (id, title) => h("a", { href: `/read/${id}`, target: "_blank", rel: "noopener" }, title || id.slice(0, 10));
const json = (data) => h("pre", {}, JSON.stringify(data, null, 2));
const actions = (...buttons) => cell("操作", h("div", { class: "actions" }, buttons));
const list = (text) => text.split(/[\s,，]+/).filter(Boolean);
const select = (name, choices, value) =>
  h(
    "select",
    { name },
    Object.entries(choices).map(([id, title]) => h("option", { value: id, selected: id === value }, title))
  );
const tag = (value) =>
  h("span", { class: "tag" + (["approved", "supported", "covered", "sufficient"].includes(value) ? " good" : " warn") }, stateNames[value] || value);

export default async function knowledge(ctx) {
  const view = ctx.params.get("view") || "sources";
  const box = h("div", { class: "stack" });
  put(
    ctx.main,
    heading("知识治理", h("a", { href: "/manager/settings?section=memories" }, "审核记忆")),
    h(
      "nav",
      { class: "tabs governance-tabs", "aria-label": "知识治理" },
      Object.entries(tabs).map(([id, text]) => h("a", { href: url(id), "aria-current": view === id ? "page" : null }, text))
    ),
    box
  );
  const pages = { sources, verify, changes, boards, gaps, snapshots };
  await (Object.hasOwn(pages, view) ? pages[view] : sources)(ctx, box);
}

async function sources(ctx, box) {
  const q = ctx.params.get("q") || "";
  const offset = Number(ctx.params.get("offset")) || 0;
  const data = await ctx.get(base + "/sources" + query({ q, offset, limit: pageSize }));
  if (!ctx.currentPage(data.total, pageSize)) return;
  const filter = h("input", { type: "search", placeholder: "按文档标题查找", value: q, "aria-label": "文档标题" });
  const history = async (row) => {
    const result = await ctx.get(base + "/sources/" + row.doc_id + "/history");
    await dialog({
      title: row.title,
      cancelText: "关闭",
      body: result.items.length
        ? result.items.map((item) =>
            h(
              "details",
              {},
              h("summary", {}, dateTime(item.created_at), " · ", item.profile.version || "未标版本", " · ", states[item.profile.status]),
              json(item.profile)
            )
          )
        : "还没有来源变更。",
    });
  };
  const edit = async (row) => {
    const current = row.profile;
    const input = (key, title, type = "text") => field(title, h("input", { type, name: key, value: current[key] ?? "" }));
    const saved = await dialog({
      title: "审核来源",
      wide: true,
      submitText: "保存档案",
      lockWhileSubmitting: true,
      body: [
        h("div", {}, link(row.doc_id, row.title), h("p", { class: "path" }, row.doc_id)),
        h(
          "div",
          { class: "grid-3" },
          field("来源类型", select("source_type", types, current.source_type)),
          field("审核状态", select("status", states, current.status)),
          field("优先级", h("input", { type: "number", min: 0, max: 100, name: "authority", value: String(current.authority), required: true })),
          input("project_id", "适用项目"),
          input("subject", "适用对象"),
          input("version", "业务版本"),
          input("effective_from", "生效日", "date"),
          input("effective_until", "有效至", "date")
        ),
        input("supersedes", "替代同文件夹文档 ID"),
        field("依赖的文档 ID", h("textarea", { rows: 2, name: "dependencies" }, current.dependencies.join("\n")), "每行一个。重新审批前请核对上游的当前版本。"),
        h("p", { class: "hint" }, "只有审批通过且在有效期内的来源可按优先级裁决。数值越大优先级越高，同级冲突保留。"),
      ],
      submit: (form) => {
        const body = {
          ...Object.fromEntries(form),
          revision: current.revision,
          stamp: current.stamp,
          authority: Number(form.get("authority")),
          memory_kind: current.memory_kind,
          dependencies: list(form.get("dependencies")),
        };
        for (const key of ["effective_from", "effective_until", "supersedes"]) body[key] ||= null;
        return api(base + "/sources/" + row.doc_id, { method: "PUT", body });
      },
    });
    if (saved && ctx.current()) {
      toast("来源档案已保存");
      await sources(ctx, box);
    }
  };
  const progress = h("div");
  put(
    box,
    h(
      "form",
      {
        class: "filters",
        onsubmit: (event) => {
          event.preventDefault();
          ctx.go(url("sources", { q: filter.value.trim() }));
        },
      },
      filter,
      h("button", { class: "btn" }, "查找"),
      action("补齐旧文档条目", async () => {
        const job = await post("/knowledge/backfill");
        follow(ctx, job.job_id, progress, (result) => {
          if (result.state !== "failed") return sources(ctx, box);
        });
      })
    ),
    progress,
    data.pending_chunks > 0 && h("p", { class: "notice warn" }, `还有 ${data.pending_chunks} 个旧切片没有知识条目。补齐后再核验正式参数。`),
    data.items.length
      ? table(
          ["文档", "来源", "项目", "版本", "状态", "操作"],
          data.items.map((row) =>
            h(
              "tr",
              {},
              cell("文档", link(row.doc_id, row.title), h("span", { class: "hint" }, row.folder)),
              cell("来源", types[row.profile.source_type]),
              cell("项目", row.profile.project_id || "—"),
              cell("版本", row.profile.version || "—"),
              cell("状态", tag(row.profile.effective)),
              actions(
                action("审核", () => edit(row)),
                action("历史", () => history(row))
              )
            )
          ),
          "来源档案"
        )
      : empty("没有可审核的文档", "先完成文件收录。"),
    pager({ limit: pageSize, offset, total: data.total, go: (start) => ctx.go(url("sources", { offset: start, q })) })
  );
}

function packet(data) {
  const detail = data.analysis;
  return [
    panel(
      "核验结果",
      h(
        "div",
        { class: "actions" },
        tag(data.status),
        data.decision.can_prefill ? "可以预填" : "不能直接预填",
        data.decision.requires_approval && "执行前需另行授权",
        data.condensed && "已摘录",
        data.budget.truncated && "预算截短"
      ),
      data.missing.length > 0 &&
        h("p", { class: "notice warn" }, data.missing.map((m) => m.replace(/（([a-z_]+)）/g, (_, k) => "（" + (stateNames[k] || k) + "）")).join(" · ")),
      data.checks.some((check) => check.limited) &&
        h("p", { class: "notice warn" }, "部分事实尚未提取或候选数量超出上限。请补齐旧文档条目，或缩小查询范围后再核验。"),
      data.checks.length > 0 &&
        table(
          ["属性", "核验", "确认值", "引用"],
          data.checks.map((c) =>
            h(
              "tr",
              {},
              cell("属性", term[c.property] || c.property),
              cell("核验", tag(c.status)),
              cell("确认值", c.value == null ? "—" : `${c.value} ${c.unit || ""}`),
              cell("引用", c.citations.join("、") || "—")
            )
          ),
          "事实核验"
        ),
      data.research.map((r) =>
        h(
          "div",
          {},
          h("p", {}, tag(r.status), " ", r.question, r.citations.length ? " [" + r.citations.join(", ") + "]" : ""),
          r.checks?.map((c) => h("span", { class: "hint" }, term[c.property] || c.property, " · ", stateNames[c.status] || c.status))
        )
      ),
      h("p", { class: "meta" }, `${data.route} · ${data.mode} · ${data.budget.used} / ${data.budget.limit} 字节`)
    ),
    detail.totals &&
      panel(
        "可见范围统计",
        h("p", {}, `${detail.totals.documents} 份文档 · 已提取 ${detail.indexed} / ${detail.totals.chunks} 个切片`),
        h(
          "div",
          { class: "actions" },
          detail.themes.map((t) => h("span", { class: "tag" }, term[t.term] || t.term, " · ", t.documents))
        ),
        detail.groups?.length > 0 &&
          h(
            "details",
            {},
            h("summary", {}, "实体群组"),
            detail.groups.map((g) => h("p", {}, g.members + " 个实体 · " + g.representatives.join("、")))
          ),
        h("details", {}, h("summary", {}, "格式、月份和数值"), json({ formats: detail.formats, timeline: detail.timeline, values: detail.values }))
      ),
    detail.edges &&
      panel(
        "关系路径",
        detail.edges.length
          ? detail.edges.map((edge) => h("p", {}, `第 ${edge.depth} 跳 · ${edge.subject} → ${edge.predicate} → ${edge.object} · `, link(edge.doc_id, "原文")))
          : "未发现明确关系。"
      ),
    detail.matches && panel("图片匹配", json(detail.matches)),
    data.evidence.length > 0 &&
      panel(
        "引用原文",
        data.evidence.map((item) =>
          h(
            "div",
            { class: "stack" },
            h(
              "div",
              { class: "actions" },
              link(item.doc_id, `[${item.citation}] ${item.doc_title}`),
              tag(item.source.effective),
              item.media.map((m) => (m.start ? m.start + (m.end ? " – " + m.end : "") : m.type))
            ),
            h("pre", {}, item.content)
          )
        )
      ),
    data.facts.length > 0 && h("details", {}, h("summary", {}, "查看事实、条件和依据"), json(data.facts)),
  ];
}

async function verify(ctx, box) {
  const out = h("div", { class: "stack" });
  const submit = h("button", { class: "btn primary", type: "submit" }, "检索并核验");
  const form = h(
    "form",
    {
      class: "panel",
      onsubmit: async (event) => {
        event.preventDefault();
        const d = new FormData(form);
        const body = {
          query: d.get("query").trim(),
          route: d.get("route"),
          purpose: d.get("purpose"),
          context_mode: d.get("context_mode"),
          questions: d
            .get("questions")
            .split("\n")
            .map((q) => q.trim())
            .filter(Boolean),
          snapshot: d.has("snapshot"),
          properties: list(d.get("properties")),
          project_id: d.get("project_id").trim(),
          subject: d.get("subject").trim(),
          media_kind: d.get("media_kind") || null,
          similar_to: d.get("similar_to").trim() || null,
          as_of: d.get("as_of") || null,
        };
        submit.disabled = true;
        put(out, h("p", { class: "meta" }, "正在检索…"));
        try {
          const data = await api("/context", { method: "POST", body, signal: ctx.signal });
          if (ctx.current()) put(out, packet(data), data.snapshot_id && h("a", { href: url("snapshots", { id: data.snapshot_id }) }, "快照已保存，查看回放"));
        } catch (e) {
          if (ctx.current()) put(out, h("p", { class: "form-error", role: "alert" }, e.message));
        } finally {
          submit.disabled = false;
        }
      },
    },
    field(
      "问题",
      h(
        "textarea",
        { name: "query", rows: 2, required: true, maxlength: 1024, placeholder: "例如 A 项目交付母版的音频采样率是多少？" },
        ctx.params.get("q") || ""
      )
    ),
    h(
      "div",
      { class: "grid-3" },
      field(
        "查询方式",
        select("route", {
          auto: "自动选择",
          facts: "结构化事实",
          keyword: "关键词",
          hybrid: "混合检索",
          graph: "实体关系",
          global: "全库分析",
          memory: "历史记忆",
          media: "图片、表格与字幕",
          live: "实时工具",
          skip: "无需检索",
        })
      ),
      field("任务目标", select("purpose", { answer: "回答问题", configure: "填写参数", execute: "准备执行" })),
      field("上下文", select("context_mode", { balanced: "均衡", brief: "摘录", research: "研究与反查", audit: "审计" }))
    ),
    h(
      "details",
      {},
      h("summary", {}, "限定范围与补查"),
      h(
        "div",
        { class: "grid-3" },
        field("项目", h("input", { name: "project_id" })),
        field("对象", h("input", { name: "subject", placeholder: "master 或 proxy" })),
        field("适用日期", h("input", { name: "as_of", type: "date" })),
        field("属性名", h("input", { name: "properties", placeholder: "例如 frame_rate" })),
        field("媒体类型", select("media_kind", { "": "不限", image: "图片", subtitle: "字幕", video: "视频帧", table: "表格", formula: "公式", code: "代码" })),
        field("相似图片的文档 ID", h("input", { name: "similar_to" }))
      ),
      field("补查问题", h("textarea", { rows: 3, name: "questions", placeholder: "每行一个，最多 6 个" }))
    ),
    h("div", { class: "actions" }, submit, check("snapshot", "保存审计快照", false, "包含问题和原文，仅管理员可回放。"))
  );
  put(box, form, out);
}

async function changes(ctx, box) {
  const data = await ctx.get(base + "/changes");
  if (!ctx.current()) return;
  const showDelta = (row) =>
    dialog({
      title: row.title || "事实变化",
      cancelText: "关闭",
      body: [
        h("p", { class: "hint" }, "各项按属性、项目、对象、条件、数值和单位排列。"),
        h("strong", {}, "移除"),
        json(row.delta.removed),
        h("strong", {}, "新增"),
        json(row.delta.added),
        row.delta.limited && h("p", { class: "notice warn" }, "只显示部分变化，请回读原文。"),
      ],
    });
  put(
    box,
    h(
      "div",
      { class: "actions" },
      action("刷新", () => changes(ctx, box)),
      h("a", { href: url("sources") }, "复核来源")
    ),
    panel(
      `上游变更影响 ${data.total_review} 份文档`,
      data.review.length ? data.review.map((r) => h("p", {}, link(r.doc_id), " 依赖 ", link(r.cause))) : "没有待复核的依赖。"
    ),
    data.tasks.length > 0 &&
      panel(
        "待复核的快照",
        data.tasks.map((r) => h("a", { href: url("snapshots", { id: r.id }) }, r.task_id || r.id.slice(0, 10), " · ", dateTime(r.created_at)))
      ),
    data.items.length
      ? table(
          ["时间", "文档", "变化", "新标识"],
          data.items.map((r) =>
            h(
              "tr",
              {},
              cell("时间", dateTime(r.created_at)),
              cell("文档", link(r.doc_id, r.title)),
              cell("变化", { profile: "档案变更", revision: "正文修订", removed: "移除" }[r.kind]),
              cell("新标识", r.current?.slice(0, 12) || "—", r.delta && action("事实变化", () => showDelta(r)))
            )
          ),
          "变更记录"
        )
      : empty("还没有变更记录")
  );
}

async function gaps(ctx, box) {
  const data = await ctx.get(base + "/gaps");
  if (!ctx.current()) return;
  put(
    box,
    data.items.length
      ? table(
          ["问题", "次数", "建议", "处理"],
          data.items.map((r) =>
            h(
              "tr",
              {},
              cell("问题", h("a", { href: url("verify", { q: r.query }) }, r.query)),
              cell("次数", r.occurrences),
              cell("建议", r.suggestion),
              cell(
                "处理",
                action("已处理", async () => {
                  await post("/knowledge/gaps/resolve", { query: r.query, kind: r.kind, fields: r.fields });
                  if (ctx.current()) await gaps(ctx, box);
                })
              )
            )
          ),
          "待处理知识缺口"
        )
      : empty("没有待处理的知识缺口")
  );
}

async function boards(ctx, box) {
  const [data, library, agents] = await Promise.all([ctx.get(base + "/workspaces"), ctx.get("/manager/folders?limit=500"), ctx.get("/manager/agent-tokens")]);
  if (!ctx.current()) return;
  const folders = Object.fromEntries(library.items.filter((r) => r.enabled).map((f) => [f.id, f.name]));
  const edit = async (item) => {
    const folder = select("folder_id", folders, item?.folder_id);
    folder.disabled = !!item;
    const members = h("div", { class: "types" });
    const refresh = () =>
      put(
        members,
        agents.items
          .filter((a) => a.folder_ids.includes(folder.value) && a.permissions.includes("knowledge.context") && a.permissions.includes("knowledge.collaborate"))
          .map((a) => h("label", {}, h("input", { type: "checkbox", name: "members", value: a.id, checked: item?.members.includes(a.id) }), a.name))
      );
    folder.onchange = refresh;
    refresh();
    const saved = await dialog({
      title: item ? "编辑工作区" : "创建工作区",
      submitText: "保存",
      body: [
        field("名称", h("input", { name: "name", value: item?.name || "", required: true })),
        field("目标", h("textarea", { name: "goal", rows: 3 }, item?.goal || "")),
        field("共享文件夹", folder),
        h("fieldset", {}, h("legend", {}, "参与的 Agent"), members),
        h("p", { class: "hint" }, "成员需要同时具备协作、上下文和该文件夹的权限。工作区仅共享引用。"),
      ],
      submit: (form) => {
        const body = { name: form.get("name"), goal: form.get("goal"), folder_id: item?.folder_id || folder.value, members: form.getAll("members") };
        if (!body.members.length) throw new Error("请先在设置里为 Agent 授权，再选择成员。");
        return api(base + "/workspaces" + (item ? "/" + item.id : ""), { method: item ? "PUT" : "POST", body });
      },
    });
    if (saved && ctx.current()) await boards(ctx, box);
  };
  const remove = async (id) => {
    const deleted = await confirm("删除工作区？", "移除成员与共享引用，保留源文档。", "删除", () => api(base + "/workspaces/" + id, { method: "DELETE" }));
    if (deleted && ctx.current()) await boards(ctx, box);
  };
  put(
    box,
    h(
      "div",
      { class: "actions" },
      action("创建工作区", () => edit(null), { kind: "primary" }),
      h("a", { href: "/manager/settings?section=agents" }, "设置 Agent 权限")
    ),
    data.items.length
      ? table(
          ["工作区", "共享文件夹", "成员", "引用", "操作"],
          data.items.map((r) =>
            h(
              "tr",
              {},
              cell("工作区", r.name, h("p", { class: "path" }, r.id)),
              cell("共享文件夹", folders[r.folder_id] || "已停用"),
              cell("成员", r.members.length),
              cell("引用", r.pins),
              actions(
                folders[r.folder_id] && action("编辑", () => edit(r)),
                action("删除", () => remove(r.id), { kind: "danger" })
              )
            )
          ),
          "工作区"
        )
      : empty("还没有共享工作区")
  );
}

async function snapshots(ctx, box) {
  const offset = Number(ctx.params.get("offset")) || 0;
  const data = await ctx.get(base + "/snapshots" + query({ offset, limit: pageSize }));
  if (!ctx.currentPage(data.total, pageSize)) return;
  const remove = async (id) => {
    const deleted = await confirm("删除快照？", "同时删除关联决策记录，不影响知识库原文。", "删除", () => api(base + "/snapshots/" + id, { method: "DELETE" }));
    if (deleted && ctx.current()) await ctx.go(url("snapshots", { offset }));
  };
  const open = async (id) => {
    const saved = await ctx.get(base + "/snapshots/" + id);
    if (!ctx.current()) return;
    const out = h("div", { class: "stack" });
    await dialog({
      title: "证据快照",
      wide: true,
      cancelText: "关闭",
      body: [
        h("strong", {}, saved.request.query),
        h("p", { class: "meta" }, `${dateTime(saved.created_at)} · ${saved.changed.length} 份来源发生变化`),
        saved.timeline.length > 1 &&
          h(
            "details",
            {},
            h("summary", {}, "本任务的检索顺序"),
            saved.timeline.map((item) => h("p", {}, dateTime(item.created_at), " · ", item.query, " · ", stateNames[item.status] || item.status))
          ),
        h("pre", {}, saved.packet.context || "无原文"),
        h(
          "details",
          {},
          h("summary", {}, "查询、模型和原始判断"),
          json({ request: saved.request, models: saved.models, checks: saved.packet.checks, decisions: saved.decisions })
        ),
        action("按当前资料重放", async () => {
          const result = await post("/knowledge/snapshots/" + id + "/replay");
          put(out, h("strong", {}, result.context_changed ? "原文已有变化" : "本轮原文一致"), packet(result.current));
        }),
        out,
      ],
    });
  };
  put(
    box,
    data.items.length
      ? table(
          ["保存时间", "问题", "任务 ID", "操作"],
          data.items.map((r) =>
            h(
              "tr",
              {},
              cell("保存时间", dateTime(r.created_at)),
              cell("问题", r.query),
              cell("任务 ID", r.task_id || "—"),
              actions(
                action("查看快照", () => open(r.id)),
                action("删除", () => remove(r.id), { kind: "danger" })
              )
            )
          ),
          "审计快照"
        )
      : empty("还没有快照", "在证据核验时可以选择保存审计快照。"),
    pager({ limit: pageSize, offset, total: data.total, go: (start) => ctx.go(url("snapshots", { offset: start })) })
  );
  const selected = ctx.params.get("id");
  if (selected && /^[0-9a-f]{32}$/.test(selected)) {
    try {
      await open(selected);
    } catch (e) {
      // 从变更记录进入时，目标快照可能刚被移除，列表仍然可用。
      if (e.status !== 404) throw e;
      toast("该快照已被移除。", "error");
    }
  }
}
