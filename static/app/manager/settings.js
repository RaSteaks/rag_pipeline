import { api } from "../api.js";
import { agentMemories } from "./agents.js";
import { h, put, field, check, dialog, toast } from "../dom.js";
import { heading, panel, action, post, confirm, passwordField, follow, cell, table } from "./common.js";

const MASK_NOTE = "密钥显示为 ********，保持不变即可保留原值。";

// 保存访客范围会整体替换授权名单。列表被代理截断、超过分页上限，或两次
// 读取之间有文件夹变动时，不能把未展示的授权当作管理员主动取消。
function guestFolderError(library, granted) {
  if (library.error) return `暂时无法读取文件夹。${library.error}`;
  const items = library.items;
  if (!Array.isArray(granted) || !Array.isArray(items)
    || items.some((f) => typeof f?.id !== "string" || !f.id || !Array.isArray(f.books))) {
    return "文件夹列表格式无效，请检查反向代理的 API 转发设置。";
  }
  const ids = new Set(items.map((f) => f.id));
  if (items.length !== library.total || ids.size !== items.length || granted.some((id) => !ids.has(id))) {
    return "未能取得完整的文件夹列表，请刷新页面或在“文件夹”中逐个调整授权。";
  }
  return null;
}

async function showToken(title, token) {
  const input = h("input", { value: token, readonly: true, class: "mono", onfocus: (e) => e.target.select() });
  await dialog({ title, cancelText: "我已保存", body: [h("p", {}, "只显示这一次，请现在保存。"),
    h("div", { class: "input-row" }, input, action("复制", async () => {
      // 非 HTTPS 页面没有剪贴板接口，选中后由用户自行复制
      if (navigator.clipboard) { await navigator.clipboard.writeText(token); toast("已复制"); } else { input.select(); toast("已选中，请按复制快捷键"); }
    }))] });
}

const permissions = {
  "knowledge.search": "搜索摘要",
  "knowledge.context": "获取上下文",
  "knowledge.read": "浏览文档和阅读原文",
  "knowledge.propose": "提交记忆待审核",
  "knowledge.analyze": "图谱和全库分析",
  "knowledge.collaborate": "工作区协作",
  "knowledge.audit": "保存快照和决策",
};

function agentPanel(agents, folders, folderError, folderName, reload) {
  if (agents.error || !Array.isArray(agents.items)) {
    return panel("Agent 令牌", h("p", { class: "form-error" }, agents.error || "无法读取 Agent 令牌。"));
  }
  const names = new Map(folders.map((f) => [f.id, folderName(f) + (f.enabled ? "" : "（已停用）")]));
  const edit = async (item) => {
    const group = (label, key, choices, selected) => h("fieldset", {},
      h("legend", {}, label), h("div", { class: "types" }, choices.map(([id, text]) =>
        h("label", {}, h("input", { type: "checkbox", name: key, value: id, checked: selected.includes(id) }), text))));
    const limit = (key, label, min, max, fallback) => field(label, h("input", { type: "number", name: key,
      min, max, value: String(item?.limits[key] ?? fallback), required: true }));
    const result = await dialog({
      title: item ? "编辑 Agent 权限" : "创建 Agent 令牌", submitText: item ? "保存" : "创建",
      lockWhileSubmitting: true,
      body: [
        field("Agent 名称", h("input", { name: "name", value: item?.name || "", maxlength: "80", required: true, placeholder: "例如 技术文档助手" })),
        group("允许的操作", "permissions", Object.entries(permissions), item?.permissions || ["knowledge.search", "knowledge.context", "knowledge.read"]),
        group("允许访问的文件夹", "folder_ids", [...names], item?.folder_ids || []),
        h("p", { class: "hint" }, "只授权勾选的文件夹。停用期间不可访问，重新启用后恢复授权。"),
        field("调度优先级", h("select", { name: "priority" },
          h("option", { value: "interactive" }, "P1 · 实时查询"),
          h("option", { value: "batch", selected: item?.limits.priority === "batch" }, "P2 · 批量研究")),
          "高负载时优先保留实时查询，批量任务稍后重试。"),
        h("details", {}, h("summary", {}, "调用限额"),
          h("div", { class: "grid-3" }, limit("per_minute", "每分钟次数", 1, 3600, 60),
            limit("concurrent", "最大并发", 1, 32, 2), limit("context_bytes", "上下文字节", 64, 32768, 8192))),
        passwordField(),
      ],
      submit: (form) => {
        const body = { name: form.get("name").trim(), password: form.get("password"),
          limits: { priority: form.get("priority"), per_minute: Number(form.get("per_minute")), concurrent: Number(form.get("concurrent")), context_bytes: Number(form.get("context_bytes")) },
          permissions: form.getAll("permissions"), folder_ids: form.getAll("folder_ids") };
        if (!body.name || !body.permissions.length || !body.folder_ids.length) {
          throw new Error("请填写名称，并至少选择一项权限和一个文件夹。");
        }
        if (!body.permissions.includes("knowledge.context") && body.permissions.some((p) => ["knowledge.collaborate", "knowledge.audit", "knowledge.analyze"].includes(p))) {
          throw new Error("分析、协作和审计需要同时勾选“获取上下文”。");
        }
        return item ? api(`/manager/agent-tokens/${item.id}`, { method: "PUT", body }) : post("/agent-tokens", body);
      },
    });
    if (!result) return;
    if (result.token) await showToken("新 Agent 令牌", result.token);
    else toast("Agent 权限已更新");
    await reload();
  };
  const revoke = async (item) => {
    if (await confirm("撤销 Agent 令牌？", `“${item.name}”将立即失去访问权限。`, "撤销",
      () => api(`/manager/agent-tokens/${item.id}`, { method: "DELETE" }))) await reload();
  };
  return panel("Agent 令牌",
    h("p", { class: "meta" }, "默认只读。允许提交记忆后，提案仍需管理员审核才能入库。"),
    agents.mcp_url ? field("MCP HTTP 地址", h("input", { value: agents.mcp_url, readonly: true, class: "mono", onfocus: (e) => e.target.select() }))
      : h("p", { class: "hint" }, "MCP HTTP 未启用。使用本机 stdio 连接时无需开启。"),
    h("div", { class: "actions" },
      h("a", { href: "/manager/settings?section=memories" }, `审核记忆（${agents.pending_memories}）`),
      h("a", { href: "/manager/logs?view=agents" }, "查看 Agent 调用")),
    agents.items.length > 0 && table(["名称", "权限", "文件夹", "操作"], agents.items.map((item) =>
      h("tr", {}, cell("名称", h("a", { href: `/manager/logs?view=agents&agent_id=${item.id}` }, item.name), h("span", { class: "hint" }, item.limits.priority === "batch" ? "批量研究" : "实时查询")), cell("权限", item.permissions.map((p) => permissions[p]).join("、")),
        cell("文件夹", item.folder_ids.map((id) => names.get(id) || "列表已变化").join("、") || "无可用授权"),
        cell("操作", h("div", { class: "actions" },
          names.size > 0 && item.folder_ids.every((id) => names.has(id)) && action("编辑权限", () => edit(item)),
          action("撤销", () => revoke(item), { kind: "danger" }))))), "Agent 令牌"),
    names.size ? h("div", { class: "actions" }, action("创建 Agent 令牌", () => edit(null)))
      : h("p", { class: "hint" }, folderError || "请先添加知识库文件夹。"));
}

export default async function settings(ctx) {
  if (ctx.params.get("section") === "memories") return agentMemories(ctx);
  // 单个接口被代理拦截时，保留访问设置，方便管理员修正代理配置。
  const extra = async (path) => {
    try { return await api(path, { signal: ctx.signal }); } catch (e) {
      if (e.name === "AbortError") throw e;
      return { error: e.message };
    }
  };
  const [s, pdf, token, library, agents] = await Promise.all([
    ctx.get("/manager/settings"), extra("/manager/pdf"), extra("/manager/api-token"),
    extra("/manager/folders?limit=500"), extra("/manager/agent-tokens"),
  ]);
  if (!ctx.current()) return;
  const folderError = guestFolderError(library, s.access.guest_folders);
  const folders = folderError ? [] : library.items;
  const restart = h("div", { class: "notice warn", hidden: !s.restart_required }, "有设置需要重启后生效。 ",
    action("重启服务", async () => {
      await post("/service/restart");
      if (ctx.current()) ctx.go("/manager/update");
    }));
  const reload = () => settings(ctx);
  const patch = (body) => api("/manager/settings", { method: "PATCH", body });
  const number = (name, label, value, min, max, hint) => field(label, h("input", { type: "number", name, value: String(value), min: String(min), max: String(max), required: true }), hint);
  const saveForm = (children, submit) => {
    const error = h("p", { class: "form-error", role: "alert", hidden: true });
    const button = h("button", { class: "btn primary" }, "保存");
    return h("form", { class: "stack", onsubmit: async (e) => {
      e.preventDefault();
      error.hidden = true;
      button.disabled = true;
      try { if (await submit(new FormData(e.target)) !== null) { toast("设置已保存"); await reload(); } } catch (err) { error.textContent = err.message; error.hidden = false; } finally { button.disabled = false; }
    } }, children, error, h("div", { class: "actions" }, button));
  };

  const r = s.retrieval;
  const open = new Set(folderError ? [] : s.access.guest_folders);
  const folderName = (f) => f.books.find((b) => b.whole_folder)?.title || f.name;
  const guests = h("fieldset", { class: "guests", hidden: !s.access.public_read }, h("legend", {}, "对访客开放的文件夹"),
    folders.length ? h("div", { class: "types" }, folders.map((f) => h("label", {},
      h("input", { type: "checkbox", name: "guest_folders", value: f.id, checked: open.has(f.id) }), folderName(f), !f.enabled && "（已停用）")))
      : h("p", { class: "meta" }, "还没有文件夹。"),
    h("span", { class: "hint" }, "没有勾选的文件夹不会出现在访客的目录、搜索结果和首页图中。"));
  const guestMode = check("public_read", "访客模式", s.access.public_read, "通过代理或允许外部访问时，访客只能阅读和搜索你开放的文件夹，不能下载原文件，也不能进入管理页面。");
  guestMode.addEventListener("change", (e) => { guests.hidden = !e.target.checked; });
  const connection = s.connection;
  const mismatch = connection && connection.url + "/manager/settings" !== location.origin + location.pathname.replace(/\/$/, "");
  const mode = (value, title, hint) => h("label", { class: "option" },
    h("input", { type: "radio", name: "mode", value, checked: s.access.mode === value }),
    h("span", {}, h("strong", {}, title), h("span", { class: "hint" }, hint)));
  const access = saveForm([
    h("div", { class: "options" },
      mode("local", "仅本机", "只有运行服务的电脑可以打开。阅读无需登录，请勿转发此模式。"),
      connection && mode("proxy", "本机反向代理", "适合反向代理或隧道与服务在同一台电脑上。只监听 127.0.0.1，信任本机代理，默认需要登录。"),
      mode("public", "允许外部访问", "适合局域网或另一台电脑上的代理。监听所有网卡，默认需要登录。外网请使用 HTTPS 并限制后端端口的访问来源。")),
    folderError ? h("p", { class: "notice warn" }, folderError, "保存时会保留访客设置。 ", h("a", { href: "/manager/folders" }, "查看文件夹")) : [guestMode, guests],
    field("可信代理地址", h("input", { name: "trusted_proxies", value: s.access.trusted_proxies.join(", "), placeholder: "例如 192.168.1.20" }),
      "填写连接服务的代理 IP 或 CIDR，多个用逗号分隔。只填写你控制的代理。本机反向代理模式已信任回环地址。"),
    connection && field("代理外部地址（可选）", h("input", { type: "url", name: "proxy_url", value: s.access.proxy_url || "", placeholder: "https://kb.example.com:8901/rag" }),
      "正常转发时留空。代理丢失协议、域名、端口或子路径时，填写浏览器访问的完整站点根地址，省略 /manager。仅对可信代理的转发请求生效。"),
    connection && h("div", { class: mismatch ? "notice warn" : "notice" },
      h("strong", {}, connection.forwarded ? "已识别可信代理" : "当前连接未使用转发信息"),
      h("p", { class: "path" }, `服务识别地址 ${connection.url} · 连接来源 ${connection.peer || "未知"}`),
      mismatch && h("p", {}, "识别地址与浏览器不一致。请检查可信代理、转发头和代理外部地址。")),
  ], async (d) => {
    const next = { mode: d.get("mode"), trusted_proxies: d.get("trusted_proxies").split(/[,，\s]+/).filter(Boolean) };
    if (connection) next.proxy_url = d.get("proxy_url").trim();
    if (!folderError) {
      next.public_read = d.has("public_read");
      next.guest_folders = d.getAll("guest_folders");
    }
    const opening = (next.mode !== "local" && next.mode !== s.access.mode) || (next.public_read && !s.access.public_read);
    if (!opening) return patch({ access: next });
    const names = folders.filter((f) => next.guest_folders.includes(f.id)).map((f) => `“${folderName(f)}”`);
    const scope = names.length ? `任何能连上这台服务的人，不登录就能阅读和搜索${names.join("、")}。` : "还没有勾选文件夹，访客暂时看不到任何内容。";
    const note = folderError ? "访客模式已开启，之前开放的文件夹仍可匿名访问。" : scope;
    return dialog({ title: "确认开放访问", submitText: "确认开放",
      body: [h("p", {}, (next.public_read ?? s.access.public_read) ? note : "其他设备将可以打开这台服务的登录页。"), passwordField()],
      submit: (f) => patch({ access: next, password: f.get("password") }) });
  });

  const engine = saveForm([
    h("div", { class: "options" },
      h("label", { class: "option" }, h("input", { type: "radio", name: "engine", value: "auto", checked: pdf.engine === "auto" }),
        h("span", {}, h("strong", {}, "自动选择"), h("span", { class: "hint" }, "装了 MinerU 就用它，否则用内置解析。"))),
      pdf.items?.map((e) => h("label", { class: "option" }, h("input", { type: "radio", name: "engine", value: e.id, checked: pdf.engine === e.id, disabled: !e.installed }),
        h("span", {}, h("strong", {}, e.name, e.version && ` ${e.version}`, !e.installed && "（不可用）"), h("span", { class: "hint" }, e.note))))),
    h("p", { class: "meta" }, "更换后只影响之后处理的文件。已有文件可以在“文件”里重新解析。"),
  ], (d) => {
    if (!d.has("engine")) throw new Error("当前解析引擎不可用，请改用“自动选择”或 PyMuPDF。");
    return api("/manager/pdf", { method: "PUT", body: { engine: d.get("engine") } });
  });
  const installBox = h("div", { class: "job-box" });
  const mineru = pdf.items?.find((e) => e.id === "mineru");

  put(ctx.main, heading("设置"), restart, h("div", { class: "stack" },
    panel("访问", access),
    pdf.error ? panel("PDF 解析", h("p", { class: "form-error" }, pdf.error)) : panel("PDF 解析", h("div", { class: "actions" },
      h("a", { href: "/manager/dependencies" }, "检测 PDF 转 Markdown 和 OCR 依赖"),
      h("a", { href: "/manager/update" }, "设置下载代理")), engine, installBox, mineru && !mineru.installed && h("div", { class: "actions" }, action("安装 MinerU", async () => {
      const job = await confirm("安装 MinerU？", "它对复杂排版、表格、公式和扫描件的识别更好，但需要下载几个 GB 的程序和模型，处理也更慢。会装在独立环境里，不影响现有服务。", "安装", () => post("/pdf/engines/mineru/install"), false);
      if (job) follow(ctx, job.job_id, installBox, (j) => { if (j.state === "succeeded") reload(); });
    }))),
    panel("搜索与保留", saveForm([h("div", { class: "grid-3" },
      number("final_top_k", "旧版接口默认返回条数", r.final_top_k, 1, 50),
      number("max_chunks_per_doc", "每份文档最多条数", r.max_chunks_per_doc, 1, 50),
      number("deleted_retention_days", "删除后保留天数", s.deleted_retention_days, 1, 3650, "源文件删除后，内容还能搜索多久"),
      number("vector_top_k", "语义候选数", r.vector_top_k, 1, 1000),
      number("bm25_top_k", "关键词候选数", r.bm25_top_k, 1, 1000),
      number("rrf_top_k", "融合候选数", r.rrf_top_k, 1, 1000),
      number("max_expansions", "最多扩展查询数", r.max_expansions, 0, 6, "0 关闭额外召回，仍识别原问题里的术语"),
      number("diversity", "内容多样性（%）", Math.round(r.diversity * 100), 0, 100, "值越高，越少展示内容相似的切片"))],
    (d) => patch({ deleted_retention_days: Number(d.get("deleted_retention_days")),
      retrieval: { ...Object.fromEntries(["final_top_k", "max_chunks_per_doc", "vector_top_k", "bm25_top_k", "rrf_top_k", "max_expansions"].map((k) => [k, Number(d.get(k))])),
        diversity: Number(d.get("diversity")) / 100 } }))),
    panel("检索术语", saveForm([
      field("自定义别名", h("textarea", { class: "mono code", name: "aliases", rows: "5", spellcheck: false },
        JSON.stringify(r.aliases, null, 2)), '填写 JSON 对象，例如 {"光圈": ["aperture", "f-stop"]}。清空自定义项请填 {}。'),
    ], (d) => {
      let aliases;
      try { aliases = JSON.parse(d.get("aliases")); } catch { throw new Error("别名格式无效，请检查引号、逗号和括号。"); }
      return patch({ retrieval: { aliases } });
    })),
    agentPanel(agents, folders, folderError, folderName, reload),
    token.error ? panel("接口令牌", h("p", { class: "form-error" }, token.error)) : panel("接口令牌", h("p", { class: "meta" }, "可访问所有已启用的文件夹、同步索引和关闭服务。只读接入请使用上方的 Agent 令牌。"),
      h("p", {}, token.configured ? "已设置令牌。" : "还没有令牌。"),
      h("div", { class: "actions" }, action(token.configured ? "重新生成" : "生成令牌", async () => {
        // 轮换成功后旧令牌立即失效，新令牌只在此次响应中返回。
        const result = await dialog({ title: token.configured ? "重新生成令牌" : "生成令牌", submitText: "生成", lockWhileSubmitting: true,
          body: [token.configured && h("p", {}, "旧令牌会立即失效，正在使用它的程序需要更新。"), passwordField()], submit: (f) => post("/api-token", { password: f.get("password") }) });
        if (!result?.token) return;
        await showToken("新令牌", result.token);
        await reload();
      }), token.configured && action("删除令牌", async () => {
        if (await confirm("删除令牌？", "正在使用它的程序将无法继续调用接口。", "删除", () => api("/manager/api-token", { method: "DELETE" }))) await reload();
      }, { kind: "danger" }))),
    panel("配置文件", h("p", { class: "meta" }, "直接编辑 config.yaml。一般不需要改这里。"), h("div", { class: "actions" }, action("编辑配置文件", async () => {
      const cfg = await ctx.get("/manager/config");
      const saved = await dialog({ title: "编辑配置文件", submitText: "保存", wide: true,
        body: [h("p", { class: "hint" }, `${cfg.path}。${MASK_NOTE}`), h("textarea", { name: "yaml", class: "mono code", rows: "22", spellcheck: "false", "aria-label": "配置内容" }, cfg.yaml_text)],
        submit: (f) => api("/manager/config", { method: "PUT", body: { yaml_text: f.get("yaml"), version: cfg.version } }) });
      if (saved) { toast(saved.job_id ? "配置已保存，正在更新文件夹的索引" : "配置已保存"); await reload(); }
    })))));
  if (ctx.params.get("section") === "agents") {
    const title = [...ctx.main.querySelectorAll("h2")].find((el) => el.textContent === "Agent 令牌");
    title?.closest("section")?.scrollIntoView();
  }
  if (ctx.params.get("section") === "pdf") engine.closest("section")?.scrollIntoView();
}
