import { api, query } from "../api.js";
import { h, put, num, bytes, params, pages, dialog, field, check, toast } from "../dom.js";
import { heading, panel, facts, action, post, follow, modelTag } from "./common.js";
import { deploymentMap, placementEditor } from "./placement.js";

const ROLE = { embedding: "Embedding 模型", reranker: "Reranker 模型" };
const ROLE_NOTE = {
  embedding: "把文档和问题转换成向量，用来找到意思相近的内容。更换后需要重建索引。",
  reranker: "对找到的内容重新排序，让最相关的排在前面。可以停用。",
};

function placement(limit) {
  if (limit === 0) return "仅系统内存（CPU）";
  if (limit === -1) return "GPU 优先，自动分配";
  return `GPU 最多 ${num(limit)} 层，其余使用系统内存`;
}

function expertPlacement(count) {
  if (count === -1) return "全部留在系统内存";
  return count ? `前 ${num(count)} 层的专家权重留在系统内存` : "跟随模型层";
}

function profile(p) {
  if (!p) return null;
  return [
    p.gpu_layer_limit !== (p.gpu_layer_initial ?? p.n_gpu_layers) && h("p", { class: "notice warn" },
      "显存不足，已降低 GPU 用量并通过检测。下次加载时会重新尝试。"),
    facts([
      p.gpu_layer_limit != null && ["加载策略", placement(p.gpu_layer_limit)],
      p.gpu_device_used && ["GPU 设备", p.gpu_device_used],
      p.gpu_reserve_mb != null && ["自动分配", `预留 ${num(p.gpu_reserve_mb)} MiB，再按可用显存分层`],
      p.offload_total > 0 && p.gpu_layer_limit !== 0 && ["GPU 实际层数", `${num(p.offloaded_layers)} / ${num(p.offload_total)} 层（运行时统计，可能含输出层）`],
      p.n_layer && ["模型层数", num(p.n_layer)],
      p.is_moe && p.n_expert && ["MoE 专家", [`${num(p.n_expert)} 个`, p.n_expert_used && `，每次激活 ${num(p.n_expert_used)} 个`]],
      p.is_moe && p.gpu_layer_limit !== 0 && ["专家权重", expertPlacement(p.n_cpu_moe)],
      p.n_embd && ["向量维度", num(p.n_embd)],
      ["单次最多输入", `${num(p.max_input_tokens)} tokens`],
      p.n_ctx && ["运行时上下文", `${num(p.n_ctx)} tokens`],
      p.n_ctx_train && ["模型支持上下文", `${num(p.n_ctx_train)} tokens`],
      p.n_params && ["参数量", params(p.n_params)],
      p.quantization && ["量化", p.quantization],
      p.size_bytes && ["文件大小", bytes(p.size_bytes)],
      p.architecture && ["架构", p.architecture],
      p.pooling && ["池化方式", p.pooling],
      ["响应时间", `${num(Math.round(p.latency_ms))} 毫秒`],
    ]),
    h("ul", { class: "checks" }, p.checks.map((c) => h("li", { class: c.ok ? "ok" : "bad" },
      h("strong", {}, c.ok ? "通过" : "未通过"), h("span", {}, c.name, c.detail && h("span", { class: "hint" }, c.detail))))),
  ];
}

export default async function models(ctx) {
  const jobBox = h("div", { class: "job-box" });
  const body = h("div", { class: "stack" });
  const plan = h("div");
  let jobRunning = false;
  let displayed = null;
  let target = null;
  const map = deploymentMap(ctx, choose);
  put(ctx.main, heading("模型与切片", action("模型设置", openSettings)), jobBox, map.root, body, plan);

  const track = (result) => {
    jobRunning = true;
    scrollTo(0, 0);
    follow(ctx, result.job_id, jobBox, () => {
      jobRunning = false;
      displayed = null;
      return refresh();
    });
  };

  async function refresh() {
    const data = await ctx.get("/manager/models");
    if (!ctx.current()) return;
    if (data.candidate?.job_id && !jobRunning) track({ job_id: data.candidate.job_id });
    map.show(data);
    put(body,
      !data.llama_server.found && h("p", { class: "notice error" },
        "没有找到可执行的 llama-server。请在“模型设置”里检查安装目录、程序路径和执行权限。"),
      h("div", { class: "columns two" }, ["embedding", "reranker"].map((role) => roleCard(role, data))));
    await refreshPlan(data);
    displayed = data;
  }

  function roleCard(role, data) {
    const m = data[role];
    const candidate = role === "embedding" && data.candidate?.model;
    const paused = role === "embedding" && m.state === "stopped";
    return h("section", { class: "panel" },
      h("div", { class: "row" }, h("h2", {}, ROLE[role]), modelTag(m)),
      h("p", { class: "meta" }, ROLE_NOTE[role]),
      m.name && h("p", { class: "model-name" }, m.name),
      m.runtime === "external" && m.name && h("p", { class: "meta" }, "通过外部服务提供，不由本程序启动。"),
      m.error && h("p", { class: "notice error" }, m.error),
      paused && h("p", { class: "notice warn" }, "为节省显存已停止旧模型。构建完成或放弃更换之前，只能按关键词搜索。"),
      m.profile && h("details", { open: !candidate }, h("summary", {}, "检测结果"), profile(m.profile)),
      candidate && candidate.name && h("div", { class: "candidate" },
        h("div", { class: "row" }, h("h3", {}, "准备更换为"), modelTag(candidate)),
        h("p", { class: "model-name" }, candidate.name),
        candidate.error && h("p", { class: "notice error" }, candidate.error),
        profile(candidate.profile),
        h("p", {}, "在下方确认切片方案并构建索引后，才会正式切换。"),
        action("放弃更换", async () => { await api("/manager/models/candidate", { method: "DELETE" }); await refresh(); })),
      h("div", { class: "actions" },
        !paused && h("button", { class: `btn${m.state === "not_selected" ? " primary" : ""}`, onclick: () => choose(role, data) }, m.name ? "更换模型" : "选择模型"),
        m.runtime === "managed" && m.name && ["ready", "failed", "stopped"].includes(m.state)
          && action("重新加载", async () => track(await post(`/models/${role}/restart`))),
        role === "reranker" && !["disabled", "not_selected"].includes(m.state)
          && action("停用", async () => { await post("/models/reranker/disable"); await refresh(); }, { success: "Reranker 已停用" })));
  }

  async function choose(role, data, preset) {
    if (jobRunning) { toast("正在处理模型任务，请完成后再调整部署。"); return; }
    const items = data.items.filter((i) => i.role === role);
    const others = data.items.filter((i) => i.role !== role);
    const current = data[role];
    const candidate = role === "embedding" && data.candidate?.model;
    const initial = candidate?.runtime === "managed" ? candidate : current;
    let selected = data.items.find((item) => item.model_id === initial.model_id);
    // A missing active file must never select a different model on a hardware-only change.
    if (preset && !initial.model_id && items.length === 1) selected = items[0];
    const missing = initial.runtime === "managed" && initial.model_id && !selected;
    const option = (i) => h("label", { class: "option" },
      h("input", { type: "radio", name: "model_id", value: i.model_id, checked: i === selected, onchange: () => select(i) }),
      h("span", {}, h("strong", {}, i.name), h("span", { class: "hint" }, [
        bytes(i.size_bytes), i.quantization, i.n_layer && `${num(i.n_layer)} 层`,
        i.is_moe && (i.n_expert ? `MoE · ${num(i.n_expert)} 个专家` : "MoE"),
        i.n_embd && role === "embedding" && `${num(i.n_embd)} 维`,
        i.n_ctx_train && `上下文 ${num(i.n_ctx_train)}`].filter(Boolean).join("，"))));
    const integer = (name, min, max) => h("input", { name, type: "number", min, max, step: 1 });
    const context = integer("n_ctx", 64, 131072);
    const parallel = integer("parallel", 1, 32);
    const gpu = h("select", { onchange: sync },
      h("option", { value: "auto" }, "GPU 优先（自动）"),
      h("option", { value: "manual" }, "手动分配 GPU 层数"),
      h("option", { value: "cpu" }, "仅系统内存（CPU）"));
    const gpuLayers = integer("n_gpu_layers", 1, 1000);
    const gpuField = field("GPU 层数上限", gpuLayers, "其余权重留在系统内存。");
    const experts = h("select", { onchange: sync },
      h("option", { value: "default" }, "跟随模型层"),
      h("option", { value: "partial" }, "前 N 层留在系统内存"),
      h("option", { value: "all" }, "全部留在系统内存"));
    const expertField = field("MoE 专家权重", experts, "仅调整专家权重的位置，不改变激活的专家数量。");
    const cpuMoe = integer("n_cpu_moe", 1, 1000);
    cpuMoe.addEventListener("change", sync);
    const cpuField = field("专家权重留在内存的层数", cpuMoe, "从第 1 层开始计数，只影响其中的专家权重。");
    const expertSettings = h("div", { class: "stack" }, expertField, cpuField);
    const hint = h("span");
    const endpoint = h("input", { name: "endpoint", type: "url", placeholder: "http://127.0.0.1:8080", oninput: sync });
    const editor = placementEditor(ROLE[role], (limit) => {
      if (limit === -1) gpu.value = "auto";
      else if (limit === 0) gpu.value = "cpu";
      else { gpu.value = "manual"; gpuLayers.value = limit; }
      sync();
    });
    gpuLayers.addEventListener("input", sync);
    let selectedProfile;

    function sync() {
      const external = !!endpoint.value.trim();
      const showExperts = selected?.is_moe && gpu.value !== "cpu";
      gpu.disabled = context.disabled = parallel.disabled = external || !selected;
      gpuField.hidden = gpuLayers.disabled = external || gpu.value !== "manual";
      expertSettings.hidden = experts.disabled = external || !showExperts;
      cpuField.hidden = cpuMoe.disabled = experts.disabled || experts.value !== "partial";
      hint.textContent = {
        auto: "优先使用 GPU。显存不足时减少 GPU 层数，必要时改用 CPU。",
        manual: "按指定上限加载。显存不足时可调低层数，或改用 GPU 优先。",
        cpu: "全部权重使用系统内存，由 CPU 计算。",
      }[gpu.value];
      const limit = gpu.value === "cpu" ? 0 : -1;
      let cpuCount = 0;
      if (!experts.disabled && experts.value === "all") cpuCount = -1;
      if (!cpuMoe.disabled && cpuMoe.validity.valid) cpuCount = cpuMoe.valueAsNumber;
      editor.show(selected, selectedProfile, gpu.value === "manual" ? Number(gpuLayers.value) : limit, cpuCount, external);
    }

    function select(item) {
      selected = item;
      // 只回填同一个文件的加载策略，避免把上一份模型的专家层数带到另一份模型。
      const active = [candidate, current].find((m) => m?.model_id && m.model_id === item?.model_id);
      const p = active?.profile;
      selectedProfile = p;
      context.value = p?.n_ctx ?? "";
      parallel.value = p?.parallel ?? "";
      gpu.value = p?.n_gpu_layers === 0 ? "cpu" : "auto";
      if (p?.n_gpu_layers > 0) gpu.value = "manual";
      if (preset) gpu.value = preset === "cpu" ? "cpu" : "auto";
      gpuLayers.value = p?.n_gpu_layers > 0 ? p.n_gpu_layers : Math.max(1, Math.floor((item?.n_layer || 2) / 2));
      experts.value = p?.n_cpu_moe === -1 ? "all" : "default";
      if (p?.n_cpu_moe > 0) experts.value = "partial";
      cpuMoe.max = Math.min(item?.n_layer || 1000, 1000);
      cpuMoe.value = p?.n_cpu_moe > 0 ? p.n_cpu_moe : 1;
      sync();
    }
    gpuLayers.required = cpuMoe.required = true;
    select(selected);
    const result = await dialog({
      title: `${preset ? "部署" : "选择"} ${ROLE[role]}`, submitText: "加载并检测", wide: true, lockWhileSubmitting: true,
      body: [
        missing && h("p", { class: "notice warn" }, "原模型文件已移动或变化。请核对模型目录并重新选择文件。"),
        items.length ? h("div", { class: "options model-picker" }, items.map(option))
          : h("p", { class: "notice" }, data.directories.length ? `模型文件夹里没有识别到 ${ROLE[role]}。` : "还没有设置模型文件夹。关闭后点“模型设置”添加。"),
        others.length > 0 && h("details", { open: others.includes(selected) }, h("summary", {}, `其他模型文件（${others.length}）`),
          h("p", { class: "hint" }, "程序判断这些不是合适的类型。确定无误时仍可选择，加载后会检测。"), h("div", { class: "options" }, others.map(option))),
        editor.root,
        h("div", { class: "memory-options" },
          h("div", { class: "stack" }, field("内存分配", gpu, hint), gpuField), expertSettings),
        current.runtime === "managed" && current.state === "ready" &&
          check("save_memory", "节省显存，加载前先停止旧模型", false, role === "embedding"
            ? "期间只能按关键词搜索，加载失败或放弃更换时会尝试恢复旧模型。"
            : "期间搜索会跳过重排，加载失败时会尝试恢复旧模型。"),
        h("details", {}, h("summary", {}, "运行参数"), h("div", { class: "grid-2" },
          field("上下文长度", context, "留空时自动选择"), field("并发数", parallel, "留空时自动"))),
        h("details", {}, h("summary", {}, "改用外部服务"), h("p", { class: "hint" }, "已有兼容 OpenAI 接口的服务时使用。填写后不再加载上面的文件。"),
          h("div", { class: "grid-2" }, field("服务地址", endpoint),
            field("模型名称", h("input", { name: "model" })))),
      ],
      submit: async (form) => {
        const endpoint = form.get("endpoint").trim();
        if (endpoint) return post("/models/external", { role, endpoint, model: form.get("model").trim() });
        if (!form.get("model_id")) throw new Error("请先选择一个模型。");
        const options = { n_gpu_layers: gpu.value === "cpu" ? 0 : -1, ...editor.options() };
        if (!experts.disabled && experts.value === "all") options.n_cpu_moe = -1;
        for (const key of ["n_ctx", "n_gpu_layers", "n_cpu_moe", "parallel"]) {
          if (form.has(key) && form.get(key) !== "") options[key] = Number(form.get(key));
        }
        return post("/models/select", { role, model_id: form.get("model_id"), options,
          strategy: form.has("save_memory") ? "save_memory" : "keep_search" });
      },
    });
    editor.close();
    if (result?.job_id) track(result);
  }

  async function openSettings() {
    const data = await ctx.get("/manager/models");
    const server = data.llama_server;
    const saved = await dialog({
      title: "模型设置", submitText: "保存",
      body: [
        field("模型文件夹", h("textarea", { name: "directories", rows: "4", spellcheck: "false" }, data.directories.join("\n")), "存放 .gguf 文件的位置，每行一个，会包含子文件夹。"),
        field("llama-server 位置", h("input", { name: "path", value: server.configured_path || "", spellcheck: "false" }),
          "填写服务所在电脑上的 llama.cpp 安装目录或 llama-server 完整路径。留空时从 PATH 查找。"),
        server.path && h("p", { class: "hint" }, `已找到 ${server.path}`,
          server.version ? `（${server.version}）` : "，未能获取版本，请检查配套动态库。"),
      ],
      submit: (form) => api("/manager/models/settings", { method: "PUT", body: {
        directories: form.get("directories").split("\n").map((s) => s.trim()).filter(Boolean), llama_server_path: form.get("path").trim(),
      } }),
    });
    if (saved) { toast("模型设置已保存"); await refresh(); }
    return null;
  }

  async function refreshPlan(data) {
    const p = await ctx.get(`/manager/chunk-plan${query({ target_tokens: target })}`);
    if (!ctx.current()) return;
    if (!p.ready) {
      put(plan, panel("切片方案", h("p", {}, p.reason || "选择 Embedding 模型并通过检测后，会自动计算切片方案。")));
      return;
    }
    const limit = p.limited_by === "reranker" ? "Reranker" : "Embedding";
    const input = h("input", { type: "number", value: String(p.target_tokens), min: String(p.min_tokens), max: String(p.hard_max_tokens), step: "1" });
    put(plan, panel("切片方案",
      h("p", { class: "meta" }, `根据 ${p.model_name} 的检测结果计算。按章节和段落切分，不会截断内容。`),
      facts([
        ["每片目标大小", `${num(p.target_tokens)} tokens${p.target_tokens === p.recommended_tokens ? "（推荐）" : `（推荐 ${num(p.recommended_tokens)}）`}`],
        ["每片上限", `${num(p.hard_max_tokens)} tokens，由 ${limit} 模型决定`],
        ["文档", `${num(p.documents)} 份${p.pending_documents && !p.needs_rebuild ? `，另有 ${num(p.pending_documents)} 份还没解析完` : ""}`],
        ["预计切片", p.estimated_chunks != null ? `${p.estimate_method === "sampled" ? "约 " : ""}${num(p.estimated_chunks)} 片` : p.estimating ? "正在计算" : "解析文档后可以计算"],
      ]),
      h("form", { class: "inline-form", onsubmit: (e) => { e.preventDefault(); target = Number(input.value); refreshPlan(data).catch((err) => toast(err.message, "error")); } },
        field("调整目标大小", input), h("button", { class: "btn" }, "重新计算"),
        action("预览切片", () => preview(p.target_tokens))),
      p.needs_rebuild ? h("div", { class: "notice warn" }, h("strong", {}, "需要构建新索引"),
        p.changes.length > 0 && h("ul", {}, p.changes.map((c) => h("li", {}, c)))) : h("p", { class: "meta" }, "当前索引与这个方案一致，不需要重建。"),
      p.needs_rebuild && h("div", { class: "actions" }, h("button", { class: "btn primary", onclick: () => build(p, data.embedding.state === "stopped") }, "构建索引"))));
    if (p.estimating) { const t = setTimeout(() => refreshPlan(data).catch(() => {}), 3000); ctx.onCleanup(() => clearTimeout(t)); }
  }

  async function build(p, paused) {
    const radio = (value, title, text, checked) => h("label", { class: "option" }, h("input", { type: "radio", name: "strategy", value, checked }),
      h("span", {}, h("strong", {}, title), h("span", { class: "hint" }, text)));
    const result = await dialog({
      title: "构建索引", submitText: "开始构建",
      body: [
        h("p", {}, `将按每片约 ${num(p.target_tokens)} tokens 处理 ${num(p.documents)} 份文档。完成后自动切换，旧索引会保留。`),
        paused ? h("p", { class: "notice" }, "旧模型已经停止，将继续使用节省显存模式。") : h("div", { class: "options" },
          radio("keep_search", "搜索不受影响", "构建时新旧两个模型同时运行，占用更多显存或内存。", true),
          radio("save_memory", "节省显存", "先停止旧模型。构建完成前只能按关键词搜索。", false)),
      ],
      submit: (form) => post("/indexes/build", { target_tokens: p.target_tokens, strategy: paused ? "save_memory" : form.get("strategy") }),
    });
    if (result?.job_id) track(result);
  }

  async function preview(tokens) {
    const docs = await ctx.get("/manager/files?status=ready&limit=200");
    if (!docs.items.length) { toast("还没有可以预览的文档"); return null; }
    const out = h("div", { class: "chunk-list", "aria-live": "polite" });
    const select = h("select", { onchange: load }, docs.items.map((d) => h("option", { value: d.doc_id }, d.book ? `${d.book.title}，${d.title}` : d.title)));
    async function load() {
      put(out, h("p", { class: "meta" }, "正在切片"));
      try {
        const data = await post("/chunk-preview", { doc_id: select.value, target_tokens: tokens, limit: 20 });
        put(out, h("p", { class: "meta" }, data.total > data.items.length ? `共 ${num(data.total)} 片，显示前 ${num(data.items.length)} 片` : `共 ${num(data.total)} 片`),
          data.items.map((c) => h("article", {}, h("div", { class: "meta" }, h("span", {}, `第 ${c.index + 1} 片`), h("span", {}, `${num(c.tokens)} tokens`),
            c.page_start && h("span", {}, pages(c.page_start)), c.path.length > 0 && h("span", {}, c.path.join(" › "))), h("p", {}, c.text))));
      } catch (e) { put(out, h("p", { class: "form-error" }, e.message)); }
    }
    load();
    await dialog({ title: "预览切片", cancelText: "关闭", wide: true, body: [field("文档", select), out] });
    return null;
  }

  // 从其他页面或服务重启进入时可能没有 job_id。按状态变化刷新，不能在
  // loading 结束时漏掉最后一次刷新，也不用每次轮询都重新扫描模型目录。
  await ctx.poll(async () => {
    if (!displayed) return refresh();
    const o = await ctx.get("/manager/overview");
    if (!ctx.current() || !displayed) return;
    if (o.index.building_job_id && !jobRunning) track({ job_id: o.index.building_job_id });
    else if (["embedding", "reranker"].some((role) =>
      o.models[role].state !== displayed[role].state || o.models[role].model_id !== displayed[role].model_id
      || o.models[role].error !== displayed[role].error)) await refresh();
  }, 5000);
}
