import { api } from "../api.js";
import { h, put, field, check, dialog, toast } from "../dom.js";
import { heading, panel, action, post, confirm, passwordField, follow } from "./common.js";

const MASK_NOTE = "密钥显示为 ********，保持不变即可保留原值。";

export default async function settings(ctx) {
  const [s, pdf, token, { items: folders }] = await Promise.all([ctx.get("/manager/settings"), ctx.get("/manager/pdf"), ctx.get("/manager/api-token"), ctx.get("/manager/folders?limit=500")]);
  if (!ctx.current()) return;
  const restart = h("div", { class: "notice warn", hidden: !s.restart_required }, "有设置需要重启后生效。 ",
    action("重启服务", () => post("/service/restart"), { success: "服务正在重启" }));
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
  const open = new Set(s.access.guest_folders);
  const folderName = (f) => f.books.find((b) => b.whole_folder)?.title || f.name;
  const guests = h("fieldset", { class: "guests", hidden: !s.access.public_read }, h("legend", {}, "对访客开放的文件夹"),
    folders.length ? h("div", { class: "types" }, folders.map((f) => h("label", {},
      h("input", { type: "checkbox", name: "guest_folders", value: f.id, checked: open.has(f.id) }), folderName(f), !f.enabled && "（已停用）")))
      : h("p", { class: "meta" }, "还没有文件夹。"),
    h("span", { class: "hint" }, "没有勾选的文件夹不会出现在访客的目录、搜索结果和首页图中。"));
  const guestMode = check("public_read", "访客模式", s.access.public_read, "允许外部访问时，没有登录的人可以阅读和搜索你开放的文件夹，不能下载原文件，也不能进入管理页面。");
  guestMode.addEventListener("change", (e) => { guests.hidden = !e.target.checked; });
  const access = saveForm([
    h("div", { class: "options" },
      h("label", { class: "option" }, h("input", { type: "radio", name: "mode", value: "local", checked: s.access.mode === "local" }),
        h("span", {}, h("strong", {}, "仅本机"), h("span", { class: "hint" }, "只有运行服务的电脑可以打开。"))),
      h("label", { class: "option" }, h("input", { type: "radio", name: "mode", value: "public", checked: s.access.mode === "public" }),
        h("span", {}, h("strong", {}, "允许外部访问"), h("span", { class: "hint" }, "局域网和外网都可以打开。除非开启访客模式，否则都需要登录。从外网访问时，请通过 HTTPS 反向代理或隧道连接，否则密码会以明文传输。")))),
    guestMode, guests,
    field("可信代理地址", h("input", { name: "trusted_proxies", value: s.access.trusted_proxies.join(", "), placeholder: "例如 127.0.0.1" }), "使用反向代理时填写它的 IP，多个用逗号分隔。"),
  ], async (d) => {
    const next = { mode: d.get("mode"), public_read: d.has("public_read"), guest_folders: d.getAll("guest_folders"), trusted_proxies: d.get("trusted_proxies").split(/[,，\s]+/).filter(Boolean) };
    const opening = (next.mode === "public" && s.access.mode !== "public") || (next.public_read && !s.access.public_read);
    if (!opening) return patch({ access: next });
    const names = folders.filter((f) => next.guest_folders.includes(f.id)).map((f) => `“${folderName(f)}”`);
    const scope = names.length ? `任何能连上这台服务的人，不登录就能阅读和搜索${names.join("、")}。` : "还没有勾选文件夹，访客暂时看不到任何内容。";
    return dialog({ title: "确认开放访问", submitText: "确认开放",
      body: [h("p", {}, next.public_read ? scope : "其他设备将可以打开这台服务的登录页。"), passwordField()],
      submit: (f) => patch({ access: next, password: f.get("password") }) });
  });

  const engine = saveForm([
    h("div", { class: "options" },
      h("label", { class: "option" }, h("input", { type: "radio", name: "engine", value: "auto", checked: pdf.engine === "auto" }),
        h("span", {}, h("strong", {}, "自动选择"), h("span", { class: "hint" }, "装了 MinerU 就用它，否则用内置解析。"))),
      pdf.items.map((e) => h("label", { class: "option" }, h("input", { type: "radio", name: "engine", value: e.id, checked: pdf.engine === e.id, disabled: !e.installed }),
        h("span", {}, h("strong", {}, e.name, e.version && ` ${e.version}`, !e.installed && "（不可用）"), h("span", { class: "hint" }, e.note))))),
    h("p", { class: "meta" }, "更换后只影响之后处理的文件。已有文件可以在“文件”里重新解析。"),
  ], (d) => {
    if (!d.has("engine")) throw new Error("当前解析引擎不可用，请改用“自动选择”或 PyMuPDF。");
    return api("/manager/pdf", { method: "PUT", body: { engine: d.get("engine") } });
  });
  const installBox = h("div", { class: "job-box" });
  const mineru = pdf.items.find((e) => e.id === "mineru");

  put(ctx.main, heading("设置"), restart, h("div", { class: "stack" },
    panel("访问", access),
    panel("PDF 解析", h("div", { class: "actions" },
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
    panel("接口令牌", h("p", { class: "meta" }, "供 OpenClaw 等程序调用搜索和同步接口，不能进入管理页面。"),
      h("p", {}, token.configured ? "已设置令牌。" : "还没有令牌。"),
      h("div", { class: "actions" }, action(token.configured ? "重新生成" : "生成令牌", async () => {
        // 轮换成功后旧令牌立即失效，新令牌只在此次响应中返回。
        const result = await dialog({ title: token.configured ? "重新生成令牌" : "生成令牌", submitText: "生成", lockWhileSubmitting: true,
          body: [token.configured && h("p", {}, "旧令牌会立即失效，正在使用它的程序需要更新。"), passwordField()], submit: (f) => post("/api-token", { password: f.get("password") }) });
        if (!result?.token) return;
        const input = h("input", { value: result.token, readonly: true, class: "mono", onfocus: (e) => e.target.select() });
        await dialog({ title: "新令牌", cancelText: "我已保存", body: [h("p", {}, "只显示这一次，请现在保存。"),
          h("div", { class: "input-row" }, input, action("复制", async () => {
            // 非 HTTPS 页面没有剪贴板接口，选中后由用户自行复制
            if (navigator.clipboard) { await navigator.clipboard.writeText(result.token); toast("已复制"); } else { input.select(); toast("已选中，请按复制快捷键"); }
          }))] });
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
  if (ctx.params.get("section") === "pdf") engine.closest("section").scrollIntoView();
}
