import { api, ApiError } from "../api.js";
import { h, put, dialog, field, num, toast } from "../dom.js";

export const heading = (title, ...actions) => h("div", { class: "page-head" }, h("h1", {}, title), h("div", { class: "actions" }, actions));

export function panel(title, ...children) {
  return h("section", { class: "panel" }, title && h("h2", {}, title), children);
}

export function facts(rows) {
  return h("dl", { class: "facts" }, rows.filter(Boolean).map(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));
}

export function table(headers, rows, label) {
  return h("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-label": label },
    h("table", {}, h("thead", {}, h("tr", {}, headers.map((t) => h("th", { scope: "col" }, t)))), h("tbody", {}, rows)));
}
// data-label 供窄屏下改成逐行显示
export const cell = (label, ...children) => h("td", { dataset: { label } }, children);

export const post = (path, body = {}) => api(`/manager${path}`, { method: "POST", body });

// 没有远端新提交也可能是本地领先，只有本次检查成功且提交一致才显示最新。
export function updateLabel(update, commit) {
  // 只支持 main 的旧服务不返回 ahead，不能据此判断当前分支是否已同步。
  if (update.ahead === undefined) return "旧版更新程序";
  if (!update.checked_at) return "尚未检查";
  if (update.behind == null || update.ahead == null || !update.target_commit) return "检查失败";
  if (update.ahead && update.behind) return `已分叉，本地领先 ${num(update.ahead)} 个提交，落后 ${num(update.behind)} 个提交`;
  if (update.ahead) return `本地领先 ${num(update.ahead)} 个提交`;
  if (update.behind) return `有 ${num(update.behind)} 个新提交`;
  return commit === update.target_commit ? "已是最新" : "请重新检查";
}

// 按钮动作：执行期间禁用，失败弹提示
export function action(label, fn, { kind = "", success } = {}) {
  const button = h("button", { class: `btn ${kind}`.trim(), type: "button", onclick: async () => {
    button.disabled = true;
    button.ariaBusy = "true";
    try {
      const result = await fn();
      if (result !== null && success) toast(success);
    } catch (e) {
      if (e.name !== "AbortError") toast(e.message, "error");
    } finally { button.disabled = false; button.ariaBusy = null; }
  } }, label);
  return button;
}

export const confirm = (title, text, submitText, submit, danger = true) =>
  dialog({ title, body: h("p", {}, text), submitText, danger, submit });

export const passwordField = (hint) => field("管理员密码",
  h("input", { name: "password", type: "password", required: true, autocomplete: "current-password" }), hint);

/* 改书名。清空后恢复成目录文件里写的名字 */
export async function renameBook(book) {
  const title = h("input", { name: "title", value: book.title, maxlength: "200" });
  return dialog({
    title: "修改书名", submitText: "保存",
    body: [field("书名", title, "留空则用目录文件里的书名。书名会参与搜索，保存后要重新处理这本书的切片。")],
    submit: (d) => api(`/manager/books/${encodeURIComponent(book.book_id)}`, { method: "PATCH", body: { title: d.get("title").trim() || null } }),
  });
}

const JOB_STATE = { queued: "排队中", running: "进行中", succeeded: "已完成", failed: "失败", cancelled: "已取消" };
export const jobActive = (job) => job.state === "queued" || job.state === "running";

export function jobTag(job) {
  return h("span", { class: `tag${job.state === "failed" ? " bad" : ""}` }, JOB_STATE[job.state] || job.state);
}

export function jobProgress(job) {
  const known = Number.isFinite(job.total) && job.total > 0;
  return h("div", { class: "job" },
    h("div", { class: "row" }, h("strong", {}, job.title), h("span", { class: "meta" },
      job.state === "queued" ? "排队中" : job.state === "succeeded" ? "" : [job.stage, known && `${num(job.done)} / ${num(job.total)}`].filter(Boolean).join("，"))),
    job.state === "running" && h("progress", known ? { max: job.total, value: job.done, "aria-label": job.title } : { "aria-label": job.title }),
    job.current && h("p", { class: "meta clip", title: job.current }, job.current),
    job.error && h("p", { class: "form-error" }, job.error));
}

// 同一页面的多个进度框共享一批请求。任务提交和重试操作本身不合并。
const pending = new WeakMap();
export function jobStatus(ctx, id) {
  return new Promise((resolve, reject) => {
    let batch = pending.get(ctx);
    if (!batch || batch.length >= 100) {
      batch = [];
      pending.set(ctx, batch);
      setTimeout(async () => {
        if (pending.get(ctx) === batch) pending.delete(ctx);
        try {
          const ids = [...new Set(batch.map((entry) => entry.id))];
          const rows = ids.length === 1 ? [await ctx.get(`/manager/jobs/${ids[0]}`)]
            : (await api("/manager/jobs/batch", { method: "POST", body: { ids }, signal: ctx.signal })).items;
          const jobs = new Map(rows.map((row) => [row.job_id, row]));
          for (const entry of batch) {
            if (jobs.has(entry.id)) entry.resolve(jobs.get(entry.id));
            else entry.reject(new ApiError("未找到该任务。", 404, "not_found"));
          }
        } catch (e) { for (const entry of batch) entry.reject(e); }
      }, 50);
    }
    batch.push({ id, resolve, reject });
  });
}

// 跟踪一个任务直到结束，结果显示在 box 中
export function follow(ctx, jobId, box, done) {
  let delay = 2500;
  ctx.poll(async (stop) => {
    const job = await jobStatus(ctx, jobId);
    delay = job.state === "queued" ? 10000 : 2500;
    if (!ctx.current()) return;
    if (jobActive(job)) {
      put(box, jobProgress(job), job.cancellable && action("取消", () => post(`/jobs/${jobId}/cancel`)));
      return;
    }
    stop();
    if (job.state === "failed") put(box, jobProgress(job), jobTag(job));
    else {
      put(box);
      toast(`${job.title}：${JOB_STATE[job.state]}`);
    }
    await done?.(job);
  }, () => delay);
}

export const MODEL_STATE = {
  not_selected: "未选择", loading: "正在加载", ready: "可用", failed: "加载失败", stopped: "已停止", disabled: "已停用",
};
export function modelTag(m) {
  const cls = { ready: " good", failed: " bad", loading: " warn", stopped: " warn", not_selected: " warn" }[m.state] || "";
  return h("span", { class: `tag${cls}` }, MODEL_STATE[m.state] || m.state);
}
