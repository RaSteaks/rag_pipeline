import { api } from "../api.js";
import { h, put, num, bytes, dateTime, empty } from "../dom.js";
import { heading, action, post, confirm, table, cell, follow } from "./common.js";

const STATE = { active: "使用中", building: "正在构建", ready: "可切换", failed: "构建失败" };

export default async function indexes(ctx) {
  const box = h("div");
  const jobBox = h("div", { class: "job-box" });
  put(ctx.main, heading("索引版本"), h("p", { class: "lead" }, "每次更换模型或切片方案都会生成新版本。旧版本留在这里，可以随时切换回去。"), jobBox, box);
  async function refresh() {
    const { items } = await ctx.get("/manager/indexes");
    if (!ctx.current()) return;
    if (!items.length) { put(box, empty("还没有索引", "选好模型后，在“模型与切片”里构建。", h("a", { class: "btn", href: "/manager/models" }, "前往模型与切片"))); return; }
    put(box, table(["模型", "状态", "切片", "创建时间", "操作"], items.map((v) => h("tr", {},
      cell("模型", h("strong", {}, v.model_name), h("span", { class: "hint" }, `${num(v.dimension)} 维，每片约 ${num(v.target_tokens)} tokens`)),
      cell("状态", h("span", { class: `tag${v.state === "active" ? " good" : v.state === "failed" ? " bad" : ""}` }, STATE[v.state])),
      cell("切片", h("span", { class: "nowrap" }, `${num(v.chunks)} 片`), h("span", { class: "hint" }, [`${num(v.documents)} 份文档`, v.size_bytes && bytes(v.size_bytes)].filter(Boolean).join("，"))),
      cell("创建时间", h("span", { class: "nowrap" }, dateTime(v.created_at))),
      cell("操作", h("div", { class: "actions" },
        v.state === "ready" && action("切换到这个版本", async () => {
          const job = await confirm("切换索引？", `搜索将改用“${v.model_name}”的索引，并加载对应的模型。`, "切换", () => post(`/indexes/${v.version}/activate`), false);
          if (job) follow(ctx, job.job_id, jobBox, () => refresh());
        }),
        ["ready", "failed"].includes(v.state) && action("删除", async () => {
          const ok = await confirm("删除这个索引版本？", "删除后不能再切换回来，需要时只能重新构建。文档不受影响。", "删除", () => api(`/manager/indexes/${v.version}`, { method: "DELETE" }));
          if (ok) await refresh();
        }))))), "索引版本列表"));
  }
  await ctx.poll(refresh, 5000);
}
