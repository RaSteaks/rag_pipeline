import { bytes, h, num, put } from "../dom.js";
import { cell, facts, panel, table } from "./common.js";

const stages = {
  total: "总耗时", plan: "理解问题", recall: "召回与读取", lexical: "关键词与标题", embedding: "查询向量",
  vector: "向量检索", fusion: "融合", rerank_tokenize: "重排分词", rerank: "模型重排",
  vector_cache: "向量候选缓存", lexical_cache: "关键词候选缓存",
  selection: "结果选择", research: "子问题与反例补查", context: "上下文构建",
  packing: "证据编排与裁减", verification: "覆盖与事实核验",
};
const duration = (v) => v == null ? "—" : `${num(v)} ms`;
const cache = (c) => `${num(c.hits)} 次命中 / ${num(c.hits + c.misses)} 次查询`;

function metrics(stats) {
  const totals = stats.counts;
  const workers = { embedding: "向量模型", reranker: "重排模型", candidate: "候选模型" };
  return [
    h("div", { class: "columns two" },
      panel("服务启动后", facts([
        ["累计检索", `${num(totals.searches ?? 0)} 次`],
        ["最近一分钟", `${num(stats.queries_per_second)} 次 / 秒`],
        ["仅关键词", `${num(totals.keyword ?? 0)} 次`],
        ["模型重排", `${num(totals.reranked ?? 0)} 次`],
        ["查询向量缓存", cache(stats.query_vectors)],
        ["候选记录缓存", cache(stats.candidate_ids)],
        ["重排分数缓存", cache(stats.rerank_scores)],
      ])),
      panel("索引与资源", facts([
        ["新生成向量", num(totals.embedded ?? 0)],
        ["复用向量", num(totals.vectors_reused ?? 0)],
        ["复用章节", num(totals.sections_reused ?? 0)],
        ["服务进程内存", bytes(stats.process.rss_bytes)],
        ["服务进程 CPU", `${num(stats.process.cpu_percent)}%`],
        ...Object.entries(stats.workers).map(([role, worker]) => [workers[role] || role,
          `${worker.active} / ${worker.limit} 运行中，${worker.waiting} 等待${worker.rss_bytes ? "，" + bytes(worker.rss_bytes) : ""}`]),
      ]))),
    h("div", { class: "columns two" },
      panel("证据覆盖", facts([
        ["材料充分", num(totals.context_sufficient ?? 0)],
        ["部分覆盖", num(totals.context_partial ?? 0)],
        ["材料不足", num(totals.context_insufficient ?? 0)],
        ["因预算裁减", num(totals.context_truncated ?? 0)],
      ]), h("p", { class: "hint" }, "按返回的证据包统计。预算裁减可与以上三类重叠。")),
      panel("召回与回退", facts([
        ["追加召回轮次", num(totals.refill_passes ?? 0)],
        ["扩展向量生成失败", num(totals.expansion_failures ?? 0)],
        ["回退到关键词", num(totals.vector_fallbacks ?? 0)],
        ["重排请求失败", num(totals.rerank_failures ?? 0)],
      ]), h("p", { class: "hint" }, "包含子问题与反例补查。未启用向量模型时不计为回退。"))),
    stats.window > 0 && panel(`最近 ${num(stats.window)} 次检索`,
      h("p", { class: "hint" }, "P95 表示 95% 的请求在这个时间内完成。各阶段只统计实际执行的请求，并行阶段的时间会重叠。"),
      table(["阶段", "P50", "P95", "P99"], Object.entries(stages).flatMap(([key, label]) => {
        const sample = stats.stages_ms[key];
        if (!sample) return [];
        return [h("tr", {}, cell("阶段", label), cell("P50", duration(sample.p50)),
          cell("P95", duration(sample.p95)), cell("P99", duration(sample.p99)))];
      }), "检索延迟分布")),
  ];
}

export default async function retrieval(ctx, box) {
  box.className = "stack";
  await ctx.poll(async () => {
    const stats = await ctx.get("/manager/retrieval");
    if (ctx.current()) put(box, metrics(stats));
  }, 5000);
}
