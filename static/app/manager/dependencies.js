import { api } from "../api.js";
import { h, put, dateTime } from "../dom.js";
import { heading, panel, table, cell } from "./common.js";

const NAMES = {
  pdf: ["文字版 PDF", "PyMuPDF"],
  mineru: ["扫描件 OCR 命令", "MinerU"],
  mineru_models: ["本地模型包", "MinerU Basic"],
  vision: ["图像描述", "视觉模型"],
  docx: ["Word 文档", "python-docx"],
  html: ["HTML 网页", "Beautiful Soup"],
};

const STATES = {
  ready: ["通过", "good"], failed: ["失败", "bad"], warning: ["需检查", "warn"],
  missing: ["未安装", ""], disabled: ["未启用", ""], configured: ["已配置", ""],
};

function results(items, label) {
  return table(["功能与依赖", "状态", "检测结果与建议"], items.map((item) => {
    const [name, dependency] = NAMES[item.id];
    const [state, color] = STATES[item.state];
    return h("tr", {},
      cell("功能与依赖", h("strong", {}, name), h("span", { class: "hint" }, dependency, item.version && ` ${item.version}`)),
      cell("状态", h("span", { class: `tag ${color}` }, state)),
      cell("检测结果", item.detail));
  }), label);
}

function engineNote(data) {
  const mineru = data.items.find((item) => item.id === "mineru");
  if (data.pdf_engine === "pymupdf") return "已指定 PyMuPDF。识别扫描件需切换至 MinerU。";
  if (data.pdf_engine === "auto" && mineru.state === "missing") return "自动选择 PyMuPDF。识别扫描件需安装 MinerU。";
  if (mineru.state === "failed") return "MinerU 检测失败。解析失败时会尝试 PyMuPDF，扫描件可能无法提取文字。";
  return `${data.pdf_engine === "auto" ? "自动选择" : "已指定"} MinerU，解析失败时会尝试 PyMuPDF。`;
}

export default async function dependencies(ctx) {
  const button = h("button", { class: "btn primary", type: "button", onclick: refresh }, "重新检测");
  const status = h("p", { class: "meta", role: "status" });
  const box = h("div", { class: "stack dependency-report" });
  put(ctx.main, heading("服务依赖", status, button),
    h("p", { class: "lead" }, "使用临时样本检测文档转换。检测不会读取知识库文件、下载模型或调用推理。"), box);
  await refresh();

  async function refresh() {
    button.disabled = true;
    put(status, "正在检测解析引擎和服务…");
    put(box);
    try {
      const data = await api("/manager/dependencies/check", { method: "POST", signal: ctx.signal });
      if (!ctx.current()) return;
      const other = (item) => item.id === "docx" || item.id === "html";
      put(status, `上次检测 ${dateTime(data.checked_at)}`);
      put(box,
        panel(null, h("div", { class: "row" }, h("h2", {}, "PDF 转 Markdown"),
          h("a", { href: "/manager/settings?section=pdf" }, "PDF 解析设置")),
          h("p", { class: "meta" }, engineNote(data)),
          results(data.items.filter((item) => !other(item)), "PDF 解析依赖")),
        panel("其他文档转 Markdown", results(data.items.filter(other), "其他文档解析依赖")));
    } catch (e) {
      if (!ctx.current() || e.name === "AbortError") return;
      put(status, "检测未完成");
      put(box, h("p", { class: "notice error", role: "alert" }, e.message));
    } finally {
      button.disabled = false;
    }
  }
}
