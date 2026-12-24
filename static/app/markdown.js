// Markdown → 安全的 DOM。依赖全局的 markdownit、DOMPurify、katex（见 static/vendor）。

const md = window.markdownit({ html: true, linkify: true, breaks: false });

function mathInline(state, silent) {
  const { src, pos } = state;
  if (src[pos] !== "$" || src[pos - 1] === "\\") return false;
  const display = src[pos + 1] === "$";
  const mark = display ? "$$" : "$";
  const start = pos + mark.length;
  if (!display && /\s/.test(src[start] || " ")) return false;
  let end = start;
  while ((end = src.indexOf(mark, end)) !== -1 && src[end - 1] === "\\") end += 1;
  if (end === -1 || end === start) return false;
  // "价格 $5 到 $8" 不是公式
  if (!display && (/\s/.test(src[end - 1]) || /\d/.test(src[end + 1] || ""))) return false;
  if (!silent) {
    const token = state.push("math", "", 0);
    token.content = src.slice(start, end);
    token.meta = { display };
  }
  state.pos = end + mark.length;
  return true;
}

function mathBlock(state, startLine, endLine, silent) {
  const first = state.src.slice(state.bMarks[startLine] + state.tShift[startLine], state.eMarks[startLine]);
  if (!first.startsWith("$$")) return false;
  const lines = [];
  let line = startLine;
  let text = first.slice(2);
  let closed = false;
  for (;;) {
    const at = text.lastIndexOf("$$");
    if (at !== -1 && !text.slice(at + 2).trim()) { lines.push(text.slice(0, at)); closed = true; break; }
    lines.push(text);
    line += 1;
    if (line >= endLine) break;
    text = state.src.slice(state.bMarks[line] + state.tShift[line], state.eMarks[line]);
  }
  if (!closed) return false;
  if (silent) return true;
  const token = state.push("math", "", 0);
  token.block = true;
  token.content = lines.join("\n");
  token.meta = { display: true };
  token.map = [startLine, line + 1];
  state.line = line + 1;
  return true;
}

md.inline.ruler.after("escape", "math", mathInline);
md.block.ruler.before("fence", "math", mathBlock, { alt: ["paragraph", "blockquote", "list"] });
md.renderer.rules.math = (tokens, i) => {
  const { content, meta } = tokens[i];
  const tag = meta.display ? "div" : "span";
  return `<${tag} class="${meta.display ? "math-display" : "math-inline"}">${md.utils.escapeHtml(content)}</${tag}>`;
};

const purify = window.DOMPurify(window);
purify.addHook("afterSanitizeAttributes", (node) => {
  if (node.tagName === "A" && node.hasAttribute("href")) {
    node.setAttribute("rel", "noopener noreferrer nofollow");
    if (!node.getAttribute("href").startsWith("#")) node.setAttribute("target", "_blank");
  }
  if (node.tagName === "IMG") {
    const src = node.getAttribute("src") || "";
    // 只允许本站图片，避免打开文档时向外部发请求
    if (!src.startsWith("/api/v1/library/")) node.removeAttribute("src");
    node.setAttribute("loading", "lazy");
  }
});

const RULES = {
  ALLOWED_TAGS: ["p", "br", "hr", "strong", "em", "s", "del", "sup", "sub", "code", "pre", "blockquote", "ul", "ol", "li",
    "h1", "h2", "h3", "h4", "h5", "h6", "table", "caption", "thead", "tbody", "tfoot", "tr", "th", "td", "a", "img", "span", "div"],
  ALLOWED_ATTR: ["href", "src", "alt", "title", "class", "colspan", "rowspan", "start"],
  ALLOW_DATA_ATTR: false,
  ALLOW_ARIA_ATTR: false,
  RETURN_DOM_FRAGMENT: true,
};

export function renderMarkdown(source) {
  const box = document.createElement("div");
  box.className = "prose";
  box.append(purify.sanitize(md.render(source || ""), RULES));
  for (const el of box.querySelectorAll(".math-inline, .math-display")) {
    const tex = el.textContent;
    try {
      window.katex.render(tex, el, {
        displayMode: el.classList.contains("math-display"),
        throwOnError: true, trust: false, maxExpand: 500, maxSize: 20, output: "html",
      });
      el.setAttribute("role", "math");
      el.setAttribute("aria-label", tex);
    } catch {
      el.textContent = tex;
      el.classList.add("math-raw");
    }
  }
  // 普通单词不断开；只有含超长字符串（路径、标识符）的单元格允许断行，免得撑宽整张表
  for (const cell of box.querySelectorAll("td, th")) {
    if (/[^\s\u3000-\u9fff-]{19,}/.test(cell.textContent)) cell.classList.add("long");
  }
  for (const table of box.querySelectorAll("table")) {
    const wrap = document.createElement("div");
    wrap.className = "table-scroll";
    wrap.tabIndex = 0;
    table.replaceWith(wrap);
    wrap.append(table);
  }
  for (const img of box.querySelectorAll("img")) {
    if (!img.getAttribute("src")) {
      const note = document.createElement("span");
      note.className = "img-missing";
      note.textContent = img.alt ? `[图片：${img.alt}]` : "[外部图片未加载]";
      img.replaceWith(note);
    }
  }
  return box;
}
