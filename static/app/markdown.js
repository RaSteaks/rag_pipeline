// Markdown → 安全的 DOM。依赖全局的 markdownit、DOMPurify、katex（见 static/vendor）。
import { appPath } from "./paths.js";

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

// 汉字夹在 \( \) 或 \[ \] 里而没有任何命令，是转义过的普通括号
const wide = /[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]/;
const formula = (text) => text.trim() !== "" && (!wide.test(text) || /\\[a-z]/i.test(text));

function mathParen(state, silent) {
  const { src, pos } = state;
  if (src[pos] !== "\\" || src[pos + 1] !== "(") return false;
  const end = src.indexOf("\\)", pos + 2);
  if (end === -1 || !formula(src.slice(pos + 2, end))) return false;
  if (!silent) {
    const token = state.push("math", "", 0);
    token.content = src.slice(pos + 2, end).trim();
    token.meta = { display: false };
  }
  state.pos = end + 2;
  return true;
}

function mathBlock(state, startLine, endLine, silent) {
  const first = state.src.slice(state.bMarks[startLine] + state.tShift[startLine], state.eMarks[startLine]);
  const mark = { "$$": "$$", "\\[": "\\]" }[first.slice(0, 2)];
  if (!mark) return false;
  const lines = [];
  let line = startLine;
  let text = first.slice(2);
  let closed = false;
  for (;;) {
    const at = text.lastIndexOf(mark);
    if (at !== -1 && !text.slice(at + 2).trim()) { lines.push(text.slice(0, at)); closed = true; break; }
    lines.push(text);
    line += 1;
    if (line >= endLine) break;
    text = state.src.slice(state.bMarks[line] + state.tShift[line], state.eMarks[line]);
  }
  // “\[1\]”是转义过的方括号，不是公式
  if (!closed || (mark !== "$$" && (!formula(lines.join("\n")) || !/[=\\^_+]/.test(lines.join("\n"))))) return false;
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
md.inline.ruler.before("escape", "math-paren", mathParen);
md.block.ruler.before("fence", "math", mathBlock, { alt: ["paragraph", "blockquote", "list"] });
md.renderer.rules.math = (tokens, i) => {
  const { content, meta } = tokens[i];
  const tag = meta.display ? "div" : "span";
  return `<${tag} class="${meta.display ? "math-display" : "math-inline"}">${md.utils.escapeHtml(content)}</${tag}>`;
};

// 作者常用 <div> 或 <p align="center"> 包住公式和图注，Markdown 不解析标签里面的内容。跳过标签和代码，只认公式
const inTags = /<!--[\s\S]*?-->|<(pre|code|script|style)\b[\s\S]*?<\/\1>|<[a-z/][^>]*>|\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\((.+?)\\\)|\\\$|\$(?![\s$])((?:\\.|[^$\\\n])+?)(?<!\s)\$(?!\d)/gi;
md.renderer.rules.html_block = (tokens, i) => tokens[i].content.replace(inTags, (all, tag, block, bracket, paren, dollar) => {
  const text = block ?? bracket ?? paren ?? dollar;
  if (text === undefined || (dollar === undefined && block === undefined && !formula(text))) return all;
  const kind = block ?? bracket ? "display" : "inline";
  return `<span class="math-${kind}">${text.replace(/</g, "&lt;").replace(/>/g, "&gt;")}</span>`;
});

// CommonMark 判断加粗时把汉字当作单词。“**[术语](x.md)**都会”这样紧挨着汉字的写法会露出星号，这里按标点处理
const { scanDelims } = md.inline.State.prototype;
md.inline.State.prototype.scanDelims = function scan(start, split) {
  const out = scanDelims.call(this, start, split);
  if (this.src[start] !== "*") return out;
  const [before, after] = [this.src[start - 1] || " ", this.src[start + out.length] || " "];
  if (!/\s/.test(after) && wide.test(before)) out.can_open = true;
  if (!/\s/.test(before) && wide.test(after)) out.can_close = true;
  return out;
};

// 正文里的站内链接由服务端生成，已含部署前缀。按浏览器规范化后的路径
// 判断归属，防止 ../ 等片段把图片请求带到同域的其他应用。
function localPath(address) {
  if (!address.startsWith("/") || address.startsWith("//") || /[\\\r\n\t]/.test(address)) return null;
  return appPath(new URL(address, location.origin).pathname);
}

const purify = window.DOMPurify(window);
purify.addHook("afterSanitizeAttributes", (node) => {
  if (node.tagName === "A" && node.hasAttribute("href")) {
    const href = node.getAttribute("href");
    if (/^\/read\/[^/]/.test(localPath(href))) return; // 知识库里的另一份文档，在本页打开
    // 相对地址在这里没有对应的文件，保留文字，不做成点不开的链接
    if (!/^(#|[a-z][a-z\d+.-]*:|\/\/)/i.test(href)) { node.removeAttribute("href"); return; }
    node.setAttribute("rel", "noopener noreferrer nofollow");
    if (!href.startsWith("#")) node.setAttribute("target", "_blank");
  }
  if (node.tagName === "IMG") {
    const src = node.getAttribute("src") || "";
    // 只允许本站图片，避免打开文档时向外部发请求
    if (!localPath(src)?.startsWith("/api/v1/library/")) node.removeAttribute("src");
    node.setAttribute("loading", "lazy");
    if (!/^\d{1,2}(\.\d+)?%$|^\d{2,4}$/.test(node.getAttribute("width") || "")) node.removeAttribute("width");
  }
});

const RULES = {
  ALLOWED_TAGS: ["p", "br", "hr", "strong", "em", "s", "del", "sup", "sub", "code", "pre", "blockquote", "ul", "ol", "li",
    "h1", "h2", "h3", "h4", "h5", "h6", "table", "caption", "thead", "tbody", "tfoot", "tr", "th", "td", "a", "img", "span", "div"],
  ALLOWED_ATTR: ["href", "src", "alt", "title", "class", "colspan", "rowspan", "start", "width", "align"],
  ALLOW_DATA_ATTR: false,
  ALLOW_ARIA_ATTR: false,
  RETURN_DOM_FRAGMENT: true,
};

function typeset(box) {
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
}

/* 章节标题里也会有公式和加粗，例如“亮度水平适应因子 $F_L$”。加粗在标题里没有意义，只留文字 */
const TITLE = { ...RULES, ALLOWED_TAGS: ["sup", "sub", "code", "span"] };
const marked = /[*$`\\]/;
function inline(source) {
  md.set({ html: false }); // “vector<int>”这样的标题不是标签
  try { return purify.sanitize(md.renderInline(source), TITLE); } finally { md.set({ html: true }); }
}
export function heading(source) {
  if (!marked.test(source || "")) return source;
  const box = document.createElement("span");
  box.append(inline(source));
  typeset(box);
  return box;
}

/* 同一个标题的纯文字，用在网页标题、提示和画布上 */
export function plain(source) {
  return marked.test(source || "") ? inline(source).textContent : source;
}

export function renderMarkdown(source) {
  const box = document.createElement("div");
  box.className = "prose";
  box.append(purify.sanitize(md.render(source || ""), RULES));
  typeset(box);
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
