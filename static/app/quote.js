// 从正文里取引文。选中的内容还原成 Markdown：公式是 LaTeX，表格带表头，出处带着文档、章节、页码和站内链接。

import { h, icon, pages, put } from "./dom.js";
import { plain, renderMarkdown } from "./markdown.js";
import { readUrl } from "./browse.js";
import { sitePath } from "./paths.js";

const MATH = ".math-inline, .math-display";
const SKIP = ".crumbs, .turn, .children, .page-mark";
const elementOf = (node) => (node.nodeType === 1 ? node : node.parentElement);

/* ---------- 正文 → Markdown ---------- */

const tex = (el) => (el.getAttribute("aria-label") || el.textContent).trim();
const wrap = (mark, text) => (text.trim() ? text.replace(/^(\s*)([\s\S]*?)(\s*)$/, `$1${mark}$2${mark}$3`) : text);

function inline(node) {
  if (node.nodeType === 3) return node.data.replace(/\s+/g, " ");
  if (node.nodeType !== 1) return "";
  if (node.matches(MATH)) return `$${tex(node)}$`;
  const inner = () => [...node.childNodes].map(inline).join("");
  switch (node.tagName) {
    case "BR": return "\n";
    case "IMG": return node.getAttribute("src") ? `![${node.alt}](${node.src})` : "";
    case "CODE": return `\`${node.textContent}\``;
    case "STRONG": return wrap("**", inner());
    case "EM": return wrap("*", inner());
    case "S": case "DEL": return wrap("~~", inner());
    case "SUP": case "SUB": { const tag = node.tagName.toLowerCase(); return `<${tag}>${inner()}</${tag}>`; }
    case "A": return node.hasAttribute("href") ? `[${inner()}](${node.href})` : inner();
    default: return inner();
  }
}

/* 合并的单元格摊开：跨行的每行都重复一遍，跨列的后面留空。rows 省略时取整张表，否则取表头和这几行 */
function table(el, rows) {
  const grid = [];
  const all = [...el.rows];
  all.forEach((tr, y) => {
    let x = 0;
    for (const cell of tr.cells) {
      while (grid[y]?.[x] !== undefined) x += 1;
      const text = [...cell.childNodes].map(inline).join("").replace(/\s*\n\s*/g, " ").replace(/\|/g, "\\|").trim();
      for (let dy = 0; dy < Math.min(cell.rowSpan, all.length - y); dy++) for (let dx = 0; dx < cell.colSpan; dx++) (grid[y + dy] ||= [])[x + dx] = dx ? "" : text;
      x += cell.colSpan;
    }
  });
  const width = Math.max(1, ...grid.map((r) => r?.length || 0));
  const line = (y) => `| ${Array.from({ length: width }, (_, i) => grid[y]?.[i] || "").join(" | ")} |`;
  const body = all.map((_, y) => y).filter((y) => y > 0 && (!rows || rows.includes(all[y])));
  return [line(0), `|${" --- |".repeat(width)}`, ...body.map(line)].join("\n");
}

function list(el, indent = "") {
  let n = el.getAttribute("start") ? Number(el.getAttribute("start")) : 1;
  const filled = (li) => li.tagName === "LI" && (li.textContent.trim() || li.querySelector("img")); // 选区带到的空项不算
  return [...el.children].filter(filled).map((li) => {
    const mark = el.tagName === "OL" ? `${n++}. ` : "- ";
    const pad = indent + " ".repeat(mark.length);
    const parts = blocks(li, pad);
    return `${indent}${mark}${parts.join(`\n${pad}`).replace(/^\s+/, "")}`;
  }).join("\n");
}

const BLOCK = /^(P|DIV|SECTION|H[1-6]|UL|OL|LI|PRE|BLOCKQUOTE|TABLE|HR)$/;
function blocks(parent, indent = "") {
  const out = [];
  let line = "";
  const flush = () => { const text = line.replace(/ *\n */g, "\n").trim(); if (text) out.push(text); line = ""; };
  for (const node of parent.childNodes) {
    if (node.nodeType !== 1) { line += inline(node); continue; }
    if (node.matches(SKIP)) continue;
    if (node.dataset.md) { flush(); out.push(node.dataset.md); continue; }
    if (node.matches(".math-display")) { flush(); out.push(`$$\n${tex(node)}\n$$`); continue; }
    if (!BLOCK.test(node.tagName)) { line += inline(node); continue; }
    flush();
    if (/^H\d$/.test(node.tagName)) out.push(wrap("**", inline(node).replace(/\*\*/g, "").trim()));
    else if (node.tagName === "UL" || node.tagName === "OL") out.push(list(node, indent));
    else if (node.tagName === "PRE") out.push(`\`\`\`\n${node.textContent.replace(/\n$/, "")}\n\`\`\``);
    else if (node.tagName === "BLOCKQUOTE") out.push(quoted(blocks(node).join("\n\n")));
    else if (node.tagName === "TABLE") out.push(table(node));
    else if (node.tagName !== "HR") out.push(...blocks(node, indent));
  }
  flush();
  return out.filter(Boolean);
}

/* 去掉记号的一行文字，给摘要用。公式留下原来的写法 */
export function flat(source) {
  const box = renderMarkdown(source);
  for (const el of box.querySelectorAll(MATH)) el.textContent = tex(el);
  return box.textContent.replace(/\s+/g, " ").trim();
}

const quoted = (text) => text.split("\n").map((l) => (l ? `> ${l}` : ">")).join("\n");

// 选区和这个元素真的有重叠的内容。拖选常常多出下一段开头的零个字
function touches(range, el) {
  if (!range.intersectsNode(el)) return false;
  const part = new Range();
  part.selectNodeContents(el);
  if (range.compareBoundaryPoints(Range.START_TO_START, part) > 0) part.setStart(range.startContainer, range.startOffset);
  if (range.compareBoundaryPoints(Range.END_TO_END, part) < 0) part.setEnd(range.endContainer, range.endOffset);
  return part.toString().trim() !== "";
}

/* 选区 → Markdown。公式只选到一半时取整个，表格选到几行就取表头和这几行 */
function selected(range, article) {
  const r = range.cloneRange();
  const [head, tail] = [r.startContainer, r.endContainer].map((node) => elementOf(node).closest(MATH));
  if (head) r.setStartBefore(head);
  if (tail) r.setEndAfter(tail);
  const top = elementOf(r.commonAncestorContainer);
  if (top.closest("pre")) { const text = r.toString().replace(/\n$/, ""); return text.includes("\n") ? `\`\`\`\n${text}\n\`\`\`` : `\`${text}\``; }
  const inside = top.closest("table");
  if (inside && !top.closest("td, th")) return table(inside, [...inside.rows].filter((tr) => touches(r, tr)));
  const tables = [...article.querySelectorAll("table")].filter((t) => r.intersectsNode(t));
  const part = r.cloneContents();
  part.querySelectorAll("table").forEach((t, i) => {
    const rows = tables[i] ? [...tables[i].rows].filter((tr) => touches(r, tr)) : [];
    const stand = document.createElement("div");
    if (rows.length) stand.dataset.md = table(tables[i], rows);
    t.replaceWith(stand);
  });
  const box = document.createElement("div");
  const items = top.closest("ul, ol") === top && top;
  if (items) { // 选了一个列表里的几项
    const shell = items.cloneNode(false);
    if (items.tagName === "OL") shell.setAttribute("start", (Number(items.getAttribute("start")) || 1) + [...items.children].findIndex((li) => touches(r, li)));
    shell.append(part);
    box.append(shell);
  } else box.append(part);
  return blocks(box).join("\n\n");
}

/* ---------- 一条引文 ---------- */

// 去掉空白后的开头一段，用来判断原文还在不在、是不是收过同一段
const squash = (text) => text.replace(/\s+/g, "").slice(0, 400);

/* doc 是文档，section 是章节，都是接口返回的样子 */
const about = (doc, section) => ({
  doc: doc.doc_id, section: section.section_id, title: doc.title, folder: doc.folder.id, book: doc.book || null,
  path: section.path.map(plain).filter((t, i) => i || t !== doc.title),
});

/* 选区里的一条。没有页码的格式只写章节 */
function fromSelection(range, article, doc, section) {
  const body = [...article.querySelectorAll(".block")].filter((b) => touches(range, b));
  const paged = doc.pages ? body.flatMap((b) => (b.dataset.page ? [b] : [...b.querySelectorAll("[data-page]")].filter((tr) => touches(range, tr)))).map((b) => Number(b.dataset.page)).filter(Boolean) : [];
  return {
    ...about(doc, section), chunk: body[0]?.dataset.chunk || null, md: selected(range, article), mark: squash(range.toString()),
    pages: paged.length ? [Math.min(...paged), Math.max(...paged)] : null,
  };
}

/* 搜索命中的一段。extra 是和它连在一起的切片。表格很长、分成几个切片时，只取表头和含有命中词的几行 */
export function fromHit(hit, doc, section, words = []) {
  const chunks = [...new Set([hit.chunk_id, ...(hit.extra || [])])];
  const parts = section.blocks.filter((b) => b.type !== "heading" && chunks.some((id) => b.chunk_ids?.includes(id)));
  const paged = doc.pages ? parts.map((b) => b.chunk_pages?.[hit.chunk_id] || b.page).filter(Boolean) : [];
  const box = document.createElement("div");
  box.append(...parts.map((b) => {
    const el = renderMarkdown(b.markdown);
    if (b.type === "table" && b.chunk_ids.length > 1) for (const t of el.querySelectorAll("table")) {
      const rows = [...t.rows].filter((tr, i) => i && words.some((w) => tr.textContent.toLowerCase().includes(w)));
      if (rows.length) t.dataset.md = table(t, rows.slice(0, 30));
    }
    return el;
  }));
  const text = parts.length ? box.textContent : hit.snippet;
  return { ...about(doc, section), chunk: hit.chunk_id, md: parts.length ? blocks(box).join("\n\n") : hit.snippet, mark: squash(text), pages: paged.length ? [Math.min(...paged), Math.max(...paged)] : null };
}

/* 章节里还有没有这一段 */
export function stillThere(item, section) {
  const box = document.createElement("div");
  box.append(...section.blocks.map((b) => renderMarkdown(b.markdown)));
  return box.textContent.replace(/\s+/g, "").includes(item.mark);
}

export const source = (item) => [item.book?.title, item.title, item.path.filter((t) => t !== item.title && t !== item.book?.title).join(" › "), item.pages && pages(...item.pages)].filter(Boolean).join("，");
export const link = (item) => new URL(sitePath(readUrl(item.doc, item.section, item.chunk)), location.origin).href;
const credit = (item) => `[${source(item).replace(/[[\]]/g, "\\$&")}](${link(item)})`;

/* 单独一条：引用块，最后一行是出处 */
const cite = (item) => `${quoted(item.md)}\n>\n> — ${credit(item)}`;

/* 编号的一组。放进文档或笔记里用 */
export const numbered = (items) => items.map((item, i) => [`**[${i + 1}]** ${credit(item)}`, quoted(item.md), item.note && `备注：${item.note}`].filter(Boolean).join("\n\n")).join("\n\n");

/* 交给 AI 的版本：要求只依据材料，并用编号注明出处 */
export const forAI = (items, question) => [
  "请只依据下面的材料回答，并用 [1] 这样的编号注明每句话的出处。材料里没有的内容，直接说明没有找到依据，不要补充。",
  ...items.map((item, i) => [`[${i + 1}] ${source(item)}`, item.md, item.note && `（备注：${item.note}）`].filter(Boolean).join("\n")),
  `问题：${question || ""}`,
].join("\n\n");

/* ---------- 复制 ---------- */

/* 用局域网地址打开时没有剪贴板接口，借系统的复制命令 */
export async function copy(text) {
  if (navigator.clipboard && isSecureContext) { await navigator.clipboard.writeText(text); return; }
  let done = false;
  const take = (e) => { e.clipboardData.setData("text/plain", text); e.preventDefault(); e.stopImmediatePropagation(); done = true; };
  document.addEventListener("copy", take, true);
  document.execCommand("copy");
  if (!done) { // 没有选中文字时，Safari 不发出复制事件
    const box = h("textarea", { class: "sr", readOnly: true });
    box.value = text;
    (document.querySelector("dialog[open]") || document.body).append(box);
    box.select();
    document.execCommand("copy");
    box.remove();
  }
  document.removeEventListener("copy", take, true);
  if (!done) throw new Error("浏览器没有允许复制。");
}

/* 按钮原地说一声结果，过一会儿变回来。宽度不变，旁边的按钮不会挪动 */
export function tell(button, text, name = "check") {
  if (!button.isConnected) return;
  clearTimeout(button.timer);
  button.before_ ||= [...button.childNodes];
  button.style.minWidth = `${button.offsetWidth}px`;
  put(button, icon(name), text);
  button.timer = setTimeout(() => { put(button, button.before_); button.before_ = null; button.style.minWidth = ""; }, 1600);
}

/* ---------- 选中之后的小条 ---------- */

/* article 是正文，scroller 是带着它滚动的元素。now() 给出正在读的 { doc, section }，keep(引文, 按钮) 收进证据 */
export function createBubble(article, { scroller, now, keep }) {
  let range = null;
  let timer = null;
  let down = false;
  const item = () => { const { doc, section } = now(); return fromSelection(range, article, doc, section); };
  const act = (run) => async (e) => { const button = e.currentTarget; try { await run(button); } catch (err) { tell(button, err.message, "close"); } };
  const el = h("div", { class: "bubble", role: "toolbar", "aria-label": "选中的文字", hidden: true },
    h("button", { type: "button", onclick: act(async (b) => { await copy(cite(item())); tell(b, "已复制"); }) }, icon("quote"), "复制引文"),
    h("button", { type: "button", onclick: act(async (b) => { await copy(link(item())); tell(b, "已复制"); }) }, icon("link"), "复制链接"),
    h("button", { type: "button", onclick: act((b) => keep(item(), b)) }, icon("plus"), "收进证据"));
  el.addEventListener("pointerdown", (e) => e.preventDefault()); // 点按钮时不丢掉选区
  el.addEventListener("mousedown", (e) => e.preventDefault());
  article.after(el);

  /* 放在选区上面，放不下就放下面，不压住选中的文字。手机上系统菜单在上面，所以总放下面 */
  function place() {
    const rects = [...range.getClientRects()].filter((r) => r.width > 1);
    if (!rects.length) { hide(); return; }
    const home = el.offsetParent.getBoundingClientRect();
    const view = scroller ? scroller.getBoundingClientRect() : { top: document.querySelector("#topbar").offsetHeight, bottom: innerHeight };
    const first = rects.reduce((a, b) => (b.top < a.top - 2 ? b : a));
    const last = rects.reduce((a, b) => (b.bottom > a.bottom + 2 ? b : a));
    const [above, below] = [first.top - el.offsetHeight - 8, last.bottom + 8];
    const fits = (y) => y >= view.top + 4 && y + el.offsetHeight <= view.bottom - 4;
    const touch = matchMedia("(pointer: coarse)").matches;
    const top = !touch && fits(above) ? above : fits(below) ? below : fits(above) ? above : view.top + 8;
    const anchor = top === below ? last : first;
    const left = Math.max(home.left + 8, Math.min(anchor.left + anchor.width / 2 - el.offsetWidth / 2, home.right - el.offsetWidth - 8));
    el.style.left = `${left - home.left}px`;
    el.style.top = `${top - home.top}px`;
    el.classList.toggle("under", top === below);
  }
  function hide() { range = null; el.hidden = true; }
  function check() {
    const picked = getSelection();
    const at = picked.rangeCount && !picked.isCollapsed ? picked.getRangeAt(0) : null;
    if (!at || !article.isConnected || !at.intersectsNode(article) || !now()) { hide(); return; }
    range = at.cloneRange(); // 拖到了正文外面时，只算正文里的
    const whole = new Range();
    whole.selectNodeContents(article);
    if (range.compareBoundaryPoints(Range.START_TO_START, whole) < 0) range.setStart(whole.startContainer, whole.startOffset);
    if (range.compareBoundaryPoints(Range.END_TO_END, whole) > 0) range.setEnd(whole.endContainer, whole.endOffset);
    if (!range.toString().trim() || ![...article.querySelectorAll(".block, h1")].some((b) => touches(range, b))) { hide(); return; }
    el.hidden = false;
    place();
  }
  const soon = (ms) => { clearTimeout(timer); timer = setTimeout(check, ms); };
  const events = {
    selectionchange: () => { if (getSelection().isCollapsed) { if (range && !el.contains(document.activeElement)) hide(); } else if (!down) soon(180); },
    pointerdown: (e) => { if (el.contains(e.target)) return; down = true; clearTimeout(timer); el.hidden = true; },
    pointerup: () => { if (down) { down = false; soon(10); } },
    pointercancel: () => { down = false; soon(180); },
    // 先收起小条，再按一次才关正文
    keydown: (e) => { if (e.key === "Escape" && !el.hidden) { getSelection().removeAllRanges(); hide(); e.preventDefault(); e.stopImmediatePropagation(); } },
  };
  for (const [name, run] of Object.entries(events)) document.addEventListener(name, run, true);
  return { el, hide, dispose() { clearTimeout(timer); for (const [name, run] of Object.entries(events)) document.removeEventListener(name, run, true); } };
}
