// 在正文里标出搜索命中的词，并能一处一处地跳。每一处包一层 <mark>，关掉时原样拆掉。

import { h, icon } from "./dom.js";

const STILL = matchMedia("(prefers-reduced-motion: reduce)");
const MOST = 200;

/* 英文和数字要整词对上，中文按字找 */
function pattern(words) {
  const parts = words.map((w) => {
    const text = w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    return `${/^[a-z0-9]/i.test(w) ? "(?<![A-Za-z0-9])" : ""}${text}${/[a-z0-9]$/i.test(w) ? "(?![A-Za-z0-9])" : ""}`;
  });
  return new RegExp(parts.join("|"), "gi");
}

/* 公式、翻页按钮和页码里的不标 */
function wrap(article, words) {
  const find = pattern(words);
  const texts = [];
  const walk = document.createTreeWalker(article, NodeFilter.SHOW_TEXT, {
    acceptNode: (node) => (node.parentElement.closest(".katex, .math-raw, .turn, .children, .crumbs, .page-mark") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT),
  });
  while (walk.nextNode()) texts.push(walk.currentNode);
  const found = [];
  for (const node of texts) {
    const pieces = [];
    let from = 0;
    for (const m of node.data.matchAll(find)) {
      if (found.length >= MOST) break;
      if (m.index > from) pieces.push(node.data.slice(from, m.index));
      found.push(h("mark", { class: "word" }, m[0]));
      pieces.push(found.at(-1));
      from = m.index + m[0].length;
    }
    if (from) node.replaceWith(...pieces, ...(from < node.data.length ? [node.data.slice(from)] : []));
  }
  return found;
}

/* article 是正文，scroller 是带着它滚动的元素（整页滚动时不传）。ondismiss 在用户关掉标记时调用 */
export function createMarks(article, { scroller, ondismiss } = {}) {
  let found = [];
  let now = 0;
  const count = h("span", { "aria-live": "polite" });
  const move = (step) => { if (found.length) { paint((now + step + found.length) % found.length); reveal(); } };
  const jumps = [h("button", { type: "button", class: "btn quiet", "aria-label": "上一处命中", dataset: { tip: "上一处　Shift N", side: "up" }, onclick: () => move(-1) }, icon("back")),
    h("button", { type: "button", class: "btn quiet forward", "aria-label": "下一处命中", dataset: { tip: "下一处　N", side: "up" }, onclick: () => move(1) }, icon("back"))];
  const el = h("div", { class: "marks", role: "group", "aria-label": "搜索命中的词", hidden: true }, count, jumps,
    h("button", { type: "button", class: "btn quiet", "aria-label": "不再标出命中的词", dataset: { tip: "不再标出", side: "up" }, onclick: () => { clear(); ondismiss?.(); } }, icon("close")));

  function paint(next) {
    found[now]?.classList.remove("now");
    now = next;
    found[now].classList.add("now");
    count.textContent = `第 ${now + 1} 处，共 ${found.length}${found.length >= MOST ? "+" : ""} 处`;
  }
  function reveal(smooth = true) {
    const box = found[now].getBoundingClientRect();
    const view = scroller ? scroller.getBoundingClientRect() : { top: 0, height: innerHeight };
    // 已经在视野中间一带就不动
    if (box.top > view.top + view.height * 0.18 && box.bottom < view.top + view.height * 0.72) return;
    (scroller || window).scrollBy({ top: box.top - view.top - view.height * 0.4, behavior: smooth && !STILL.matches ? "smooth" : "instant" });
  }
  function clear() {
    for (const m of found) m.replaceWith(...m.childNodes);
    if (found.length) article.normalize();
    found = [];
    now = 0;
    el.hidden = true;
  }
  const onKey = (e) => {
    if (e.key.toLowerCase() !== "n" || !found.length || !el.isConnected || e.altKey || e.metaKey || e.ctrlKey) return;
    if (e.target.closest?.("input, textarea, select, dialog") || document.querySelector("dialog[open]")) return;
    e.preventDefault();
    move(e.shiftKey ? -1 : 1);
  };
  document.addEventListener("keydown", onKey);

  return {
    el,
    clear,
    /* hit 是命中的那一段。从它里面的第一处开始数；整节都没有原词时说明是按意思找到的 */
    show(words, hit) {
      clear();
      if (!words.length) return false;
      found = wrap(article, words);
      for (const b of jumps) b.hidden = found.length < 2;
      el.hidden = !found.length && !hit;
      if (!found.length) { count.textContent = "按意思找到的，这一节没有原词"; return false; }
      const first = hit ? found.findIndex((m) => hit.contains(m)) : 0;
      paint(Math.max(0, first));
      if (hit && first >= 0) reveal(false);
      return !hit || first >= 0;
    },
    dispose() { clear(); document.removeEventListener("keydown", onKey); },
  };
}
