// 证据：把要用的几段收在一起，排序、写备注，再整理成带编号的引文或交给 AI。只存在这个浏览器里，访客和管理员分开存。

import { api, query } from "./api.js";
import { sitePath } from "./paths.js";
import { h, icon, num, purgeText, put, toast } from "./dom.js";
import { heap, slice, tints } from "./glass.js";
import { renderMarkdown } from "./markdown.js";
import { personal, store } from "./prefs.js";
import { readUrl } from "./browse.js";
import { copy, forAI, fromHit, link, numbered, source, stillThere, tell } from "./quote.js";

const STILL = matchMedia("(prefers-reduced-motion: reduce)");
let items = [];
let colour = new Map(); // 文件夹的颜色，和首页一致
let known = false;
let ui = null;

const load = () => { const saved = store(personal("kb.tray")); items = Array.isArray(saved) ? saved : []; };
function save() {
  try { localStorage.setItem(personal("kb.tray"), JSON.stringify(items)); return true; } catch { return false; }
}
const tint = (folder) => colour.get(folder) ?? tints([{ id: folder }]).get(folder);

/* ---------- 收进来 ---------- */

/* 收一条，返回要告诉用户的话。from 是点的按钮，新的一片从那里飞过来 */
function collect(item, from) {
  const same = items.find((i) => i.doc === item.doc && i.mark === item.mark);
  if (same) { ui.nudge(same.id); return "已经收过了"; }
  const next = { ...item, id: `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`, at: Math.floor(Date.now() / 1000), note: "" };
  items.push(next);
  if (!save()) {
    items.pop();
    throw new Error("没有收进去，浏览器的存储空间满了。");
  }
  ui.added(next, from);
  return "已收进";
}
export const evidence = () => [...items];
export const keep = (item, button) => tell(button, collect(item, button));

/* 按命中的切片收。取的是整段原文，不是摘要 */
export async function collectHit(hit, words, from) {
  const base = `/library/documents/${encodeURIComponent(hit.doc_id)}`;
  const [doc, section] = await Promise.all([api(base), api(`${base}/sections/${encodeURIComponent(hit.section_id)}`)]);
  return collect(fromHit(hit, doc, section, words), from);
}

/* 搜索结果旁边的“+” */
export function keepButton(hit, words, text) {
  const kept = () => items.some((i) => i.doc === hit.doc_id && i.chunk === hit.chunk_id);
  const show = (done) => {
    button.classList.toggle("done", done);
    button.setAttribute("aria-label", done ? "已收进证据" : "收进证据");
    if (!text) button.dataset.tip = done ? "已收进证据" : "收进证据";
    put(button, icon(done ? "check" : "plus"), text && (done ? "已收进证据" : "收进证据"));
  };
  const button = h("button", { type: "button", class: `keep${text ? " btn quiet" : ""}`, dataset: { side: "left" }, onclick: async () => {
    if (button.ariaBusy === "true") return;
    button.ariaBusy = "true";
    try {
      await collectHit(hit, words, button);
      show(true);
    } catch (e) { toast(e.message, "error"); } finally { button.ariaBusy = null; }
  } });
  show(kept());
  return button;
}

/* ---------- 右下角的一小摞和它的面板 ---------- */

export function mountTray() {
  load();
  const status = new Map(); // 每条的来源现在怎么样
  const art = h("span", { class: "heap-art" });
  const count = h("b");
  const button = h("button", { type: "button", class: "heap", "aria-controls": "tray", "aria-expanded": "false", onclick: () => toggle() }, art, h("span", {}, "证据 ", count));
  const total = h("p", { class: "meta" });
  const list = h("ol", { class: "proofs" });
  const said = h("p", { class: "sr", "aria-live": "polite" });
  const act = (run, done) => async (e) => { const b = e.currentTarget; try { await run(); tell(b, done); } catch (err) { toast(err.message, "error"); } };
  const question = () => new URLSearchParams(location.search).get("q") || "";
  const panel = h("aside", { class: "tray cut", id: "tray", "aria-label": "证据", tabindex: "-1", hidden: true },
    h("div", { class: "tray-head" }, h("div", {}, h("h2", {}, "证据"), total),
      h("button", { type: "button", class: "btn quiet", "aria-label": "收起证据", dataset: { tip: "收起" }, onclick: () => toggle(false) }, icon("close"))),
    list, said,
    h("div", { class: "tray-foot" },
      h("button", { type: "button", class: "btn primary", onclick: act(() => copy(forAI(items, question())), "已复制") }, icon("copy"), "复制给 AI"),
      h("button", { type: "button", class: "btn", onclick: act(() => copy(numbered(items)), "已复制") }, icon("quote"), "复制引文"),
      h("button", { type: "button", class: "btn quiet", "aria-label": "下载为 Markdown 文件", dataset: { tip: "下载 Markdown", side: "up" }, onclick: download }, icon("download")),
      h("button", { type: "button", class: "btn quiet", "aria-label": "清空证据", dataset: { tip: "清空", side: "up" }, onclick: () => remove([...items]) }, icon("trash"))));

  function download() {
    const url = URL.createObjectURL(new Blob([`# 证据\n\n${numbered(items)}\n`], { type: "text/markdown" }));
    h("a", { href: url, download: `证据 ${new Date().toLocaleDateString("zh-CN").replaceAll("/", "-")}.md` }).click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }

  /* 摞起来的样子：一条是一片，颜色和来源文件夹相同，新收的在最上面 */
  function stack() {
    button.hidden = !items.length && panel.hidden;
    put(art, heap(items.length ? items.map((i) => tint(i.folder)).reverse() : [0]));
    count.textContent = num(items.length);
    button.setAttribute("aria-label", `证据，${num(items.length)} 条`);
    const docs = new Set(items.map((i) => i.doc)).size;
    total.textContent = items.length ? `${num(items.length)} 条，来自 ${num(docs)} 份文档` : "还没有收进来的内容";
    panel.classList.toggle("bare", !items.length);
    if (!known && items.length) paint();
  }
  // 颜色要看全部文件夹才能定。读不到时按各自的编号算，多数情况下一样
  function paint() {
    known = true;
    api("/library/home").then((data) => { colour = tints(data.folders); stack(); if (!panel.hidden) draw(); }).catch(() => { known = false; });
  }

  const tag = (item) => {
    const now = status.get(item.id);
    return now ? h("span", { class: `tag ${now.kind}` }, now.text) : null;
  };
  // 在首页就留在首页打开，搜索词也留着；在别处就进阅读页
  const place = (item) => {
    if (document.body.dataset.view !== "home") return readUrl(item.doc, item.section, item.chunk);
    const now = new URLSearchParams(location.search);
    return `/${query({ folder: now.get("folder"), q: now.get("q"), ranking: now.get("ranking"), doc: item.doc, section: item.section, chunk: item.chunk })}`;
  };

  function row(item, i) {
    const text = h("div", { class: "proof-text" }, renderMarkdown(item.md));
    const more = h("button", { type: "button", class: "more", hidden: true, onclick: () => { const open = text.classList.toggle("open"); more.textContent = open ? "收起" : "展开全文"; } }, "展开全文");
    const note = h("textarea", { class: "proof-note", rows: 1, placeholder: "写点备注", "aria-label": `第 ${i + 1} 条的备注`, oninput: () => { item.note = note.value.trim(); save(); grow(); } });
    const grow = () => { note.style.height = "auto"; note.style.height = `${note.scrollHeight + 2}px`; };
    note.value = item.note || "";
    const from = h("a", { class: "proof-from", href: link(item), onclick: () => { from.href = sitePath(place(item)); } }, source(item));
    const el = h("li", { class: "proof", dataset: { id: item.id } },
      h("button", { type: "button", class: "grab", "aria-label": `第 ${i + 1} 条，拖动或按上下键调整顺序` }, slice(tint(item.folder), 0.3), h("span", {}, num(i + 1))),
      h("div", {}, text, more, from, tag(item), note),
      h("button", { type: "button", class: "btn quiet drop", "aria-label": `移除第 ${i + 1} 条`, onclick: () => remove([item]) }, icon("close")));
    el.settle = () => { more.hidden = text.scrollHeight <= text.clientHeight + 6; grow(); };
    return el;
  }
  function draw() {
    put(list, items.length ? items.map(row) : h("li", { class: "proof-none" }, "选中正文里的一段，或点搜索结果旁边的“+”，就会收到这里。"));
    for (const el of list.children) el.settle?.();
  }

  /* 拿掉几条，可以撤销 */
  function remove(gone) {
    const before = [...items];
    const at = items.indexOf(gone[0]);
    items = items.filter((i) => !gone.includes(i));
    save(); stack(); draw();
    (list.querySelectorAll(".drop")[Math.min(at, items.length - 1)] || panel).focus({ preventScroll: true });
    toast(gone.length > 1 ? `已清空 ${num(gone.length)} 条证据` : "已移除一条证据", "info", { text: "撤销", run: () => {
      // 中间又收了新的，也要留着
      items = [...before, ...items.filter((i) => !before.includes(i))];
      save(); stack(); draw();
    } });
  }

  /* 调整顺序：拖动，或者在手柄上按上下键 */
  function reorder(from, to, focus) {
    if (to < 0 || to >= items.length || to === from) return;
    items.splice(to, 0, ...items.splice(from, 1));
    save(); stack(); draw();
    if (focus) list.children[to].querySelector(".grab").focus({ preventScroll: true });
    list.children[to].scrollIntoView({ block: "nearest" });
    said.textContent = `移到第 ${to + 1} 条`;
  }
  list.addEventListener("keydown", (e) => {
    const step = e.target.closest(".grab") && { ArrowUp: -1, ArrowDown: 1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const from = [...list.children].indexOf(e.target.closest("li"));
    reorder(from, from + step, true);
  });
  list.addEventListener("pointerdown", (e) => {
    const grab = e.target.closest(".grab");
    if (!grab || e.button) return;
    e.preventDefault();
    const held = grab.closest("li");
    const rows = [...list.children];
    const from = rows.indexOf(held);
    const mids = rows.map((r) => r.offsetTop + r.offsetHeight / 2);
    const [y0, scroll0, step] = [e.clientY, list.scrollTop, held.offsetHeight + (parseFloat(getComputedStyle(list).rowGap) || 0)];
    let to = from;
    let y = y0;
    let timer = 0;
    grab.setPointerCapture(e.pointerId);
    held.classList.add("held");
    const shift = () => {
      const by = y - y0 + list.scrollTop - scroll0;
      held.style.translate = `0 ${by}px`;
      // 边缘越过邻居的中线就换位，几条高矮不同时也顺手
      const [top, bottom] = [held.offsetTop + by, held.offsetTop + held.offsetHeight + by];
      to = from + mids.filter((m, i) => i > from && bottom > m).length - mids.filter((m, i) => i < from && top < m).length;
      rows.forEach((r, i) => { if (r !== held) r.style.translate = i > from && i <= to ? `0 ${-step}px` : i < from && i >= to ? `0 ${step}px` : ""; });
    };
    // 拖到边上时跟着滚
    const roll = () => {
      const box = list.getBoundingClientRect();
      const by = y < box.top + 40 ? -7 : y > box.bottom - 40 ? 7 : 0;
      if (by) { list.scrollTop += by; shift(); }
      timer = requestAnimationFrame(roll);
    };
    const move = (ev) => { y = ev.clientY; shift(); };
    const end = (ev) => {
      cancelAnimationFrame(timer);
      grab.removeEventListener("pointermove", move);
      for (const name of ["pointerup", "pointercancel"]) grab.removeEventListener(name, end);
      held.classList.remove("held");
      for (const r of rows) r.style.translate = "";
      if (ev.type === "pointerup") reorder(from, to);
    };
    grab.addEventListener("pointermove", move);
    for (const name of ["pointerup", "pointercancel"]) grab.addEventListener(name, end);
    roll();
  });

  /* 来源后来有没有变：文档被清理、源文件被删、正文里已经没有这一段 */
  async function verify() {
    const docs = new Map();
    const get = (path) => api(path).catch((e) => ({ error: e.status || -1 }));
    await Promise.all([...new Set(items.map((i) => i.doc))].map(async (id) => docs.set(id, await get(`/library/documents/${encodeURIComponent(id)}`))));
    await Promise.all(items.map(async (item) => {
      const doc = docs.get(item.doc);
      let now = null;
      if (!doc || (doc.error && doc.error !== 404)) return; // 连不上服务时不下结论
      if (doc.error) now = { kind: "bad", text: "来源已经不在知识库里" };
      else if (doc.status === "deleted") now = { kind: "warn", text: `源文件已删除，${purgeText(doc.purge_at)}` };
      else if (doc.updated_at > item.at && doc.outline?.length) {
        const section = await get(`/library/documents/${encodeURIComponent(item.doc)}/sections/${encodeURIComponent(item.section)}`);
        if (section.error === 404 || (section.blocks && !stillThere(item, section))) now = { kind: "warn", text: "原文已更新，这一段有变化" };
      }
      if (now) status.set(item.id, now); else status.delete(item.id);
      const el = [...list.children].find((r) => r.dataset.id === item.id);
      if (!el) return;
      el.querySelector(".tag")?.remove();
      if (now) el.querySelector(".proof-from").after(tag(item));
    }));
  }

  function toggle(open = panel.hidden) {
    if (open === !panel.hidden) return;
    const inside = panel.contains(document.activeElement);
    panel.hidden = !open;
    document.body.classList.toggle("tray-open", open);
    button.setAttribute("aria-expanded", String(open));
    if (open) { stack(); draw(); verify(); panel.focus({ preventScroll: true }); }
    else { stack(); if (inside) button.focus({ preventScroll: true }); }
    dispatchEvent(new Event("tray")); // 网状图让出面板占的位置
  }
  panel.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.stopPropagation(); e.preventDefault(); toggle(false); } });
  // 在别的标签页里改了，这里也跟着变
  addEventListener("storage", (e) => { if (e.key === personal("kb.tray")) { load(); stack(); if (!panel.hidden) draw(); } });

  ui = {
    added(item, from) {
      stack();
      if (!panel.hidden) { draw(); list.lastElementChild.scrollIntoView({ block: "nearest" }); }
      fly(from, item);
    },
    nudge(id) {
      const el = panel.hidden ? button : [...list.children].find((r) => r.dataset.id === id);
      el?.scrollIntoView({ block: "nearest" });
      if (!STILL.matches) el?.animate([{ translate: "0" }, { translate: "-6px 0" }, { translate: "5px 0" }, { translate: "0" }], { duration: 260, easing: "ease-out" });
    },
  };
  /* 新的一片从按钮飞到右下角，看得见收到了哪里 */
  function fly(from, item) {
    if (STILL.matches || !from) return;
    const [a, b] = [from.getBoundingClientRect(), art.getBoundingClientRect()];
    const [x, y] = [a.left + a.width / 2 - 16, a.top + a.height / 2 - 16];
    const [dx, dy] = [b.left + b.width / 2 - 16 - x, b.top + 6 - y];
    const piece = h("span", { class: "flying" }, slice(tint(item.folder), 0.3));
    piece.style.left = `${x}px`;
    piece.style.top = `${y}px`;
    document.body.append(piece);
    const time = Math.min(620, 300 + Math.hypot(dx, dy) * 0.35);
    piece.animate([{ translate: "0 0", scale: 0.6, opacity: 0.4 }, { translate: `${dx * 0.45}px ${dy * 0.45 - 70}px`, scale: 1.25, opacity: 1, offset: 0.45 }, { translate: `${dx}px ${dy}px`, scale: 1, opacity: 1 }], { duration: time, easing: "cubic-bezier(0.45, 0, 0.3, 1)" })
      .finished.catch(() => {}).then(() => { piece.remove(); art.animate([{ translate: "0 0" }, { translate: "0 3px" }, { translate: "0 0" }], { duration: 180, easing: "ease-out" }); });
  }

  document.body.append(button, panel);
  stack();
}
