// 还在试的几种玩法，地址加 ?lab=1 才会载入，加 ?lab=0 退出。都只用现有的数据和接口，去留由使用者决定。
// 圈选：圈出几份，只在这几份里找。热区：哪些常被搜到，哪些从没被搜到。成书：把收集的证据排成一本小书。开口：库先说一句。

import { h, icon, num, put, toast } from "./dom.js";
import { book as bookIcon, slice, tints } from "./glass.js";
import { renderMarkdown } from "./markdown.js";
import { newcomers, progress } from "./progress.js";
import { personal, recents, store } from "./prefs.js";
import { link, numbered, source } from "./quote.js";
import { evidence } from "./tray.js";

const STILL = matchMedia("(prefers-reduced-motion: reduce)");
const SVG = "http://www.w3.org/2000/svg";
const shape = (tag, attrs) => { const el = document.createElementNS(SVG, tag); for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v); return el; };
const heat = () => store(personal("kb.heat")) || {};

/* host：root、graph、data()、go(地址)、within(编号集合)（只在这几份里搜）、ask(搜索词)、pair(两份)、open(文档, 章节) */
export function mount(host) {
  const { root, graph, data } = host;
  const style = h("link", { rel: "stylesheet", href: new URL("./lab.css", import.meta.url).href });
  document.head.append(style);
  const tools = [["fit", "圈选", lasso], ["jobs", "热区", hot], ["library", "成书", bind], ["logs", "开口", speak]]
    .map(([name, text, run]) => h("button", { type: "button", class: "btn quiet", "aria-pressed": "false", onclick: (e) => run(e.currentTarget) }, icon(name), text));
  const bar = h("div", { class: "lab-bar", role: "group", "aria-label": "实验" }, h("span", { class: "meta" }, "实验"), tools);
  const layer = h("div", { class: "lab-layer" }); // 圈选的线和热区画在这里，盖在图上
  root.append(layer, bar);
  const nameOf = (id) => data().documents.find((d) => d.doc_id === id)?.title || data().books.find((b) => b.book_id === id)?.title;
  const stops = [];
  const press = (button, on) => button.setAttribute("aria-pressed", String(on));

  /* ---------- 圈选：在图上圈出几份，只在这几份里找 ---------- */

  let circling = null;
  function lasso(button) {
    if (circling) { circling(); return; }
    press(button, true);
    const svg = shape("svg", { class: "lab-draw" });
    const path = shape("path", {});
    svg.append(path);
    const input = h("input", { type: "search", placeholder: "只在这几份里找", "aria-label": "只在圈出的几份里找", enterkeyhint: "search" });
    const count = h("strong");
    const both = h("button", { type: "button", class: "btn", hidden: true }, icon("columns"), "并排读");
    const ask = h("form", { class: "lab-ask", hidden: true, onsubmit: (e) => {
      e.preventDefault();
      if (!input.value.trim()) { input.focus(); return; }
      host.within(new Set(picked));
      host.ask(input.value.trim());
      end(true);
    } }, count, input, h("button", { class: "btn primary" }, "搜索"), both);
    const hint = h("p", { class: "lab-hint" }, "按住拖一圈，把想问的几份圈起来");
    layer.append(svg, ask, hint);
    layer.classList.add("drawing");
    let points = null;
    let picked = [];
    const where = (e) => { const box = layer.getBoundingClientRect(); return [e.clientX - box.left, e.clientY - box.top]; };
    const inside = ([x, y]) => { // 射线法
      let odd = false;
      for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
        const [[ax, ay], [bx, by]] = [points[i], points[j]];
        if ((ay > y) !== (by > y) && x < ((bx - ax) * (y - ay)) / (by - ay) + ax) odd = !odd;
      }
      return odd;
    };
    const redraw = (shut) => path.setAttribute("d", points?.length ? `M${points.map((p) => p.map(Math.round).join(" ")).join("L")}${shut ? "Z" : ""}` : "");
    svg.addEventListener("pointerdown", (e) => { if (e.button) return; svg.setPointerCapture(e.pointerId); points = [where(e)]; ask.hidden = true; hint.hidden = true; });
    svg.addEventListener("pointermove", (e) => {
      if (!points || !svg.hasPointerCapture(e.pointerId)) return;
      const p = where(e);
      if (Math.hypot(p[0] - points.at(-1)[0], p[1] - points.at(-1)[1]) < 4) return;
      points.push(p);
      redraw(false);
      picked = points.length > 3 ? graph.spots().filter((s) => inside([s.x, s.y])).map((s) => s.id) : [];
      graph.found(new Map(picked.map((id) => [id, { layers: [] }])), { still: true });
    });
    svg.addEventListener("pointerup", () => {
      if (!points) return;
      redraw(true);
      ask.hidden = !picked.length;
      hint.hidden = !!picked.length;
      count.textContent = `圈了 ${num(picked.length)} 份`;
      const docs = picked.filter((id) => data().documents.some((d) => d.doc_id === id));
      both.hidden = docs.length !== 2;
      both.onclick = () => { host.pair(...docs); end(); };
      if (picked.length) input.focus({ preventScroll: true }); else points = null;
    });
    const key = (e) => { if (e.key === "Escape") { e.preventDefault(); e.stopImmediatePropagation(); end(); } };
    document.addEventListener("keydown", key, true);
    function end(keep) {
      document.removeEventListener("keydown", key, true);
      layer.classList.remove("drawing");
      for (const el of [svg, ask, hint]) el.remove();
      if (!keep) graph.found(null, { still: true });
      press(button, false);
      circling = null;
    }
    circling = end;
  }

  /* ---------- 热区：被搜到的次数，画在每一摞脚下 ---------- */

  const count = (e) => { const all = heat(); for (const id of e.detail) all[id] = (all[id] || 0) + 1; store(personal("kb.heat"), all); warm?.(); };
  addEventListener("searched", count);
  stops.push(() => removeEventListener("searched", count));
  let warm = null;
  let cool = null;
  function hot(button) {
    if (cool) { cool(); return; }
    press(button, true);
    const canvas = h("canvas", { class: "lab-heat" });
    const card = h("aside", { class: "lab-card" });
    layer.append(canvas, card);
    const g = canvas.getContext("2d");
    const paint = () => {
      const box = layer.getBoundingClientRect();
      const dpr = Math.min(2, devicePixelRatio || 1);
      if (canvas.width !== Math.round(box.width * dpr)) { canvas.width = Math.round(box.width * dpr); canvas.height = Math.round(box.height * dpr); }
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, box.width, box.height);
      const all = heat();
      const most = Math.max(1, ...Object.values(all));
      for (const s of graph.spots()) {
        const n = all[s.id];
        if (!n) continue;
        const t = Math.sqrt(n / most);
        const r = s.r * (1.5 + 1.6 * t);
        const glow = g.createRadialGradient(s.x, s.foot, 0, s.x, s.foot, r);
        const hue = t > 0.6 ? "255, 92, 57" : t > 0.3 ? "239, 114, 170" : "156, 129, 247";
        glow.addColorStop(0, `rgba(${hue}, ${0.35 + 0.45 * t})`);
        glow.addColorStop(1, `rgba(${hue}, 0)`);
        g.save(); g.translate(0, s.foot); g.scale(1, 0.62); g.translate(0, -s.foot);
        g.fillStyle = glow; g.beginPath(); g.arc(s.x, s.foot, r, 0, Math.PI * 2); g.fill();
        g.restore();
      }
    };
    const list = () => {
      const all = heat();
      const known = [...data().documents.map((d) => d.doc_id), ...data().books.map((b) => b.book_id)];
      const top = Object.entries(all).filter(([id]) => known.includes(id)).sort((a, b) => b[1] - a[1]);
      const never = known.filter((id) => !all[id]);
      put(card, h("h2", {}, "提问热区"),
        top.length ? h("ol", {}, top.slice(0, 5).map(([id, n]) => h("li", {}, h("button", { type: "button", onclick: () => graph.visit(id) }, h("span", {}, nameOf(id)), h("span", { class: "meta" }, `${num(n)} 次`))))) : h("p", { class: "meta" }, "还没有记录。打开实验后搜过的才算，先搜几次再回来看。"),
        top.length > 0 && h("p", { class: "meta" }, `${num(never.length)} 份从来没有被搜到过`),
        top.length > 0 && h("button", { type: "button", class: "btn quiet", onclick: () => { store(personal("kb.heat"), {}); warm(); } }, "清空记录"));
    };
    warm = () => { list(); paint(); };
    const stop = graph.follow(paint);
    warm();
    cool = () => { stop(); canvas.remove(); card.remove(); press(button, false); warm = cool = null; };
  }

  /* ---------- 成书：收集的证据排成一本可以翻、可以打印的小书 ---------- */

  async function bind(button) {
    const items = evidence();
    if (!items.length) { toast("先收几条证据。选中正文，或点搜索结果旁边的“+”。"); return; }
    press(button, true);
    const colour = tints(data().folders);
    // 图上每一片从自己的位置飞到中间，叠成一本
    const spots = new Map(graph.spots().map((s) => [s.id, s]));
    const middle = [layer.clientWidth / 2 - 24, layer.clientHeight / 2 - 24];
    if (!STILL.matches) await Promise.all(items.slice(0, 14).map((item, i) => {
      const s = spots.get(item.book?.book_id || item.doc) || { x: layer.clientWidth - 60, y: layer.clientHeight - 90 };
      const piece = h("span", { class: "lab-slice" }, slice(colour.get(item.folder) ?? 0, (i % 6) / 6));
      layer.append(piece);
      const [dx, dy] = [middle[0] - s.x + 24, middle[1] - s.y + 24 - i * 3];
      piece.style.left = `${s.x - 24}px`; piece.style.top = `${s.y - 24}px`;
      return piece.animate([{ translate: "0 0", scale: 0.7, opacity: 0 }, { translate: "0 -34px", scale: 1, opacity: 1, offset: 0.3 }, { translate: `${dx}px ${dy}px`, scale: 1.25, opacity: 1 }], { duration: 760, delay: i * 55, easing: "cubic-bezier(0.4, 0, 0.2, 1)", fill: "both" }).finished.catch(() => {}).then(() => piece);
    })).then(async (all) => { await new Promise((r) => { setTimeout(r, 160); }); all.forEach((p) => p.remove()); });
    press(button, false);

    const key = personal("kb.book");
    const name = h("input", { class: "lab-title", value: store(key) || "我的小书", "aria-label": "书名", oninput: () => store(key, name.value) });
    const jump = (i) => pages.children[i].scrollIntoView({ behavior: STILL.matches ? "instant" : "smooth", inline: "start", block: "nearest" });
    const cover = h("section", { class: "lab-page cover" }, h("div", { class: "lab-cover" }, bookIcon(5)), name,
      h("p", { class: "meta" }, `${num(items.length)} 段，来自 ${num(new Set(items.map((i) => i.doc)).size)} 份资料　${new Date().toLocaleDateString("zh-CN")}`),
      h("ol", { class: "lab-toc" }, items.map((item, i) => h("li", {}, h("button", { type: "button", onclick: () => jump(i + 1) }, h("span", {}, item.path.at(-1) || item.title, item.path.length > 0 && h("span", { class: "meta" }, item.title)), h("span", {}, num(i + 1)))))));
    const pages = h("div", { class: "lab-pages", tabindex: "0" }, cover, items.map((item, i) => h("section", { class: "lab-page" },
      h("h2", {}, item.path.at(-1) || item.title), renderMarkdown(item.md), item.note && h("p", { class: "lab-note" }, item.note),
      h("footer", {}, h("a", { href: link(item), target: "_blank" }, source(item)), h("span", {}, num(i + 1))))));
    const el = h("dialog", { class: "lab-book", "aria-label": "小书" }, h("div", { class: "lab-book-bar" }, h("span", { class: "meta" }, "实验：成书"), h("span", { class: "spacer" }),
      h("button", { type: "button", class: "btn", onclick: () => window.print() }, icon("page"), "打印或存为 PDF"),
      h("button", { type: "button", class: "btn", onclick: () => { const url = URL.createObjectURL(new Blob([`# ${name.value}\n\n${numbered(items)}\n`], { type: "text/markdown" })); h("a", { href: url, download: `${name.value}.md` }).click(); setTimeout(() => URL.revokeObjectURL(url), 5000); } }, icon("download"), "Markdown"),
      h("button", { type: "button", class: "btn quiet", "aria-label": "合上", onclick: () => el.close() }, icon("close"))), pages);
    el.addEventListener("close", () => el.remove());
    pages.addEventListener("keydown", (e) => {
      if (e.target !== pages) return;
      const by = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (by) { e.preventDefault(); pages.scrollBy({ left: by * cover.offsetWidth, behavior: "smooth" }); }
    });
    document.body.append(el);
    el.showModal();
    pages.focus({ preventScroll: true });
  }

  /* ---------- 开口：根据读过的、新来的和相近的，先说一句 ---------- */

  /* 不调用任何模型，只把已经算好的关系说出来。每条 { at, text, act, run } */
  function ideas() {
    const { documents, books, links, topics = [] } = data();
    const ready = documents.filter((d) => d.status === "ready");
    const byId = new Map(ready.map((d) => [d.doc_id, d]));
    const read = progress();
    const been = new Set([...Object.keys(read), ...recents().map((r) => r.doc)]);
    const near = (id) => links.filter(([a, b]) => a === id || b === id).map(([a, b, , terms]) => ({ id: a === id ? b : a, terms }));
    const out = [];
    const list = (terms) => `${/^[\x21-\x7e]/.test(terms[0]) ? " " : ""}${terms.join("、")}`; // 汉字后面接英文时空一格
    const { fresh } = newcomers(ready.map((d) => ({ id: d.doc_id, added: d.added_at })).filter((d) => d.added));
    for (const { id } of fresh) {
      const mate = near(id).find((n) => been.has(n.id) && byId.has(n.id));
      if (mate) out.push({ at: id, text: `新来的“${nameOf(id)}”和你读过的“${nameOf(mate.id)}”${mate.terms.length ? `都讲到${list(mate.terms)}` : "内容相近"}。`, act: "并排读", run: () => host.pair(id, mate.id) });
    }
    for (const [id, r] of Object.entries(read).reverse()) {
      const doc = byId.get(id);
      if (!doc || r.n < 3 || r.n !== doc.ring.length || r.c.length === r.n) continue;
      const next = Array.from({ length: r.n }, (_, i) => i).find((i) => i > Math.max(...r.c)) ?? 0;
      out.push({ at: id, text: `“${doc.title}”读过 ${num(r.c.length)} 章，还剩 ${num(r.n - r.c.length)} 章。`, act: "接着读", run: () => host.chapter(id, next) });
    }
    if (been.size) for (const t of topics.filter((t) => !t.doc_ids.some((id) => been.has(id)))) out.push({ at: t.doc_ids[0], text: `“${t.name}”这一片有 ${num(t.doc_ids.length)} 份，你还没有读过。`, act: "靠近看看", run: () => graph.approach(t.topic_id) });
    for (const [a, b, , terms] of [...links].sort((x, y) => y[2] - x[2])) {
      if (terms.length > 1 && byId.has(a) && byId.has(b) && !been.has(a) && !been.has(b)) out.push({ at: a, text: `“${nameOf(a)}”和“${nameOf(b)}”都讲${list(terms)}，可以对照着看。`, act: "并排读", run: () => host.pair(a, b) });
    }
    if (!out.length && books.length) out.push({ at: books[0].book_id, text: `“${books[0].title}”有 ${num(books[0].chapters)} 章，还没有打开过。`, act: "翻开", run: () => host.openBook(books[0].book_id) });
    // 同一类不连着说
    const kinds = Map.groupBy ? [...Map.groupBy(out, (o) => o.act).values()] : [out];
    return kinds.flatMap((list, i) => list.slice(0, 3).map((o, j) => ({ ...o, order: j * 10 + i }))).sort((x, y) => x.order - y.order);
  }
  let quiet = null;
  function speak(button) {
    if (quiet) { quiet(); return; }
    const list = ideas();
    if (!list.length) { toast("还没有可以说的。读几份、搜几次之后再来。"); return; }
    press(button, true);
    let now = 0;
    const text = h("p", { "aria-live": "polite" });
    const go = h("button", { type: "button", class: "btn primary" });
    const el = h("div", { class: "lab-say" }, text, h("div", {}, go, h("button", { type: "button", class: "btn quiet", onclick: () => show((now + 1) % list.length) }, "换一条"), h("button", { type: "button", class: "btn quiet", "aria-label": "不说了", onclick: () => quiet() }, icon("close"))));
    const line = shape("svg", { class: "lab-tail" });
    const stem = shape("path", {});
    line.append(stem);
    layer.append(line, el);
    // 跟着那一摞走，放在它旁边空的一侧
    const place = () => {
      const s = graph.spots().find((x) => x.id === list[now].at);
      if (!s) return;
      const [w, tall, wide] = [layer.clientWidth, el.offsetHeight, el.offsetWidth];
      const right = s.x + s.r + 60 + wide < w - 12;
      const x = right ? s.x + s.r + 56 : Math.max(12, s.x - s.r - 56 - wide);
      const y = Math.max(bar.offsetTop + bar.offsetHeight + 12, Math.min(layer.clientHeight - tall - 70, s.y - tall - 6));
      el.style.translate = `${Math.round(x)}px ${Math.round(y)}px`;
      const [ax, ay] = [right ? x : x + wide, y + tall - 22];
      stem.setAttribute("d", `M${s.x} ${s.y - s.r * 0.3}Q${(s.x + ax) / 2} ${s.y - s.r * 0.3} ${ax} ${ay}`);
    };
    function show(i) {
      now = i;
      const idea = list[i];
      text.textContent = idea.text;
      go.textContent = idea.act;
      go.onclick = () => { quiet(); idea.run(); };
      graph.found(new Map([[idea.at, { layers: [] }]]), { still: true });
      place();
      if (!STILL.matches) el.animate([{ opacity: 0, scale: 0.94 }, { opacity: 1, scale: 1 }], { duration: 220, easing: "cubic-bezier(0.2, 0.8, 0.2, 1)" });
    }
    const stop = graph.follow(place);
    quiet = () => { stop(); el.remove(); line.remove(); graph.found(null, { still: true }); press(button, false); quiet = null; };
    show(0);
  }
  // 打开首页停一会儿，没有在做别的事，就自己说第一句
  const first = setTimeout(() => { if (!root.classList.contains("reading") && !new URLSearchParams(location.search).get("q") && !circling && !quiet && ideas().length) speak(tools[3]); }, 2600);
  stops.push(() => clearTimeout(first));

  return {
    // 开始读正文、搜索或离开首页时收起来
    calm() { circling?.(true); quiet?.(); },
    dispose() { circling?.(); cool?.(); quiet?.(); stops.forEach((stop) => stop()); bar.remove(); layer.remove(); style.remove(); },
  };
}
