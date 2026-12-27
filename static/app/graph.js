// 首页的知识库沙盘：布局、镜头、文字与操作。
// 每份文档是一摞玻璃切片，一层是一章；很多 Markdown 组成的书只画成一本书，一章一片；文件夹是底盘。
// 归属画在地面，内容相近画成空中的弧线。
// 位置由后端给的固定编号算出，每次打开都一样。

import { createScene, Lines, PAGE, Pile } from "./scene.js";
import { cover, rgb, shade, tints } from "./glass.js";

const STILL = matchMedia("(prefers-reduced-motion: reduce)");
const clamp = (v, low, high) => Math.min(high, Math.max(low, v));
const ease = (t, power) => 1 - (1 - clamp(t, 0, 1)) ** power;
const GAP = 27; // 螺旋的疏密，相邻文档约相距 48
const FOOT = 28; // 切片的宽
const TURN = -0.5; // 切片摆放的角度
const DISH = 4; // 底盘厚度
const CORE = 58; // 中心那一摞的宽
const CASE = 2.6; // 封面和封底的厚度
const OPEN = [0.42, 2.62]; // 指着时封面掀起的角度，打开时翻到左边的角度
const LEAVES = 40; // 一本书最多画几片，再多就按目录的分组合并
const NEAREST = 6; // 最多放大到几倍
const [COS, SIN] = [Math.cos(TURN), Math.sin(TURN)];
const REACH = 0.5 * Math.abs(COS) + (PAGE / 2) * Math.abs(SIN); // 切片在屏幕上的半宽
const single = (n) => n?.kind === "doc" || n?.kind === "book"; // 可以打开来读的，区别于文件夹

/* 拖过边缘后越拖越重，像拉橡皮筋。taut 是反过来算：半路抓住正在弹回的画面时，从看到的位置接着拖 */
const PULL = 0.55;
const soft = (v, [low, high], room) => {
  const over = v < low ? low - v : v > high ? v - high : 0;
  return over ? clamp(v, low, high) + Math.sign(v - low) * ((over * room * PULL) / (room + PULL * over)) : v;
};
const taut = (v, [low, high], room) => {
  const seen = Math.min(room * 0.9, v < low ? low - v : v > high ? v - high : 0);
  return seen ? clamp(v, low, high) + Math.sign(v - low) * ((seen * room) / (PULL * (room - seen))) : v;
};

/* 松手前 100 毫秒的速度，每毫秒多少像素。停住再松手就没有惯性 */
function flung(track, now) {
  const last = track.at(-1);
  const first = last && track.find((p) => last[2] - p[2] < 100);
  if (!last || now - last[2] > 60 || last[2] - first[2] < 8) return null;
  const [x, y] = [0, 1].map((i) => (last[i] - first[i]) / (last[2] - first[2]));
  const speed = Math.hypot(x, y);
  const cap = Math.min(1, 3 / speed);
  return speed > 0.12 ? { x: x * cap, y: y * cap } : null;
}

/* 鼠标滚轮一格一格地报，触控板报连续的小数值。macOS 的滚轮以 4.000244 为单位 */
const notched = (e) => e.deltaMode !== 0 || (!e.deltaX && e.deltaY !== 0 && (Math.abs(e.deltaY) >= 50 || Math.abs(e.deltaY) % 4.000244140625 === 0));

/* 底盘刚好围住里面的文档，points 是 [x, y, 自己占的半径]。圆心和大小都取整到格子上，多一两份文档不会让整张图挪动 */
function enclose(points) {
  if (!points.length) return { x: 0, y: 0, reach: 48 };
  let [x, y] = [0, 1].map((i) => points.reduce((sum, p) => sum + p[i], 0) / points.length);
  const edge = (p) => Math.hypot(p[0] - x, p[1] - y) + p[2];
  const far = () => points.reduce((best, p) => (edge(p) > edge(best) ? p : best));
  for (let i = 1; i <= 60; i++) { const p = far(); x += (p[0] - x) / (i + 1); y += (p[1] - y) / (i + 1); }
  [x, y] = [Math.round(x / 24) * 24, Math.round(y / 24) * 24];
  return { x, y, reach: Math.max(56, Math.ceil(edge(far()) / 16) * 16) };
}

/* 各层的厚度比例，从第一章开始。章节长短可差上千倍，这里开平方，并保证每层看得见 */
const cut = (doc) => share(doc.ring.length > 1 ? doc.ring : Array(doc.sections > 24 ? 8 : 1).fill(1));
function share(sizes) {
  const roots = sizes.map((n) => Math.sqrt(Math.max(1, n)));
  const sum = roots.reduce((a, b) => a + b, 0);
  const parts = roots.map((v) => Math.max(v / sum, 0.45 / sizes.length));
  const total = parts.reduce((a, b) => a + b, 0);
  return parts.map((v) => v / total);
}

/* 把一本书的章节分到各片上，从前往后。一般一章一片；太多时按目录的顶层分组合并，再多就平均分 */
function bind(pages) {
  const all = pages.filter((p) => p.doc_id);
  let leaves = all.map((p) => ({ name: p.title, pages: [p] }));
  if (all.length > LEAVES) {
    leaves = [];
    for (const p of pages) {
      if (!p.depth || !leaves.length) leaves.push({ name: p.title, pages: [] });
      if (p.doc_id) leaves.at(-1).pages.push(p);
    }
    leaves = leaves.filter((l) => l.pages.length);
    if (leaves.length < 4 || leaves.length > LEAVES) {
      const step = Math.ceil(all.length / LEAVES);
      leaves = Array.from({ length: Math.ceil(all.length / step) }, (_, i) => all.slice(i * step, (i + 1) * step))
        .map((part) => ({ name: part.length > 1 ? `${part[0].title} 等 ${part.length} 章` : part[0].title, pages: part }));
    }
  }
  if (!leaves.length) leaves = [{ name: "", pages: [] }];
  return {
    parts: share(leaves.map((l) => l.pages.reduce((sum, p) => sum + (p.size || 0), 0))),
    names: leaves.map((l) => l.name),
    heads: leaves.map((l) => l.pages[0]?.doc_id),
    states: leaves.map((l) => (l.pages.every((p) => p.status === "failed") ? "failed" : l.pages.some((p) => p.status === "processing") ? "processing" : "ready")),
    leafOf: new Map(leaves.flatMap((l, i) => l.pages.map((p) => [p.doc_id, i]))),
  };
}

function build(data, wide) {
  const colour = tints(data.folders);
  const folders = data.folders.map((f) => ({ kind: "folder", id: f.id, label: f.book?.title || f.name, count: f.book ? f.book.chapters : f.documents + (f.books || 0), tint: colour.get(f.id), docs: [], tx: 0, ty: 0 }));
  const byFolder = new Map(folders.map((f) => [f.id, f]));
  for (const d of data.documents) {
    const folder = byFolder.get(d.folder_id);
    if (!folder) continue;
    folder.docs.push({
      kind: "doc", id: d.doc_id, label: d.title, doc: d, status: d.status, sections: d.sections, slot: d.slot, folder, near: [], parts: cut(d), chapters: d.ring.length > 1,
      size: FOOT, h: clamp(6 + 4.6 * Math.log2(1 + d.sections), 10, 38),
    });
  }
  for (const b of data.books || []) {
    const folder = byFolder.get(b.folder.id);
    if (!folder) continue;
    const node = {
      kind: "book", id: b.book_id, label: b.title, book: b, status: b.status, sections: 1e6, slot: b.slot, folder, near: [], chapters: true, ...bind(b.pages),
      size: b.whole_folder ? 66 : 42, h: clamp(12 + 1.35 * b.pages.length, 16, 46),
    };
    if (b.whole_folder) folder.book = node; // 整个文件夹就是这本书，指着底盘等于指着书
    folder.docs.push(node);
  }
  for (const f of folders) {
    let next = Math.max(-1, ...f.docs.map((n) => n.slot ?? -1)) + 1;
    // 书比单份文档大，有书的文件夹摆得疏一些
    const gap = f.docs.some((n) => n.kind === "book") ? 34 : GAP;
    for (const n of f.docs) n.slot ??= next++; // 还没分配位置的先放在外圈
    for (const n of f.docs) {
      const radius = gap * Math.sqrt(n.slot + 4) - 12;
      n.at = n === f.book ? [0, 0] : [Math.cos(n.slot * 2.399963) * radius, Math.sin(n.slot * 2.399963) * radius];
    }
    const ring = enclose(f.docs.map((n) => [...n.at, n.kind === "book" ? n.size * 0.85 : 27]));
    f.reach = ring.reach;
    for (const n of f.docs) n.at = [n.at[0] - ring.x, n.at[1] - ring.y];
  }
  const alone = folders.length === 1;
  const sum = folders.reduce((n, f) => n + Math.sqrt(f.count + 1), 0);
  const root = { kind: "library", label: "知识库", count: data.total + (data.books?.length || 0), tx: 0, ty: 0, h: 46, parts: folders.map((f) => Math.sqrt(f.count + 1) / sum) };
  if (!alone) {
    const total = folders.reduce((n, f) => n + f.reach, 0);
    let turn = folders.length === 2 ? (wide ? Math.PI : -Math.PI / 2) : wide ? -Math.PI * 0.8 : -Math.PI / 2;
    folders.forEach((f, i) => {
      if (i) turn += ((folders[i - 1].reach + f.reach) / total) * Math.PI;
      f.turn = turn;
    });
    // 方向固定，沿着方向往外找第一个放得下的距离。图越大显示得越小，间距要相应放宽，才留得出写名称的位置
    const [ax, ay] = wide ? [1, 1.06] : [0.72, 1.4];
    const [w, h] = wide ? [1000, 1120] : [350, 700];
    let k = 1;
    for (let round = 0; round < 4; round++) {
      const placed = [{ tx: 0, ty: -16, reach: Math.max(CORE * 1.15, 52 / k) }]; // 中心那一摞有高度，后方多留一些
      for (const f of [...folders].sort((p, q) => q.reach - p.reach)) {
        // 把底盘在射线上挡住的区间一次算出。逐格试探时，几百个文件夹就会卡住主线程。
        const x = Math.cos(f.turn) * ax;
        const y = Math.sin(f.turn) * ay;
        const length = Math.hypot(x, y * 0.93);
        const blocked = [];
        for (const p of placed) {
          const radius = f.reach + p.reach + 24 / k;
          const cross = (x * p.ty - y * p.tx) * 0.93 / length;
          if (Math.abs(cross) >= radius) continue;
          const along = (x * p.tx + y * p.ty * 0.93 ** 2) / length;
          const half = Math.sqrt(radius ** 2 - cross ** 2);
          blocked.push([(along - half) / length, (along + half) / length]);
        }
        let d = f.reach;
        for (const [start, end] of blocked.sort((a, b) => a[0] - b[0])) {
          if (start > d) break;
          if (end > d) d += 5 * Math.ceil((end - d) / 5);
        }
        f.tx = x * d;
        f.ty = y * d;
        placed.push(f);
      }
      const span = (axis) => Math.max(...folders.map((f) => f[axis] + f.reach)) - Math.min(...folders.map((f) => f[axis] - f.reach));
      // 太密时隐藏重叠的名称，不能让给名称预留的空隙反过来撑大整张图。
      k = clamp(Math.min(w / span("tx"), h / span("ty")), 0.25, 1);
    }
  }
  const docs = folders.flatMap((f) => f.docs);
  for (const n of docs) [n.tx, n.ty] = [n.folder.tx + n.at[0], n.folder.ty + n.at[1]];
  return { root: alone ? null : root, folders, docs, byId: new Map(docs.map((n) => [n.id, n])), byFolder, pairs: [] };
}

/* 常驻的相近关系只留最强的几条，优先跨文件夹，每份文档最多出现一次 */
function strongest(pairs, documents, most) {
  const budget = Math.min(most, Math.ceil(documents / 4));
  const cross = (l) => l.a.folder !== l.b.folder;
  const pool = [...pairs].sort((x, y) => y.score - x.score).slice(0, budget * 2)
    .sort((x, y) => cross(y) - cross(x) || y.score - x.score);
  const used = new Set();
  const between = new Map();
  const out = [];
  for (const l of pool) {
    if (out.length >= budget || used.has(l.a) || used.has(l.b)) continue;
    const key = cross(l) && [l.a.folder.id, l.b.folder.id].sort().join(" ");
    if (key && (between.get(key) || 0) >= 2) continue;
    if (key) between.set(key, (between.get(key) || 0) + 1);
    used.add(l.a).add(l.b);
    out.push(l);
  }
  return out;
}

/* glass 画模型，marks 在上面写字并接收操作。浏览器不支持 WebGL 时返回 null */
export function createGraph(glass, marks, first, on, inset) {
  const scene = createScene(glass, () => wake());
  if (!scene) return null;
  const g = marks.getContext("2d");
  if (!g) { scene.dispose(); return null; }
  const start = marks.getBoundingClientRect();
  let size = { w: start.width || 1, h: start.height || 1 };
  let wide = size.w >= size.h;
  let source = first;
  let model = null;
  const view = { x: 0, y: 0, k: 1 };
  let minZoom = 0.05;
  // node 是凑近看的那一份；reading 表示正文已经弹出，书也可以只翻开、还没读
  // found 是搜索命中的文档，Map(编号 → { place: 名次, layers: [命中的层] })，没有名次的只是标题相符
  // beside 是并排读时右边那一份
  const scope = { folder: null, node: null, beside: null, reading: false, part: -1, names: [], found: null, seeking: false };
  let hot = null; // 鼠标、键盘或左侧目录指着的节点
  let finger = -1; // 指着正在读的文档的哪一层
  let peeked = -1; // 目录预览里指着的那一章
  let drop = null; // 拖入文件时所在的文件夹
  let pressed = null; // 按着还没松手的节点
  let mouse = null; // 鼠标在画布上的位置
  let shown = [];
  let tween = null;
  let glide = null; // 松手后的惯性
  let spread = null;
  let hotArc = null; // 指着的那条弧线
  let hotTopic = null; // 指着的那片主题
  let signs = []; // 写出来的主题名各占哪一块
  let stirred = 0; // 鼠标上次快速移动的时间
  let news = new Set(); // 新增、还没看过的文档
  let newsUntil = 0; // 新文档轻轻呼吸到什么时候
  let history = {}; // 读过的章节，每份文档一条
  let read = new Map(); // 换算到图上：编号 → Set(第几层)
  let touched = false; // 用户移动过画面后，不再自动调整视野
  let closeUp = false; // 镜头推近在命中的那一片
  let origin = null; // 搜索之前用户自己调整过的视野
  let frame = 0;
  let visitTimer = null;
  let restTimer = null;
  let entered = 0; // 上次切换浏览范围的时间
  let told = ""; // 上次告诉工具栏的缩放状态
  let before = 0;
  const followers = new Set();
  const kept = new Map(); // 用户调整过的视野，退回上一层时还原
  const colors = {};
  const batch = { tracks: new Lines(), floor: new Pile(), plates: new Pile(), shadows: new Pile(), slabs: new Pile(), boards: new Pile(), spines: new Pile(), ghosts: new Pile(), arcs: new Lines() };

  const wake = () => { frame ||= requestAnimationFrame(tick); };
  const all = () => [...(model.root ? [model.root] : []), ...model.folders, ...model.docs];
  // 镜头的俯角。竖屏抬高一些，前后排才不会挤在一起
  const tilt = () => (wide ? [0.669, 0.743] : [0.766, 0.643]);
  const toScreen = (n, z = 0) => { const [se, ce] = tilt(); return [n.x * view.k + view.x, (n.y * se - z * ce) * view.k + view.y]; };
  // 缩小时切片略大一些，放大时让出位置给名称
  const grow = (k = view.k) => (k < 1 ? Math.min(1.12, k ** -0.2) : k ** -0.22);
  const foot = (n) => (n.size || CORE) * grow();
  const paper = (n) => foot(n) * (n.kind === "book" ? 0.965 : 1); // 书页比封面小一圈
  // 展开时每两层之间的空隙。书页夹在封面里，只松开一点
  const loose = (n) => (n.parts.length < 2 ? 0 : n.kind === "book" ? Math.min(2, 9 / n.parts.length) : Math.min(7, 34 / n.parts.length));
  const cased = (n) => (n.kind === "book" ? CASE * 2 : 0);
  const full = (n) => n.h + cased(n) + loose(n) * (n.parts.length - 1); // 完全展开的高度
  const lift = (n) => loose(n) * Math.max(n.open, n.pulse || 0);
  const risen = (n) => (n.rise ?? 1) * (1 - 0.1 * (n.press || 0)); // 按下时整摞压低一点
  const tall = (n) => (n.h + cased(n) + lift(n) * (n.parts.length - 1)) * grow() * risen(n) + (single(n) ? DISH : 0);

  function palette() {
    const css = getComputedStyle(document.documentElement);
    for (const name of ["ground", "sheet", "ink", "ink-2", "accent", "bad", "lit", "lit-ink", "scene-fog", "scene-plate", "scene-shade", "scene-glow", "scene-arc", "scene-idle", "scene-pale"]) colors[name] = css.getPropertyValue(`--${name}`).trim();
    colors.font = css.getPropertyValue("--sans");
    colors.dark = css.getPropertyValue("color-scheme").trim() === "dark";
    for (const name of ["fog", "plate", "shade", "glow", "arc", "idle", "pale"]) colors[name] = rgb(colors[`scene-${name}`]);
    colors.accentRgb = rgb(colors.accent);
    wake();
  }

  function links(pairs) {
    model.pairs = [];
    for (const n of model.docs) n.near = [];
    for (const [a, b, score, terms] of [...pairs].sort((x, y) => y[2] - x[2])) {
      const l = { a: model.byId.get(a), b: model.byId.get(b), score, terms: terms || [] };
      if (!l.a || !l.b) continue;
      model.pairs.push(l);
      if (l.a.near.length < 3) l.a.near.push(l);
      if (l.b.near.length < 3) l.b.near.push(l);
    }
    choose();
  }

  /* 区域主题：一片挨着的、内容相近的文档。名称写在这一片的中间 */
  function topics(list) {
    hotTopic = null;
    model.topics = (list || []).map((t) => ({ id: t.topic_id, name: t.name, nodes: t.doc_ids.map((id) => model.byId.get(id)).filter(Boolean) })).filter((t) => t.nodes.length > 2);
    for (const t of model.topics) {
      const mean = (key) => t.nodes.reduce((sum, n) => sum + n[key], 0) / t.nodes.length;
      Object.assign(t, { folder: t.nodes[0].folder, x: mean("tx"), y: mean("ty") });
      t.reach = Math.max(...t.nodes.map((n) => Math.hypot(n.tx - t.x, n.ty - t.y))) + FOOT;
    }
    model.topics.sort((a, b) => b.nodes.length - a.nodes.length);
  }

  function retrace() {
    read = new Map();
    for (const n of model.docs) {
      if (n.kind === "book") {
        const leaves = new Set([...(n.leafOf || [])].filter(([id]) => history[id]?.s.length).map(([, i]) => i));
        if (leaves.size) read.set(n.id, leaves);
      } else if (n.chapters && history[n.id]?.n === n.parts.length) read.set(n.id, new Set(history[n.id].c));
    }
  }

  function choose() {
    const f = scope.folder;
    const pairs = f ? model.pairs.filter((l) => l.a.folder === f && l.b.folder === f) : model.pairs;
    shown = strongest(pairs, f ? f.docs.length : model.docs.length, size.w < 640 ? 8 : 24);
  }

  function load(data, opening) {
    const old = model;
    source = data;
    model = build(data, wide);
    for (const n of all()) {
      const was = single(n) ? old?.byId.get(n.id) : n.kind === "folder" ? old?.byFolder.get(n.id) : old?.root;
      const from = was || (single(n) ? n.folder : { x: 0, y: 0 });
      n.fx = old ? from.x ?? n.tx : 0;
      n.fy = old ? from.y ?? n.ty : 0;
      n.x = n.fx; n.y = n.fy;
      Object.assign(n, { open: was?.open || 0, lit: was?.lit || 0, level: was?.level ?? 1, hinge: was?.hinge || 0, slide: [], fresh: !was, rise: was ? 1 : 0 });
    }
    scope.folder = model.byFolder.get(scope.folder?.id) || null;
    scope.node = model.byId.get(scope.node?.id) || null;
    scope.beside = model.byId.get(scope.beside?.id) || null;
    setHot(null);
    setFinger(-1);
    drop = null;
    links(data.links);
    topics(data.topics);
    retrace();
    if (STILL.matches || (!opening && !old)) { for (const n of all()) { n.x = n.tx; n.y = n.ty; n.rise = 1; } spread = null; }
    else spread = { start: performance.now(), move: opening ? 620 : 420, opening };
    wake();
  }

  /* 视野 */
  // 缩放、键盘选择和新增文档共用未被目录与工具栏遮住的中心点。
  const center = (box = inset()) => [(size.w + box.left - box.right) / 2, (size.h + box.top - box.bottom) / 2];

  // 节点占的范围，y 已经按俯角压扁
  function extent(nodes) {
    const [se, ce] = tilt();
    let [x1, y1, x2, y2] = [Infinity, Infinity, -Infinity, -Infinity];
    for (const n of nodes) {
      const pad = n.kind === "folder" ? n.reach : n.kind === "library" ? CORE * 0.7 : n.size;
      x1 = Math.min(x1, n.tx - pad); x2 = Math.max(x2, n.tx + pad);
      y1 = Math.min(y1, (n.ty - pad) * se - (n.kind === "folder" ? (n.book ? 40 : 14) : n.h) * ce); y2 = Math.max(y2, (n.ty + pad) * se);
    }
    return Number.isFinite(x1) ? [x1, y1, x2, y2] : [-60, -60, 60, 60];
  }

  // 视野正中始终落在内容里面，整张图不会被拖丢，放大时也不会对着空白。放大后仍能看到最边上的文档
  function limits(k = view.k) {
    const [x1, y1, x2, y2] = extent([...(model.root ? [model.root] : []), ...model.folders]).map((v) => v * k);
    const box = inset();
    const [cx, cy] = center(box);
    const x = Math.min((x2 - x1) * 0.22, (size.w - box.left - box.right) * 0.25);
    const y = Math.min((y2 - y1) * 0.22, (size.h - box.top - box.bottom) * 0.25);
    return { x: [cx - x2 + x, cx - x1 - x], y: [cy - y2 + y, cy - y1 - y] };
  }
  const inside = (to, room = limits(to.k)) => ({ k: to.k, x: clamp(to.x, ...room.x), y: clamp(to.y, ...room.y) });
  // 停下来时视野中间要看得到一个底盘，否则移到最近的那个，不停在一片空白上
  function land(to) {
    const at = inside(to);
    const box = inset();
    const [w, h] = [size.w - box.left - box.right, size.h - box.top - box.bottom];
    const [left, right, top, bottom] = [box.left + w * 0.3, box.left + w * 0.7, box.top + h * 0.3, box.top + h * 0.7]; // 视野中间的一块
    const se = tilt()[0];
    let best = null;
    for (const f of model.folders) {
      const r = f.reach * at.k * 0.7; // 圆盘里放得下的方形的一半
      const [x, y] = [f.tx * at.k + at.x, f.ty * se * at.k + at.y];
      const dx = Math.max(0, left - x - r) - Math.max(0, x - r - right);
      const dy = Math.max(0, top - y - r * se) - Math.max(0, y - r * se - bottom);
      const far = Math.hypot(dx, dy);
      if (!best || far < best.far) best = { far, dx, dy };
    }
    return best?.far ? { k: at.k, x: at.x + best.dx, y: at.y + best.dy } : at;
  }

  function frameOf(nodes, most) {
    const [x1, y1, x2, y2] = extent(nodes);
    const box = inset();
    const w = Math.max(80, size.w - box.left - box.right);
    const h = Math.max(80, size.h - box.top - box.bottom - 30); // 下方留出文件夹名
    const k = Math.min(w / (x2 - x1), h / (y2 - y1), most);
    // 大图的全览比例可能低于常规下限，放大后仍要能缩回全览。
    if (!scope.folder) minZoom = Math.min(0.05, k);
    return { k, x: box.left + w / 2 - ((x1 + x2) / 2) * k, y: box.top + h / 2 - ((y1 + y2) / 2) * k };
  }

  /* 翻开的书在屏幕上占的范围，封面在左，抽出的章节在右，都要放得下 */
  function frameBook(n) {
    const [se, ce] = tilt();
    const high = full(n) / n.size;
    const cover = [1.045 * Math.cos(OPEN[1]) - 0.5, high + 1.045 * Math.sin(OPEN[1])];
    const points = [[-0.575, 0], [-0.575, high], [0.545, 0], [0.86, high], cover]
      .flatMap(([x, z]) => [-0.7, 0.7].map((y) => [(COS * x - SIN * y) * n.size, ((SIN * x + COS * y) * se - z * ce) * n.size]));
    const [x1, x2] = [Math.min(...points.map((p) => p[0])), Math.max(...points.map((p) => p[0]))];
    const [y1, y2] = [Math.min(...points.map((p) => p[1])), Math.max(...points.map((p) => p[1]))];
    const box = inset();
    const label = size.w - box.left - box.right > 680 ? 190 : 0; // 右边写章节名
    const w = Math.max(80, size.w - box.left - box.right - label - 40);
    const h = Math.max(60, size.h - box.top - box.bottom - 36);
    let k = 1;
    for (let i = 0; i < 12; i++) k = clamp(Math.min(w / (x2 - x1), h / (y2 - y1)) / grow(k), 0.4, 7);
    return {
      k,
      x: box.left + 20 + w / 2 - (n.tx + ((x1 + x2) / 2) * grow(k)) * k + (scope.reading ? label / 2 : 0),
      y: box.top + 18 + h / 2 - (n.ty * se + ((y1 + y2) / 2) * grow(k) - DISH * ce) * k,
    };
  }

  function target() {
    const [se, ce] = tilt();
    if (scope.node?.kind === "book") return frameBook(scope.node);
    if (scope.node) {
      const n = scope.node;
      const box = inset();
      const h = Math.max(60, size.h - box.top - box.bottom);
      const deep = FOOT * (0.5 * Math.abs(SIN) + (PAGE / 2) * COS) * se * 2;
      const k = clamp((h - 34) / ((full(n) * ce + deep) * 0.8), 0.8, 4.2);
      const z = (DISH + full(n) * grow(k) / 2) * ce;
      return { k, x: center(box)[0] - n.tx * k, y: box.top + h / 2 - (n.ty * se - z) * k };
    }
    if (scope.folder) return frameOf([scope.folder], 3);
    const maximum = model.folders[0]?.book ? 3 : clamp(Math.min(size.w, size.h) / 380, 1.7, 2.6);
    return frameOf(model.folders.length > 1 ? [model.root, ...model.folders] : model.folders, maximum);
  }

  // 刚好放得下这个文件夹时的缩放
  const whole = (f) => {
    const box = inset();
    return Math.min(3, (size.w - box.left - box.right) / (f.reach * 2), (size.h - box.top - box.bottom - 30) / (f.reach * 2 * tilt()[0]));
  };

  // 命中集中在一片时镜头推近，分散时保持全览
  function aim() {
    const all = target();
    const hits = [...(scope.found || [])].filter(([, mark]) => mark.place).map(([id]) => model.byId.get(id)).filter(Boolean);
    closeUp = false;
    if (scope.node || !hits.length) return all;
    const close = frameOf(hits.map((n) => ({ tx: n.tx, ty: n.ty, size: 58, h: full(n) * 1.2 + 30 })), all.k * 2.2); // 上方留出写名次的地方
    closeUp = close.k > all.k * 1.3;
    return closeUp ? close : all;
  }

  function moveTo(to, time = 520) {
    glide = null;
    if (STILL.matches) { Object.assign(view, to); tween = null; }
    else tween = { from: { ...view }, to, start: performance.now(), time };
    wake();
  }

  const around = (from, factor, x, y) => {
    const k = clamp(from.k * factor, minZoom, NEAREST);
    return inside({ k, x: x - (x - from.x) * (k / from.k), y: y - (y - from.y) * (k / from.k) });
  };
  // 跟着手指走，不加动画
  function zoomAt(factor, x, y) {
    Object.assign(view, around(view, factor, x, y));
    touched = true;
    tween = glide = null;
    pointAt();
    setHot(null);
    wake();
  }
  // 按钮、按键和滚轮一格一格地放大时平滑过去。连着按就从上一次的目标接着加
  function zoomTo(factor, x, y, time) {
    const to = land(around(tween?.zoom ? tween.to : view, factor, x, y));
    touched = true;
    setHot(null);
    moveTo(to, time);
    if (tween) tween.zoom = true;
  }
  function pan(x, y) {
    Object.assign(view, inside({ k: view.k, x: view.x + x, y: view.y + y }));
    touched = true;
    tween = glide = null;
    pointAt();
    setHot(null);
    wake();
  }
  // 停在边缘外或空白处时滑回来
  function settleIn() {
    const to = land(view);
    if (Math.abs(to.x - view.x) + Math.abs(to.y - view.y) < 0.5) return false;
    moveTo(to, 380);
    return true;
  }
  // 画面停下后，指针下面的那一摞直接亮起来，不用再晃一下鼠标
  function rest() {
    if (mouse && !pointers.size && !scope.node && !tween && !glide) setHot(under(mouse, 2), true);
  }
  const restSoon = () => { clearTimeout(restTimer); restTimer = setTimeout(() => { if (tween || glide || pointers.size || !settleIn()) rest(); }, 160); };

  function tick(now) {
    frame = 0;
    const ms = clamp(now - before, 1, 50);
    before = now;
    if (spread) {
      const t = now - spread.start;
      const e = ease(t / spread.move, 4);
      let done = t >= spread.move;
      for (const n of all()) {
        n.x = n.fx + (n.tx - n.fx) * e; n.y = n.fy + (n.ty - n.fy) * e;
        if (!n.fresh) continue;
        // 底盘滑开后，切片由内向外一摞摞升起
        const wait = spread.opening ? (n.kind === "library" ? 0 : 240 + Math.min(420, (n.slot || 0) * 9)) : 200;
        n.rise = ease((t - wait) / 460, 3);
        if (n.rise < 1) done = false;
      }
      if (done) { for (const n of all()) n.fresh = false; spread = null; }
      wake();
    }
    if (tween) {
      const t = clamp((now - tween.start) / tween.time, 0, 1);
      const e = ease(t, 3);
      // 缩放按比例插值，拉近和拉远的速度看起来才均匀
      const k = tween.from.k * (tween.to.k / tween.from.k) ** e;
      const s = Math.abs(tween.to.k - tween.from.k) < 1e-4 ? e : (k - tween.from.k) / (tween.to.k - tween.from.k);
      Object.assign(view, { k, x: tween.from.x + (tween.to.x - tween.from.x) * s, y: tween.from.y + (tween.to.y - tween.from.y) * s });
      if (t === 1) tween = null;
      wake();
    }
    if (glide) {
      const keep = 0.995 ** ms;
      const room = limits();
      let past = false; // 冲出了边缘
      for (const a of ["x", "y"]) {
        view[a] += glide[a] * ms;
        const out = view[a] < room[a][0] || view[a] > room[a][1];
        glide[a] *= out ? keep * 0.8 ** (ms / 8) : keep;
        past ||= out;
      }
      if (Math.hypot(glide.x, glide.y) < (past ? 0.4 : 0.02)) { glide = null; if (!settleIn()) rest(); }
      wake();
    }
    settle(ms);
    draw(now);
  }

  /* 指针附近的六份文档，名称自己浮出来。画面在动、鼠标划得很快、正在搜索或读正文时没有 */
  function around6() {
    if (!mouse || pointers.size || tween || glide || spread || scope.node || scope.found || scope.seeking || performance.now() - stirred < 80) return new Set();
    return new Set(model.docs.map((n) => { const [x, y] = toScreen(n, tall(n) / 2); return [Math.hypot(mouse[0] - x, (mouse[1] - y) * 1.3), n]; })
      .filter(([d]) => d < 150).sort((a, b) => a[0] - b[0]).slice(0, 6).map(([, n]) => n));
  }

  /* 展开、点亮和变暗都逐帧靠近目标，中途改变主意也不会跳 */
  function settle(ms) {
    const step = STILL.matches ? 1 : 1 - Math.exp(-ms / 85);
    let moving = false;
    const near = (n, key, to) => {
      const left = to - (n[key] || 0);
      if (Math.abs(left) < 0.004) { n[key] = to; return; }
      n[key] = (n[key] || 0) + left * step;
      moving = true;
    };
    const focus = scope.node || (single(hot) ? hot : null);
    const kin = focus && new Set(focus.near.flatMap((l) => [l.a, l.b]));
    const found = scope.node ? null : scope.found;
    const nearby = around6();
    for (const n of all()) {
      const mark = found?.get(n.id);
      let level = 1;
      if (n.kind === "library") level = scope.folder || scope.node || found ? 0.4 : 1;
      else {
        const folder = n.kind === "folder" ? n : n.folder;
        if (scope.node) level = n === scope.node || n === scope.beside || n === scope.node.folder ? 1 : 0.3;
        else if (drop) level = folder === drop ? 1 : 0.45;
        else if (found) {
          if (n.kind === "folder") level = n.docs.some((d) => found.has(d.id)) ? 1 : 0.5;
          else level = n === hot ? 1 : !mark ? 0.24 : single(hot) ? 0.7 : 1;
        } else if (scope.seeking) level = n.kind === "folder" ? 1 : 0.5;
        else if (hotTopic) level = n.kind === "folder" ? 1 : hotTopic.nodes.includes(n) ? 1 : 0.38;
        else if (hotArc) level = n.kind === "folder" || n === hotArc.a || n === hotArc.b ? 1 : 0.55;
        else if (focus) level = n === focus || kin.has(n) || n.kind === "folder" ? 1 : folder === focus.folder ? 0.62 : 0.5;
        else if (scope.folder) level = folder === scope.folder ? 1 : 0.3;
        else if (hot?.kind === "folder") level = folder === hot ? 1 : 0.6;
      }
      near(n, "level", level);
      near(n, "open", n === focus || (n === scope.beside && scope.node) || mark?.place || (n.kind === "library" && hot === n) ? 1 : 0);
      near(n, "lit", n === hot || n === drop || n === focus ? 1 : 0);
      near(n, "press", n === pressed ? 1 : 0);
      if (n.whisper || nearby.has(n)) near(n, "whisper", nearby.has(n) ? 1 : 0);
      if (n.kind === "book") near(n, "hinge", n === scope.node ? OPEN[1] : n === hot || mark?.place ? OPEN[0] : 0);
      if (n === focus || mark || n.slide.some((v) => v > 0)) {
        for (let i = 0; i < n.parts.length; i++) {
          const on = n === scope.node ? (hasChapters(n) && i === scope.part ? 1 : i === finger ? (scope.reading ? 0.3 : 1) : 0) : n === hot && peeked >= 0 ? +(i === peeked) : mark?.layers.includes(i) ? 1 : 0;
          near(n.slide, i, on);
        }
      }
    }
    if (moving) wake();
  }

  /* 绘制 */
  const mixed = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);

  // 一摞切片从上到下的位置。每层是 { z, th, slide }
  function* slabs(n) {
    const s = grow() * risen(n);
    const step = lift(n) * s;
    const seam = Math.min(2, (n.h / n.parts.length) * 0.3) * s;
    let z = tall(n) - (cased(n) / 2) * s;
    for (let i = 0; i < n.parts.length; i++) {
      const full = n.parts[i] * n.h * s;
      const th = Math.max(0.4, full - (i < n.parts.length - 1 ? seam : 0));
      z -= full;
      yield { i, z: z + (full - th), th, slide: n.slide?.[i] || 0 };
      z -= step;
    }
  }

  // 弧线从 a 到 b 第 t 处在空中的位置
  function* bow(a, b, steps, grown = 1) {
    const [za, zb] = [tall(a) + 1, tall(b) + 1];
    const top = Math.max(za, zb) + 14 + Math.hypot(b.x - a.x, b.y - a.y) * 0.3;
    for (let i = 0; i <= steps; i++) {
      const t = (i / steps) * grown;
      yield [a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, (1 - t) * (1 - t) * za + 2 * t * (1 - t) * (2 * top - (za + zb) / 2) + t * t * zb, t];
    }
  }
  const above = ([x, y, z]) => { const [se, ce] = tilt(); return [x * view.k + view.x, (y * se - z * ce) * view.k + view.y]; };
  // soft 让弧线中段变淡，两头仍看得清连着哪两份
  function arc(l, from, colour, alpha, width, grown = 1, soft = 0) {
    const [se, ce] = tilt();
    const [a, b] = from === l.b ? [l.b, l.a] : [l.a, l.b];
    batch.arcs.add([...bow(a, b, 28, grown)].map((p) => [...above(p), p[1] * ce + p[2] * se, ...colour, alpha * (1 - soft * Math.sin(Math.PI * p[3]))]), width);
  }
  // 指着哪一条弧线。正在画的那几条里找最近的
  function arcAt(px, py) {
    if (scope.node || scope.found || spread) return null;
    let best = [7, null];
    for (const l of shown) {
      if (Math.min(l.a.level, l.b.level) < 0.5) continue;
      let last = null;
      for (const p of bow(l.a, l.b, 16)) {
        const [x, y] = above(p);
        if (last) {
          const [dx, dy] = [x - last[0], y - last[1]];
          const t = clamp(((px - last[0]) * dx + (py - last[1]) * dy) / (dx * dx + dy * dy || 1), 0, 1);
          const d = Math.hypot(px - last[0] - dx * t, py - last[1] - dy * t);
          if (d < best[0]) best = [d, l];
        }
        last = [x, y];
      }
    }
    return best[1];
  }

  function model3d(now) {
    const [se, ce] = tilt();
    const { k } = view;
    for (const list of Object.values(batch)) list.clear();
    const lamps = [];
    let busy = false;
    const seen = (n, pad) => {
      const [x, y] = toScreen(n);
      return x + pad > 0 && y + pad > 0 && x - pad < size.w && y - pad < size.h;
    };
    const focus = scope.node || (single(hot) ? hot : null);

    // 地面：中心到各文件夹的归属
    if (model.root) {
      for (const f of model.folders) {
        const on = hot === f || drop === f || focus?.folder === f;
        const alpha = (on ? 1 : 0.55) * Math.min(1, model.root.level + 0.1);
        const c = shade(f.tint, 0.1);
        const ends = [model.root, f].map((n) => [n.x * k + view.x, n.y * se * k + view.y, n.y * ce]);
        batch.tracks.add([[...ends[0], ...colors.shade, alpha * 0.35], [(ends[0][0] + ends[1][0]) / 2, (ends[0][1] + ends[1][1]) / 2, 0, ...c, alpha], [...ends[1], ...c, alpha]], on ? 4 : 2);
      }
    }
    for (const f of model.folders) {
      if (!seen(f, f.reach * k * 1.3)) continue;
      const open = spread?.opening ? ease((Math.hypot(f.x, f.y) + 1) / (Math.hypot(f.tx, f.ty) + 1), 2) : 1;
      const c = shade(f.tint, 0.12);
      batch.floor.add(f.x, f.y, 0, f.reach * open, 0, 12, 13, (colors.dark ? 0.5 : 0.2) * f.level, ...mixed(c, colors.shade, 0.5), 1);
      batch.plates.add(f.x, f.y, 0, DISH, f.reach * open, 0, Math.max(f.lit, focus?.folder === f ? 0.5 : 0) * (f === drop ? 2.2 : 1), Math.max(0.55, f.level), ...(f === drop ? colors.accentRgb : c), 2);
    }

    const stack = (n, at, colour, solid) => {
      const s = paper(n);
      const list = solid ? batch.slabs : batch.ghosts;
      for (const { i, z, th, slide } of slabs(n)) {
        // 被指着或正在读的那一片向右前方抽出来
        const out = slide * s * 0.36;
        const marked = read.get(n.id)?.has(i) ? 0.3 : 0;
        list.add(at.x + COS * out, at.y + SIN * out, z, th, s, TURN, slide, n.level, ...(i === 0 && news.has(n.id) ? fresh(colour(i)) : colour(i)), (i === 0 ? 1 : 0) + marked);
        if (slide > 0.05 && single(n)) lamps.push({ at: [at.x + COS * out, at.y + SIN * out, z + th / 2, s * 0.95], power: slide * 0.95, order: scope.found?.get(n.id)?.place || 0 });
      }
    };
    const last = (n) => Math.max(1, n.parts.length - 1);
    const grey = colors.idle;
    const breath = now < newsUntil && !STILL.matches;
    const fresh = (c) => mixed(c, [1, 1, 1], breath ? 0.72 + 0.2 * Math.sin(now / 420) : 0.8);
    if (breath && news.size) busy = true;
    // 封底、书脊和封面。封面绕着书脊翻开，里面的章节才看得见
    const bindery = (n) => {
      const s = foot(n);
      const th = CASE * grow() * n.rise;
      const top = tall(n);
      const c = n.status === "failed" ? grey : cover(n.folder.tint, n.book);
      batch.boards.add(n.x, n.y, DISH, th, s, TURN, 0, n.level, ...c, 3);
      batch.spines.add(n.x, n.y, DISH, top - DISH, s, TURN, 0, n.level, ...c, 4);
      batch.boards.add(n.x, n.y, top - th, th, s, TURN, n.hinge, n.level, ...c, 3);
      // 翻到左边的封面也有影子
      const wide = Math.max(0, -Math.cos(n.hinge)) * s;
      if (wide > 1) batch.shadows.add(n.x - COS * (s * 0.5 + wide * 0.5), n.y - SIN * (s * 0.5 + wide * 0.5), DISH + 0.06, s * 0.9, TURN, 5 + top * 0.8, 9, (colors.dark ? 0.4 : 0.22) * n.level * (wide / s), ...(colors.dark ? mixed(c, colors.shade, 0.7) : c), 0);
    };
    for (const n of model.docs) {
      const s = foot(n);
      if (n.rise <= 0 || !seen(n, (s + tall(n)) * k)) continue;
      const state = n.status;
      const h = tall(n) - DISH;
      const base = shade(n.folder.tint, 0.3);
      if (state !== "deleted") batch.shadows.add(n.x, n.y, DISH + 0.06, s, TURN, 5 + h * 0.62, 3.4, (colors.dark ? 0.55 : 0.42) * n.level * n.rise, ...base, 0);
      const beat = STILL.matches ? 0.5 : 0.5 + 0.5 * Math.sin(now / 340 + n.slot);
      const pale = (at) => mixed(shade(n.folder.tint, at), colors.pale, 0.62 - beat * 0.2);
      if (n.kind === "book") {
        // 每一章各有状态，没处理好的那几片单独变淡或变灰
        busy ||= n.states.includes("processing");
        stack(n, n, (i) => (n.states[i] === "failed" ? grey : n.states[i] === "processing" ? pale(i / last(n)) : shade(n.folder.tint, 0.9 * i / last(n))), true);
        bindery(n);
      } else if (state === "processing") {
        // 处理中：切片轻轻起伏，还没有颜色
        busy = true;
        // 起伏不能回写交互动画的目标值，否则减少动态效果时也会不停重绘。
        n.pulse = beat * 0.6;
        stack(n, n, (i) => pale(i / last(n)), true);
      } else if (state === "failed") stack(n, n, () => grey, true);
      else stack(n, n, (i) => shade(n.folder.tint, n.parts.length > 1 ? i / last(n) : 0.05), state !== "deleted");
      if (n === focus && n.lit > 0.05) lamps.push({ at: [n.x + s * 0.5, n.y + s * 0.7, DISH + 2, s * 1.5], power: n.lit * 0.4 });
      // 命中的文档还不知道是哪一层时，先整份亮着
      const mark = scope.node ? null : scope.found?.get(n.id);
      if (mark?.place && !mark.layers.length) lamps.push({ at: [n.x, n.y, tall(n) + 4, s * 1.2], power: n.open * 0.6, order: mark.place });
    }
    const root = model.root;
    if (root && seen(root, 120 * k)) {
      const s = foot(root);
      batch.floor.add(root.x, root.y, 0, s, TURN, 34 * root.rise, 5, (colors.dark ? 0.6 : 0.42) * root.level, ...shade(0, 0.35), 0);
      // 中心的每一层是一个文件夹，颜色和底盘对应
      stack(root, root, (i) => shade(model.folders[i].tint, 0.12), true);
    }

    lamps.sort((a, b) => (a.order || 0) - (b.order || 0)); // 同时最多亮八盏，名次靠前的优先
    // 空中：内容相近的文档。搜索时不画，免得和命中的混在一起
    if (!spread && !scope.node && !scope.found) {
      const glow = colors.glow;
      if (focus) for (const l of focus.near) {
        const e = clamp(focus.lit * 1.15, 0, 1);
        arc(l, focus, glow, 0.25 * e, 9, e);
        arc(l, focus, glow, e, 1.8 + 1.4 * l.score, e);
        const other = l.a === focus ? l.b : l.a;
        if (e > 0.6) lamps.push({ at: [other.x, other.y, tall(other) + 5, foot(other) * 0.8], power: (e - 0.6) * 1.5 });
      }
      // 平时是安静的浅色，指着文档时才用黄色。图缩得越小，弧线越细越淡，不盖过文档
      const near = clamp(FOOT * k / 16, 0.3, 1);
      if (hotArc) {
        arc(hotArc, hotArc.a, glow, 0.25, 9);
        arc(hotArc, hotArc.a, glow, 1, 3);
        for (const n of [hotArc.a, hotArc.b]) lamps.push({ at: [n.x, n.y, tall(n) + 5, foot(n) * 0.8], power: 0.6 });
      }
      for (const l of shown) if (l !== hotArc) arc(l, l.a, colors.arc, 0.75 * near * Math.min(l.a.level, l.b.level) ** 2 * (focus || drop || hotTopic || hotArc ? 0.25 : 1), 1 + 0.6 * near, 1, 0.6);
    }
    scene.render({ ...size, ...view, se, ce, dark: colors.dark, fog: colors.fog, plate: colors.plate, shade: colors.shade, lamps }, { ...batch, near: FOOT * k > 11 });
    return busy;
  }

  function short(n, font, width) {
    if (n.cut?.font === font && n.cut.limit === width) return n.cut;
    g.font = font;
    let text = n.label;
    if (g.measureText(text).width > width) {
      const chars = Array.from(text);
      let low = 1;
      let high = chars.length;
      while (low < high) {
        const mid = (low + high + 1) >> 1;
        if (g.measureText(`${chars.slice(0, mid).join("")}…`).width <= width) low = mid; else high = mid - 1;
      }
      text = `${chars.slice(0, low).join("").trimEnd()}…`;
    }
    n.cut = { font, limit: width, text, width: g.measureText(text).width };
    return n.cut;
  }

  // 不截断，按宽度折行。拉丁单词尽量不拆开
  function wrap(n, font, width) {
    if (n.rows?.font === font && n.rows.limit === width) return n.rows;
    g.font = font;
    const text = [];
    let line = "";
    for (const word of n.label.match(/[\u0000-\u024f\u2010-\u2027]+?(?:\s+|(?=[^\u0000-\u024f\u2010-\u2027])|$)|[^][，。、：；！？）》」』”]*/gu) || []) {
      if (!line || g.measureText((line + word).trimEnd()).width <= width) { line += word; continue; }
      text.push(line.trimEnd());
      line = word;
    }
    if (line.trim()) text.push(line.trimEnd());
    const wide = text.map((v) => g.measureText(v).width);
    n.rows = { font, limit: width, text, width: Math.max(...wide), last: wide.at(-1) };
    return n.rows;
  }

  // 一摞切片最靠前的边在屏幕上的位置，名称写在它下面
  const front = (n) => foot(n) * (0.5 * Math.abs(SIN) + (PAGE / 2) * COS) * tilt()[0] * view.k;

  /* 文字始终是同样大小。放不下的先不显示，放大后再出现 */
  function captions() {
    const dpr = Math.min(2, devicePixelRatio || 1);
    const { k } = view;
    const [se] = tilt();
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, size.w, size.h);
    if (spread) return;
    g.textBaseline = "top";
    g.lineJoin = "round";
    const seen = (n, pad) => { const [x, y] = toScreen(n); return x + pad > 0 && y + pad > 0 && x - pad < size.w && y - pad < size.h; };
    const focus = scope.node || (single(hot) ? hot : null);
    const kin = focus && new Set(focus.near.flatMap((l) => [l.a, l.b]));
    const named = k * GAP >= 27;
    // 书和文档放在一起的文件夹。缩小时文档不写名称，书名仍然要写，得绕开旁边的文档
    const books = model.docs.filter((n) => n.kind === "book" && n !== n.folder.book);
    const shared = new Set(books.map((n) => n.folder));
    const visible = named ? model.docs.filter((n) => seen(n, 80)).sort((a, b) => b.sections - a.sections) : model.docs.filter((n) => shared.has(n.folder) && seen(n, 80));
    const taken = [];
    const texts = []; // 只有文字占的位置。附近的名称可以压在切片上，但不能互相压住
    signs = [];
    // 缩到看不清单份文档时，按整组预留空间，避免名牌遮住相邻底盘上的切片。
    if (!named && !scope.node) {
      for (const f of model.folders) {
        const r = f.reach * k;
        if (r < 12 || !seen(f, r)) continue;
        const [x, y] = toScreen(f);
        taken.push([x - r * 0.75, y - r * se, x + r * 0.75, y + r * se * 0.7]);
      }
      if (model.root) {
        const [x, y] = toScreen(model.root);
        const r = foot(model.root) * k;
        taken.push([x - r / 2, y - r, x + r / 2, y + r * 0.4]);
      }
    }
    for (const n of visible) { // 名称不能压住切片
      const [x, y] = toScreen(n, DISH);
      const r = foot(n) * REACH * k * 0.8;
      taken.push([x - r, y - (tall(n) - DISH) * tilt()[1] * k - front(n) * 0.5, x + r, y + front(n) * 0.7]);
    }
    const free = (box) => !taken.some((b) => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1]);
    const write = (rows, width, x, top, font, color, alpha, must, halo) => {
      const lines = [rows].flat();
      const box = [x - width / 2 - 5, top - 1, x + width / 2 + 5, top + 17 * lines.length];
      if (!must && !free(box)) return false;
      taken.push(box);
      texts.push(box);
      g.globalAlpha = alpha;
      g.font = font;
      g.textAlign = "center";
      lines.forEach((text, i) => {
        if (halo) { g.strokeStyle = halo; g.lineWidth = 4; g.strokeText(text, x, top + 17 * i); }
        g.fillStyle = color;
        g.fillText(text, x, top + 17 * i);
      });
      return true;
    };
    const fonts = { root: `700 15px ${colors.font}`, folder: `650 14px ${colors.font}`, doc: `520 12.5px ${colors.font}`, book: `650 13px ${colors.font}`, small: `450 12.5px ${colors.font}`, part: `650 13.5px ${colors.font}`, place: `700 11.5px ${colors.font}`, topic: `650 14px ${colors.font}`, note: `450 11.5px ${colors.font}`, fresh: `650 10.5px ${colors.font}` };
    // 文件夹的名牌：名称和数量写在一行，垫一层底色，连线从下面穿过。书名写全，写不下就换行
    const plaque = (n, font, x, top, limit) => {
      const cut = n.book ? wrap(n, font, limit) : short(n, font, limit);
      const rows = [cut.text].flat();
      const count = n.book ? `${n.count} 章` : `${n.count}`;
      g.font = fonts.small;
      const extra = g.measureText(count).width;
      const tail = rows.length > 1 ? cut.last : cut.width; // 数量跟在最后一行后面
      const all = Math.max(cut.width, tail + extra + 7);
      if (x > 0 && x < size.w) x = clamp(x, Math.min(all / 2 + 14, size.w / 2), Math.max(size.w - all / 2 - 14, size.w / 2)); // 靠边时往里让
      const left = x - all / 2;
      const down = 17 * (rows.length - 1);
      if ((n.kind === "folder" || !named) && n !== hot && n.book !== hot && n !== scope.folder && !free([left - 9, top - 4, left + all + 9, top + 20 + down])) return false;
      const alpha = 0.25 + 0.75 * (n.book || n).level;
      g.globalAlpha = 0.88;
      g.fillStyle = colors["scene-fog"];
      g.beginPath(); g.roundRect(left - 9, top - 4, all + 18, 24 + down, 8); g.fill();
      const middle = rows.length > 1 ? x : left + cut.width / 2;
      if (rows.length > 1) {
        write(rows.slice(0, -1), cut.width, middle, top, font, colors.ink, alpha, true);
        const start = x - (tail + extra + 7) / 2;
        write(rows.at(-1), tail, start + tail / 2, top + down, font, colors.ink, alpha, true);
        write(count, extra, start + tail + 7 + extra / 2, top + down + 1.5, fonts.small, colors["ink-2"], alpha, true);
        return true;
      }
      write(rows, cut.width, middle, top, font, colors.ink, alpha, true);
      write(count, extra, left + cut.width + 7 + extra / 2, top + 1.5, fonts.small, colors["ink-2"], alpha, true);
      return true;
    };
    const reading = !!scope.node;
    if (model.root && !reading && !scope.folder && seen(model.root, 90)) {
      const [x, y] = toScreen(model.root);
      plaque(model.root, fonts.root, x, y + front(model.root) + 10, 90);
    }
    const name = (n, must) => {
      if (!seen(n, 80)) return false;
      const limit = must ? 240 : n.kind === "book" ? 200 : Math.round(clamp(GAP * 3 * k, 112, 190) / 8) * 8;
      const cut = n.kind === "book" ? wrap(n, fonts.book, limit) : short(n, fonts.doc, limit);
      const [x, y] = toScreen(n, DISH);
      const middle = clamp(x, cut.width / 2 + 6, Math.max(size.w - cut.width / 2 - 6, cut.width / 2 + 6));
      const put = (top, sure) => write(cut.text, cut.width, middle, top, n.kind === "book" ? fonts.book : fonts.doc, n.status === "failed" ? colors.bad : colors.ink, 0.15 + 0.85 * n.level, sure, colors["scene-plate"]);
      if (put(y + front(n) + 3, must)) return true;
      // 书名写在书的下面，放不下时写到上面
      return n.kind === "book" && put(y - (tall(n) - DISH) * tilt()[1] * k - front(n) - 17 * cut.text.length - 2);
    };
    // 整个文件夹是一本书时，底盘的名牌就是书名。其余的书名先写，文件夹的名牌再往下让
    const label = (f) => {
      if (!seen(f, f.reach * k + 30)) return;
      const [x, y] = toScreen(f);
      const top = y + f.reach * se * k + 11;
      const limit = f.book ? clamp(f.reach * k * 2.4, 160, 260) : clamp(f.reach * k * 1.7, 60, 260);
      for (const down of shared.has(f) ? [0, 17, 34] : [0]) if (plaque(f, fonts.folder, x, top + down, limit)) return;
    };
    if (reading) {
      chapter(fonts.part);
      return;
    }
    // 搜索时只写命中的：名次加名称。排在后面的、放不下的只写名次，指着时再写全
    if (scope.found) {
      const hits = [...scope.found].map(([id, mark]) => [model.byId.get(id), mark]).filter(([n]) => n && seen(n, 80));
      const floor = size.h - inset().bottom; // 再往下是图例和按钮
      const up = (n) => (tall(n) - DISH) * tilt()[1] * k;
      taken.length = 0;
      for (const [n] of hits) {
        const [x, y] = toScreen(n, DISH);
        const r = foot(n) * REACH * k * 0.8;
        taken.push([x - r, y - up(n) - front(n) * 0.5, x + r, y + front(n) * 0.7]);
      }
      const tag = (n, place, full, must) => {
        const cut = full ? short(n, n.kind === "book" ? fonts.book : fonts.doc, 210) : { text: "", width: 0 };
        const wide = place ? (place > 9 ? 23 : 17) : 0;
        const lead = wide && cut.width ? wide + 6 : wide;
        const all = lead + cut.width;
        const [x, y] = toScreen(n, DISH);
        const left = clamp(x - all / 2, 6, Math.max(6, size.w - all - 6));
        const below = y + front(n) + 4;
        const top = [below, y - up(n) - front(n) - 20].find((t) => t + 17 < floor && free([left - 5, t - 1, left + all + 5, t + 17])) ?? (must ? below : null);
        if (top === null) return false;
        taken.push([left - 5, top - 1, left + all + 5, top + 17]);
        if (wide) { // 名次和左侧列表里的一样，是一小块金色
          g.fillStyle = colors.lit;
          g.beginPath(); g.roundRect(left, top - 1, wide, 17, 5); g.fill();
          write(`${place}`, wide, left + wide / 2, top + 1.5, fonts.place, colors["lit-ink"], 1, true);
        }
        if (cut.width) write(cut.text, cut.width, left + lead + cut.width / 2, top, n.kind === "book" ? fonts.book : fonts.doc, colors.ink, 1, true, colors["scene-plate"]);
        return true;
      };
      hits.sort(([a], [b]) => (b === hot) - (a === hot));
      hits.forEach(([n, { place }], i) => { if (!tag(n, place, n === hot || i < 8, n === hot) && place) tag(n, place, false, true); });
      if (single(hot) && !scope.found.has(hot.id)) name(hot, true);
      if (model.root) for (const f of model.folders) if (toScreen(f)[1] + f.reach * se * k + 34 < floor) label(f);
      g.globalAlpha = 1;
      return;
    }
    // 区域主题：整个文件夹都看得到时写在各自那一片上，再放大就让给文档名
    const themed = new Set(); // 写了主题的文件夹，其中的文档平时不再零散地写名称
    const clear = ([x1, y1, x2, y2]) => !texts.some((b) => x1 < b[2] && x2 > b[0] && y1 < b[3] && y2 > b[1]);
    for (const t of model.topics) {
      const far = clamp((1.5 - k / whole(t.folder)) / 0.3, 0, 1);
      if (!far || (scope.folder && t.folder !== scope.folder) || (model.root && t.folder.reach * k < 105)) continue;
      const cut = short({ label: t.name }, fonts.topic, 190);
      const x = t.nodes.reduce((sum, n) => sum + toScreen(n)[0], 0) / t.nodes.length;
      const y = t.nodes.reduce((sum, n) => sum + toScreen(n, tall(n) / 2)[1], 0) / t.nodes.length;
      const half = cut.width / 2 + 10;
      const top = [0, -26, 26, -46].map((d) => y - 12 + d).find((v) => clear([x - half, v, x + half, v + 25]));
      if (top === undefined || x + half < 0 || x - half > size.w || top > size.h) continue;
      const on = t === hotTopic;
      const alpha = far * (hotTopic && !on ? 0.45 : 1) * (focus || hotArc ? 0.35 : 1);
      g.globalAlpha = alpha * 0.9;
      g.fillStyle = colors["scene-plate"];
      g.beginPath(); g.roundRect(x - half, top, half * 2, 25, 8); g.fill();
      if (on) { g.globalAlpha = alpha; g.strokeStyle = colors.lit; g.lineWidth = 1.5; g.stroke(); }
      const box = [x - half, top, x + half, top + 25];
      write(cut.text, cut.width, x, top + 5, fonts.topic, colors.ink, alpha, true);
      texts.push(box); taken.push(box);
      if (far > 0.5) { signs.push({ box, topic: t }); themed.add(t.folder); }
    }
    const quiet = (n) => themed.has(n.folder);
    const titled = new Set();
    const title = (n, must) => { if (name(n, must)) titled.add(n); };
    /* 写在切片下面，放不下就写到上面。note 是第二行小字。都放不下就不写 */
    const tagged = (n, alpha, note) => {
      const cut = short(n, n.kind === "book" ? fonts.book : fonts.doc, 180);
      g.font = fonts.note;
      const extra = note ? short({ label: note }, fonts.note, 200) : null;
      const half = Math.max(cut.width, extra?.width || 0) / 2 + 4;
      const high = extra ? 33 : 17;
      const [x0, y] = toScreen(n, DISH);
      const x = clamp(x0, half + 4, Math.max(half + 4, size.w - half - 4));
      const top = [y + front(n) + 3, y - (tall(n) - DISH) * tilt()[1] * k - front(n) - high - 1].find((v) => clear([x - half, v - 1, x + half, v + high]));
      if (top === undefined) return;
      titled.add(n);
      write(cut.text, cut.width, x, top, n.kind === "book" ? fonts.book : fonts.doc, n.status === "failed" ? colors.bad : colors.ink, alpha, true, colors["scene-plate"]);
      if (extra) write(extra.text, extra.width, x, top + 16, fonts.note, colors["ink-2"], alpha, true, colors["scene-plate"]);
    };
    for (const f of model.folders) if (f.book) label(f);
    if (k * GAP >= 14) for (const n of books) if (n !== focus && n.level > 0.45) title(n); // 再小就会写到别的文件夹上
    for (const f of model.folders) if (!f.book) label(f);
    if (focus && focus !== focus.folder.book) title(focus, true);
    // 指着一份文档时，和它相连的几份写明共同讲的是什么
    if (focus) for (const l of focus.near) tagged(l.a === focus ? l.b : l.a, focus.lit, l.terms.join("、") || "内容相近");
    if (hotArc) {
      const [x, y] = above([...bow(hotArc.a, hotArc.b, 2)][1]);
      const both = hotArc.a.kind === "doc" && hotArc.b.kind === "doc";
      const cut = short({ label: hotArc.terms.join("、") || "内容相近" }, fonts.doc, 260);
      g.font = fonts.note;
      const half = Math.max(cut.width, both ? g.measureText("点一下并排读").width : 0) / 2 + 11;
      const mid = clamp(x, half + 6, Math.max(half + 6, size.w - half - 6));
      const top = Math.max(inset().top, y - (both ? 50 : 34));
      g.globalAlpha = 0.95;
      g.fillStyle = colors.ink;
      g.beginPath(); g.roundRect(mid - half, top, half * 2, both ? 41 : 26, 8); g.fill();
      write(cut.text, cut.width, mid, top + 6, fonts.doc, colors.ground, 1, true);
      if (both) write("点一下并排读", 70, mid, top + 23, fonts.note, colors.ground, 0.72, true);
      texts.push([mid - half, top, mid + half, top + 41]);
      for (const n of [hotArc.a, hotArc.b]) tagged(n, 1);
    }
    if (hotTopic) for (const n of hotTopic.nodes) if (n !== focus) tagged(n, 0.95);
    if (named) for (const n of visible) if (n !== focus && n.kind === "doc" && !titled.has(n) && n.level > 0.45 && !quiet(n)) title(n);
    // 放大是为了看清是哪几份。下面没有空的地方时，压着旁边的切片也写出来，从画面中间往外
    if (!hotTopic && !hotArc && !focus) {
      const [cx, cy] = center();
      const far = (n) => { const [x, y] = toScreen(n); return Math.hypot(x - cx, y - cy); };
      for (const n of visible.filter((d) => d.kind === "doc" && !titled.has(d) && k > whole(d.folder) * 1.45).sort((a, b) => far(a) - far(b))) tagged(n, 0.9 * n.level);
    }
    // 指针附近的几份，名称浮出来
    const around = model.docs.filter((n) => n.whisper > 0.03 && !titled.has(n) && n !== focus);
    if (around.length && mouse) around.sort((p, q) => { const d = (n) => { const [x, y] = toScreen(n, tall(n) / 2); return Math.hypot(mouse[0] - x, mouse[1] - y); }; return d(p) - d(q); });
    for (const n of around) tagged(n, n.whisper * (0.35 + 0.6 * n.level));
    // 新来的
    if (k * GAP > 17) for (const n of model.docs) {
      if (!news.has(n.id) || n.level < 0.5 || !seen(n, 40)) continue;
      const [x, y] = toScreen(n, tall(n));
      const at = [x + foot(n) * REACH * k * 0.62, y - front(n) * 0.75 - 6];
      if (!clear([at[0] - 9, at[1] - 7, at[0] + 9, at[1] + 8])) continue;
      g.globalAlpha = n.level;
      g.fillStyle = colors.ink;
      g.beginPath(); g.roundRect(at[0] - 9, at[1] - 7, 18, 15, 5); g.fill();
      write("新", 11, at[0], at[1] - 5, fonts.fresh, colors.ground, 1, true);
    }
    g.globalAlpha = 1;
  }

  // 超过 24 章时后端省略 ring，图上只画示意层。刷新时目录和切片也可能暂时属于不同版本。
  const hasChapters = (n) => n.chapters && n.parts.length === scope.names.length;

  // 阅读时在抽出的那一片旁边写出章节名
  function chapter(font) {
    const n = scope.node;
    if (!hasChapters(n)) return;
    const i = finger >= 0 ? finger : scope.part;
    const text = scope.names[i];
    if (!text) return;
    const slab = [...slabs(n)][i];
    const s = paper(n);
    const out = (slab.slide * 0.36 + REACH) * s;
    const [x, y] = toScreen({ x: n.x + out * 0.98, y: n.y + SIN * slab.slide * s * 0.36 }, slab.z + slab.th / 2);
    const left = x + 34;
    g.strokeStyle = colors["ink-2"];
    g.globalAlpha = 0.6;
    g.lineWidth = 1;
    g.beginPath(); g.moveTo(x + 6, y); g.lineTo(left - 7, y); g.stroke();
    g.globalAlpha = 1;
    const cut = short({ label: text }, font, Math.max(60, size.w - left - 16));
    g.font = font;
    g.textAlign = "left";
    g.strokeStyle = colors["scene-fog"]; g.lineWidth = 4; g.strokeText(cut.text, left, y - 8);
    g.fillStyle = colors.ink;
    g.fillText(cut.text, left, y - 8);
  }

  function draw(now = 0) {
    const busy = model3d(now);
    captions();
    // 到头了的缩放按钮、已经在全览时的“全部显示”都不必再点
    const state = { closer: view.k < NEAREST * 0.999, farther: view.k > minZoom * 1.001, moved: touched || closeUp };
    const text = JSON.stringify(state);
    if (text !== told) { told = text; on.view(state); }
    for (const fn of followers) fn();
    if (busy && !STILL.matches) wake();
  }

  /* 操作 */
  // 到一摞切片中轴线的距离，在里面时为负
  function away(n, px, py) {
    const [x, y] = toScreen(n, single(n) ? DISH : 0);
    const [, up] = toScreen(n, tall(n));
    return Math.hypot(px - x, py - clamp(py, up, y)) - foot(n) * REACH * view.k * 0.86;
  }

  function hits(px, py, slack) {
    return model.docs.map((n) => [away(n, px, py), n]).filter(([d]) => d < slack)
      // 都在里面时，靠前的那一摞挡住后面的
      .sort(([a, m], [b, n]) => (a < 0 && b < 0 ? n.y - m.y : a - b)).map(([, n]) => n);
  }

  function folderAt(px, py) {
    const se = tilt()[0];
    return model.folders.find((f) => {
      const [x, y] = toScreen(f, DISH);
      return Math.hypot(px - x, (py - y) / se) < f.reach * view.k + 6;
    }) || null;
  }

  // 指着正在读的文档的哪一层
  function partAt(px, py) {
    const n = scope.node;
    if (!n || !hasChapters(n)) return -1;
    const s = paper(n);
    const [x] = toScreen(n);
    // 逐层按与顶点着色器相同的旋转和抽出量投影。最靠前的是左下角，靠后的层不能抢走点击。
    const [se, ce] = tilt();
    const corner = (a, b) => [(COS * a - SIN * b) * s, (SIN * a + COS * b) * s];
    const left = corner(-0.5, -PAGE / 2);
    const tip = corner(-0.5, PAGE / 2);
    const right = corner(0.5, PAGE / 2);
    const front = (u) => {
      const [p, q] = u < tip[0] ? [left, tip] : [tip, right];
      return p[1] + (q[1] - p[1]) * (u - p[0]) / (q[0] - p[0]);
    };
    const hit = (slab, out) => {
      const u = (px - x) / view.k - COS * out;
      if (u < left[0] || u > right[0]) return false;
      const v = (py - view.y) / view.k - (n.y + SIN * out) * se;
      return v >= -front(-u) * se - (slab.z + slab.th) * ce && v <= front(u) * se - slab.z * ce;
    };
    // 先按没抽出时的位置找，鼠标停着不动时，抽出的动画不会让目标跳到下一片；再看抽出来露在外面的部分
    const all = [...slabs(n)];
    const found = all.find((slab) => hit(slab, 0)) || all.find((slab) => slab.slide > 0.05 && hit(slab, slab.slide * s * 0.36));
    if (found) return found.i;
    return -1;
  }

  // 文档在屏幕上占的范围，按展开后的高度算，预览要放在它旁边
  const at = (n) => {
    const height = (full(n) + (n.kind === "book" ? n.size * Math.sin(OPEN[0]) * 0.5 : 0)) * grow() + DISH;
    const [x, y] = toScreen(n, height / 2);
    return { x, y, r: (height / 2) * tilt()[1] * view.k + front(n), side: foot(n) * (REACH + 0.36) * view.k };
  };

  // quiet：由左侧目录或画面停下引起的，不弹出预览。之后鼠标真的动了再弹
  let hushed = false;
  function setHot(n, quiet) {
    if (hot === n && (quiet || !hushed || !n)) return;
    hot = n;
    hushed = !!quiet;
    peeked = -1;
    marks.style.cursor = n ? "pointer" : "";
    on.hover(n, single(n) && at(n), quiet);
    wake();
  }

  function pointAt(topic = null, arc = null) {
    if (topic === hotTopic && arc === hotArc) return;
    hotTopic = topic;
    hotArc = arc;
    wake();
  }
  // 点主题名：靠近这一片，直到看得清文档名
  function approach(t) {
    pointAt();
    setHot(null);
    const near = frameOf(t.nodes.map((n) => ({ tx: n.tx, ty: n.ty, size: 34, h: n.h + 16 })), 3.4);
    const k = Math.max(near.k, whole(t.folder) * 1.6);
    const [cx, cy] = center();
    touched = true;
    moveTo({ k, x: cx - t.x * k, y: cy - (t.y * tilt()[0] - 14) * k }, 620);
  }
  const signAt = ([x, y]) => signs.find(({ box }) => x > box[0] && x < box[2] && y > box[1] && y < box[3])?.topic;

  function setFinger(i, quiet) {
    if (finger === i) return;
    finger = i;
    if (!quiet && scope.node?.kind === "book") on.finger(scope.node.heads[i]);
    marks.style.cursor = i >= 0 ? "pointer" : "";
    wake();
  }

  function activate(n) {
    if (n.kind === "doc") on.open(n.id);
    else if (n.kind === "book") on.enter(n.folder.id, n.id);
    else on.enter(n.kind === "library" || n === scope.folder ? null : n.id);
  }
  const turnTo = (i) => on.part(i, scope.node.heads?.[i]);

  /* 方向键：从现在这一份走到那个方向上最近的一份。搜索时只在命中的几份之间走 */
  function beside(key) {
    const [dx, dy] = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[key];
    const all = scope.found ? [...scope.found.keys()].map((id) => model.byId.get(id)).filter(Boolean) : scope.folder ? scope.folder.docs : model.docs;
    const spots = all.map((n) => [n, ...toScreen(n)]);
    if (!single(hot)) { // 还没有选中的，从画面中间开始
      const [cx, cy] = center();
      return spots.sort((a, b) => Math.hypot(a[1] - cx, a[2] - cy) - Math.hypot(b[1] - cx, b[2] - cy))[0]?.[0];
    }
    const [x, y] = toScreen(hot);
    for (const wide of [1.2, 4]) { // 先找正对着的，没有再放宽角度
      let best = null;
      for (const [n, u, v] of spots) {
        const along = (u - x) * dx + (v - y) * dy;
        const off = Math.abs((u - x) * dy - (v - y) * dx);
        if (n === hot || along < 3 || off > along * wide) continue;
        const cost = along + off * 1.6;
        if (!best || cost < best[0]) best = [cost, n];
      }
      if (best) return best[1];
    }
    return null;
  }

  const pointers = new Map();
  const rolling = { at: -1e3, notched: false, scale: 1 }; // 滚轮和触控板正在进行的那一次
  let drag = null;
  let moved = 0;
  let calm = null;
  const where = (e) => { const box = marks.getBoundingClientRect(); return [e.clientX - box.left, e.clientY - box.top]; };
  const under = (p, slack) => {
    const found = hits(...p, slack)[0] || (model.root && away(model.root, ...p) < slack ? model.root : null) || folderAt(...p);
    const n = found?.book?.kind === "book" ? found.book : found;
    if (n?.kind === "folder" && !model.root) return null; // 只有一个文件夹时，底盘不是可以进出的一层
    return n === scope.folder || n === scope.node ? null : n; // 已经在这个文件夹或这本书里，空白处不再响应
  };
  const events = {
    pointerdown(e) {
      if (e.button) return;
      marks.setPointerCapture(e.pointerId);
      const p = where(e);
      pointers.set(e.pointerId, p);
      const caught = !!glide; // 按住正在滑动的画面只是让它停下，不算点击
      tween = glide = null;
      if (pointers.size > 1) { pressed = null; if (drag) drag.moved = true; return; }
      const touch = e.pointerType !== "mouse";
      drag = { start: p, last: p, moved: false, caught, slack: touch ? 12 : 2, track: [] };
      pressed = caught || partAt(...p) >= 0 ? null : under(p, drag.slack);
      if (touch) setHot(pressed, true); // 触屏没有悬停，手指一落下就亮
      wake();
    },
    pointermove(e) {
      const p = where(e);
      if (e.pointerType === "mouse") mouse = p;
      if (!pointers.has(e.pointerId)) {
        if (e.pointerType !== "mouse") return;
        const speed = Math.hypot(e.movementX, e.movementY) / Math.max(1, e.timeStamp - moved);
        moved = e.timeStamp;
        if (speed > 1.1) { stirred = performance.now(); clearTimeout(calm); calm = setTimeout(wake, 90); } // 划得很快时不冒名称
        const topic = signAt(p);
        const part = topic ? -1 : partAt(...p);
        setFinger(part);
        const n = topic || part >= 0 ? null : under(p, 2);
        const arc = topic || part >= 0 || single(n) ? null : arcAt(...p);
        pointAt(topic, arc);
        setHot(arc ? null : n);
        if (topic || arc) marks.style.cursor = "pointer";
        wake();
        return;
      }
      const old = [...pointers.values()];
      pointers.set(e.pointerId, p);
      const now = [...pointers.values()];
      if (now.length === 2) {
        const mid = (q) => [(q[0][0] + q[1][0]) / 2, (q[0][1] + q[1][1]) / 2];
        const gap = (q) => Math.hypot(q[0][0] - q[1][0], q[0][1] - q[1][1]) || 1;
        const [m0, m1] = [mid(old), mid(now)];
        view.x += m1[0] - m0[0];
        view.y += m1[1] - m0[1];
        zoomAt(gap(now) / gap(old), ...m1);
        if (drag) drag.raw = null;
        return;
      }
      if (!drag || now.length > 2) return;
      if (!drag.moved && Math.hypot(p[0] - drag.start[0], p[1] - drag.start[1]) < 5) return;
      if (!drag.moved) { drag.moved = true; pressed = null; pointAt(); setHot(null); on.pan(); marks.style.cursor = "grabbing"; }
      if (!drag.raw) { drag.room = limits(); drag.raw = [taut(view.x, drag.room.x, size.w), taut(view.y, drag.room.y, size.h)]; }
      drag.raw = drag.raw.map((v, i) => v + p[i] - drag.last[i]);
      view.x = soft(drag.raw[0], drag.room.x, size.w);
      view.y = soft(drag.raw[1], drag.room.y, size.h);
      drag.last = p;
      drag.track.push([...p, e.timeStamp]);
      if (drag.track.length > 16) drag.track.shift();
      touched = true;
      wake();
    },
    pointerup(e) {
      if (!pointers.delete(e.pointerId)) return;
      const done = drag;
      pressed = null;
      wake();
      if (!pointers.size) drag = null;
      else if (done && pointers.size === 1) Object.assign(done, { last: pointers.values().next().value, raw: null, track: [] });
      if (!done) return;
      if (done.moved) {
        marks.style.cursor = "";
        if (pointers.size) return;
        glide = STILL.matches ? null : flung(done.track, e.timeStamp);
        if (!glide && !settleIn()) rest();
        return;
      }
      if (done.caught) { rest(); return; }
      const topic = signAt(done.last);
      if (topic) { approach(topic); return; }
      const part = partAt(...done.last);
      if (part >= 0) { turnTo(part); return; }
      const found = hits(...done.last, done.slack);
      // 点到好几份挨在一起的文档时，列出名称让用户选，不替他猜
      const tight = GAP * 1.75 * view.k < (done.slack > 4 ? 34 : 15);
      if (tight && found.length > 1) { on.choose(found.slice(0, 8), { x: done.last[0], y: done.last[1], r: 8, side: 8 }); return; }
      const n = under(done.last, done.slack);
      const arc = e.pointerType === "mouse" && !single(n) && arcAt(...done.last);
      if (arc && arc.a.kind === "doc" && arc.b.kind === "doc") on.pair(arc.a.id, arc.b.id); // 并排看这两份
      else if (n) activate(n); else on.pan();
    },
    pointercancel(e) { pointers.delete(e.pointerId); drag = pressed = null; settleIn(); wake(); },
    pointerleave(e) { mouse = null; pointAt(); setFinger(-1); if (e.pointerType === "mouse" && !pointers.size) on.leave(e); },
    // 触控板双指滑动是平移，捏合是缩放；鼠标滚轮是缩放。按住 ⌘ 滚动总是缩放
    wheel(e) {
      e.preventDefault();
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? size.h : 1;
      const [x, y] = [e.deltaX * unit, e.deltaY * unit];
      if (e.timeStamp - rolling.at > 200) rolling.notched = notched(e); // 一次滚动中途不改判断
      rolling.at = e.timeStamp;
      on.pan();
      if (e.ctrlKey) zoomAt(Math.exp(-clamp(y, -60, 60) * 0.01), ...where(e));
      else if (rolling.notched) zoomTo(Math.exp(-clamp(y, -240, 240) * 0.0022), ...where(e), 180);
      else if (e.metaKey) zoomAt(Math.exp(-clamp(y, -240, 240) * 0.0044), ...where(e));
      else pan(-x, -y);
      restSoon();
    },
    // Safari 的触控板捏合不发滚轮事件。不接过来，放大的就是整个网页。触屏上的捏合已由上面的指针事件处理
    gesturestart(e) { e.preventDefault(); rolling.scale = 1; on.pan(); },
    gesturechange(e) {
      e.preventDefault();
      if (pointers.size) return;
      zoomAt(e.scale / rolling.scale, ...where(e));
      rolling.scale = e.scale;
    },
    gestureend(e) { e.preventDefault(); restSoon(); },
    // 双击空白处放大。刚用双击打开一个文件夹时，第二下不能又放大
    dblclick(e) {
      const p = where(e);
      if (e.timeStamp - entered < 700 || signAt(p) || arcAt(...p) || under(p, 2) || partAt(...p) >= 0) return;
      zoomTo(e.altKey || e.shiftKey ? 1 / 1.8 : 1.8, ...p, 320);
    },
    keydown(e) {
      if (e.altKey || e.metaKey || e.ctrlKey) return;
      const turn = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (turn && scope.node?.kind === "book") { // 翻开的书里，方向键一章一章地走
        const count = scope.node.heads.length;
        const from = finger >= 0 ? finger : scope.part;
        setFinger(from < 0 ? (turn > 0 ? 0 : count - 1) : (from + turn + count) % count);
      } else if (e.key === "Enter" && finger >= 0) turnTo(finger);
      else if (turn) {
        const n = beside(e.key);
        if (!n) { e.preventDefault(); return; } // 这个方向上没有了，留在原处
        const [x, y] = toScreen(n);
        const box = inset();
        if (x < box.left + 20 || x > size.w - box.right - 20 || y < box.top + 20 || y > size.h - box.bottom - 40) {
          const [cx, cy] = center(box);
          view.x += cx - x; view.y += cy - y; touched = true;
        }
        pointAt();
        setHot(n);
        on.say(n);
      } else if (e.key === "Enter" && hot) activate(hot);
      else return;
      e.preventDefault();
    },
  };
  for (const [name, fn] of Object.entries(events)) marks.addEventListener(name, fn, { passive: false });

  const resize = new ResizeObserver(() => {
    const box = marks.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const dpr = Math.min(2, devicePixelRatio || 1);
    // 旧视野使用绝对像素坐标，旋转设备或调整窗口宽度后不能直接恢复。
    if (size.w !== box.width || wide !== (box.width >= box.height)) {
      touched = false;
      kept.clear();
      on.pan();
    }
    size = { w: box.width, h: box.height };
    for (const canvas of [glass, marks]) {
      canvas.width = Math.round(box.width * dpr);
      canvas.height = Math.round(box.height * dpr);
    }
    if (wide !== size.w >= size.h) { wide = !wide; load(source); touched = false; }
    choose();
    if (scope.node || !touched) { tween = null; Object.assign(view, aim()); }
    draw(performance.now()); // 改变画布大小会清空内容，立即重画以免闪烁
  });
  const themes = new MutationObserver(palette);
  const scheme = matchMedia("(prefers-color-scheme: dark)");

  const api = {
    links(pairs, themes) { Object.assign(source, { links: pairs, topics: themes }); links(pairs); topics(themes); wake(); },
    load(data) { load(data); if (!touched || scope.node) moveTo(aim()); },
    // 搜索结果出来或清除时调用。still 为真时镜头不动
    found(marks, { still } = {}) {
      const was = scope.found;
      scope.found = marks?.size ? marks : null;
      setHot(null);
      if (scope.node || still) { wake(); return; }
      if (scope.found && !was) origin = touched && { ...view };
      if (scope.found) { touched = false; moveTo(aim()); }
      else if (was) { touched = !!origin; closeUp = false; moveTo(origin || target()); origin = null; }
      wake();
    },
    lit: () => wake(), // 命中的层补上了
    seek(on) { scope.seeking = on; wake(); }, // 正在搜索，画面先暗下来
    layers: (id) => model.byId.get(id)?.parts.length || 0,
    leaf: (book, doc) => model.byId.get(book)?.leafOf?.get(doc) ?? -1,
    // 当前浏览的范围：全库、某个文件夹，或凑近看的一份文档、一本书。reading 表示正文已经弹出
    scope(folder, id, reading, other) {
      clearTimeout(visitTimer);
      const f = model.byFolder.get(folder) || null;
      const d = model.byId.get(id) || null;
      const same = f === scope.folder && d === scope.node && reading === scope.reading;
      const place = (x) => x?.id || "";
      if (!same && !scope.node) kept.set(place(scope.folder), touched && { ...view });
      const back = !same && !d && (scope.node || !f) && kept.get(place(f));
      if (d !== scope.node || !reading) Object.assign(scope, { part: -1, names: d?.names || [] });
      Object.assign(scope, { folder: f, node: d, reading: !!reading, beside: model.byId.get(other) || null });
      setHot(null);
      setFinger(-1);
      choose();
      if (!same) { touched = !!back; entered = performance.now(); moveTo(back || aim()); }
      wake();
    },
    part(i, names) { Object.assign(scope, { part: i, names }); wake(); }, // 正在读第几章
    page(id, title) { // 正在读书里的哪一章。几章合成一片时写上这一章自己的名称
      const n = scope.node;
      const i = n?.leafOf?.get(id) ?? -1;
      Object.assign(scope, { part: i, names: (n?.names || []).map((name, j) => (j === i ? title : name)) });
      wake();
    },
    // 预览里指着第几章。书按章节的文档编号找
    peek(i) { peeked = typeof i === "string" ? hot?.leafOf?.get(i) ?? -1 : i; wake(); },
    point(id) {
      const leaf = id ? scope.node?.leafOf?.get(id) : undefined;
      setFinger(leaf ?? -1, true);
      setHot(id && leaf === undefined ? model.byId.get(id) || model.byFolder.get(id) || null : null, true);
    },
    visit(id) { // 移到新上传的文档，不改变浏览范围
      const n = model.byId.get(id);
      if (!n) return;
      const k = Math.max(view.k, 1.3);
      const [cx, cy] = center();
      touched = true;
      moveTo({ k, x: cx - n.tx * k, y: cy - n.ty * tilt()[0] * k }, 650);
      clearTimeout(visitTimer);
      visitTimer = setTimeout(() => { if (model.byId.get(id) === n) setHot(n); }, STILL.matches ? 0 : 670);
    },
    dropAt(x, y) { const f = x === undefined ? null : folderAt(x, y); if (f !== drop) { drop = f; wake(); } return drop && { id: drop.id, name: drop.label }; },
    blur: () => setHot(null),
    zoom(factor) { zoomTo(factor, ...center(), 260); },
    fit() { touched = closeUp = false; moveTo(target()); },
    fresh(ids) { const more = ids.some((id) => !news.has(id)); news = new Set(ids); if (more) newsUntil = performance.now() + 9000; wake(); }, // 新增、还没看过的
    traces(records) { history = records; retrace(); wake(); }, // 读过的章节，见 progress.js
    themes: () => model.topics.map((t) => t.name),
    approach(id) { const t = model.topics.find((x) => x.id === id); if (t) approach(t); },
    // 每份文档现在画在哪里：正中、脚下和半宽。follow 在每次重画之后调用，返回的函数用来停止。给 lab.js 用
    spots: () => model.docs.map((n) => { const [x, y] = toScreen(n, tall(n) / 2); return { id: n.id, x, y, foot: toScreen(n, DISH)[1], r: foot(n) * REACH * view.k }; }),
    follow(fn) { followers.add(fn); return () => followers.delete(fn); },
    room() { if (!touched || scope.node) moveTo(aim()); }, // 旁边的面板打开或收起，留给图的地方变了
    dispose() {
      clearTimeout(visitTimer);
      clearTimeout(restTimer);
      clearTimeout(calm);
      cancelAnimationFrame(frame);
      frame = -1;
      resize.disconnect();
      themes.disconnect();
      scheme.removeEventListener("change", palette);
      scene.dispose();
    },
  };

  palette();
  load(first, true);
  Object.assign(view, target());
  resize.observe(marks);
  themes.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  scheme.addEventListener("change", palette);
  return api;
}
