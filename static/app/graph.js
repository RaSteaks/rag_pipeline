// 首页的知识库沙盘：布局、镜头、文字与操作。
// 每份文档是一摞玻璃切片，一层是一章；文件夹是底盘。归属画在地面，内容相近画成空中的弧线。
// 位置由后端给的固定编号算出，每次打开都一样。

import { createScene, Lines, PAGE, Pile } from "./scene.js";
import { rgb, shade, tints } from "./glass.js";

const STILL = matchMedia("(prefers-reduced-motion: reduce)");
const clamp = (v, low, high) => Math.min(high, Math.max(low, v));
const ease = (t, power) => 1 - (1 - clamp(t, 0, 1)) ** power;
const GAP = 27; // 螺旋的疏密，相邻文档约相距 48
const FOOT = 28; // 切片的宽
const TURN = -0.5; // 切片摆放的角度
const DISH = 4; // 底盘厚度
const CORE = 58; // 中心那一摞的宽
const [COS, SIN] = [Math.cos(TURN), Math.sin(TURN)];
const REACH = 0.5 * Math.abs(COS) + (PAGE / 2) * Math.abs(SIN); // 切片在屏幕上的半宽

/* 底盘刚好围住里面的文档。圆心和大小都取整到格子上，多一两份文档不会让整张图挪动 */
function enclose(points) {
  if (!points.length) return { x: 0, y: 0, reach: 48 };
  let [x, y] = [0, 1].map((i) => points.reduce((sum, p) => sum + p[i], 0) / points.length);
  const far = () => points.reduce((best, p) => (Math.hypot(p[0] - x, p[1] - y) > Math.hypot(best[0] - x, best[1] - y) ? p : best));
  for (let i = 1; i <= 60; i++) { const p = far(); x += (p[0] - x) / (i + 1); y += (p[1] - y) / (i + 1); }
  [x, y] = [Math.round(x / 24) * 24, Math.round(y / 24) * 24];
  const p = far();
  return { x, y, reach: Math.max(56, Math.ceil((Math.hypot(p[0] - x, p[1] - y) + 27) / 16) * 16) };
}

/* 各层的厚度比例，从第一章开始。章节长短可差上千倍，这里开平方，并保证每层看得见 */
function cut(doc) {
  const sizes = doc.ring.length > 1 ? doc.ring : Array(doc.sections > 24 ? 8 : 1).fill(1);
  const roots = sizes.map((n) => Math.sqrt(Math.max(1, n)));
  const sum = roots.reduce((a, b) => a + b, 0);
  const parts = roots.map((v) => Math.max(v / sum, 0.45 / sizes.length));
  const total = parts.reduce((a, b) => a + b, 0);
  return parts.map((v) => v / total);
}

function build(data, wide) {
  const colour = tints(data.folders);
  const folders = data.folders.map((f) => ({ kind: "folder", id: f.id, label: f.name, count: f.documents, tint: colour.get(f.id), docs: [], tx: 0, ty: 0 }));
  const byFolder = new Map(folders.map((f) => [f.id, f]));
  for (const d of data.documents) {
    const folder = byFolder.get(d.folder_id);
    if (!folder) continue;
    folder.docs.push({
      kind: "doc", id: d.doc_id, label: d.title, doc: d, folder, near: [], parts: cut(d), chapters: d.ring.length > 1,
      h: clamp(6 + 4.6 * Math.log2(1 + d.sections), 10, 38),
    });
  }
  for (const f of folders) {
    let next = Math.max(-1, ...f.docs.map((n) => n.doc.slot ?? -1)) + 1;
    for (const n of f.docs) n.slot = n.doc.slot ?? next++; // 还没分配位置的先放在外圈
    for (const n of f.docs) {
      const radius = GAP * Math.sqrt(n.slot + 4) - 12;
      n.at = [Math.cos(n.slot * 2.399963) * radius, Math.sin(n.slot * 2.399963) * radius];
    }
    const ring = enclose(f.docs.map((n) => n.at));
    f.reach = ring.reach;
    for (const n of f.docs) n.at = [n.at[0] - ring.x, n.at[1] - ring.y];
  }
  const single = folders.length === 1;
  const sum = folders.reduce((n, f) => n + Math.sqrt(f.count + 1), 0);
  const root = { kind: "library", label: "知识库", count: data.total, tx: 0, ty: 0, h: 46, parts: folders.map((f) => Math.sqrt(f.count + 1) / sum) };
  if (!single) {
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
  return { root: single ? null : root, folders, docs, byId: new Map(docs.map((n) => [n.id, n])), byFolder, pairs: [] };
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
  const scope = { folder: null, doc: null, part: -1, names: [] };
  let hot = null; // 鼠标、键盘或左侧目录指着的节点
  let finger = -1; // 指着正在读的文档的哪一层
  let peeked = -1; // 目录预览里指着的那一章
  let drop = null; // 拖入文件时所在的文件夹
  let shown = [];
  let tween = null;
  let spread = null;
  let touched = false; // 用户移动过画面后，不再自动调整视野
  let frame = 0;
  let visitTimer = null;
  let before = 0;
  const kept = new Map(); // 用户调整过的视野，退回上一层时还原
  const colors = {};
  const batch = { tracks: new Lines(), floor: new Pile(), plates: new Pile(), shadows: new Pile(), slabs: new Pile(), ghosts: new Pile(), arcs: new Lines() };

  const wake = () => { frame ||= requestAnimationFrame(tick); };
  const all = () => [...(model.root ? [model.root] : []), ...model.folders, ...model.docs];
  // 镜头的俯角。竖屏抬高一些，前后排才不会挤在一起
  const tilt = () => (wide ? [0.669, 0.743] : [0.766, 0.643]);
  const toScreen = (n, z = 0) => { const [se, ce] = tilt(); return [n.x * view.k + view.x, (n.y * se - z * ce) * view.k + view.y]; };
  // 缩小时切片略大一些，放大时让出位置给名称
  const grow = (k = view.k) => (k < 1 ? Math.min(1.12, k ** -0.2) : k ** -0.22);
  const foot = (n) => (n.kind === "library" ? CORE : FOOT) * grow();
  const lift = (n) => (n.parts.length > 1 ? Math.min(7, 34 / n.parts.length) : 0) * Math.max(n.open, n.pulse || 0);
  const tall = (n) => (n.h + lift(n) * (n.parts.length - 1)) * grow() * (n.rise ?? 1) + (n.kind === "doc" ? DISH : 0);

  function palette() {
    const css = getComputedStyle(document.documentElement);
    for (const name of ["ground", "sheet", "ink", "ink-2", "accent", "bad", "scene-fog", "scene-plate", "scene-shade", "scene-glow"]) colors[name] = css.getPropertyValue(`--${name}`).trim();
    colors.font = css.getPropertyValue("--sans");
    colors.dark = css.getPropertyValue("color-scheme").trim() === "dark";
    for (const name of ["fog", "plate", "shade", "glow"]) colors[name] = rgb(colors[`scene-${name}`]);
    colors.accentRgb = rgb(colors.accent);
    wake();
  }

  function links(pairs) {
    model.pairs = [];
    for (const n of model.docs) n.near = [];
    for (const [a, b, score] of [...pairs].sort((x, y) => y[2] - x[2])) {
      const l = { a: model.byId.get(a), b: model.byId.get(b), score };
      if (!l.a || !l.b) continue;
      model.pairs.push(l);
      if (l.a.near.length < 3) l.a.near.push(l);
      if (l.b.near.length < 3) l.b.near.push(l);
    }
    choose();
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
      const was = n.kind === "doc" ? old?.byId.get(n.id) : n.kind === "folder" ? old?.byFolder.get(n.id) : old?.root;
      const from = was || (n.kind === "doc" ? n.folder : { x: 0, y: 0 });
      n.fx = old ? from.x ?? n.tx : 0;
      n.fy = old ? from.y ?? n.ty : 0;
      n.x = n.fx; n.y = n.fy;
      Object.assign(n, { open: was?.open || 0, lit: was?.lit || 0, level: was?.level ?? 1, slide: [], fresh: !was, rise: was ? 1 : 0 });
    }
    scope.folder = model.byFolder.get(scope.folder?.id) || null;
    scope.doc = model.byId.get(scope.doc?.id) || null;
    setHot(null);
    setFinger(-1);
    drop = null;
    links(data.links);
    if (STILL.matches || (!opening && !old)) { for (const n of all()) { n.x = n.tx; n.y = n.ty; n.rise = 1; } spread = null; }
    else spread = { start: performance.now(), move: opening ? 620 : 420, opening };
    wake();
  }

  /* 视野 */
  function frameOf(nodes, most) {
    const [se, ce] = tilt();
    let [x1, y1, x2, y2] = [Infinity, Infinity, -Infinity, -Infinity];
    for (const n of nodes) {
      const pad = n.kind === "folder" ? n.reach : n.kind === "library" ? CORE * 0.7 : FOOT;
      x1 = Math.min(x1, n.tx - pad); x2 = Math.max(x2, n.tx + pad);
      y1 = Math.min(y1, (n.ty - pad) * se - (n.kind === "folder" ? 14 : n.h) * ce); y2 = Math.max(y2, (n.ty + pad) * se);
    }
    if (!Number.isFinite(x1)) [x1, y1, x2, y2] = [-60, -60, 60, 60];
    const box = inset();
    const w = Math.max(80, size.w - box.left - box.right);
    const h = Math.max(80, size.h - box.top - box.bottom - 30); // 下方留出文件夹名
    const k = Math.min(w / (x2 - x1), h / (y2 - y1), most);
    // 大图的全览比例可能低于常规下限，放大后仍要能缩回全览。
    if (!scope.folder) minZoom = Math.min(0.05, k);
    return { k, x: box.left + w / 2 - ((x1 + x2) / 2) * k, y: box.top + h / 2 - ((y1 + y2) / 2) * k };
  }

  function target() {
    const [se, ce] = tilt();
    if (scope.doc) {
      const n = scope.doc;
      const box = inset();
      const h = Math.max(60, size.h - box.top - box.bottom);
      const full = n.h + Math.min(7, 34 / n.parts.length) * (n.parts.length - 1);
      const deep = FOOT * (0.5 * Math.abs(SIN) + (PAGE / 2) * COS) * se * 2;
      const k = clamp((h - 34) / ((full * ce + deep) * 0.8), 0.8, 4.2);
      const z = (DISH + full * grow(k) / 2) * ce;
      return { k, x: size.w / 2 - n.tx * k, y: box.top + h / 2 - (n.ty * se - z) * k };
    }
    if (scope.folder) return frameOf([scope.folder], 3);
    return frameOf(model.folders.length > 1 ? [model.root, ...model.folders] : model.folders, 1.7);
  }

  function moveTo(to, time = 520) {
    if (STILL.matches) { Object.assign(view, to); tween = null; }
    else tween = { from: { ...view }, to, start: performance.now(), time };
    wake();
  }

  function zoomAt(factor, x, y) {
    const k = clamp(view.k * factor, minZoom, 6);
    view.x = x - (x - view.x) * (k / view.k);
    view.y = y - (y - view.y) * (k / view.k);
    view.k = k;
    touched = true;
    tween = null;
    setHot(null);
    wake();
  }

  function tick(now) {
    frame = 0;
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
    settle(Math.min(50, now - before || 16));
    before = now;
    draw(now);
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
    const focus = scope.doc || (hot?.kind === "doc" ? hot : null);
    const kin = focus && new Set(focus.near.flatMap((l) => [l.a, l.b]));
    for (const n of all()) {
      let level = 1;
      if (n.kind === "library") level = scope.folder || scope.doc ? 0.4 : 1;
      else {
        const folder = n.kind === "folder" ? n : n.folder;
        if (scope.doc) level = n === scope.doc || n === scope.doc.folder ? 1 : 0.3;
        else if (drop) level = folder === drop ? 1 : 0.45;
        else if (focus) level = n === focus || kin.has(n) || n.kind === "folder" ? 1 : folder === focus.folder ? 0.62 : 0.5;
        else if (scope.folder) level = folder === scope.folder ? 1 : 0.3;
        else if (hot?.kind === "folder") level = folder === hot ? 1 : 0.6;
      }
      near(n, "level", level);
      near(n, "open", n === focus || (n.kind === "library" && hot === n) ? 1 : 0);
      near(n, "lit", n === hot || n === drop || n === focus ? 1 : 0);
      if (n === focus || n.slide.some((v) => v > 0)) {
        for (let i = 0; i < n.parts.length; i++) {
          const on = n === scope.doc ? (hasChapters(n) && i === scope.part ? 1 : i === finger ? 0.3 : 0) : n === hot && i === peeked ? 1 : 0;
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
    const s = grow() * (n.rise ?? 1);
    const step = lift(n) * s;
    const seam = Math.min(2, (n.h / n.parts.length) * 0.3) * s;
    let z = tall(n);
    for (let i = 0; i < n.parts.length; i++) {
      const full = n.parts[i] * n.h * s;
      const th = Math.max(0.4, full - (i < n.parts.length - 1 ? seam : 0));
      z -= full;
      yield { i, z: z + (full - th), th, slide: n.slide?.[i] || 0 };
      z -= step;
    }
  }

  function arc(l, from, colour, alpha, width, grown = 1) {
    const [se, ce] = tilt();
    const [a, b] = from === l.b ? [l.b, l.a] : [l.a, l.b];
    const [za, zb] = [tall(a) + 1, tall(b) + 1];
    const long = Math.hypot(b.x - a.x, b.y - a.y);
    const top = Math.max(za, zb) + 14 + long * 0.3;
    const points = [];
    for (let i = 0; i <= 28; i++) {
      const t = (i / 28) * grown;
      const [x, y] = [a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t];
      const z = (1 - t) * (1 - t) * za + 2 * t * (1 - t) * (2 * top - (za + zb) / 2) + t * t * zb;
      points.push([x * view.k + view.x, (y * se - z * ce) * view.k + view.y, y * ce + z * se, ...colour, alpha]);
    }
    batch.arcs.add(points, width);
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
    const focus = scope.doc || (hot?.kind === "doc" ? hot : null);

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
      const s = foot(n);
      const list = solid ? batch.slabs : batch.ghosts;
      for (const { i, z, th, slide } of slabs(n)) {
        // 被指着或正在读的那一片向右前方抽出来
        const out = slide * s * 0.36;
        list.add(at.x + COS * out, at.y + SIN * out, z, th, s, TURN, slide, n.level, ...colour(i), i === 0 ? 1 : 0);
        if (slide > 0.05 && n.kind === "doc") lamps.push({ at: [at.x + COS * out, at.y + SIN * out, z + th / 2, s * 0.95], power: slide * 0.95 });
      }
    };
    const last = (n) => Math.max(1, n.parts.length - 1);
    for (const n of model.docs) {
      const s = foot(n);
      if (n.rise <= 0 || !seen(n, (s + tall(n)) * k)) continue;
      const state = n.doc.status;
      const h = tall(n) - DISH;
      const base = shade(n.folder.tint, 0.3);
      if (state !== "deleted") batch.shadows.add(n.x, n.y, DISH + 0.06, s, TURN, 5 + h * 0.62, 3.4, (colors.dark ? 0.55 : 0.42) * n.level * n.rise, ...base, 0);
      const grey = mixed(colors.shade, colors.plate, 0.45);
      if (state === "processing") {
        // 处理中：切片轻轻起伏，还没有颜色
        busy = true;
        const beat = STILL.matches ? 0.5 : 0.5 + 0.5 * Math.sin(now / 340 + n.slot);
        // 起伏不能回写交互动画的目标值，否则减少动态效果时也会不停重绘。
        n.pulse = beat * 0.6;
        stack(n, n, (i) => mixed(shade(n.folder.tint, i / last(n)), colors.plate, 0.62 - beat * 0.2), true);
      } else if (state === "failed") stack(n, n, () => grey, true);
      else stack(n, n, (i) => shade(n.folder.tint, n.parts.length > 1 ? i / last(n) : 0.15), state !== "deleted");
      if (n === focus && n.lit > 0.05) lamps.push({ at: [n.x + s * 0.5, n.y + s * 0.7, DISH + 2, s * 1.5], power: n.lit * 0.4 });
    }
    const root = model.root;
    if (root && seen(root, 120 * k)) {
      const s = foot(root);
      batch.floor.add(root.x, root.y, 0, s, TURN, 34 * root.rise, 5, (colors.dark ? 0.6 : 0.42) * root.level, ...shade(0, 0.35), 0);
      // 中心的每一层是一个文件夹，颜色和底盘对应
      stack(root, root, (i) => shade(model.folders[i].tint, 0.12), true);
    }

    // 空中：内容相近的文档
    if (!spread && !scope.doc) {
      const glow = colors.glow;
      if (focus) for (const l of focus.near) {
        const e = clamp(focus.lit * 1.15, 0, 1);
        arc(l, focus, glow, 0.25 * e, 9, e);
        arc(l, focus, glow, e, 1.8 + 1.4 * l.score, e);
        const other = l.a === focus ? l.b : l.a;
        if (e > 0.6) lamps.push({ at: [other.x, other.y, tall(other) + 5, foot(other) * 0.8], power: (e - 0.6) * 1.5 });
      }
      // 图缩得越小，弧线越细越淡，不盖过文档
      const near = clamp(FOOT * k / 16, 0.3, 1);
      for (const l of shown) arc(l, l.a, glow, 0.8 * near * Math.min(l.a.level, l.b.level) ** 2 * (focus || drop ? 0.25 : 1), 1 + 0.8 * near);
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
    const focus = scope.doc || (hot?.kind === "doc" ? hot : null);
    const kin = focus && new Set(focus.near.flatMap((l) => [l.a, l.b]));
    const named = k * GAP >= 27;
    const visible = named ? model.docs.filter((n) => seen(n, 80)).sort((a, b) => b.doc.sections - a.doc.sections) : [];
    const taken = [];
    for (const n of visible) { // 名称不能压住切片
      const [x, y] = toScreen(n, DISH);
      const r = foot(n) * REACH * k * 0.8;
      taken.push([x - r, y - (tall(n) - DISH) * tilt()[1] * k - front(n) * 0.5, x + r, y + front(n) * 0.7]);
    }
    const write = (text, width, x, top, font, color, alpha, must, halo) => {
      const box = [x - width / 2 - 5, top - 1, x + width / 2 + 5, top + 17];
      if (!must && taken.some((b) => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) return false;
      taken.push(box);
      g.globalAlpha = alpha;
      g.font = font;
      g.textAlign = "center";
      if (halo) { g.strokeStyle = halo; g.lineWidth = 4; g.strokeText(text, x, top); }
      g.fillStyle = color;
      g.fillText(text, x, top);
      return true;
    };
    const fonts = { root: `700 15px ${colors.font}`, folder: `650 14px ${colors.font}`, doc: `520 12.5px ${colors.font}`, small: `450 12.5px ${colors.font}`, part: `650 13.5px ${colors.font}` };
    // 文件夹的名牌：名称和数量写在一行，垫一层底色，连线从下面穿过
    const plaque = (n, font, x, top, limit) => {
      const cut = short(n, font, limit);
      const count = `${n.count}`;
      g.font = fonts.small;
      const extra = g.measureText(count).width;
      const all = cut.width + extra + 7;
      const left = x - all / 2;
      if (n.kind === "folder" && n !== hot && n !== scope.folder && taken.some((b) =>
        left - 9 < b[2] && left + all + 9 > b[0] && top - 4 < b[3] && top + 20 > b[1])) return;
      const alpha = 0.25 + 0.75 * n.level;
      g.globalAlpha = 0.88;
      g.fillStyle = colors["scene-fog"];
      g.beginPath(); g.roundRect(left - 9, top - 4, all + 18, 24, 8); g.fill();
      write(cut.text, cut.width, left + cut.width / 2, top, font, colors.ink, alpha, true);
      write(count, extra, left + cut.width + 7 + extra / 2, top + 1.5, fonts.small, colors["ink-2"], alpha, true);
    };
    const reading = !!scope.doc;
    if (model.root && !reading && !scope.folder && seen(model.root, 90)) {
      const [x, y] = toScreen(model.root);
      plaque(model.root, fonts.root, x, y + front(model.root) + 10, 90);
    }
    if (!reading) for (const f of model.folders) {
      if (!seen(f, f.reach * k + 30)) continue;
      const [x, y] = toScreen(f);
      plaque(f, fonts.folder, x, y + f.reach * se * k + 11, clamp(f.reach * k * 1.7, 90, 260));
    }
    const name = (n, must) => {
      if (!seen(n, 80)) return;
      const cut = short(n, fonts.doc, must ? 240 : Math.round(clamp(GAP * 3 * k, 112, 190) / 8) * 8);
      const [x, y] = toScreen(n, DISH);
      const middle = clamp(x, cut.width / 2 + 6, Math.max(size.w - cut.width / 2 - 6, cut.width / 2 + 6));
      write(cut.text, cut.width, middle, y + front(n) + 3, fonts.doc, n.doc.status === "failed" ? colors.bad : colors.ink, 0.15 + 0.85 * n.level, must, colors["scene-plate"]);
    };
    if (reading) {
      chapter(fonts.part);
      return;
    }
    if (focus) name(focus, true);
    if (named) {
      if (kin) for (const n of visible) if (kin.has(n) && n !== focus) name(n);
      for (const n of visible) if (n !== focus && !kin?.has(n) && n.level > 0.45) name(n);
    }
    g.globalAlpha = 1;
  }

  // 超过 24 章时后端省略 ring，图上只画示意层。刷新时目录和切片也可能暂时属于不同版本。
  const hasChapters = (n) => n.chapters && n.parts.length === scope.names.length;

  // 阅读时在抽出的那一片旁边写出章节名
  function chapter(font) {
    const n = scope.doc;
    if (!hasChapters(n)) return;
    const i = finger >= 0 ? finger : scope.part;
    const text = scope.names[i];
    if (!text) return;
    const slab = [...slabs(n)][i];
    const s = foot(n);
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
    if (busy && !STILL.matches) wake();
  }

  /* 操作 */
  // 到一摞切片中轴线的距离，在里面时为负
  function away(n, px, py) {
    const [x, y] = toScreen(n, n.kind === "doc" ? DISH : 0);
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
    const n = scope.doc;
    if (!n || !hasChapters(n)) return -1;
    const s = foot(n);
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
    for (const slab of slabs(n)) {
      const out = slab.slide * s * 0.36;
      const u = (px - x) / view.k - COS * out;
      if (u < left[0] || u > right[0]) continue;
      const v = (py - view.y) / view.k - (n.y + SIN * out) * se;
      if (v >= -front(-u) * se - (slab.z + slab.th) * ce && v <= front(u) * se - slab.z * ce) return slab.i;
    }
    return -1;
  }

  // 文档在屏幕上占的范围，按展开后的高度算，预览要放在它旁边
  const at = (n) => {
    const height = (n.h + Math.min(7, 34 / n.parts.length) * (n.parts.length - 1)) * grow() + DISH;
    const [x, y] = toScreen(n, height / 2);
    return { x, y, r: (height / 2) * tilt()[1] * view.k + front(n), side: foot(n) * (REACH + 0.36) * view.k };
  };

  // quiet：由左侧目录引起的，不弹出预览
  function setHot(n, quiet) {
    if (hot === n) return;
    hot = n;
    peeked = -1;
    marks.style.cursor = n ? "pointer" : "";
    on.hover(n, n?.kind === "doc" && at(n), quiet);
    wake();
  }

  function setFinger(i) {
    if (finger === i) return;
    finger = i;
    marks.style.cursor = i >= 0 ? "pointer" : "";
    wake();
  }

  function activate(n) {
    if (n.kind === "doc") on.open(n.id);
    else on.enter(n.kind === "library" || n === scope.folder ? null : n.id);
  }

  const pointers = new Map();
  let drag = null;
  const where = (e) => { const box = marks.getBoundingClientRect(); return [e.clientX - box.left, e.clientY - box.top]; };
  const under = (p, slack) => {
    const n = hits(...p, slack)[0] || (model.root && away(model.root, ...p) < slack ? model.root : null) || folderAt(...p);
    return n === scope.folder ? null : n; // 已经在这个文件夹里，空白处不再响应
  };
  const events = {
    pointerdown(e) {
      if (e.button) return;
      marks.setPointerCapture(e.pointerId);
      const p = where(e);
      pointers.set(e.pointerId, p);
      tween = null;
      if (pointers.size === 1) drag = { start: p, last: p, moved: false, slack: e.pointerType === "mouse" ? 2 : 12 };
      else if (drag) drag.moved = true;
    },
    pointermove(e) {
      const p = where(e);
      if (!pointers.has(e.pointerId)) {
        if (e.pointerType !== "mouse") return;
        const part = partAt(...p);
        setFinger(part);
        setHot(part >= 0 ? null : under(p, 2));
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
        return;
      }
      if (!drag || now.length > 2) return;
      if (!drag.moved && Math.hypot(p[0] - drag.start[0], p[1] - drag.start[1]) < 5) return;
      if (!drag.moved) { drag.moved = true; setHot(null); on.pan(); marks.style.cursor = "grabbing"; }
      view.x += p[0] - drag.last[0];
      view.y += p[1] - drag.last[1];
      drag.last = p;
      touched = true;
      wake();
    },
    pointerup(e) {
      if (!pointers.delete(e.pointerId)) return;
      const done = drag;
      if (!pointers.size) drag = null;
      else if (done && pointers.size === 1) done.last = pointers.values().next().value;
      if (!done) return;
      if (done.moved) { marks.style.cursor = ""; return; }
      const part = partAt(...done.last);
      if (part >= 0) { on.part(part); return; }
      const found = hits(...done.last, done.slack);
      // 点到好几份挨在一起的文档时，列出名称让用户选，不替他猜
      const tight = GAP * 1.75 * view.k < (done.slack > 4 ? 34 : 15);
      if (tight && found.length > 1) { on.choose(found.slice(0, 8), { x: done.last[0], y: done.last[1], r: 8, side: 8 }); return; }
      const n = under(done.last, done.slack);
      if (n) activate(n); else on.pan();
    },
    pointercancel(e) { pointers.delete(e.pointerId); drag = null; },
    pointerleave(e) { setFinger(-1); if (e.pointerType === "mouse" && !pointers.size) on.leave(e); },
    wheel(e) {
      e.preventDefault();
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? size.h : 1;
      on.pan();
      zoomAt(Math.exp(-clamp(e.deltaY * unit, -240, 240) * (e.ctrlKey ? 0.01 : 0.0022)), ...where(e));
    },
    keydown(e) {
      if (e.altKey || e.metaKey || e.ctrlKey) return;
      const turn = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (turn) {
        const order = (scope.folder ? [scope.folder] : model.folders).flatMap((f) => [...f.docs].sort((a, b) => a.label.localeCompare(b.label, "zh-CN")));
        if (!order.length) return;
        const from = order.indexOf(hot);
        const n = order[from < 0 ? (turn > 0 ? 0 : order.length - 1) : (from + turn + order.length) % order.length];
        const [x, y] = toScreen(n);
        const box = inset();
        if (x < box.left + 20 || x > size.w - box.right - 20 || y < box.top + 20 || y > size.h - box.bottom - 40) { view.x += (size.w + box.left - box.right) / 2 - x; view.y += size.h / 2 - y; touched = true; }
        setHot(n);
      } else if (e.key === "Enter" && hot) activate(hot);
      else if (e.key === "+" || e.key === "=") zoomAt(1.3, size.w / 2, size.h / 2);
      else if (e.key === "-") zoomAt(1 / 1.3, size.w / 2, size.h / 2);
      else return;
      e.preventDefault();
    },
  };
  for (const [name, fn] of Object.entries(events)) marks.addEventListener(name, fn, { passive: false });

  const resize = new ResizeObserver(() => {
    const box = marks.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const dpr = Math.min(2, devicePixelRatio || 1);
    size = { w: box.width, h: box.height };
    for (const canvas of [glass, marks]) {
      canvas.width = Math.round(box.width * dpr);
      canvas.height = Math.round(box.height * dpr);
    }
    if (wide !== size.w >= size.h) { wide = !wide; load(source); touched = false; }
    choose();
    if (scope.doc || !touched) { tween = null; Object.assign(view, target()); }
    draw(performance.now()); // 改变画布大小会清空内容，立即重画以免闪烁
  });
  const themes = new MutationObserver(palette);
  const scheme = matchMedia("(prefers-color-scheme: dark)");

  const api = {
    links(pairs) { source.links = pairs; links(pairs); wake(); },
    load(data) { load(data); if (!touched || scope.doc) moveTo(target()); },
    // 当前浏览的范围：全库、某个文件夹，或正在阅读的文档
    scope(folder, doc) {
      clearTimeout(visitTimer);
      const f = model.byFolder.get(folder) || null;
      const d = model.byId.get(doc) || null;
      const same = f === scope.folder && d === scope.doc;
      const place = (x) => x?.id || "";
      if (!same && !scope.doc) kept.set(place(scope.folder), touched && { ...view });
      const back = !same && !d && (scope.doc || !f) && kept.get(place(f));
      if (d !== scope.doc) Object.assign(scope, { part: -1, names: [] });
      Object.assign(scope, { folder: f, doc: d });
      setHot(null);
      setFinger(-1);
      choose();
      if (!same) { touched = !!back; moveTo(back || target()); }
      wake();
    },
    part(i, names) { Object.assign(scope, { part: i, names }); wake(); }, // 正在读第几章
    peek(i) { peeked = i; wake(); }, // 预览里指着第几章
    point(id) { setHot(id ? model.byId.get(id) || model.byFolder.get(id) || null : null, true); },
    visit(id) { // 移到新上传的文档，不改变浏览范围
      const n = model.byId.get(id);
      if (!n) return;
      const k = Math.max(view.k, 1.3);
      const box = inset();
      touched = true;
      moveTo({ k, x: (size.w + box.left - box.right) / 2 - n.tx * k, y: size.h / 2 - n.ty * tilt()[0] * k }, 650);
      clearTimeout(visitTimer);
      visitTimer = setTimeout(() => { if (model.byId.get(id) === n) setHot(n); }, STILL.matches ? 0 : 670);
    },
    dropAt(x, y) { const f = x === undefined ? null : folderAt(x, y); if (f !== drop) { drop = f; wake(); } return drop && { id: drop.id, name: drop.label }; },
    blur: () => setHot(null),
    zoom(factor) { const box = inset(); zoomAt(factor, (size.w + box.left - box.right) / 2, (size.h + box.top - box.bottom) / 2); },
    fit() { touched = false; moveTo(target()); },
    dispose() {
      clearTimeout(visitTimer);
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
