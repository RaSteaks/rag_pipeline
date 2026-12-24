// 首页网状图的布局、绘制与操作。位置由后端给的固定编号算出，每次打开都一样。

const STILL = matchMedia("(prefers-reduced-motion: reduce)");
const clamp = (v, low, high) => Math.min(high, Math.max(low, v));
const TURN = Math.PI * 2;
const GAP = 27; // 螺旋的疏密，相邻文档约相距 48
const CENTER = 42;
const HUB = 14;

/* 文件夹的占地按档位增长，多一两份文档不会让整张图挪动 */
const room = (n) => (n <= 4 ? 4 : Math.ceil(2 ** (Math.ceil(Math.log2(n) * 2) / 2)));

// 章节长短相差可达上千倍，圆环只示意结构：开平方，并保证每段看得见
function arcs(ring) {
  const roots = ring.map((n) => Math.sqrt(Math.max(1, n)));
  const sum = roots.reduce((a, b) => a + b, 0);
  const parts = roots.map((v) => Math.max(v / sum, 0.35 / ring.length));
  const total = parts.reduce((a, b) => a + b, 0);
  let at = 0;
  return parts.map((v) => [at, at += v / total]);
}

function build(data, wide) {
  const folders = data.folders.map((f) => ({ kind: "folder", id: f.id, label: f.name, count: f.documents, docs: [], r: HUB, tx: 0, ty: 0 }));
  const byFolder = new Map(folders.map((f) => [f.id, f]));
  for (const d of data.documents) {
    const folder = byFolder.get(d.folder_id);
    if (!folder) continue;
    folder.docs.push({
      kind: "doc", id: d.doc_id, label: d.title, doc: d, folder, near: [],
      r: clamp(5.5 + Math.sqrt(d.sections) * 0.55, 6, 10.5), arcs: d.ring.length > 1 ? arcs(d.ring) : null,
    });
  }
  for (const f of folders) {
    let next = Math.max(-1, ...f.docs.map((n) => n.doc.slot ?? -1)) + 1;
    for (const n of f.docs) n.slot = n.doc.slot ?? next++; // 还没分配位置的先放在外圈
    f.reach = f.docs.length ? GAP * Math.sqrt(room(next) + 4) + 18 : 40;
  }
  const single = folders.length === 1;
  const root = { kind: "library", label: "知识库", count: data.total, r: CENTER, tx: 0, ty: 0 };
  if (!single) {
    const total = folders.reduce((sum, f) => sum + f.reach, 0);
    let turn = folders.length === 2 ? (wide ? Math.PI : -Math.PI / 2) : wide ? -Math.PI * 0.8 : -Math.PI / 2;
    folders.forEach((f, i) => {
      if (i) turn += ((folders[i - 1].reach + f.reach) / total) * Math.PI;
      f.turn = turn;
    });
    // 方向固定，沿着方向往外找第一个放得下的距离。图越大显示得越小，间距要相应放宽，才留得出写名称的位置
    const [ax, ay] = wide ? [1.25, 0.85] : [0.85, 1.25];
    const [w, h] = wide ? [1240, 600] : [350, 520];
    let k = 1;
    for (let round = 0; round < 4; round++) {
      const placed = [{ tx: 0, ty: 0, reach: Math.max(CENTER + 8, 36 / k) }];
      for (const f of [...folders].sort((p, q) => q.reach - p.reach)) {
        for (let d = f.reach; ; d += 5) {
          f.tx = Math.cos(f.turn) * d * ax;
          f.ty = Math.sin(f.turn) * d * ay;
          if (placed.every((p) => Math.hypot(f.tx - p.tx, f.ty - p.ty) >= f.reach + p.reach + Math.max(22, 25 / k))) break;
        }
        placed.push(f);
      }
      const span = (axis) => Math.max(...folders.map((f) => f[axis] + f.reach)) - Math.min(...folders.map((f) => f[axis] - f.reach));
      k = Math.min(1, w / span("tx"), h / span("ty"));
    }
  }
  const docs = folders.flatMap((f) => f.docs);
  for (const n of docs) {
    const radius = GAP * Math.sqrt(n.slot + 4);
    n.tx = n.folder.tx + Math.cos(n.slot * 2.399963) * radius;
    n.ty = n.folder.ty + Math.sin(n.slot * 2.399963) * radius;
  }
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

export function createGraph(canvas, first, on, inset) {
  const g = canvas.getContext("2d");
  const start = canvas.getBoundingClientRect();
  let size = { w: start.width || 1, h: start.height || 1 };
  let wide = size.w >= size.h;
  let source = first;
  let model = null;
  const view = { x: 0, y: 0, k: 1 };
  const scope = { folder: null, doc: null, part: -1 };
  let hot = null; // 鼠标或键盘指着的节点
  let drop = null; // 拖入文件时所在的文件夹
  let shown = [];
  let tween = null;
  let spread = null;
  let touched = false; // 用户移动过画面后，不再自动调整视野
  let frame = 0;
  const kept = new Map(); // 用户调整过的视野，退回上一层时还原
  const colors = {};

  const wake = () => { frame ||= requestAnimationFrame(tick); };
  const all = () => [...(model.root ? [model.root] : []), ...model.folders, ...model.docs];
  const toScreen = (n) => [n.x * view.k + view.x, n.y * view.k + view.y];
  // 缩得很小时节点保持看得见，放大时让出位置给名称
  const grow = () => (view.k < 1 ? Math.max(1, Math.min(1.7, 0.42 / view.k)) : 1 / Math.sqrt(view.k));
  const radius = (n) => n.r * grow();

  function palette() {
    const css = getComputedStyle(document.documentElement);
    for (const name of ["ground", "sheet", "ink", "ink-2", "rule", "fill", "pine", "pine-ink", "marker-line", "bad"]) colors[name] = css.getPropertyValue(`--${name}`).trim();
    colors.font = css.getPropertyValue("--sans");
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
      const before = n.kind === "doc" ? old?.byId.get(n.id) : n.kind === "folder" ? old?.byFolder.get(n.id) : old?.root;
      const from = before || (n.kind === "doc" ? n.folder : { x: 0, y: 0 });
      n.fx = old ? from.x ?? n.tx : 0;
      n.fy = old ? from.y ?? n.ty : 0;
      n.x = n.fx; n.y = n.fy;
    }
    scope.folder = model.byFolder.get(scope.folder?.id) || null;
    scope.doc = model.byId.get(scope.doc?.id) || null;
    hot = null;
    links(data.links);
    if (STILL.matches || (!opening && !old)) { for (const n of all()) { n.x = n.tx; n.y = n.ty; } spread = null; }
    else spread = { start: performance.now(), time: opening ? 760 : 420 };
    wake();
  }

  /* 视野 */
  function frameOf(nodes, most) {
    let [x1, y1, x2, y2] = [Infinity, Infinity, -Infinity, -Infinity];
    for (const n of nodes) {
      const pad = n.kind === "folder" ? n.reach : n.r + 8;
      x1 = Math.min(x1, n.tx - pad); x2 = Math.max(x2, n.tx + pad);
      y1 = Math.min(y1, n.ty - pad); y2 = Math.max(y2, n.ty + pad);
    }
    if (!Number.isFinite(x1)) [x1, y1, x2, y2] = [-60, -60, 60, 60];
    const box = inset();
    const w = Math.max(80, size.w - box.left - box.right);
    const h = Math.max(80, size.h - box.top - box.bottom - 26); // 上方留出文件夹名
    const k = clamp(Math.min(w / (x2 - x1), h / (y2 - y1)), 0.05, most);
    return { k, x: box.left + w / 2 - ((x1 + x2) / 2) * k, y: box.top + 26 + h / 2 - ((y1 + y2) / 2) * k };
  }

  function target() {
    if (scope.doc) {
      const n = scope.doc;
      const box = inset();
      const h = Math.max(60, size.h - box.top - box.bottom);
      const k = clamp(h / 105, 1, 2);
      return { k, x: size.w / 2 - n.tx * k, y: box.top + h / 2 - 8 - n.ty * k };
    }
    if (scope.folder) return frameOf([scope.folder], 2.6);
    return frameOf(model.folders.length > 1 ? [model.root, ...model.folders] : model.folders, 1.7);
  }

  function moveTo(to, time = 420) {
    if (STILL.matches) { Object.assign(view, to); tween = null; }
    else tween = { from: { ...view }, to, start: performance.now(), time };
    wake();
  }

  function zoomAt(factor, x, y) {
    const k = clamp(view.k * factor, 0.05, 6);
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
      const t = clamp((now - spread.start) / spread.time, 0, 1);
      const e = 1 - (1 - t) ** 4;
      for (const n of all()) { n.x = n.fx + (n.tx - n.fx) * e; n.y = n.fy + (n.ty - n.fy) * e; }
      if (t === 1) spread = null;
      wake();
    }
    if (tween) {
      const t = clamp((now - tween.start) / tween.time, 0, 1);
      const e = 1 - (1 - t) ** 3;
      for (const key of ["x", "y", "k"]) view[key] = tween.from[key] + (tween.to[key] - tween.from[key]) * e;
      if (t === 1) tween = null;
      wake();
    }
    draw(now);
  }

  /* 绘制 */
  const circle = (x, y, r) => { g.beginPath(); g.arc(x, y, r, 0, TURN); };
  const line = (a, b) => { g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke(); };

  // 相近关系画成弧线，和归属的直线区分开，并绕开中心，免得看起来是从中心连出来的
  function bend({ a, b }) {
    const same = a.folder === b.folder;
    const c = same ? a.folder : { x: 0, y: 0 };
    const long = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    const [ux, uy] = [(b.x - a.x) / long, (b.y - a.y) / long];
    const mx = (a.x + b.x) / 2;
    const my = (a.y + b.y) / 2;
    const off = (my - c.y) * ux - (mx - c.x) * uy; // 中心到连线的距离，带方向
    const along = Math.abs((c.x - mx) * ux + (c.y - my) * uy);
    const clear = along < long / 2 ? (same ? HUB * 1.9 : CENTER * 2.1) : 0;
    const push = Math.max(long * 0.12, 2 * (clear - Math.abs(off))) * (off < 0 ? -1 : 1);
    g.beginPath();
    g.moveTo(a.x, a.y);
    g.quadraticCurveTo(mx - uy * push, my + ux * push, b.x, b.y);
    g.stroke();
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

  function draw(now = 0) {
    const dpr = devicePixelRatio || 1;
    const { k } = view;
    const focus = scope.doc || (hot?.kind === "doc" ? hot : null);
    const lit = focus && new Set([focus, focus.folder, ...focus.near.flatMap((l) => [l.a, l.b])]);
    const level = (n) => {
      if (n.kind === "library") return scope.folder || scope.doc ? 0.35 : 1;
      const folder = n.kind === "folder" ? n : n.folder;
      if (lit) return lit.has(n) ? 1 : scope.doc ? 0.2 : 0.5;
      if (drop) return folder === drop ? 1 : 0.4;
      return scope.folder && folder !== scope.folder ? 0.22 : 1;
    };
    const seen = (n, pad) => {
      const [x, y] = toScreen(n);
      return x + pad > 0 && y + pad > 0 && x - pad < size.w && y - pad < size.h;
    };
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, size.w, size.h);
    g.setTransform(dpr * k, 0, 0, dpr * k, dpr * view.x, dpr * view.y);

    // 归属：中心到文件夹的主干、文件夹的区域、少量文档时的细线
    if (model.root) {
      for (const f of model.folders) {
        g.globalAlpha = scope.folder || scope.doc ? 0.3 : 1;
        g.strokeStyle = colors.rule;
        g.lineWidth = 2 / k;
        line(model.root, f);
      }
    }
    for (const f of model.folders) {
      if (!seen(f, f.reach * k)) continue;
      const open = spread ? clamp((Math.hypot(f.x - f.fx, f.y - f.fy) + 1) / (Math.hypot(f.tx - f.fx, f.ty - f.fy) + 1), 0, 1) : 1;
      const target = f === drop;
      circle(f.x, f.y, f.reach * open);
      g.globalAlpha = 1;
      g.fillStyle = colors.ground;
      g.fill();
      g.globalAlpha = (target || hot === f ? 1 : 0.62) * level(f);
      g.fillStyle = colors.fill;
      g.fill();
      if (target) { g.globalAlpha = 1; g.strokeStyle = colors.pine; g.lineWidth = 3 / k; g.stroke(); }
      if (f.docs.length <= 24) {
        g.globalAlpha = 0.9 * level(f);
        g.strokeStyle = colors.rule;
        g.lineWidth = 1.2 / k;
        for (const n of f.docs) line(f, n);
      }
    }

    g.strokeStyle = colors.pine;
    g.lineCap = "round";
    if (!lit) for (const l of shown) {
      g.globalAlpha = (drop ? 0.15 : 0.45) * Math.min(level(l.a), level(l.b));
      g.lineWidth = 1.5 / k;
      bend(l);
    }
    if (lit) for (const l of focus.near) {
      g.globalAlpha = 0.95;
      g.lineWidth = (1.4 + 1.6 * l.score) / k;
      bend(l);
    }
    g.lineCap = "butt";

    let busy = false;
    const s = grow();
    for (const n of model.docs) {
      const r = n.r * s;
      if (!seen(n, r * k * 2.2)) continue;
      g.globalAlpha = level(n);
      const state = n.doc.status;
      const chosen = scope.doc === n;
      const over = hot === n;
      circle(n.x, n.y, r);
      g.fillStyle = chosen ? colors["marker-line"] : state === "deleted" || state === "processing" ? colors.ground : state === "failed" ? colors.bad : over ? colors.pine : colors.ink;
      g.fill();
      if (chosen) { g.strokeStyle = colors.ink; g.lineWidth = 1.4 / k; g.stroke(); }
      if (state === "deleted") {
        g.strokeStyle = colors["ink-2"]; g.lineWidth = 1.6 / k; g.setLineDash([3.5 / k, 3 / k]); g.stroke(); g.setLineDash([]);
      } else if (state === "processing") {
        busy = true;
        g.strokeStyle = colors.rule; g.lineWidth = 3 / k; g.stroke();
        const at = STILL.matches ? 0 : (now / 900) % 1;
        g.beginPath(); g.arc(n.x, n.y, r, at * TURN, (at + 0.3) * TURN);
        g.strokeStyle = colors.pine; g.stroke();
      } else if (n.arcs && r * k >= 7) {
        const ring = r * 1.5 + 0.8 * s;
        const width = r * 0.3;
        const gap = Math.min(1.7 / k / ring, 0.12 * TURN / n.arcs.length);
        for (const [i, [from, to]] of n.arcs.entries()) {
          const on = chosen && i === scope.part;
          g.beginPath();
          g.arc(n.x, n.y, ring, from * TURN - Math.PI / 2 + gap / 2, to * TURN - Math.PI / 2 - gap / 2);
          g.strokeStyle = on ? colors["marker-line"] : over ? colors.pine : colors["ink-2"];
          g.lineWidth = on ? width * 1.9 : width;
          g.stroke();
        }
      }
    }

    for (const f of model.folders) {
      const back = scope.folder === f && model.root;
      const r = radius(f) * (back ? 1.35 : 1);
      g.globalAlpha = level(f);
      circle(f.x, f.y, r);
      g.fillStyle = colors.pine;
      g.fill();
      if (hot === f) { g.strokeStyle = colors.ink; g.lineWidth = 2 / k; g.stroke(); }
      if (back) { // 进入文件夹后，中心就是返回上一层的按钮
        g.strokeStyle = colors["pine-ink"]; g.lineWidth = r * 0.16; g.lineCap = "round"; g.lineJoin = "round";
        g.beginPath(); g.moveTo(f.x + r * 0.16, f.y - r * 0.36); g.lineTo(f.x - r * 0.2, f.y); g.lineTo(f.x + r * 0.16, f.y + r * 0.36); g.stroke();
        g.lineCap = "butt";
      }
    }
    const root = model.root;
    const inside = root && root.r * k >= 33;
    if (root) {
      const r = Math.max(root.r, 13 / k);
      g.globalAlpha = 1;
      circle(root.x, root.y, r + 5 / k);
      g.fillStyle = colors.ground;
      g.fill();
      g.globalAlpha = level(root);
      g.strokeStyle = colors.pine;
      g.lineWidth = (hot === root ? 3 : 1.6) / k;
      g.stroke();
      circle(root.x, root.y, r);
      g.fillStyle = colors.pine;
      g.fill();
    }

    /* 文字始终是同样大小。放不下的先不显示，放大后再出现 */
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.textAlign = "center";
    g.textBaseline = "top";
    g.lineJoin = "round";
    const taken = [];
    const named = !spread && k * GAP >= 24;
    const visible = named ? model.docs.filter((n) => seen(n, 80)).sort((a, b) => b.doc.sections - a.doc.sections) : [];
    if (named) for (const n of [...model.folders, ...visible]) { // 名称不能压住节点
      const [x, y] = toScreen(n);
      const r = radius(n) * k * 1.1;
      taken.push([x - r, y - r, x + r, y + r]);
    }
    const write = (text, width, x, top, font, color, alpha, must, halo = colors.ground) => {
      const box = [x - width / 2 - 5, top - 1, x + width / 2 + 5, top + 17];
      if (!must && taken.some((b) => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) return false;
      taken.push(box);
      g.globalAlpha = alpha;
      g.font = font;
      if (halo) { g.strokeStyle = halo; g.lineWidth = 4; g.strokeText(text, x, top); }
      g.fillStyle = color;
      g.fillText(text, x, top);
      return true;
    };
    const fonts = { root: `680 15px ${colors.font}`, folder: `650 14px ${colors.font}`, doc: `520 12.5px ${colors.font}`, small: `400 12px ${colors.font}` };
    if (root && !spread && seen(root, 60)) {
      const [x, y] = toScreen(root);
      const count = `${root.count} 份`;
      const top = inside ? y - 17 : y + Math.max(root.r * k, 13) + 9;
      write(root.label, 48, x, top, fonts.root, inside ? colors["pine-ink"] : colors.ink, level(root), true, inside ? null : colors.ground);
      if (inside) write(count, 40, x, top + 19, fonts.small, colors["pine-ink"], level(root), true, null);
    }
    if (!spread) for (const f of model.folders) {
      const [x, y] = toScreen(f);
      if (!seen(f, f.reach * k + 30)) continue;
      const cut = short(f, fonts.folder, clamp(f.reach * k * 2, 90, 260));
      write(cut.text, cut.width, x, y - f.reach * k - 21, fonts.folder, colors.ink, level(f), true);
    }
    const name = (n, must) => {
      if (!seen(n, 80)) return;
      const cut = short(n, fonts.doc, must ? 220 : Math.round(clamp(GAP * 3 * k, 112, 190) / 8) * 8);
      const [x, y] = toScreen(n);
      const middle = clamp(x, cut.width / 2 + 6, Math.max(size.w - cut.width / 2 - 6, cut.width / 2 + 6));
      const r = radius(n) * k * (n.arcs && radius(n) * k >= 7 ? 1.75 : 1);
      const put = (top) => write(cut.text, cut.width, middle, top, fonts.doc, colors.ink, level(n), must);
      if (!put(y + r + 4)) put(y - r - 18); // 下方放不下时试试上方
    };
    if (scope.doc) name(scope.doc, true);
    if (focus && focus !== scope.doc) name(focus, true);
    if (named) {
      if (lit) for (const n of visible) if (lit.has(n) && n !== focus) name(n);
      for (const n of visible) if (n !== focus && !lit?.has(n) && level(n) > 0.3) name(n);
    }
    g.globalAlpha = 1;
    if (busy && !STILL.matches) wake();
  }

  /* 操作 */
  function hits(px, py, slack) {
    const found = [];
    for (const n of model.docs) {
      const [x, y] = toScreen(n);
      const d = Math.hypot(px - x, py - y) - radius(n) * view.k * (n.arcs ? 1.6 : 1);
      if (d < slack) found.push([d, n]);
    }
    return found.sort((a, b) => a[0] - b[0]).map((f) => f[1]);
  }

  function folderAt(px, py) {
    return model.folders.find((f) => {
      const [x, y] = toScreen(f);
      return Math.hypot(px - x, py - y) < f.reach * view.k + 8;
    }) || null;
  }

  function hub(px, py) {
    for (const n of [...(model.root ? [model.root] : []), ...model.folders]) {
      const [x, y] = toScreen(n);
      if (Math.hypot(px - x, py - y) < Math.max(radius(n) * view.k, 13) + 5) return n;
    }
    return null;
  }

  const at = (n) => { const [x, y] = toScreen(n); return { x, y, r: radius(n) * view.k * (n.arcs ? 1.75 : 1) }; };

  function setHot(n) {
    if (hot === n) return;
    hot = n;
    canvas.style.cursor = n ? "pointer" : "";
    on.hover(n, n && at(n));
    wake();
  }

  function activate(n) {
    if (n.kind === "doc") on.open(n.id);
    else if (n.kind === "library" || (n === scope.folder && model.root) || !model.root) on.enter(null);
    else on.enter(n.id);
  }

  const pointers = new Map();
  let drag = null;
  const where = (e) => { const box = canvas.getBoundingClientRect(); return [e.clientX - box.left, e.clientY - box.top]; };
  const under = (p, slack) => hits(...p, slack)[0] || hub(...p) || (scope.folder && folderAt(...p) === scope.folder ? null : folderAt(...p));
  const events = {
    pointerdown(e) {
      if (e.button) return;
      canvas.setPointerCapture(e.pointerId);
      const p = where(e);
      pointers.set(e.pointerId, p);
      tween = null;
      if (pointers.size === 1) drag = { start: p, last: p, moved: false, slack: e.pointerType === "mouse" ? 4 : 14 };
      else if (drag) drag.moved = true;
    },
    pointermove(e) {
      const p = where(e);
      if (!pointers.has(e.pointerId)) { if (e.pointerType === "mouse") setHot(under(p, 4)); return; }
      const before = [...pointers.values()];
      pointers.set(e.pointerId, p);
      const after = [...pointers.values()];
      if (after.length === 2) {
        const mid = (q) => [(q[0][0] + q[1][0]) / 2, (q[0][1] + q[1][1]) / 2];
        const gap = (q) => Math.hypot(q[0][0] - q[1][0], q[0][1] - q[1][1]) || 1;
        const [m0, m1] = [mid(before), mid(after)];
        view.x += m1[0] - m0[0];
        view.y += m1[1] - m0[1];
        zoomAt(gap(after) / gap(before), ...m1);
        return;
      }
      if (!drag || after.length > 2) return;
      if (!drag.moved && Math.hypot(p[0] - drag.start[0], p[1] - drag.start[1]) < 5) return;
      if (!drag.moved) { drag.moved = true; setHot(null); on.pan(); }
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
      if (!done || done.moved) return;
      const found = hits(...done.last, done.slack);
      // 点到好几份挨在一起的文档时，列出名称让用户选，不替他猜
      const tight = GAP * 1.75 * view.k < (done.slack > 4 ? 30 : 13);
      if (tight && found.length > 1) { on.choose(found.slice(0, 8), { x: done.last[0], y: done.last[1], r: 8 }); return; }
      const n = under(done.last, done.slack);
      if (n) activate(n); else on.pan();
    },
    pointercancel(e) { pointers.delete(e.pointerId); drag = null; },
    pointerleave(e) { if (e.pointerType === "mouse" && !pointers.size) on.leave(e); },
    wheel(e) {
      e.preventDefault();
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? size.h : 1;
      on.pan();
      zoomAt(Math.exp(-clamp(e.deltaY * unit, -240, 240) * (e.ctrlKey ? 0.01 : 0.0022)), ...where(e));
    },
    keydown(e) {
      const order = (scope.folder ? [scope.folder] : model.folders).flatMap((f) => [...f.docs].sort((a, b) => a.label.localeCompare(b.label, "zh-CN")));
      const turn = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (turn && order.length) {
        const from = order.indexOf(hot);
        const n = order[from < 0 ? (turn > 0 ? 0 : order.length - 1) : (from + turn + order.length) % order.length];
        const [x, y] = toScreen(n);
        const box = inset();
        if (x < box.left + 20 || x > size.w - box.right - 20 || y < box.top + 20 || y > size.h - box.bottom - 40) { view.x += size.w / 2 - x; view.y += size.h / 2 - y; touched = true; }
        setHot(n);
      } else if (e.key === "Enter" && hot) activate(hot);
      else if (e.key === "+" || e.key === "=") zoomAt(1.3, size.w / 2, size.h / 2);
      else if (e.key === "-") zoomAt(1 / 1.3, size.w / 2, size.h / 2);
      else return;
      e.preventDefault();
    },
  };
  for (const [name, fn] of Object.entries(events)) canvas.addEventListener(name, fn, { passive: false });

  const resize = new ResizeObserver(() => {
    const box = canvas.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const dpr = devicePixelRatio || 1;
    size = { w: box.width, h: box.height };
    canvas.width = Math.round(box.width * dpr);
    canvas.height = Math.round(box.height * dpr);
    if (wide !== size.w >= size.h) { wide = !wide; load(source); touched = false; }
    choose();
    if (scope.doc || !touched) { tween = null; Object.assign(view, target()); }
    draw(performance.now()); // 改变画布大小会清空内容，立即重画以免闪烁
  });
  const themes = new MutationObserver(palette);
  const scheme = matchMedia("(prefers-color-scheme: dark)");

  const api = {
    links(pairs) { links(pairs); wake(); },
    load(data) { load(data); if (!touched || scope.doc) moveTo(target()); },
    // 当前浏览的范围：全库、某个文件夹，或正在阅读的文档
    scope(folder, doc, part = -1) {
      const f = model.byFolder.get(folder) || null;
      const d = model.byId.get(doc) || null;
      const same = f === scope.folder && d === scope.doc;
      const place = (x) => x?.id || "";
      if (!same && !scope.doc) kept.set(place(scope.folder), touched && { ...view });
      const back = !same && !d && (scope.doc || !f) && kept.get(place(f));
      Object.assign(scope, { folder: f, doc: d, part });
      setHot(null);
      choose();
      if (!same) { touched = !!back; moveTo(back || target()); }
      wake();
    },
    part(i) { scope.part = i; wake(); },
    visit(id) { // 移到新上传的文档，不改变浏览范围
      const n = model.byId.get(id);
      if (!n) return;
      const k = Math.max(view.k, 1.3);
      touched = true;
      moveTo({ k, x: size.w / 2 - n.tx * k, y: size.h / 2 - n.ty * k }, 600);
      setTimeout(() => { if (model.byId.get(id) === n) setHot(n); }, STILL.matches ? 0 : 620);
    },
    dropAt(x, y) { const f = x === undefined ? null : folderAt(x, y); if (f !== drop) { drop = f; wake(); } return drop && { id: drop.id, name: drop.label }; },
    blur: () => setHot(null),
    zoom: (factor) => zoomAt(factor, size.w / 2, size.h / 2),
    fit() { touched = false; moveTo(target()); },
    dispose() {
      cancelAnimationFrame(frame);
      frame = -1;
      resize.disconnect();
      themes.disconnect();
      scheme.removeEventListener("change", palette);
    },
  };

  load(first, true);
  palette();
  Object.assign(view, target());
  resize.observe(canvas);
  themes.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  scheme.addEventListener("change", palette);
  return api;
}
