// 玻璃切片的配色和小图形。颜色取自三个页面图标，调到相近的明暗，放在一起时谁也不抢眼。黄色只留给“找到的那一片”。

const TINTS = [
  ["#ff6a4d", "#7d4af2"], // 首页图标：珊瑚到紫
  ["#668bfe", "#9f3ecb"], // 登录页图标：蓝到紫
  ["#fc8f40", "#db305c"], // 管理页图标：橙到红
  ["#ef72aa", "#6f44da"],
  ["#41b2ec", "#5055e6"],
  ["#9c81f7", "#fa6446"], // 晚霞：上面是紫，贴近地面是珊瑚
];
const STEPS = 24;

export const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
const hex = (c) => `#${c.map((v) => Math.round(Math.min(1, Math.max(0, v)) * 255).toString(16).padStart(2, "0")).join("")}`;

/* 在 OKLab 里混色，珊瑚到紫的中段才会是粉而不是灰 */
const linear = (v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
const gamma = (v) => (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055);
function toLab([r, g, b]) {
  [r, g, b] = [linear(r), linear(g), linear(b)];
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}
function fromLab([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s]
    .map((v) => gamma(Math.min(1, Math.max(0, v))));
}
const RAMPS = TINTS.map(([top, bottom]) => {
  const [a, b] = [toLab(rgb(top)), toLab(rgb(bottom))];
  return Array.from({ length: STEPS + 1 }, (_, i) => fromLab(a.map((v, j) => v + (b[j] - v) * (i / STEPS))));
});

// 从上往下第 at（0 到 1）处的颜色
export const shade = (tint, at) => RAMPS[tint][Math.round(Math.min(1, Math.max(0, at)) * STEPS)];
export const css = (tint, at) => hex(shade(tint, at));

/* 每个文件夹固定一种颜色。由编号算出，首页、列表和搜索结果里都一样 */
export function tints(folders) {
  const out = new Map();
  const used = new Set();
  for (const id of folders.map((f) => f.id).sort()) {
    let t = 0;
    for (const c of id) t = (t * 31 + c.charCodeAt(0)) >>> 0;
    t %= TINTS.length;
    if (used.size === TINTS.length) used.clear();
    while (used.has(t)) t = (t + 1) % TINTS.length;
    used.add(t);
    out.set(id, t);
  }
  return out;
}

const SVG = "http://www.w3.org/2000/svg";
const mix = (c, to, by) => c.map((v, i) => v + (to[i] - v) * by);
const WHITE = [1, 1, 1];
const BLACK = [0, 0, 0];
const GOLD = rgb("#ffc845");

/* 小图形用网状图的角度来画，列表里的一摞和图中的一摞朝向相同。
   x 沿宽，y 沿长，原点在纸面中心，z 向上。s 是宽度，mid 是纸面中心在画面上的位置 */
const [COS, SIN, TILT] = [Math.cos(-0.5), Math.sin(-0.5), 0.6];
const lens = (s, mid) => (x, y, z = 0) => [mid[0] + (COS * x - SIN * y) * s, mid[1] + (SIN * x + COS * y) * TILT * s - z];
const xy = (p) => p.map((v) => +v.toFixed(2)).join(" ");

function canvas() {
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", "0 0 28 28");
  svg.setAttribute("class", "pile");
  svg.setAttribute("aria-hidden", "true");
  const draw = (d, attrs) => {
    const el = document.createElementNS(SVG, "path");
    for (const [k, v] of Object.entries({ d, ...attrs })) el.setAttribute(k, v);
    svg.append(el);
  };
  return {
    svg,
    // round 是圆角，可以给一个数，也可以逐个角指定
    face(points, fill, round = 0) {
      const n = points.length;
      draw(`${points.map((p, i) => {
        const r = round[i] ?? round;
        if (!r) return `${i ? "L" : "M"}${xy(p)}`;
        const [a, b] = [points[(i + n - 1) % n], points[(i + 1) % n]].map((q) => mix(p, q, Math.min(0.5, r / Math.hypot(q[0] - p[0], q[1] - p[1]))));
        return `${i ? "L" : "M"}${xy(a)}Q${xy(p)} ${xy(b)}`;
      }).join("")}Z`, { fill: hex(fill) });
    },
    line: (points, stroke, width, opacity = 1) => draw(`M${points.map(xy).join("L")}`, { fill: "none", stroke: hex(stroke), "stroke-width": width, "stroke-opacity": opacity, "stroke-linecap": "round", "stroke-linejoin": "round" }),
  };
}

/* 一片玻璃：两个侧面，加上切掉一角的纸面。z 是底面高度，out 是抽出来多远，print 为真时画出折角和字 */
function slab(g, spot, z, thick, out, c, print) {
  const top = z + thick;
  const at = (x, y, h) => spot(x + out * 0.3, y + out, h); // 往右前方抽
  const page = [[-0.5, -0.65], [0.2, -0.65], [0.5, -0.35], [0.5, 0.65], [-0.5, 0.65]];
  const [left, , , right, front] = page;
  g.face([at(...left, top), at(...right, top), at(...right, z), at(...front, z), at(...left, z)], mix(c, BLACK, 0.04), [1, 1, 0.9, 0.5, 0.9]);
  g.face([at(...left, top), at(...front, top), at(...front, z), at(...left, z)], mix(c, WHITE, 0.16), [1, 0, 0.3, 0.9]);
  g.face(page.map((p) => at(...p, top)), mix(c, WHITE, 0.4), [1.3, 0.3, 0.3, 1.3, 1.3]);
  if (print) {
    const ink = mix(c, WHITE, 0.8);
    g.face([at(0.2, -0.65, top), at(0.5, -0.35, top), at(0.2, -0.35, top)], mix(c, WHITE, 0.72), 0.3);
    for (const [y, end] of [[-0.14, 0.28], [0.1, 0.28], [0.34, 0]]) g.line([at(-0.3, y, top), at(end, y, top)], ink, 0.85, 0.85);
  }
  // 靠近观看者的两条棱受光
  g.line([at(-0.47, -0.55, top), at(-0.47, 0.61, top), at(0.42, 0.61, top)], WHITE, 0.45, 0.55);
}

/* 一摞切片的小图，和网状图里的画法一致。layers 是层数，lit 是抽出并点亮的那一层 */
export function pile(tint, layers = 3, lit = -1) {
  const n = Math.max(1, Math.min(5, layers));
  const g = canvas();
  const [thick, gap] = [[5, 0], [3.8, 0.8], [3.1, 0.75], [2.5, 0.72], [2.05, 0.68]][n - 1];
  const high = n * thick + (n - 1) * gap;
  const at = lens(lit < 0 ? 15.2 : 14, [lit < 0 ? 14 : 12.8, 13.35 + high / 2 - (lit < 0 ? 0 : 0.6)]);
  for (let i = n - 1; i >= 0; i--) {
    slab(g, at, (n - 1 - i) * (thick + gap), thick, i === lit ? 0.32 : 0, i === lit ? GOLD : shade(tint, n === 1 ? 0.05 : i / (n - 1)), !i);
  }
  return g.svg;
}

/* 一本书里的某一章，at（0 到 1）是它在书中的位置，颜色和网状图里那一片相同 */
export function slice(tint, at) {
  const g = canvas();
  slab(g, lens(15.2, [14, 14.9]), 0, 3.2, 0, shade(tint, 0.9 * at), true);
  return g.svg;
}

/* 收在一起的证据：一条是一片，颜色取自来源文件夹，从上到下排好。越高画面越高，宽度不变 */
export function heap(colours) {
  const n = Math.min(9, colours.length);
  const g = canvas();
  const [thick, gap] = [2.5, 0.85];
  const high = n * thick + (n - 1) * gap;
  g.svg.setAttribute("viewBox", `0 ${(-8.4 - high).toFixed(2)} 28 ${(16.8 + high).toFixed(2)}`);
  g.svg.setAttribute("class", "heap-pile");
  const at = lens(15.2, [14, 0]);
  for (let i = n - 1; i >= 0; i--) slab(g, at, (n - 1 - i) * (thick + gap), thick, 0, shade(colours[i], 0.16 + (i % 2) * 0.14), !i);
  return g.svg;
}

/* 书的封面颜色。同一个文件夹里有很多本书时，在这个文件夹的色带上各取一处，便于区分 */
export function cover(tint, item) {
  if (!item || item.whole_folder) return shade(tint, 1);
  let n = 0;
  for (const c of item.book_id) n = (n * 31 + c.charCodeAt(0)) >>> 0;
  return shade(tint, [1, 0.72, 0.42, 0.1][n % 4]);
}

/* 一本书的小图：左边是鼓起的书脊，封面和封底之间夹着各章。不传 item 时用于图例 */
export function book(tint, item) {
  const g = canvas();
  const c = cover(tint, item);
  const at = lens(14.4, [14.3, 17.6]);
  const [high, board, tall] = [8.8, 1.2, 0.695];
  const paper = mix(c, WHITE, 0.86);
  // 封底、各章、封面从下往上
  const front = (z0, z1, fill, x0, x1, y) => g.face([at(x0, y, z1), at(x1, y, z1), at(x1, y, z0), at(x0, y, z0)], fill);
  g.face([at(-0.5, -tall), at(0.545, -tall), at(0.545, tall), at(-0.5, tall)].map((p) => [p[0], p[1] - board]), mix(c, BLACK, 0.25), 0.8);
  front(0, board, mix(c, BLACK, 0.06), -0.5, 0.545, tall);
  const [low, room] = [board + 0.15, high - 2 * board - 0.3];
  for (let i = 0; i < 4; i++) front(low + (room * i) / 4, low + (room * (i + 0.82)) / 4, mix(shade(tint, 0.9 * (1 - i / 3)), WHITE, 0.2), -0.47, 0.5, 0.65);
  front(high - board, high, mix(c, BLACK, 0.06), -0.5, 0.545, tall);
  // 书脊的横截面是半个椭圆
  const arc = Array.from({ length: 9 }, (_, i) => { const a = (i / 8 - 0.5) * Math.PI; return [-0.5 - 0.085 * Math.cos(a), (high / 2) * (1 + Math.sin(a))]; });
  g.face([...arc.map(([x, z]) => at(x, -tall, z)), ...arc.map(([x, z]) => at(x, tall, z)).reverse()], mix(c, WHITE, 0.12));
  g.face([...arc.map(([x, z]) => at(x, tall, z)), at(-0.45, tall, high), at(-0.45, tall, 0)], mix(c, BLACK, 0.2));
  g.face([at(-0.585, -0.34, high * 0.3), at(-0.585, 0.08, high * 0.3), at(-0.57, 0.08, high * 0.72), at(-0.57, -0.34, high * 0.72)], paper);
  g.face([at(-0.5, -tall, high), at(0.545, -tall, high), at(0.545, tall, high), at(-0.5, tall, high)], mix(c, WHITE, 0.26), [0.5, 1, 1, 0.5]);
  g.line([at(-0.39, -tall + 0.03, high), at(-0.39, tall - 0.03, high)], mix(c, BLACK, 0.12), 0.7);
  g.face([at(-0.22, -0.42, high), at(0.38, -0.42, high), at(0.38, 0.04, high), at(-0.22, 0.04, high)], paper, 0.5);
  g.line([at(-0.1, -0.26, high), at(0.26, -0.26, high)], mix(c, WHITE, 0.2), 0.8);
  g.line([at(-0.1, -0.1, high), at(0.1, -0.1, high)], mix(c, WHITE, 0.2), 0.8);
  g.line([at(-0.42, tall - 0.03, high), at(0.5, tall - 0.03, high)], WHITE, 0.45, 0.5);
  return g.svg;
}

/* 由章节数决定画几层 */
export const layers = (sections) => (sections > 60 ? 5 : sections > 20 ? 4 : sections > 7 ? 3 : sections > 2 ? 2 : 1);
