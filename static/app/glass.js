// 玻璃切片的配色和小图形。颜色取自三个页面图标，黄色只留给“找到的那一片”。

const TINTS = [
  ["#ff6a4d", "#7d4af2"], // 首页图标：珊瑚到紫
  ["#4f6bff", "#b64be0"], // 登录页图标：蓝到紫
  ["#ff9d42", "#ee3a68"], // 管理页图标：橙到红
  ["#f2569b", "#6b3fd8"],
  ["#2fa8ee", "#4d50e6"],
  ["#a65cf2", "#e4477c"],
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
function shape(points, fill) {
  const el = document.createElementNS(SVG, "polygon");
  el.setAttribute("points", points.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" "));
  el.setAttribute("fill", fill);
  return el;
}
const mix = (c, to, by) => c.map((v, i) => v + (to[i] - v) * by);
const WHITE = [1, 1, 1];

const GOLD = rgb("#ffc845");

/* 一摞切片的小图，和网状图里的画法一致。layers 是层数，lit 是抽出并点亮的那一层 */
export function pile(tint, layers = 3, lit = -1) {
  const n = Math.max(1, Math.min(5, layers));
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", "0 0 28 28");
  svg.setAttribute("class", "pile");
  svg.setAttribute("aria-hidden", "true");
  const [thick, step] = [[7, 0], [4.4, 6], [3, 4.4], [2.3, 3.5], [1.8, 2.8]][n - 1];
  const base = 14 + ((n - 1) * step + thick) / 2 - 0.5;
  for (let i = n - 1; i >= 0; i--) {
    const c = i === lit ? GOLD : shade(tint, n === 1 ? 0.15 : i / (n - 1));
    const y = base - (n - 1 - i) * step + (i === lit ? 1.6 : 0);
    const out = i === lit ? 3 : 0;
    const [left, front, right, back] = [[3 + out, y - 1], [13 + out, y + 5], [25 + out, y - 1.5], [15 + out, y - 7.5]];
    const up = ([x, v]) => [x, v - thick];
    svg.append(
      shape([left, front, up(front), up(left)], hex(mix(c, WHITE, 0.16))),
      shape([front, right, up(right), up(front)], hex(c)),
      shape([up(left), up(front), up(right), up([21 + out, y - 4.5]), up([17.5 + out, y - 6.2]), up(back)], hex(mix(c, WHITE, 0.45))));
  }
  return svg;
}

/* 由章节数决定画几层 */
export const layers = (sections) => (sections > 60 ? 5 : sections > 20 ? 4 : sections > 7 ? 3 : sections > 2 ? 2 : 1);
