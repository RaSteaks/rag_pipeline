// 玻璃切片的 WebGL 绘制。只管几何、材质和光，不知道文档是什么。
// 坐标：x 向右，y 向观看者，z 向上。正交投影，所以平移和缩放就是屏幕上的平移和缩放。

const FLOATS = 12;
export const PAGE = 1.3; // 切片的长宽比
const CUT = 0.3; // 右上角切掉的大小，和图标一样
const BULGE = "0.075"; // 书脊鼓出的多少
export const SUN = [0.63, 0.777]; // 阳光从左后方照来，影子落向右前方

const SPACE = `
uniform vec2 uSize; uniform vec3 uCam; uniform vec2 uTilt;
vec4 project(vec3 w) {
  vec2 p = vec2(w.x * uCam.z + uCam.x, (w.y * uTilt.x - w.z * uTilt.y) * uCam.z + uCam.y);
  return vec4(p.x / uSize.x * 2. - 1., 1. - p.y / uSize.y * 2., -(w.y * uTilt.y + w.z * uTilt.x) / 30000., 1.);
}`;

const SOLID_VS = `#version 300 es
precision highp float;
layout(location=0) in vec4 aOut; layout(location=1) in vec2 aRing;
layout(location=2) in vec4 iPos; layout(location=3) in vec4 iForm; layout(location=4) in vec4 iTint;
${SPACE}
out vec3 vN; out vec3 vW; out vec3 vL; out float vUp; flat out vec4 vTint; flat out vec2 vState; flat out float vThick;
void main() {
  float s = iForm.x, th = iPos.w, b = min(th * .42, iTint.w > 1.5 ? 1.6 : s * .045);
  float c = cos(aRing.x), up = sin(aRing.x);
  vec2 flat2 = aOut.xy * s - aOut.zw * b * (1. - c);
  float z = aRing.y > .5 ? th - b + b * up : b + b * up;
  vec3 at = vec3(flat2, z), n = vec3(aOut.zw * c, up);
  vState = iForm.zw; vThick = th;
  if (iTint.w > 3.5) {
    // 书脊：高度方向是半个椭圆，朝左鼓出来
    float out1 = step(aOut.x, -.499) * ${BULGE} * s;
    at = vec3(aOut.xy * s - vec2(out1 * c, 0.), th * (.5 + .5 * up));
    n = aOut.z < -.5 ? normalize(vec3(-c * th * .5, 0., up * ${BULGE} * s)) : vec3(aOut.zw, 0.);
  } else if (iTint.w > 2.5) {
    // 封面绕书脊翻开，iForm.z 是翻开的角度
    float hc = cos(iForm.z), hs = sin(iForm.z);
    at.x += .5 * s;
    at = vec3(at.x * hc - at.z * hs - .5 * s, at.y, at.x * hs + at.z * hc);
    n = vec3(n.x * hc - n.z * hs, n.y, n.x * hs + n.z * hc);
  }
  if (iTint.w > 2.5) vState.x = 0.;
  mat2 turn = mat2(cos(iForm.y), sin(iForm.y), -sin(iForm.y), cos(iForm.y));
  vW = vec3(iPos.xy + turn * at.xy, iPos.z + at.z);
  vN = vec3(turn * n.xy, n.z);
  vL = vec3(aOut.xy, iTint.w > 3.5 ? .5 + .5 * up : z / max(th, .001));
  vUp = up; vTint = iTint;
  gl_Position = project(vW);
}`;

const SOLID_FS = `#version 300 es
precision highp float;
uniform vec2 uTilt; uniform float uDark, uAlpha;
uniform vec3 uFog, uPlate, uShade;
uniform vec4 uLamp[8]; uniform float uPower[8]; uniform int uLamps;
in vec3 vN; in vec3 vW; in vec3 vL; in float vUp; flat in vec4 vTint; flat in vec2 vState; flat in float vThick;
out vec4 o;
const vec3 GOLD = vec3(1., .76, .27), GLOW = vec3(1., .6, .4), PALE = vec3(1., .955, .74), WHITE = vec3(1.);
const vec2 SUN = vec2(${SUN.join(",")});
float bar(vec2 p, float y, float x0, float x1) {
  vec2 d = abs(p - vec2((x0 + x1) * .5, y)) - vec2((x1 - x0) * .5 - .028, 0.);
  float r = length(max(d, 0.)) - .028, w = fwidth(p.y) + fwidth(p.x);
  return 1. - smoothstep(-w * .5, w * .5, r);
}
// 圆角矩形，边缘按像素大小柔化
float plate(vec2 p, vec2 mid, vec2 half2, float r) {
  vec2 d = abs(p - mid) - half2 + r;
  float w = fwidth(p.x) + fwidth(p.y);
  return 1. - smoothstep(-w * .5, w * .5, length(max(d, 0.)) + min(max(d.x, d.y), 0.) - r);
}
void main() {
  vec3 N = normalize(vN), V = vec3(0., uTilt.y, uTilt.x), c = vTint.rgb;
  float lift = mix(1., .55, uDark), top = smoothstep(.45, .95, N.z);
  float through = max(dot(N.xy, SUN), 0.), facing = max(-dot(N.xy, SUN), 0.);
  vec3 col;
  if (vTint.w > 2.5) {
    // 封面、封底和书脊：颜色深一些的厚玻璃，书名贴在浅色的签条上
    float sun = .5 + .5 * dot(N, normalize(vec3(-SUN * .7, 1.)));
    vec3 paper = mix(c, WHITE, .84 * lift + .08);
    col = mix(c * mix(vec3(.62), c, .3), c, .25 + .75 * sun);
    if (vTint.w > 3.5) {
      vec2 p = vL.yz;
      float band = plate(p, vec2(-.47, .5), vec2(.012, 9.), 0.) + plate(p, vec2(.47, .5), vec2(.012, 9.), 0.);
      col = mix(col, paper, step(vL.x, -.4995) * (.8 * plate(p, vec2(-.13, .5), vec2(.21, .27), .02) + .6 * band)); // 只印在外侧
    } else {
      float outer = smoothstep(.5, .95, vUp), inner = smoothstep(.5, .95, -vUp);
      vec2 p = vL.xy;
      vec3 face = mix(col, WHITE, .1 * lift * clamp(.6 - p.y * .7 - p.x * .3, 0., 1.));
      face = mix(face, face * .7, .7 * plate(p, vec2(-.405, 0.), vec2(.011, 9.), 0.)); // 书槽
      float label = plate(p, vec2(.06, -.2), vec2(.31, .2), .025);
      float ink = max(max(bar(p, -.27, -.16, .28), bar(p, -.17, -.16, .1)), .0);
      face = mix(face, mix(paper, c, .85 * ink), label);
      face = mix(face, paper, .75 * bar(p, .47, -.05, .17));
      col = mix(mix(col, WHITE, .16 * lift), face, outer);
      col = mix(col, mix(c, WHITE, .62 * lift + .06), inner * plate(p, vec2(.02, 0.), vec2(.485, .66), .03)); // 衬纸
    }
    float shine = pow(max(dot(N, normalize(vec3(-SUN * .45, .9) + V)), 0.), 34.);
    col = mix(col, WHITE, (shine * .4 * (1. - smoothstep(.9, 1., abs(vUp))) + pow(1. - max(dot(N, V), 0.), 4.) * .18) * lift);
  } else if (vTint.w > 1.5) {
    // 文件夹的底盘：接近中性的磨砂玻璃，不和切片抢颜色。光从左后方穿过，颜色聚在右前方的边缘
    float side = dot(vL.xy, SUN), rim = smoothstep(.8, 1., length(vL.xy)) * (.3 + .7 * smoothstep(-.3, 1., side));
    vec3 face = mix(uPlate, c, .03 + .15 * rim + .07 * vState.x);
    face = mix(face, WHITE, .05 * lift * (1. - smoothstep(-1., .5, side)));
    vec3 edge = mix(uPlate, c, min(1., .6 + .4 * vState.x));
    col = mix(edge, face, top);
    col = mix(col, WHITE, .35 * lift * smoothstep(.25, .6, N.z) * (1. - top) * (.4 + facing));
  } else {
    // 切片：背光的一侧颜色最浓，朝上的一面最浅
    vec3 side = mix(c * (.84 + .2 * through), WHITE, (.08 + .3 * facing) * lift);
    side = mix(side, mix(c, WHITE, .42 * lift), smoothstep(.5, 1., vL.z) * .55);
    side = mix(side, c * c * .92, (1. - smoothstep(0., .55, vL.z)) * .28);
    vec3 face = mix(c, WHITE, (.3 + .22 * clamp(.5 - vL.y * .7 - vL.x * .35, 0., 1.)) * lift);
    // 读过的章节，侧面靠上亮一道边。粗细固定，厚的章节也只是一条线
    float down = (1. - vL.z) * vThick, half1 = min(.95, vThick * .24), soft1 = max(fwidth(down), .12);
    float line = 1. - smoothstep(half1 - soft1 * .5, half1 + soft1 * .5, abs(down - min(2.1, vThick * .46)));
    side = mix(side, mix(c, WHITE, .94), step(.2, fract(vTint.w)) * line * mix(.95, .86, uDark));
    vec3 glowFace = mix(GOLD, PALE, exp(-dot(vL.xy, vL.xy) * 5.));
    vec3 glowSide = mix(GOLD * vec3(1., .93, .8), PALE, .25 + .45 * vL.z);
    face = mix(face, glowFace, vState.x);
    side = mix(side, glowSide, vState.x);
    if (vTint.w > .5 || vState.x > .01) {
      // 折角和两行字，和图标一致
      vec2 p = vL.xy;
      float fold = step(.5 - ${CUT}, p.x) * step(p.y, ${CUT} - ${PAGE / 2}) * floor(vTint.w);
      face = mix(face, WHITE, fold * .5 * lift);
      float ink = max(max(bar(p, -.16, -.32, .30), bar(p, .06, -.32, .30)), bar(p, .28, -.32, .04));
      vec3 print = mix(mix(c, WHITE, .86 * lift + .1), vec3(.88, .36, .16), vState.x);
      face = mix(face, print, ink * mix(.62, .9, vState.x) * (1. - fold));
    }
    col = mix(side, face, top);
    float edge = pow(max(dot(N, normalize(vec3(-SUN * .45, .9) + V)), 0.), 26.) * (1. - top * .75);
    col = mix(col, WHITE, edge * .55 * lift + pow(1. - max(dot(N, V), 0.), 4.) * .22 * lift);
  }
  // 发光的切片把周围照暖。灰色照上黄光会发橄榄色，所以底盘和没有颜色的切片改用偏珊瑚的光
  float hue = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
  vec3 beam = mix(GLOW, GOLD, vTint.w > 1.5 && vTint.w < 2.5 ? 0. : smoothstep(.1, .4, hue));
  for (int i = 0; i < uLamps; i++) {
    vec3 d = uLamp[i].xyz - vW;
    float a = exp(-dot(d, d) / (uLamp[i].w * uLamp[i].w)) * uPower[i];
    float wrap = .55 + .45 * max(dot(N, normalize(d + vec3(0., 0., .01))), 0.);
    float hold = vTint.w > 1.5 ? .5 : .85 * (1. - vState.x);
    // 叠加而不是混合，黄光照在蓝色上才不会发绿
    col = 1. - (1. - col) * (1. - beam * a * wrap * hold);
    col = mix(col, mix(beam, PALE, a), a * wrap * hold * .3);
  }
  col = mix(uFog, col, vState.y);
  o = vec4(col * uAlpha, uAlpha);
}`;

const SHADOW_VS = `#version 300 es
precision highp float;
layout(location=0) in vec4 aOut;
layout(location=2) in vec4 iPos; layout(location=3) in vec4 iForm; layout(location=4) in vec4 iTint;
${SPACE}
out vec2 vP; flat out vec4 vForm; flat out vec4 vTint; flat out float vS;
void main() {
  float far = iPos.w * (iTint.w > .5 ? 1. : .85) + iForm.y + iForm.z * 2.;
  vP = aOut.xy * far; vForm = iForm; vTint = iTint; vS = iPos.w;
  gl_Position = project(vec3(iPos.xy + vP, iPos.z));
}`;

const SHADOW_FS = `#version 300 es
precision highp float;
in vec2 vP; flat in vec4 vForm; flat in vec4 vTint; flat in float vS;
uniform vec3 uShade; out vec4 o;
void main() {
  vec2 S = vec2(${SUN.join(",")}) * max(vForm.y, .01);
  float t = clamp(dot(vP, S) / dot(S, S), 0., 1.);
  vec2 q = vP - S * t; float d;
  if (vTint.w > .5) d = length(q) - vS;
  else {
    float c = cos(vForm.x), n = sin(vForm.x);
    vec2 b = abs(vec2(c * q.x + n * q.y, -n * q.x + c * q.y)) - vec2(.42, ${(PAGE / 2 - 0.08).toFixed(3)}) * vS;
    d = length(max(b, 0.)) + min(max(b.x, b.y), 0.) - .08 * vS;
  }
  float blur = vForm.z * mix(.35, 1., t);
  float a = (1. - smoothstep(-blur, blur, d)) * mix(1., .12, t) * vForm.w;
  o = vec4(mix(uShade, vTint.rgb, .45 + .4 * t) * a, a);
}`;

const LINE_VS = `#version 300 es
precision highp float;
layout(location=0) in vec4 aAt; layout(location=1) in vec4 aTint;
uniform vec2 uSize; out float vEdge; out vec4 vTint;
void main() {
  vEdge = aAt.w; vTint = aTint;
  gl_Position = vec4(aAt.x / uSize.x * 2. - 1., 1. - aAt.y / uSize.y * 2., -aAt.z / 30000., 1.);
}`;
const LINE_FS = `#version 300 es
precision highp float;
in float vEdge; in vec4 vTint; out vec4 o;
void main() {
  float a = vTint.a * (1. - smoothstep(1. - fwidth(vEdge) * 1.4, 1., abs(vEdge)));
  o = vec4(vTint.rgb * a, a);
}`;

/* 多边形的每个角按给定半径倒圆，返回带法线的外轮廓 */
function rounded(corners, steps) {
  const out = [];
  corners.forEach(([x, y, r], i) => {
    const [px, py] = corners.at(i - 1);
    const [nx, ny] = corners[(i + 1) % corners.length];
    const unit = (a, b) => { const l = Math.hypot(a, b); return [a / l, b / l]; };
    const [ax, ay] = unit(px - x, py - y);
    const [bx, by] = unit(nx - x, ny - y);
    const half = Math.acos(ax * bx + ay * by) / 2;
    const [mx, my] = unit(ax + bx, ay + by);
    const [cx, cy] = [x + (mx * r) / Math.sin(half), y + (my * r) / Math.sin(half)];
    const t = r / Math.tan(half); // 切点到角的距离
    const start = Math.atan2(y + ay * t - cy, x + ax * t - cx);
    let sweep = Math.atan2(y + by * t - cy, x + bx * t - cx) - start;
    while (sweep > Math.PI) sweep -= Math.PI * 2;
    while (sweep < -Math.PI) sweep += Math.PI * 2;
    for (let s = 0; s <= steps; s++) {
      const a = start + (sweep * s) / steps;
      out.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r, Math.cos(a), Math.sin(a)]);
    }
  });
  return out;
}

const bevelled = (n, side = 1) => Array.from({ length: n }, (_, i) => [((i + 1) / n) * (Math.PI / 2) * side, side > 0 ? 1 : 0]);
/* 沿轮廓立起侧面，上沿带倒角，顶面用扇形封住。底面一般看不到，只有会翻过来的封面才画（under）。书脊两头都不封 */
function solid(outline, bevel, { under = false, caps = true } = {}) {
  const rings = [...(under ? bevelled(bevel, -1).reverse() : [[-0.7, 0]]), [0, 0], [0, 1], ...bevelled(bevel)];
  const verts = [];
  const faces = [];
  for (const [angle, top] of rings) for (const p of outline) verts.push(...p, angle, top);
  const n = outline.length;
  for (let r = 0; r < rings.length - 1; r++) {
    for (let i = 0; i < n; i++) {
      const [a, b] = [r * n + i, r * n + ((i + 1) % n)];
      faces.push(a, b, a + n, b, b + n, a + n);
    }
  }
  if (!caps) return { verts: new Float32Array(verts), faces: new Uint16Array(faces) };
  const centre = verts.length / 6;
  verts.push(0, 0, 0, 0, Math.PI / 2, 1);
  const last = (rings.length - 1) * n;
  for (let i = 0; i < n; i++) faces.push(last + i, last + ((i + 1) % n), centre);
  if (under) {
    verts.push(0, 0, 0, 0, -Math.PI / 2, 0);
    for (let i = 0; i < n; i++) faces.push(i, (i + 1) % n, centre + 1);
  }
  return { verts: new Float32Array(verts), faces: new Uint16Array(faces) };
}

const page = (r) => [[-0.5, -PAGE / 2, r], [0.5 - CUT, -PAGE / 2, 0.02], [0.5, CUT - PAGE / 2, 0.02], [0.5, PAGE / 2, r], [-0.5, PAGE / 2, r]];
const ring = (n) => Array.from({ length: n }, (_, i) => { const a = (i / n) * Math.PI * 2; return [Math.cos(a), Math.sin(a), Math.cos(a), Math.sin(a)]; });
const TALL = PAGE / 2 + 0.045; // 封面比书页大一圈
const board = [[-0.5, -TALL, 0.03], [0.545, -TALL, 0.05], [0.545, TALL, 0.05], [-0.5, TALL, 0.03]];
const spine = [[-0.5, -TALL, -1, 0], [-0.5, TALL, -1, 0], [-0.5, TALL, 0, 1], [-0.45, TALL, 0, 1], [-0.45, TALL, 1, 0], [-0.45, -TALL, 1, 0], [-0.45, -TALL, 0, -1], [-0.5, -TALL, 0, -1]];
const SHAPES = {
  page: () => solid(rounded(page(0.1), 5), 3),
  far: () => solid(rounded(page(0.08), 1), 1), // 缩得很小时用的简化模型
  disc: () => solid(ring(112), 3),
  board: () => solid(rounded(board, 4), 2, { under: true }),
  spine: () => solid(spine, 9, { under: true, caps: false }),
  quad: () => ({ verts: new Float32Array([-1, -1, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, -1, 1, 0, 0, 0, 0]), faces: new Uint16Array([0, 1, 2, 0, 2, 3]) }),
};

/* 每帧重填的实例数据 */
export class Pile {
  constructor() { this.data = new Float32Array(FLOATS * 256); this.count = 0; }
  clear() { this.count = 0; }
  add(...values) {
    const at = this.count * FLOATS;
    if (at + FLOATS > this.data.length) { const bigger = new Float32Array(this.data.length * 2); bigger.set(this.data); this.data = bigger; }
    this.data.set(values, at);
    this.count += 1;
  }
}

/* 屏幕上的线带。点带深度，被前面的切片挡住的部分不画 */
export class Lines {
  constructor() { this.data = []; }
  clear() { this.data.length = 0; }
  // points: [x, y, 深度, r, g, b, a]
  add(points, width) {
    const half = width / 2 + 0.7;
    const row = (i, side) => {
      const [p, q, at] = [points[Math.max(0, i - 1)], points[Math.min(points.length - 1, i + 1)], points[i]];
      const l = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1;
      this.data.push(at[0] - ((q[1] - p[1]) / l) * half * side, at[1] + ((q[0] - p[0]) / l) * half * side, at[2], side, at[3], at[4], at[5], at[6]);
    };
    for (let i = 0; i < points.length - 1; i++) { row(i, -1); row(i, 1); row(i + 1, -1); row(i, 1); row(i + 1, 1); row(i + 1, -1); }
  }
}

export function createScene(canvas, restored) {
  const gl = canvas.getContext("webgl2", { alpha: true, antialias: true, premultipliedAlpha: true });
  if (!gl) return null;
  let programs, meshes, stream, strip;

  function program(vs, fs) {
    const p = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, source);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(p));
    const at = {};
    for (let i = 0; i < (gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) || 0); i++) {
      const name = gl.getActiveUniform(p, i).name.replace("[0]", "");
      at[name] = gl.getUniformLocation(p, name);
    }
    return { p, at };
  }

  function setup() {
    programs = { solid: program(SOLID_VS, SOLID_FS), shadow: program(SHADOW_VS, SHADOW_FS), line: program(LINE_VS, LINE_FS) };
    stream = gl.createBuffer();
    meshes = {};
    for (const [name, make] of Object.entries(SHAPES)) {
      const { verts, faces } = make();
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 24, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 24, 16);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, stream);
      for (let i = 0; i < 3; i++) {
        gl.enableVertexAttribArray(2 + i);
        gl.vertexAttribPointer(2 + i, 4, gl.FLOAT, false, FLOATS * 4, i * 16);
        gl.vertexAttribDivisor(2 + i, 1);
      }
      meshes[name] = { vao, size: faces.length };
    }
    strip = { vao: gl.createVertexArray(), buffer: gl.createBuffer() };
    gl.bindVertexArray(strip.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, strip.buffer);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 32, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 16);
    gl.bindVertexArray(null);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthFunc(gl.LEQUAL);
  }
  // Some drivers create the context but fail to compile the programs. Use the list fallback there too.
  try {
    setup();
  } catch (error) {
    console.warn("网状图初始化失败", error);
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return null;
  }
  const lost = (e) => e.preventDefault();
  const back = () => { setup(); restored(); };
  canvas.addEventListener("webglcontextlost", lost);
  canvas.addEventListener("webglcontextrestored", back);

  return {
    // look: 尺寸、镜头、主题色和灯；其余是这一帧要画的东西
    render(look, { tracks, floor, plates, shadows, slabs, boards, spines, ghosts, arcs, near }) {
      if (gl.isContextLost()) return;
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.depthMask(true);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const use = ({ p, at }) => {
        gl.useProgram(p);
        gl.uniform2f(at.uSize, look.w, look.h);
        if (at.uCam) gl.uniform3f(at.uCam, look.x, look.y, look.k);
        if (at.uTilt) gl.uniform2f(at.uTilt, look.se, look.ce);
        if (at.uShade) gl.uniform3fv(at.uShade, look.shade);
        return at;
      };
      const fill = (mesh, pile) => {
        if (!pile.count) return;
        gl.bindVertexArray(mesh.vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, stream);
        gl.bufferData(gl.ARRAY_BUFFER, pile.data.subarray(0, pile.count * FLOATS), gl.DYNAMIC_DRAW);
        gl.drawElementsInstanced(gl.TRIANGLES, mesh.size, gl.UNSIGNED_SHORT, 0, pile.count);
      };
      const lines = (set) => {
        if (!set.data.length) return;
        use(programs.line);
        gl.bindVertexArray(strip.vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, strip.buffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(set.data), gl.DYNAMIC_DRAW);
        gl.drawArrays(gl.TRIANGLES, 0, set.data.length / 8);
      };
      const solidUp = (alpha) => {
        const at = use(programs.solid);
        gl.uniform1f(at.uDark, look.dark ? 1 : 0);
        gl.uniform1f(at.uAlpha, alpha);
        gl.uniform3fv(at.uFog, look.fog);
        gl.uniform3fv(at.uPlate, look.plate);
        const lamps = look.lamps.slice(0, 8);
        gl.uniform1i(at.uLamps, lamps.length);
        if (lamps.length) {
          gl.uniform4fv(at.uLamp, lamps.flatMap((l) => l.at));
          gl.uniform1fv(at.uPower, lamps.map((l) => l.power));
        }
      };
      gl.disable(gl.DEPTH_TEST);
      use(programs.shadow); fill(meshes.quad, floor);
      lines(tracks);
      gl.enable(gl.DEPTH_TEST);
      solidUp(1); fill(meshes.disc, plates);
      gl.depthMask(false);
      use(programs.shadow); fill(meshes.quad, shadows);
      gl.depthMask(true);
      solidUp(1); fill(near ? meshes.page : meshes.far, slabs);
      fill(meshes.board, boards); fill(meshes.spine, spines);
      if (ghosts.count) { solidUp(0.34); fill(near ? meshes.page : meshes.far, ghosts); }
      gl.depthMask(false);
      lines(arcs);
      gl.bindVertexArray(null);
    },
    dispose() {
      canvas.removeEventListener("webglcontextlost", lost);
      canvas.removeEventListener("webglcontextrestored", back);
      gl.getExtension("WEBGL_lose_context")?.loseContext();
    },
  };
}
