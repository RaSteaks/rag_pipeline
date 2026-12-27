// 读过哪些章节，哪些新文档还没看过。只记在这个浏览器里，访客和管理员分开存。

import { personal, store } from "./prefs.js";
import { chapters } from "./read.js";

/* ---------- 读过的章节 ---------- */

/* 每份文档一条：{ n: 共几章, c: [第几章], s: [章节编号], t: 时间 } */
export const progress = () => store(personal("kb.read")) || {};
export function setProgress(records) {
  store(personal("kb.read"), records);
  dispatchEvent(new Event("progress"));
}

function record(doc, tree, section) {
  const tops = chapters(tree);
  let top = tree.nodes.get(section);
  while (top && !tops.includes(top)) top = tree.nodes.get(top.parent_id);
  const records = progress();
  const had = records[doc];
  // 章数变了说明文档更新过，原来的第几章已经对不上
  const next = had?.n === tops.length ? had : { n: tops.length, c: [], s: [] };
  const at = tops.indexOf(top);
  if (at >= 0 && !next.c.includes(at)) next.c.push(at);
  if (!next.s.includes(section)) next.s.push(section);
  delete records[doc];
  records[doc] = { ...next, s: next.s.slice(-600), t: Math.floor(Date.now() / 1000) }; // 最近读的排在最后
  const ids = Object.keys(records);
  for (const old of ids.slice(0, Math.max(0, ids.length - 600))) delete records[old];
  setProgress(records);
}

/* 停留够久，或者翻到末尾又停了一会儿才算读过，匆匆点开的不算。el 是这一节的正文，返回的函数用来停止 */
export function dwell(doc, tree, section, el) {
  const need = Math.min(15, Math.max(4, section.blocks.reduce((n, b) => n + b.markdown.length, 0) / 45));
  const end = el.querySelector(".turn");
  let [spent, ended] = [0, false];
  const watch = end && new IntersectionObserver(([e]) => { ended ||= e.isIntersecting; });
  if (end) watch.observe(end);
  const stop = () => { clearInterval(timer); watch?.disconnect(); };
  const timer = setInterval(() => {
    if (!el.isConnected) { stop(); return; }
    if (document.visibilityState !== "visible") return;
    spent += 1;
    if (spent < need && !(ended && spent >= 3)) return;
    stop();
    record(doc.doc_id, tree, section.section_id);
  }, 1000);
  return stop;
}

/* ---------- 新增的文档 ---------- */

const midnight = () => new Date().setHours(0, 0, 0, 0) / 1000;
function seen() {
  const key = personal("kb.seen");
  const saved = store(key);
  if (saved) return saved;
  const first = { since: midnight(), ids: [] }; // 第一次打开时，早就在库里的不算新的
  store(key, first);
  return first;
}
/* nodes 是 [{ id, added }]。返回今天新增的份数，和值得看一眼的几份，新的在前 */
export function newcomers(nodes) {
  const { since, ids } = seen();
  const old = new Set(ids);
  const from = Math.max(since, Date.now() / 1000 - 7 * 86400);
  const today = nodes.filter((n) => n.added >= midnight());
  const fresh = nodes.filter((n) => n.added >= from && !old.has(n.id));
  const list = [...new Set([...today, ...fresh])].sort((a, b) => b.added - a.added).slice(0, 12);
  return { today: today.length, fresh, list };
}
export function see(id) {
  const saved = seen();
  if (saved.ids.includes(id)) return false;
  saved.ids = [...saved.ids, id].slice(-2000);
  store(personal("kb.seen"), saved);
  return true;
}
