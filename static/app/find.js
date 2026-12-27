// 在首页上找东西：边输入边对标题；按回车后，搜索结果留在左侧，命中的切片在网状图里亮起来。

import { api, query } from "./api.js";
import { h, put, icon, num, pages, purgeText, toast } from "./dom.js";
import { hitRanking, intents, snippet } from "./browse.js";
import { buildTree, chapters } from "./read.js";
import { book as bookIcon, layers, pile } from "./glass.js";
import { heading } from "./markdown.js";
import { personal } from "./prefs.js";
import { flat } from "./quote.js";
import { collectHit, keepButton } from "./tray.js";

/* ---------- 标题匹配。不发请求，在已经拿到的标题里找 ---------- */

// 大小写、空格和连字符不影响匹配，输入 bt2020 能找到 ITU-R_BT.2020-2。at 记下每个字符在原标题里的位置
const LOOSE = /[\s\-_.·,，、。:：/\\()（）“”"'《》]/;
function fold(text) {
  let s = "";
  const at = [];
  let i = 0;
  for (const c of text) {
    if (!LOOSE.test(c)) {
      const plain = c.normalize("NFKC").toLowerCase();
      s += plain;
      for (let k = 0; k < plain.length; k++) at.push(i);
    }
    i += c.length;
  }
  return { s, at };
}

/* 可以按标题找的东西：文档、书，还有书里的每一章。node 是它在图上的编号 */
export const titlesOf = (data) => [
  ...data.documents.map((doc) => ({ node: doc.doc_id, title: doc.title, doc })),
  ...data.books.flatMap((book) => [
    { node: book.book_id, title: book.title, book },
    ...book.pages.filter((p) => p.doc_id).map((page) => ({ node: book.book_id, title: page.title, book, page })),
  ]),
].map((entry) => ({ ...entry, plain: fold(entry.title) }));

/* 输入的每一段都要出现。开头就对上的排前面，其次是单词开头，标题短的优先 */
export function matchTitles(entries, text) {
  const words = text.trim().split(/\s+/).map((w) => fold(w).s).filter(Boolean);
  if (!words.length) return [];
  const out = [];
  for (const entry of entries) {
    const { s, at } = entry.plain;
    const spans = [];
    let score = 0;
    for (const w of words) {
      const i = s.indexOf(w);
      if (i < 0) { score = 0; break; }
      score += i === 0 ? 3 : LOOSE.test(entry.title[at[i] - 1] || "") ? 2 : 1;
      spans.push([at[i], at[i + w.length - 1] + 1]);
    }
    if (score) out.push({ ...entry, spans, score: score / words.length - entry.title.length / 400 - (entry.page ? 0.3 : 0) });
  }
  return out.sort((a, b) => b.score - a.score);
}

/* 全文没找到时退一步：沾边的标题也算，对上的越多越靠前。连续的汉字按两字一组 */
function nearTitles(entries, text) {
  const words = [...new Set((text.match(/[A-Za-z0-9]+(?:[.\-_][A-Za-z0-9]+)*|[\u3400-\u9fff]{2,}/g) || [])
    .flatMap((w) => (/[\u3400-\u9fff]/.test(w) ? Array.from({ length: w.length - 1 }, (_, i) => w.slice(i, i + 2)) : fold(w).s)))].filter((w) => w.length > 1);
  return entries.map((entry) => {
    const { s, at } = entry.plain;
    const spans = words.map((w) => [s.indexOf(w), w.length]).filter(([i]) => i >= 0).map(([i, n]) => [at[i], at[i + n - 1] + 1]);
    return { ...entry, spans, score: spans.length - entry.title.length / 400 - (entry.page ? 0.3 : 0) };
  }).filter((e) => e.spans.length).sort((a, b) => b.score - a.score);
}

// 标出标题里对上的部分，挨着的并成一段
export function strong(title, spans) {
  const runs = [];
  for (const [a, b] of [...spans].sort((x, y) => x[0] - y[0])) {
    if (runs.length && a <= runs.at(-1)[1]) runs.at(-1)[1] = Math.max(runs.at(-1)[1], b);
    else runs.push([a, b]);
  }
  let from = 0;
  const out = runs.map(([a, b]) => { const part = [title.slice(from, a), h("b", {}, title.slice(a, b))]; from = b; return part; });
  return [out, title.slice(from)];
}

/* ---------- 全文搜索 ---------- */

/* 命中的词。接口已经在摘要里标出来了，收集起来给正文用，不在前端另外切词 */
const wordsOf = (items) => [...new Set(items.flatMap((item) => {
  const chars = Array.from(item.snippet || "");
  return (item.highlights || []).map(([a, b]) => chars.slice(a, b).join("").trim().toLowerCase());
}))].filter((w) => w.length > 1).sort((a, b) => b.length - a.length);

/* 首页和单独的结果页共用。结果记在会话里，阅读页据此标出命中的词和同一份文档里的其他命中 */
/* within 是一组编号，只留这几份里的命中（圈选用） */
export async function search(q, { folder, ranking, signal, within } = {}) {
  const data = await api("/search", { method: "POST", body: { query: q, top_k: within ? 50 : 20, folder_id: folder || undefined, debug: Boolean(ranking) }, signal });
  if (within) {
    const kept = data.items.map((item, i) => [item, data.diagnostics?.ranking[i]]).filter(([item]) => within.has(item.book?.book_id || item.doc_id));
    data.items = kept.map(([item]) => item);
    if (data.diagnostics) data.diagnostics.ranking = kept.map(([, rank]) => rank);
  }
  data.words = wordsOf(data.items);
  dispatchEvent(new CustomEvent("searched", { detail: [...new Set(data.items.map((i) => i.book?.book_id || i.doc_id))] }));
  try {
    sessionStorage.setItem(personal("kb.hits"), JSON.stringify({ q, folder: folder || "", ranking, words: data.words, items: data.items.map((i) => [i.doc_id, i.section_id, i.chunk_id]) }));
  } catch { /* 隐私模式下存不了，搜索照常 */ }
  return data;
}

/* 按图上的节点归组，次序跟着各自最靠前的那一处。同一节里的几处命中只留第一处 */
function groupHits(items) {
  const groups = new Map();
  items.forEach((item, rank) => {
    const id = item.book?.book_id || item.doc_id;
    const group = groups.get(id) || { id, hits: [] };
    if (!group.hits.some((hit) => hit.doc_id === item.doc_id && hit.section_id === item.section_id)) group.hits.push({ ...item, rank });
    groups.set(id, group);
  });
  return [...groups.values()];
}

/* 章节在图上是第几层。只画示意层的文档按先后位置取个大概 */
function layerOf(outline, section, count) {
  if (count < 2) return 0;
  const tree = buildTree(outline);
  const node = tree.nodes.get(section);
  if (!node) return -1;
  const tops = chapters(tree);
  if (tops.length !== count) return Math.min(count - 1, Math.floor((node.index / tree.nodes.size) * count));
  let top = node;
  while (top && !tops.includes(top)) top = tree.nodes.get(top.parent_id);
  return Math.max(0, tops.indexOf(top)); // 正文在第一章之前时算第一层
}

/* ---------- 首页左侧的结果 ---------- */

/* host 提供首页上的东西：graph、index（左侧列表）、title、where、data()、colour()、folder()（正在看的文件夹）、
   几种地址（url 带着搜索词，docUrl 和 bookUrl 不带，clearUrl 清除搜索，wideUrl 搜全部文件夹）、
   outline(文档) 和 describe()（重画左侧） */
export function createFinder(host) {
  let entries = null;
  let drawn = {}; // 左侧现在画的是哪次搜索的哪个阶段。没变就不重画，关掉正文回来时还停在原处
  let typed = ""; // 正在输入、还没按回车的字
  let run = { key: "" }; // 当前这次搜索：{ key, state, data, groups }
  let abort = null;

  const glyph = (group) => {
    const book = host.data().books.find((b) => b.book_id === group.id);
    const doc = host.data().documents.find((d) => d.doc_id === group.id);
    const tint = host.colour().get((book?.folder.id || doc?.folder_id) ?? group.hits?.[0].folder.id) ?? 0;
    return book || group.hits?.[0].book ? bookIcon(tint, book) : pile(tint, Math.max(3, doc ? layers(doc.sections) : 3), group.hits ? 1 : -1);
  };

  // 在某个文件夹里时只对这个文件夹里的标题
  const titles = () => {
    entries ||= titlesOf(host.data());
    const folder = host.folder();
    return folder ? entries.filter((e) => (e.book ? e.book.folder.id : e.doc.folder_id) === folder.id) : entries;
  };
  // 不同文件夹里常有同名的文档，下面注明在哪个文件夹
  const titleRow = (e) => {
    const folder = !host.folder() && host.data().folders.length > 1 && host.data().folders.find((f) => f.id === (e.book ? e.book.folder.id : e.doc.folder_id));
    const under = e.page ? e.book.title : !e.book?.whole_folder && folder?.name;
    return h("li", {}, h("a", { href: e.page ? host.docUrl(e.page.doc_id) : e.book ? host.bookUrl(e.book) : host.docUrl(e.doc.doc_id), dataset: { id: e.node } }, glyph({ id: e.node }),
      h("span", { class: "name" }, strong(e.title, e.spans), under && h("span", { class: "under" }, under))));
  };

  /* 边输入边对标题 */
  function suggest() {
    drawn = {};
    const found = matchTitles(titles(), typed);
    const rows = found.slice(0, 6);
    host.graph.found(new Map(found.map((e) => [e.node, { layers: [] }])), { still: true });
    put(host.index,
      rows.length > 0 && h("section", {}, h("h2", {}, "标题相符"), h("ul", {}, rows.map(titleRow),
        found.length > rows.length && h("li", { class: "note" }, `还有 ${num(found.length - rows.length)} 个，再多输入几个字`))),
      h("p", { class: "note" }, rows.length ? "" : "没有标题相符的文档。", "按 ", h("kbd", {}, "回车"), " 搜索全文"));
  }

  const row = (hit, group, place) => {
    const info = run.data.diagnostics?.ranking[hit.rank];
    // 章节名就是文档名时不重复写，改写在哪个文件夹
    const owner = hit.book?.title || (hit.title === hit.doc_title ? hit.folder.name : hit.doc_title);
    const under = [group.hits[0] === hit && owner, hit.book && hit.title !== hit.doc_title && hit.doc_title, hit.page_start && pages(hit.page_start)].filter(Boolean).join("，");
    return [h("a", { href: host.url(hit.doc_id, hit.section_id, hit.chunk_id), dataset: { id: group.id } },
      place && h("span", { class: "seat" }, glyph(group), h("b", {}, num(place))),
      h("span", { class: "name" }, h("strong", {}, heading(hit.title || hit.doc_title)), under && h("span", { class: "under" }, under), place && snippet(hit),
        hit.deleted && h("span", { class: "tag warn" }, `源文件已删除，${purgeText(hit.purge_at)}`), info && hitRanking(info))), keepButton(hit, run.data.words)];
  };

  const clear = () => h("a", { href: host.clearUrl(), class: "back" }, icon("back"), "清除搜索");

  /* ---------- 整理成证据：让服务挑出一组材料，并检查还缺什么。只核对材料，不生成回答 ---------- */

  const VERDICT = { sufficient: ["够了", "good"], partial: ["不完整", "warn"], insufficient: ["不够", "bad"] };
  const PART = { neighbor: "上下文", parent: "上级章节", link: "文中链接到的", relation: "提到同一对象的" };
  // 缺的是某个词时可以接着搜，是一句说明时只写出来
  const isTerm = (text) => !/[。，？?]/.test(text) && text.length <= 40;
  const asHit = (e) => {
    const main = e.sources.find((s) => s.kind === "hit") || e.sources[0];
    return { doc_id: e.doc_id, section_id: e.section_id, chunk_id: main.chunk_id, snippet: e.content, extra: e.chunk_ids };
  };

  async function organize() {
    const mine = run;
    mine.proof = { state: "busy" };
    host.describe();
    try {
      const data = await api("/context", { method: "POST", body: { query: mine.q, folder_id: host.folder()?.id, top_k: 8, max_tokens: 16384 } });
      mine.proof = { state: "done", data, picked: new Set(data.evidence.map((e) => e.citation)) };
    } catch (error) { mine.proof = { state: "done", error }; }
    if (run !== mine) return;
    host.describe();
    light(mine);
  }
  const leaveProof = () => { run.proof = null; host.describe(); light(run); };

  function showProof() {
    const { state, data, error, picked } = run.proof;
    const back = h("button", { type: "button", class: "back", onclick: leaveProof }, icon("back"), "回到搜索结果");
    say("证据");
    put(host.where, back);
    if (state === "busy") { put(host.index, ghosts()); return; }
    if (error) { put(host.index, h("p", { class: "note" }, error.message), h("p", { class: "note" }, h("button", { class: "btn", onclick: organize }, "重试"))); return; }
    const [word, kind] = VERDICT[data.status];
    const terms = data.missing.filter(isTerm);
    const notes = data.missing.filter((m) => !isTerm(m));
    const take = h("button", { type: "button", class: "btn primary", onclick: async () => {
      take.ariaBusy = "true";
      // 一条一条收，次序和编号一致
      let count = 0;
      for (const e of data.evidence) if (picked.has(e.citation)) { try { await collectHit(asHit(e), run.data.words, take); count += 1; } catch { /* 这一条已经不在了，接着收下一条 */ } }
      take.ariaBusy = null;
      toast(count ? `已收进 ${num(count)} 条证据` : "没有收进来，请重新整理一次。", count ? "info" : "error");
    } });
    const tally = () => { put(take, icon("plus"), `收进证据 ${num(picked.size)} 条`); take.disabled = !picked.size; };
    tally();
    put(host.index,
      h("section", { class: `verdict ${kind}` },
        h("p", {}, "材料", h("strong", {}, word)),
        h("p", { class: "note" }, "这里只核对材料能不能覆盖问题，不生成回答。"),
        terms.length > 0 && h("ul", { class: "lacks" }, terms.map((t) => h("li", {}, "还缺 ", h("b", {}, t), h("a", { href: `/${query({ q: t, folder: host.folder()?.id })}` }, "再搜这个")))),
        notes.map((t) => h("p", { class: "note" }, t))),
      data.evidence.length > 0 && h("ol", { class: "net-hits proofing" }, data.evidence.map((e) => {
        const hit = asHit(e);
        const box = h("input", { type: "checkbox", checked: true, "aria-label": `采用第 ${e.citation} 条`, onchange: () => { box.checked ? picked.add(e.citation) : picked.delete(e.citation); item.classList.toggle("out", !box.checked); tally(); } });
        const kinds = [...new Set(e.sources.map((s) => PART[s.kind]).filter(Boolean))];
        const alone = !e.sources.some((s) => s.kind === "hit");
        const id = e.book?.book_id || e.doc_id;
        const item = h("li", {}, box, h("a", { href: host.url(e.doc_id, e.section_id, hit.chunk_id), dataset: { id } },
          h("span", { class: "seat" }, glyph({ id, hits: [{ ...e, folder: e.folder }] }), h("b", {}, num(e.citation))),
          h("span", { class: "name" }, h("strong", {}, heading(e.path.at(-1) || e.doc_title)),
            h("span", { class: "under" }, [e.book?.title, e.path.at(-1) === e.doc_title && !e.book ? e.folder.name : e.doc_title, e.page_start && pages(e.page_start)].filter(Boolean).join("，")),
            h("span", { class: "snippet" }, flat(e.content.replace(/^#{1,6}[^\n]*\n+/, ""))),
            kinds.length > 0 && h("span", { class: "under" }, alone ? `补充：${kinds.join("、")}` : `连同${kinds.join("、")}`),
            e.deleted && h("span", { class: "tag warn" }, "源文件已删除"))));
        return item;
      })),
      data.evidence.length > 0 && h("div", { class: "proof-take" }, take));
  }

  const say = (text) => { host.title.textContent = host.title.title = text; };
  const ghosts = () => h("ul", { class: "ghosts", "aria-hidden": "true" }, [0, 1, 2, 3].map(() => h("li", {}, h("i"), h("span", {}, h("i"), h("i"), h("i")))));

  /* 画出这次搜索的状态：正在找、没找到、找到了 */
  function show() {
    if (drawn.run === run && drawn.state === run.state && drawn.proof === run.proof) return;
    drawn = { run, state: run.state, proof: run.proof };
    const { state, data, groups, error } = run;
    const folder = host.folder();
    const wider = folder && h("a", { href: host.wideUrl() }, "搜索全部文件夹");
    host.title.classList.remove("long");
    if (run.proof) { showProof(); return; }
    if (state === "busy") {
      say("正在找");
      put(host.where, clear());
      put(host.index, ghosts());
      return;
    }
    if (error) {
      say("没有搜索成功");
      put(host.where, clear());
      put(host.index, h("p", { class: "note" }, error.message), h("p", { class: "note" }, h("button", { class: "btn", onclick: host.again }, "重试")));
      return;
    }
    if (!groups.length) {
      const near = nearTitles(titles(), run.q).slice(0, 4);
      say("没有找到");
      put(host.where, clear(), wider);
      put(host.index, data.notice && h("p", { class: "note" }, data.notice), h("p", { class: "note" }, "换一种说法，或者减少关键词再试。"),
        near.length > 0 && h("section", {}, h("h2", {}, "标题相近"), h("ul", {}, near.map(titleRow))));
      return;
    }
    const hits = groups.reduce((n, g) => n + g.hits.length, 0);
    const info = data.diagnostics;
    say(`${num(hits)} 处命中`);
    const books = groups.filter((g) => g.hits[0].book).length;
    const inside = [groups.length > books && `${num(groups.length - books)} 份文档`, books > 0 && `${num(books)} 本书`].filter(Boolean).join("、");
    put(host.where, clear(), h("span", {}, run.within ? `只在圈出的 ${num(run.within.size)} 份里找` : folder ? `在“${folder.book?.title || folder.name}”的 ${inside}里` : `在 ${inside}里`), wider, info && h("span", {}, `${intents[info.intent]}，${num(data.latency_ms)} ms`));
    put(host.index, data.notice && h("p", { class: "note" }, data.notice),
      h("button", { type: "button", class: "organize", onclick: organize }, icon("models"), h("span", {}, h("b", {}, "整理成证据"), "挑出要用的材料，检查还缺什么")),
      info?.expansions.length > 0 && h("p", { class: "note" }, `扩展查询　${info.expansions.join("、")}`),
      h("ol", { class: "net-hits" }, groups.map((group, i) => {
        const [first, ...rest] = group.hits;
        const more = h("ul", { hidden: true }, rest.map((hit) => h("li", {}, row(hit, group))));
        const button = rest.length > 0 && h("button", { type: "button", class: "more", "aria-expanded": "false", onclick: () => {
          more.hidden = !more.hidden;
          button.setAttribute("aria-expanded", String(!more.hidden));
          button.textContent = more.hidden ? `还有 ${num(rest.length)} 处` : "收起";
        } }, `还有 ${num(rest.length)} 处`);
        return h("li", {}, row(first, group, i + 1), button, more);
      })));
  }

  /* 先点亮整份文档，读到各自的目录后再抽出命中的那几层 */
  async function light(mine) {
    // 整理好的证据按编号标，平时按名次标
    const proof = mine.proof?.data?.evidence;
    const shown = proof ? groupHits(proof.map((e) => ({ ...asHit(e), book: e.book, folder: e.folder }))) : mine.groups;
    const marks = new Map(shown.map((g) => [g.id, { place: proof ? g.hits[0].rank + 1 : mine.groups.indexOf(g) + 1, layers: [] }]));
    host.graph.found(marks);
    await Promise.all(shown.map(async (group) => {
      const mark = marks.get(group.id);
      const count = host.graph.layers(group.id);
      try {
        for (const hit of group.hits) {
          const layer = hit.book ? host.graph.leaf(group.id, hit.doc_id) : count < 2 ? 0 : layerOf(await host.outline(hit.doc_id), hit.section_id, count);
          if (layer >= 0) mark.layers.push(layer);
        }
      } catch { /* 读不到目录时整份亮着，不影响打开 */ }
      if (run === mine) host.graph.lit();
    }));
  }

  async function start(q, folder, ranking, within) {
    abort?.abort();
    abort = new AbortController();
    const mine = { key: keyOf(q, folder, ranking, within), q, within, state: "busy" };
    run = mine;
    host.graph.found(null);
    host.graph.seek(true);
    show();
    try {
      mine.data = await search(q, { folder, ranking, signal: abort.signal, within });
      mine.groups = groupHits(mine.data.items);
    } catch (e) {
      if (e.name === "AbortError") return;
      mine.error = e;
    }
    if (run !== mine) return;
    mine.state = "done";
    host.graph.seek(false);
    if (!typed) host.describe();
    if (mine.groups?.length) light(mine);
  }
  // 不再按标题匹配，恢复成这次搜索的样子
  const relight = () => { if (run.groups?.length) light(run); else host.graph.found(null, { still: true }); };
  const keyOf = (q, folder, ranking, within) => (q ? JSON.stringify([q, folder || "", ranking ? 1 : 0, within ? [...within] : 0]) : "");

  return {
    // 地址里的搜索变了就重新找，没变就保持原样。返回后左侧显示什么由 describe 决定
    set(q, folder, ranking, within) {
      const was = typed;
      typed = "";
      const key = keyOf(q, folder, ranking, within);
      if (key === run.key && !run.error) { if (was) relight(); return; }
      if (q) { start(q, folder, ranking, within); return; }
      abort?.abort();
      run = { key: "" };
      host.graph.seek(false);
      host.graph.found(null);
    },
    type(text) {
      const now = text.trim() === (run.q || "") ? "" : text.trim();
      if (now === typed) return;
      typed = now;
      if (!typed) relight();
      host.describe();
    },
    typing: () => !!typed,
    // 左侧由搜索占用时画出来并返回 true
    draw() {
      if (typed) suggest(); else if (run.key) show(); else { drawn = {}; return false; }
      return true;
    },
    stale() { entries = null; drawn = {}; }, // 文档名单变了
    done: () => !typed && run.groups?.length > 0, // 左侧和图上正显示着结果
    organized: () => !!run.proof?.data, // 显示的是整理好的证据
    // 一份文档里命中的章节，和一本书里命中的各章。目录用它点出命中的位置
    hits(id) {
      const items = run.data?.items || [];
      if (!items.length) return null;
      const first = (list) => new Map([...list].reverse()); // 同一处命中几次时留最靠前的
      return { sections: first(items.filter((i) => i.doc_id === id).map((i) => [i.section_id, i.chunk_id])), docs: first(items.map((i) => [i.doc_id, [i.doc_id, i.section_id, i.chunk_id]])) };
    },
    words: () => run.data?.words || [],
    // 点图上的一摞时，打开它最靠前的那一处
    best: (id) => (typed ? null : run.groups?.find((g) => g.id === id)?.hits[0]),
    dispose() { abort?.abort(); },
  };
}
