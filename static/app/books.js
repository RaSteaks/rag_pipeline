// 由很多 Markdown 组成的书：把目录、正在读的章节和它自己的小节接成一棵树。

/* 目录树，节点的形状和 buildTree 一样，renderToc 可以直接画。
   doc 和 tree 是正在读的那一章，它的小节接在自己的章名下面；不传时只有章节 */
export function contents(book, doc, tree) {
  const nodes = new Map();
  const roots = [];
  const same = new Map(); // 章首标题就是章名，两者当作同一个节点
  const line = [];
  const add = (node) => { nodes.set(node.section_id, node); return node; };
  for (const [i, page] of book.pages.entries()) {
    line.length = Math.min(line.length, page.depth);
    const parent = line.at(-1);
    const node = add({ ...page, section_id: page.doc_id ? `doc:${page.doc_id}` : `group:${i}`, group: !page.doc_id, parent_id: parent?.section_id || null, index: i, children: [] });
    (parent ? parent.children : roots).push(node);
    line.push(node);
    if (!doc || page.doc_id !== doc.doc_id) continue;
    let own = tree.roots;
    if (own.length === 1 || own[0]?.synthetic) {
      same.set(own[0].section_id, node.section_id);
      own = own.length === 1 ? own[0].children : own.slice(1);
    }
    for (const n of tree.nodes.values()) if (!same.has(n.section_id)) add(own.includes(n) ? { ...n, parent_id: node.section_id } : n);
    node.children.push(...own.map((n) => nodes.get(n.section_id)));
  }
  // 分组的长短是里面各章之和
  for (const node of [...nodes.values()].reverse()) {
    const parent = nodes.get(node.parent_id);
    if (parent?.group) parent.size = (parent.size || 0) + (node.size || 0);
  }
  return { nodes, roots, find: (id) => nodes.get(same.get(id) || id) };
}

/* 每一章在书里的位置（0 到 1），用来取颜色 */
export function spots(book) {
  const all = book.pages.filter((p) => p.doc_id);
  return new Map(all.map((p, i) => [p.doc_id, all.length > 1 ? i / (all.length - 1) : 0]));
}

/* 章首标题不重复显示：书里的面包屑从章名开始 */
export function trail(doc, tree, section) {
  const path = section.path.slice(0, -1);
  if (!doc.book) return path;
  if (tree.roots.length === 1) return path.length ? [doc.title, ...path.slice(1)] : [];
  return section.synthetic && !path.length ? [] : [doc.title, ...path];
}

export const STATE = { processing: "处理中", failed: "失败", deleted: "已删除" };
