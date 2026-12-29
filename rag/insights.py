"""Structured aggregations and evidence-backed graph traversal inside the query scope."""

import json
from collections import Counter

from . import entities
from .config import Problem
from .queries import normalize


def clusters(pairs):
    """Connected components of explicit relationships, without inventing indirect claims."""
    graph = {}
    for row in pairs:
        graph.setdefault(row["subject"], set()).add(row["object"])
        graph.setdefault(row["object"], set()).add(row["subject"])
    result = []
    while graph:
        todo = [next(iter(graph))]
        group = []
        while todo:
            node = todo.pop()
            if node not in graph:
                continue
            neighbors = graph.pop(node)
            group.append((node, len(neighbors)))
            todo.extend(neighbors)
        group.sort(key=lambda pair: (-pair[1], pair[0]))
        result.append({"members": len(group), "representatives": [name for name, _ in group[:8]]})
    return sorted(result, key=lambda row: -row["members"])[:20]


def analyze(db, scope, version, body, strategy, dictionary):
    if strategy not in ("graph", "global"):
        return {}, []
    if scope.reader.restricted and "knowledge.analyze" not in scope.reader.permissions:
        raise Problem("当前身份没有全库分析权限。", 403)
    source = f""" FROM chunks c JOIN documents d ON d.doc_id=c.doc_id JOIN folders f ON f.id=d.folder_id
                   WHERE c.version=? AND {scope.sql} AND d.deleted_at IS NULL"""
    args = (version, *scope.params)
    items = source.replace(
        " FROM chunks c", " FROM knowledge_items i JOIN chunks c ON c.chunk_id=i.chunk_id"
    )
    if strategy == "global":
        # The denominator comes from the complete visible catalogue, never the top-k snippets.
        totals = db.one("SELECT count(DISTINCT d.doc_id) documents,count(*) chunks" + source, args)
        indexed = db.one("SELECT count(*) n" + items + " AND i.kind='chunk'", args)["n"]
        themes = db.rows(
            """SELECT i.kind,i.term,count(DISTINCT d.doc_id) documents,count(*) mentions,
                min(c.chunk_id) example"""
            + items
            + """ AND i.kind IN ('entity','fact','media')
                GROUP BY i.kind,i.term ORDER BY documents DESC,mentions DESC,i.term LIMIT 40""",
            args,
        )
        formats = db.rows(
            "SELECT d.format,count(DISTINCT d.doc_id) documents"
            + source
            + " GROUP BY d.format ORDER BY documents DESC",
            args,
        )
        timeline = db.rows(
            "SELECT strftime('%Y-%m',d.added_at,'unixepoch') month,count(DISTINCT d.doc_id) documents"
            + source
            + " GROUP BY month ORDER BY month DESC LIMIT 24",
            args,
        )
        values = []
        if body.properties:
            marks = ",".join("?" * len(body.properties))
            values = db.rows(
                """SELECT i.term property,json_extract(i.data,'$.value') value,
              json_extract(i.data,'$.unit') unit,count(DISTINCT d.doc_id) documents,min(c.chunk_id) example"""
                + items
                + f""" AND i.kind='fact' AND i.term IN ({marks}) AND json_extract(i.data,'$.polarity')='asserted'
              GROUP BY property,value,unit ORDER BY documents DESC,property,value LIMIT 50""",
                (*args, *body.properties),
            )
        pairs = db.rows(
            "SELECT DISTINCT i.term subject,json_extract(i.data,'$.object') object"
            + items
            + " AND i.kind='edge' ORDER BY subject,object LIMIT 2001",
            args,
        )
        result = {
            "groups": clusters(pairs[:2000]),
            "groups_limited": len(pairs) > 2000,
            "totals": totals,
            "indexed": indexed,
            "complete": indexed == totals["chunks"],
            "themes": themes,
            "formats": formats,
            "timeline": timeline,
            "values": values,
        }
        return result, list(dict.fromkeys(row["example"] for row in values + themes))[: body.top_k]

    names, _ = entities.extract(body.query, "", dictionary)
    frontier = {normalize(body.entity)} if body.entity else set(names)
    seen = set()
    edges = []
    used = set()
    nodes = Counter()
    truncated = False
    for depth in range(1, body.hops + 1):
        if not frontier:
            break
        if scope.call:
            scope.call.check()
        bound = sorted(frontier)[:32]
        marks = ",".join("?" * len(bound))
        rows = db.rows(
            """SELECT i.term,i.data,c.chunk_id,d.doc_id,c.section_id,c.page_start"""
            + items
            + f""" AND i.kind='edge' AND (i.term IN ({marks}) OR json_extract(i.data,'$.object') IN ({marks}))
                ORDER BY c.chunk_id,i.rowid LIMIT 201""",
            (*args, *bound, *bound),
        )
        if len(rows) > 200 or len(frontier) > 32:
            truncated = True
        seen.update(bound)
        frontier = set()
        for row in rows[:200]:
            edge = json.loads(row.pop("data"))
            left, right = row.pop("term"), edge["object"]
            key = (left, edge["predicate"], right, row["chunk_id"])
            if key in used:
                continue
            used.add(key)
            edges.append(row | edge | {"subject": left, "depth": depth})
            nodes.update((left, right))
            frontier.update({left, right} - seen)
            if len(edges) >= 64:
                truncated = True
                break
        if len(edges) >= 64:
            break
    return {
        "nodes": [{"name": key, "degree": n} for key, n in nodes.most_common()],
        "edges": edges,
        "truncated": truncated,
    }, list(dict.fromkeys(e["chunk_id"] for e in edges))[: body.top_k]
