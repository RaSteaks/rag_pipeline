"""Build a cited evidence packet for an agent. No generator or external API is required."""

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

from . import entities, markdown_links
from .book_views import reference
from .queries import clean, contains, identifiers, normalize, units
from .recall import (
    SearchScope,
    candidates,
    check_publication,
    elapsed,
    expression,
    keyword_hits,
    phrase,
)
from .retrieval import finish, highlighter, retrieve


def visible(db, hits, scope, ids):
    return candidates(db, hits.version, {"evidence": ids}, scope, evidence=True)


def surroundings(db, hits, scope, seeds, radius, parents):
    """Never cross section boundaries implicitly, including adjacent book chapters."""
    if not seeds or not (radius or parents):
        return []
    ids = [r["chunk_id"] for r in seeds]
    marks = ",".join("?" * len(ids))
    related = {}
    if radius:
        rows = db.rows(
            f"""SELECT b.chunk_id,abs(a.position-b.position) distance FROM chunks a
                JOIN chunks b ON b.version=a.version AND b.doc_id=a.doc_id AND b.section_id=a.section_id
                AND b.position BETWEEN a.position-? AND a.position+?
                WHERE a.chunk_id IN ({marks}) AND b.position<>a.position ORDER BY distance,b.position""",
            [radius, radius, *ids],
        )
        related.update((r["chunk_id"], "neighbor") for r in rows)
    if parents:
        keys = list(dict.fromkeys(r["parent_id"] for r in seeds if r["parent_id"]))
        if keys:
            marks = ",".join("?" * len(keys))
            rows = db.rows(
                f"""SELECT (SELECT chunk_id FROM chunks WHERE section_id=s.section_id AND version=?
                       ORDER BY position LIMIT 1) chunk_id FROM sections s WHERE s.section_id IN ({marks})""",
                [hits.version, *keys],
            )
            related.update((r["chunk_id"], "parent") for r in rows if r["chunk_id"])
    rows = visible(db, hits, scope, related)
    return [rows[k] | {"kind": kind} for k, kind in related.items() if k in rows]


def linked_chunks(db, hits, scope, row):
    """Follow only local Markdown links with a published, visible target."""
    if row["format"] != "md":
        return
    doc = row | {"folder_id": row["id"]}
    block_ids = json.loads(row["block_ids"])
    for start in range(0, len(block_ids), 400):
        batch = block_ids[start : start + 400]
        marks = ",".join("?" * len(batch))
        blocks = db.rows(
            f"SELECT block_id,type,markdown FROM blocks WHERE section_id=? AND block_id IN ({marks}) ORDER BY position",
            [row["section_id"], *batch],
        )
        for block in blocks:
            for _, _, path, anchor, image in markdown_links.references(block):
                if image:
                    continue
                target = next(
                    (
                        d
                        for p in markdown_links.locations(doc, path)
                        if (d := markdown_links.document_at(db, doc, p, guest=scope.guest))
                    ),
                    None,
                )
                if not target or target["doc_id"] == row["doc_id"]:
                    continue
                key = target["doc_id"]
                if scope.folder is not None and not db.one(
                    "SELECT 1 FROM documents WHERE doc_id=? AND folder_id=?", (key, scope.folder)
                ):
                    continue
                section = markdown_links.anchors(db, key).get(anchor.casefold()) if anchor else None
                match = db.one(
                    """SELECT chunk_id FROM chunks WHERE version=? AND doc_id=?
                       AND (? IS NULL OR section_id=?) ORDER BY position LIMIT 1""",
                    (hits.version, key, section, section),
                )
                if match:
                    yield match["chunk_id"]


def associations(db, hits, scope, seeds, dictionary):
    # One hop only. Relationships are extracted from the actual evidence, never
    # inferred from the geometry of the home page or sent to another model.
    links, bridges = {}, {}
    for row in seeds[:4]:
        for i, key in enumerate(linked_chunks(db, hits, scope, row)):
            links.setdefault(key, row["chunk_id"])
            if i == 1:
                break
        _, relations = entities.extract(row["body"], row["chunk_id"], dictionary)
        for edge in relations:
            if hits.plan.matches(edge["subject"]) or contains(
                normalize(hits.plan.query), edge["subject"]
            ):
                bridges.setdefault(edge["object"], row)
    result = []
    linked = visible(db, hits, scope, links)
    for key, source in links.items():
        if key in linked:
            result.append(linked[key] | {"kind": "link", "via": source})
    for term, row in list(bridges.items())[:4]:
        ids = keyword_hits(db, hits.version, scope, expression([phrase(term), *identifiers(term)]), 12)
        found = visible(db, hits, scope, ids)
        for key in ids:
            item = found.get(key)
            if item and item["doc_id"] != row["doc_id"] and contains(normalize(item["text"]), term):
                result.append(item | {"kind": "relation", "via": row["chunk_id"]})
                break
    return result


def compatible(plan, row):
    # Avoid importing an adjacent release's instructions into an explicit
    # version request, while allowing headings without a repeated version.
    versions = {v for v in plan.literals if re.fullmatch(r"v?\d+(?:\.\d+)+", v)}
    if not versions:
        return True
    found = {
        v
        for v in identifiers(row["text"] + " " + row["doc_title"])
        if re.fullmatch(r"v?\d+(?:\.\d+)+", v)
    }
    return not found or bool(versions & found)


def pack(plan, rows, budget):
    """Spend on primary evidence first, then restore original reading order."""
    seen, chosen = set(), {}
    remaining = budget
    truncated = False
    for row in rows:
        key = row["chunk_id"]
        if key in chosen or row.get("via") and row["via"] not in chosen:
            continue
        if not compatible(plan, row):
            continue
        body = row["body"]
        # Indentation can carry meaning in code. Two manuals can also give
        # the same answer for two different products in a comparison.
        signature = (row["doc_id"] if plan.intent == "compare" else None, body)
        if not body.strip() or signature in seen:
            continue
        # Each item reserves "[NNN] " and two newlines. Merging neighbours
        # below can only reduce this cost. The caller's tokenizer is unknown.
        size = len(body.encode())
        if size + 8 > remaining:
            truncated = True
            if chosen:
                continue
            # With a tiny budget keep the matching region, never broken UTF-8.
            hit = highlighter(plan.query).search(body)
            raw = body.encode()
            offset = len(body[: hit.start()].encode()) if hit else 0
            start = max(0, min(offset - (budget - 8) // 4, len(raw) - (budget - 8)))
            body = raw[start : start + budget - 8].decode("utf8", "ignore")
            row = row | {"clipped": True}
            size = len(body.encode())
        seen.add(signature)
        chosen[key] = row | {"body": body}
        remaining -= size + 8
    order = {k: i for i, k in enumerate(chosen)}
    by_section = defaultdict(list)
    for item in chosen.values():
        by_section[item["section_id"]].append(item)
    groups = []
    for section in by_section.values():
        group = []
        for row in sorted(section, key=lambda r: r["position"]):
            if group and row["position"] != group[-1]["position"] + 1:
                groups.append(group)
                group = []
            group.append(row)
        if group:
            groups.append(group)
    groups.sort(key=lambda g: min(order[r["chunk_id"]] for r in g))
    return groups, truncated


def citation(group, number, dictionary, prefix):
    first = group[0]
    path = json.loads(first["path"])
    names = set()
    relations = []
    sources = []
    for row in group:
        found, edges = entities.extract(row["body"], row["chunk_id"], dictionary)
        names.update(found)
        relations.extend(edges)
        sources.append(
            {
                "chunk_id": row["chunk_id"],
                "page": row["page_start"],
                "block_ids": json.loads(row["block_ids"]),
                "kind": row["kind"],
                "via": row.get("via"),
                "clipped": bool(row.get("clipped")),
            }
        )
    hit = next((r for r in group if r["kind"] == "hit"), first)
    url = f"/read/{quote(hit['doc_id'])}?section={quote(hit['section_id'])}&chunk={quote(hit['chunk_id'])}"
    return {
        "citation": number,
        "doc_id": first["doc_id"],
        "doc_title": first["doc_title"],
        "file_name": Path(first["relative_path"]).name,
        "book": reference(first),
        "folder": {"id": first["id"], "name": first["name"]},
        "section_id": first["section_id"],
        "path": path,
        "page_start": hit["page_start"],
        "url": prefix + url,
        "deleted": first["deleted_at"] is not None,
        "chunk_ids": [r["chunk_id"] for r in group],
        "sources": sources,
        "content": "\n\n".join(r["body"] for r in group),
        "entities": sorted(names),
        "relations": relations,
    }


def render_context(evidence, budget):
    # Spend leftover bytes on provenance only after the actual excerpts fit.
    lines = [f"[{e['citation']}] {e['content']}" for e in evidence]
    remaining = budget - len("\n\n".join(lines).encode())
    for i, item in enumerate(evidence):
        titles = [(item["book"] or {}).get("title"), item["doc_title"], *item["path"]]
        heading = " / ".join(dict.fromkeys(t for t in titles if t)) + "\n"
        size = len(heading.encode())
        if size <= remaining:
            lines[i] = f"[{item['citation']}] {heading}{item['content']}"
            remaining -= size
    return "\n\n".join(lines)


def sufficiency(plan, evidence):
    """Conservative coverage check over what actually fits, not unreturned candidates."""
    if not evidence:
        return "insufficient", ["没有找到能够核实问题的证据。"]
    text = normalize(
        "\n".join(
            e["doc_title"]
            + " "
            + Path(e["file_name"]).stem
            + " "
            + (e["book"] or {}).get("title", "")
            + " "
            + " / ".join(e["path"])
            + "\n"
            + e["content"]
            for e in evidence
        )
    )
    present = units(text)
    required = plan.literals | {g[0] for g in plan.aliases}
    missing = sorted(required - plan.matches(text))
    for part in plan.parts:
        words = units(part)
        if (
            words
            and not (words & present)
            and not any(
                any(contains(part, v) for v in group) and group[0] in plan.matches(text)
                for group in plan.aliases
            )
        ):
            missing.append(part)
    question = clean(plan.query)
    for name in (*plan.literals, *(v for g in plan.aliases for v in g)):
        question = question.replace(name, " ")
    details = units(re.sub("版本|型号|手册|文档|分别|查询|请问", " ", question))
    if details and len(details & present) / len(details) < 0.5:
        missing.append("证据未覆盖足够的问题细节。")
    if not required and not (plan.concepts & present):
        missing.append("缺少可核对的关键词。")
    if any(s["clipped"] for item in evidence for s in item["sources"]):
        missing.append("证据受上下文预算限制，正文不完整。")
    return ("partial" if missing else "sufficient"), list(dict.fromkeys(missing))


def build_context(service, body, *, guest=False, prefix=""):
    started = time.monotonic()
    scope = SearchScope(service.db, body.folder_id, guest)
    hits = retrieve(service, body.query, body.top_k, scope)
    start = time.monotonic()
    db = service.db
    plan = hits.plan
    dictionary = entities.vocabulary(service.settings.cfg.retrieval.aliases)
    # A shared word such as "supports" cannot tie a different product to
    # an explicit model. Other entities need an actual link from a seed.
    if plan.literals and plan.intent != "compare":
        keys = [r["chunk_id"] for r in hits.rows if r["matches"] & plan.literals]
    elif plan.literals or plan.aliases:
        keys = [r["chunk_id"] for r in hits.rows if r["matches"]]
    else:
        keys = [r["chunk_id"] for r in hits.rows if r["coverage"] >= 0.25 or r["full_phrase"]]
    found = visible(db, hits, scope, keys)
    seeds = [found[k] | {"kind": "hit"} for k in keys if k in found and compatible(plan, found[k])]
    related = associations(db, hits, scope, seeds, dictionary) if body.follow_links else []
    extra = surroundings(db, hits, scope, seeds, body.neighbors, body.include_parent)
    groups, truncated = pack(plan, seeds + related + extra, body.max_tokens)
    evidence = [citation(g, i, dictionary, prefix) for i, g in enumerate(groups, 1)]
    status, missing = sufficiency(plan, evidence)
    check_publication(db, hits.version, scope, [k for e in evidence for k in e["chunk_ids"]])
    context = render_context(evidence, body.max_tokens)
    hits.timings["context"] = elapsed(start)
    result = {
        "query": body.query,
        "mode": hits.mode,
        "reranked": hits.reranked,
        "notice": hits.notice,
        "intent": plan.intent,
        "version": hits.version,
        "answerable": status == "sufficient",
        "status": status,
        "missing": missing,
        "context": context,
        "evidence": evidence,
        "budget": {
            "limit": body.max_tokens,
            "used": len(context.encode()),
            "unit": "utf8_bytes",
            "truncated": truncated,
        },
        "latency_ms": finish(service, hits, started, True),
    }
    if body.debug and not guest:
        result["diagnostics"] = hits.diagnostics()
    return result
