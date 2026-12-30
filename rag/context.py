"""Build a cited evidence packet for an agent. No generator or external API is required."""

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

from . import (
    audit,
    entities,
    facts,
    insights,
    knowledge,
    markdown_links,
    media,
    native,
    research,
    workspaces,
)
from .access import FULL_READER
from .book_views import reference
from .config import Problem
from .queries import MEASUREMENT, contains, identifiers, normalize, normalized_identifiers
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
    related = []
    if radius:
        rows = db.rows(
            """SELECT a.chunk_id via,b.chunk_id,abs(a.position-b.position) distance
                FROM json_each(?) seed JOIN chunks a ON a.chunk_id=seed.value
                JOIN chunks b ON b.version=a.version AND b.doc_id=a.doc_id AND b.section_id=a.section_id
                AND b.position BETWEEN a.position-? AND a.position+?
                WHERE b.position<>a.position ORDER BY distance,seed.key,b.position""",
            [json.dumps(ids), radius, radius],
        )
        related.extend((r["chunk_id"], "neighbor", r["via"]) for r in rows)
    if parents:
        keys = list(dict.fromkeys(r["parent_id"] for r in seeds if r["parent_id"]))
        if keys:
            marks = ",".join("?" * len(keys))
            rows = db.rows(
                f"""SELECT s.section_id,(SELECT chunk_id FROM chunks WHERE section_id=s.section_id AND version=?
                       ORDER BY position LIMIT 1) chunk_id FROM sections s WHERE s.section_id IN ({marks})""",
                [hits.version, *keys],
            )
            parents_by_id = {r["section_id"]: r["chunk_id"] for r in rows if r["chunk_id"]}
            for seed in seeds:
                if key := parents_by_id.get(seed["parent_id"]):
                    related.append((key, "parent", seed["chunk_id"]))
    # A neighbor may belong to several hits. Keep all anchors until pack()
    # knows which ones survived the byte budget, then cite the first survivor.
    rows = visible(db, hits, scope, [key for key, _, _ in related])
    return [rows[k] | {"kind": kind, "via": via} for k, kind, via in related if k in rows]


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
                        if (d := markdown_links.document_at(db, doc, p, reader=scope.reader))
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
    query = normalize(hits.plan.query)
    for row in seeds[:4]:
        for i, key in enumerate(linked_chunks(db, hits, scope, row)):
            links.setdefault(key, row["chunk_id"])
            if i == 1:
                break
        _, relations = entities.extract(row["body"], row["chunk_id"], dictionary)
        for edge in relations:
            # An already requested term is not a bridge to a new entity.
            # Otherwise AX3000 + HEVC can pull in any other camera mentioning HEVC.
            if edge["predicate"] in ("不支持", "does not support"):
                continue
            if hits.plan.matches(edge["object"]) or contains(query, edge["object"]):
                continue
            if hits.plan.matches(edge["subject"]) or contains(query, edge["subject"]):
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
            if (
                not item
                or item["doc_id"] == row["doc_id"]
                or not contains(normalize(item["text"]), term)
            ):
                continue
            # Two products using the same part are not evidence about each
            # other. Follow an incoming edge only if the target also describes it.
            _, edges = entities.extract(item["body"], key, dictionary)
            if (
                any(e["object"] == term for e in edges)
                and not any(e["subject"] == term for e in edges)
                and not contains(normalize(item["title"] + " " + item["doc_title"]), term)
            ):
                continue
            result.append(item | {"kind": "relation", "via": row["chunk_id"]})
            break
    return result


def compatible(plan, row):
    # Avoid importing an adjacent release's instructions into an explicit
    # version request, while allowing headings without a repeated version.
    versions = {v for v in plan.literals if re.fullmatch(r"v?\d+(?:\.\d+)+", v)}
    if not versions:
        return True
    text = normalize(row["text"] + " " + row["doc_title"])
    found = {
        v
        for v in normalized_identifiers(MEASUREMENT.sub(" ", text))
        if re.fullmatch(r"v?\d+(?:\.\d+)+", v)
    }
    return not found or bool(versions & found)


def pack(plan, rows, budget):
    """Spend bytes in retrieval priority order, keeping dependents after their anchors."""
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
        # Indentation can carry meaning in code. Two sections in the same
        # manual can also give identical instructions for different products.
        signature = (row["section_id"] if plan.intent == "compare" else None, body)
        if not body.strip() or signature in seen:
            continue
        # Each item reserves "[NNN] " and two newlines. Merging neighbours
        # below can only reduce this cost. The caller's tokenizer is unknown.
        raw = body.encode()
        size = len(raw)
        if size + 8 > remaining:
            truncated = True
            if chosen:
                continue
            # With a tiny budget keep the matching region, never broken UTF-8.
            hit = highlighter(plan.query, plan.aliases).search(body)
            offset = len(body[: hit.start()].encode()) if hit else 0
            start = max(0, min(offset - (budget - 8) // 4, len(raw) - (budget - 8)))
            body = raw[start : start + budget - 8].decode("utf8", "ignore")
            if not body.strip():
                # A tiny window may not fit even one complete Unicode scalar.
                continue
            row = row | {"clipped": True}
            size = len(body.encode())
        seen.add(signature)
        chosen[key] = row | {"body": body}
        remaining -= size + 8
    return list(chosen.values()), truncated


def group_evidence(rows, previous):
    """Merge adjacent chunks only after selection, then restore citation order."""
    order = {row["chunk_id"]: i for i, row in enumerate(rows)}
    by_section = defaultdict(list)
    for item in rows:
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
    if previous:
        carried = {key: i for i, key in enumerate(previous)}
        groups.sort(key=lambda g: min(carried.get(r["chunk_id"], len(carried)) for r in g))
    return groups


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
                "condensed": bool(row.get("condensed")),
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


def render_context(groups, budget=0):
    # Spend leftover bytes on provenance only after the actual excerpts fit.
    contents = ["\n\n".join(row["body"] for row in group) for group in groups]
    lines = [f"[{i}] {content}" for i, content in enumerate(contents, 1)]
    if budget:
        remaining = budget - len("\n\n".join(lines).encode())
        for i, group in enumerate(groups):
            first = group[0]
            titles = [first["book_title"], first["doc_title"], *json.loads(first["path"])]
            heading = " / ".join(dict.fromkeys(t for t in titles if t)) + "\n"
            size = len(heading.encode())
            if size <= remaining:
                lines[i] = f"[{i + 1}] {heading}{contents[i]}"
                remaining -= size
    return "\n\n".join(lines)


def fit_window(rows, previous, budget, tokenizer, token_limit):
    groups = group_evidence(rows, previous)
    context = render_context(groups, budget)
    if not tokenizer:
        return groups, context, None, False

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    used = count(context)
    if used <= token_limit:
        return groups, context, used, False

    # Titles are also available in citation metadata. Keep whole source chunks
    # before titles, neighbours and older turns. A prefix of the priority list
    # cannot retain a dependent without its anchor. Count the final rendering,
    # including renumbering, since token counts are not additive.
    plain = render_context(groups)
    used = count(plain)
    if used <= token_limit:
        # A title can carry a project or a version. Even if the body fits,
        # omitting source context must keep automatic prefill disabled.
        return groups, plain, used, True
    low, high = 1, len(rows) - 1
    best = ([], "", 0, True)
    while low <= high:
        length = (low + high) // 2
        groups = group_evidence(rows[:length], previous)
        context = render_context(groups)
        used = count(context)
        if used <= token_limit:
            best = (groups, context, used, True)
            low = length + 1
        else:
            high = length - 1
    if not best[0]:
        # A long leading hit must not suppress a shorter, independent answer.
        for row in rows[1:]:
            if row["kind"] != "hit":
                break
            context = render_context([[row]])
            used = count(context)
            if used <= token_limit:
                return [[row]], context, used, True
    return best


def sufficiency(plan, evidence, excerpts):
    """Check the cited text, without borrowing detail from unrelated earlier turns."""
    requirement = plan.requirement()
    matches = [plan.matches(p.text) for p in excerpts]
    matched = set().union(*matches)
    missing = sorted(requirement.names - matched)
    coverage = []
    for part in plan.parts:
        needed = plan.requirement(part)
        citations = [
            p.item["citation"]
            for p, names in zip(excerpts, matches, strict=True)
            if needed.covered(p.text, p.terms, names)
        ]
        coverage.append({"part": part, "covered": bool(citations), "citations": citations})
        if not citations:
            missing.append(part)
    if not evidence:
        return "insufficient", ["没有找到能够核实问题的证据。"], coverage

    # Compound questions have their own per-part witnesses above. Otherwise
    # the detail must come from a named source or an explicit one-hop reference.
    subjects = plan.literals or requirement.names
    anchors = {
        key
        for p, names in zip(excerpts, matches, strict=True)
        if subjects <= names
        for key in p.item["chunk_ids"]
    }
    present = set()
    supported = set()
    for p, names in zip(excerpts, matches, strict=True):
        if (
            plan.parts
            or not anchors.isdisjoint(p.item["chunk_ids"])
            or any(s["kind"] in ("link", "relation") and s["via"] in anchors for s in p.item["sources"])
        ):
            present.update(p.terms)
            supported.update(names)
    if not requirement.names <= supported and not missing:
        missing.append("缺少能关联所查询对象的证据。")
    if len(requirement.details & present) * 2 < len(requirement.details):
        missing.append("证据未覆盖足够的问题细节。")
    if not requirement.names and not (plan.concepts & present):
        missing.append("缺少可核对的关键词。")
    if any(s["clipped"] for item in evidence for s in item["sources"]):
        missing.append("证据受上下文预算限制，正文不完整。")
    return ("partial" if missing else "sufficient"), list(dict.fromkeys(missing)), coverage


def select_evidence(db, body, scope, hits, followup, previous, requested, dictionary):
    plan = hits.plan
    strategy = scope.strategy
    # A shared word such as "supports" cannot tie a different product to
    # an explicit model. Other entities need an actual link from a seed.
    if plan.literals and plan.intent != "compare":
        keys = [r["chunk_id"] for r in hits.rows if r["matches"] & plan.literals]
    elif plan.literals or plan.aliases:
        keys = [r["chunk_id"] for r in hits.rows if r["matches"]]
    else:
        keys = [r["chunk_id"] for r in hits.rows if r["coverage"] >= 0.25 or r["full_phrase"]]
    keys = list(dict.fromkeys(followup + keys))
    lookup = "facts" if requested and strategy in ("hybrid", "keyword") else strategy
    supplement, limited = knowledge.extra_candidates(db, hits.version, scope, body, lookup, requested)
    analysis, examples = insights.analyze(db, scope, hits.version, body, strategy, dictionary)
    if strategy in ("global", "graph"):
        keys = examples
    if body.similar_to and strategy == "media":
        analysis, supplement = media.similar(db, scope, hits.version, body)
        keys = supplement
    candidate_keys = list(dict.fromkeys([*keys, *supplement]))
    found = visible(db, hits, scope, candidate_keys)
    comparisons = {}
    if strategy in ("media", "memory"):
        if not keys and re.search(r"列出|展示|全部|最近|历史经验|长期记忆", body.query):
            if not scope.sources.audit:
                current, historical = scope.sources.partition(found)
                found = current or historical
            keys = [key for key in supplement if key in found][: body.top_k]
    elif lookup == "facts":
        docs = scope.sources.load(found.values())
        target = knowledge.scope_of(body)
        claims = []
        for key in candidate_keys:
            row = found.get(key)
            if not row or not compatible(plan, row):
                continue
            claims.extend(
                f
                for f in knowledge.collect(row, docs[row["doc_id"]], target, plan)
                if f["property"] in requested
            )
        # The first page of semantic hits can miss a higher authority or a
        # contradicting value. Compare the structured channel before packing.
        comparisons, relevant, conflicts = knowledge.prioritize(claims, requested, previous)
        keys = list(dict.fromkeys(followup + relevant + keys))[: body.top_k + len(followup)]
        keys.extend(k for k in conflicts if k not in keys and k not in previous)
    seeds = [found[k] | {"kind": "hit"} for k in keys if k in found and compatible(plan, found[k])]
    return seeds, comparisons, limited, analysis


def decision_for(
    body, strategy, evidence, checks, analysis, matrix, status, missing, truncated, degraded
):
    condensed = any(s["condensed"] for e in evidence for s in e["sources"])
    blocked = {
        "conflicting",
        "explicitly_unknown",
        "contradicted",
        "out_of_scope",
        "outdated",
        "partial",
        "missing",
    }
    for check in checks:
        if check["status"] in blocked or (body.purpose != "answer" and not check["verified"]):
            missing.append(
                f"{facts.LABELS.get(check['property'], check['property'])}（{check['status']}）"
            )
    if body.similar_to and strategy == "media" and evidence:
        status, missing = "sufficient", []
    if strategy == "global" and analysis["totals"]["chunks"]:
        status = "sufficient" if analysis["complete"] else "partial"
        missing = [] if analysis["complete"] else ["部分切片尚未提取知识条目。"]
    if strategy == "graph" and analysis["edges"]:
        status = "sufficient"
        missing = ["图谱达到遍历上限。"] if analysis["truncated"] else []
    if evidence and not any(item["source"]["effective"] in knowledge.CURRENT for item in evidence):
        missing.append("未找到当前可用的有效来源。")
    if body.purpose != "answer":
        if not checks:
            missing.append("缺少可核验的结构化参数。")
        if degraded or truncated or condensed:
            missing.append("降级、截短或摘录结果需回读完整原文。")
    if strategy in ("live", "skip"):
        missing = ["需要宿主查询实时状态。" if strategy == "live" else "可直接使用会话上下文。"]
    if missing:
        status = "partial" if evidence else "insufficient"
    counter = any(row["status"] == "counterevidence" for row in matrix)
    verified = bool(checks) and all(c["verified"] for c in checks)
    incomplete = truncated or condensed or degraded
    if native.core:
        decision = native.core.decision(body.purpose, strategy, verified, missing, counter, incomplete)
    else:
        decision = _decision(body.purpose, strategy, verified, missing, counter, incomplete)
    return status, list(dict.fromkeys(missing)), condensed, decision


def _decision(purpose, strategy, verified, missing, counter, incomplete):
    can_fill = (
        verified
        and not (missing or counter or incomplete)
        and strategy in ("facts", "keyword", "hybrid")
    )
    next_step = "answer"
    if strategy == "live":
        next_step = "live_tool"
    elif strategy == "skip":
        next_step = "use_input"
    elif missing or counter or (purpose != "answer" and not can_fill):
        next_step = "review"
    elif can_fill and purpose == "execute":
        next_step = "verify_action"
    elif can_fill and purpose == "configure":
        next_step = "prefill"
    return {"can_prefill": can_fill, "requires_approval": purpose == "execute", "next": next_step}


def build_context(service, body, *, reader=FULL_READER, prefix="", call=None):
    started = time.monotonic()
    epoch = service.db.search_generation
    budget = min(body.max_tokens, reader.limits.context_bytes) if reader.limits else body.max_tokens
    budget, token_limit, tokenizer = research.window(body, budget)
    if body.workspace_id:
        body = workspaces.apply(service.db, reader, body)
    strategy = knowledge.route(body)
    requested = list(dict.fromkeys(normalize(v.strip()) for v in body.properties)) or (
        facts.properties(body.query)
        if strategy == "facts" or (body.route in ("hybrid", "keyword") and body.purpose != "answer")
        else []
    )
    previous = (
        []
        if strategy in ("live", "skip", "graph", "global")
        else list(dict.fromkeys(body.previous_chunk_ids))
    )
    sources = knowledge.Sources(service.db, body)
    scope = SearchScope(
        service.db, body.folder_id, reader, body, call=call, strategy=strategy, sources=sources
    )
    # Old hits must not consume the new top_k. Resolve IDs again against this
    # publication and this caller's current grants, never trust supplied text.
    fresh = (
        SearchScope(
            service.db,
            body.folder_id,
            reader,
            body,
            previous,
            call=call,
            strategy=strategy,
            sources=sources,
        )
        if previous
        else scope
    )
    hits = retrieve(service, body.query, body.top_k, fresh)
    start = time.monotonic()
    followup, matrix = research.expand(service, body, fresh, hits)
    if matrix:
        hits.timings["research"] = elapsed(start)
    start = time.monotonic()
    db = service.db
    plan = hits.plan
    dictionary = entities.vocabulary(service.settings.cfg.retrieval.aliases)
    seeds, comparisons, limited, analysis = select_evidence(
        db, body, scope, hits, followup, previous, requested, dictionary
    )
    expand = body.context_mode != "brief" and strategy not in ("global", "graph", "memory", "media")
    related = associations(db, hits, scope, seeds, dictionary) if expand and body.follow_links else []
    extra = surroundings(db, hits, scope, seeds, body.neighbors, body.include_parent) if expand else []
    known = visible(db, hits, scope, previous)
    carried = [
        known[k] | {"kind": "previous"} for k in previous if k in known and compatible(plan, known[k])
    ]
    rows = seeds + carried + related + extra
    source_state = sources.load(rows)
    if body.context_mode != "audit":
        rows = [
            row
            for row in rows
            if source_state[row["doc_id"]]["source_type"] != "memory"
            or source_state[row["doc_id"]]["effective"] == "approved"
        ]
    packing = time.monotonic()
    if body.context_mode == "brief":
        rows = research.compact(plan, rows)
    selected, truncated = pack(plan, rows, budget) if budget >= 9 else ([], bool(rows))
    groups, context, token_count, shortened = fit_window(
        selected, previous, budget, tokenizer, token_limit
    )
    truncated = truncated or shortened
    evidence = [citation(g, i, dictionary, prefix) for i, g in enumerate(groups, 1)]
    media.evidence(db, evidence)
    hits.timings["packing"] = elapsed(packing)
    verification = time.monotonic()
    claims, checks = knowledge.verify(
        body, groups, evidence, source_state, requested, comparisons, limited, plan
    )
    excerpts = list(research.passages(evidence))
    status, missing, coverage = sufficiency(plan, evidence, excerpts)
    matrix = research.coverage(matrix, excerpts)
    research.check_matrix(matrix, claims)
    for question in matrix:
        if question["status"] not in ("covered", "counterevidence", "none_found"):
            missing.append(question["question"])
    status, missing, condensed, decision = decision_for(
        body,
        strategy,
        evidence,
        checks,
        analysis,
        matrix,
        status,
        missing,
        truncated,
        bool(call and call.level),
    )
    if epoch != db.search_generation and (
        body.purpose != "answer" or strategy in ("graph", "global") or body.workspace_id
    ):
        raise Problem("核验期间来源或授权已变化，请重新检索。", 409)
    if body.workspace_id and not workspaces.boards(db, reader, body.workspace_id):
        raise Problem("工作区授权发生变化。", 409)
    check_publication(db, hits.version, scope, [k for e in evidence for k in e["chunk_ids"]])
    hits.timings["verification"] = elapsed(verification)
    hits.timings["context"] = elapsed(start)
    result = {
        "query": body.query,
        "mode": hits.mode,
        "reranked": hits.reranked,
        "notice": hits.notice,
        "intent": plan.intent,
        "version": hits.version,
        "route": strategy,
        "analysis": analysis,
        "research": matrix,
        "context_mode": body.context_mode,
        "condensed": condensed,
        "facts": claims,
        "checks": checks,
        "decision": decision,
        "answerable": status == "sufficient",
        "status": status,
        "missing": missing,
        "coverage": coverage,
        "unavailable_previous": len(previous) - len(carried),
        "context": context,
        "evidence": evidence,
        "budget": {
            "limit": budget,
            "token_limit": token_limit,
            "tokens_used": token_count,
            "used": len(context.encode()),
            "unit": "utf8_bytes",
            "truncated": truncated,
        },
        "latency_ms": finish(
            service,
            hits,
            started,
            True,
            status=status,
            truncated=truncated,
            gap=audit.gap(body, strategy, checks, missing, status, reader, truncated, call),
        ),
    }
    if body.debug and not reader.restricted:
        result["diagnostics"] = hits.diagnostics()
    return result
