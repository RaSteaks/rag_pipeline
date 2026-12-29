import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .access import FULL_READER
from .book_views import reference
from .queries import COMMON, Plan, plan_query, terms
from .ranking import fuse, rerank, select, shortlist
from .recall import SearchScope, candidates, check_publication, elapsed, recall

# Remove real markup only. vector<int> and <name> are content.
MARKUP = re.compile(
    r"</?(?:br|hr|p|div|span|b|i|u|em|strong|su[bp]|code|pre|a|img|ul|ol|li|table|thead|tbody|t[rdh]|h[1-6])"
    r"(?:\s[^<>]*)?/?>",
    re.IGNORECASE,
)


def highlighter(query):
    """Match what a reader would call a hit: whole words and at least two Han characters."""
    words = [re.escape(query.strip())]
    for word in terms(query):
        if len(word) > 1 and word not in COMMON:
            words.append(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])")
    for run in re.findall(r"[\u3400-\u9fff]{2,}", query):
        words.extend(run[i : i + 2] for i in range(len(run) - 1) if run[i : i + 2] not in COMMON)
    words = [w for w in words if w] or ["(?!)"]
    return re.compile("|".join(sorted(dict.fromkeys(words), key=len, reverse=True)), re.IGNORECASE)


def snippet(body, query: str | re.Pattern[str]):
    body = re.sub(r"^#{1,6}[^\n]*\n+", "", body)
    text = re.sub(r"!?(?:\[([^\]]*)\])\([^)]+\)", r"\1", body)
    text = re.sub(r"(?m)^\s*(?:#{1,6}|[-+*>]|\d+\.)\s+|[*`$|]|~~|__|---+", " ", text)
    text = MARKUP.sub(" ", text)
    text = " ".join(text.split())
    pattern = highlighter(query) if isinstance(query, str) else query
    hit = pattern.search(text)
    start = max(0, min(len(text) - 240, hit.start() - 60)) if hit else 0
    text = text[start : start + 240]
    spans = []
    for m in pattern.finditer(text):
        if spans and spans[-1][1] == m.start():
            spans[-1][1] = m.end()
        else:
            spans.append([m.start(), m.end()])
    return text, spans


def chunk_totals(db, version, docs):
    """Count just the documents selected for the legacy response (up to 1,000)."""
    totals = {}
    for pos in range(0, len(docs), 500):
        batch = docs[pos : pos + 500]
        marks = ",".join("?" * len(batch))
        counts = db.rows(
            f"""SELECT doc_id,count(*) n FROM chunks WHERE version=?
                AND doc_id IN ({marks}) GROUP BY doc_id""",
            [version, *batch],
        )
        totals.update((row["doc_id"], row["n"]) for row in counts)
    return totals


@dataclass
class Hits:
    plan: Plan
    version: str
    rows: list[dict]
    mode: str
    reranked: bool
    notice: str | None
    timings: dict
    channels: dict

    def diagnostics(self):
        # Keep the first position, including gaps left by unpublished IDs.
        # A legacy request may return 1,000 hits across several channels.
        ranks = {row["chunk_id"]: {} for row in self.rows}
        for name, ids in self.channels.items():
            for rank, key in enumerate(ids, 1):
                if key in ranks:
                    ranks[key].setdefault(name, rank)
        return {
            "version": self.version,
            "intent": self.plan.intent,
            "subqueries": list(self.plan.parts),
            "expansions": list(self.plan.variants),
            "stages_ms": self.timings,
            "candidates": {name: len(ids) for name, ids in self.channels.items()},
            "ranking": [
                {
                    "chunk_id": row["chunk_id"],
                    "ranks": ranks[row["chunk_id"]],
                    "fusion": row["fusion"],
                    "rerank": row.get("rerank_score"),
                    "coverage": round(row["coverage"], 3),
                    "exact": sorted(row["matches"]),
                }
                for row in self.rows
            ],
        }


def retrieve(service, query, top_k, scope: SearchScope):
    db = service.db
    opts = service.settings.cfg.retrieval
    level = scope.call.level if scope.call else 0
    if level:
        opts = opts.model_copy(
            update={"max_expansions": min(opts.max_expansions, 1 if level == 1 else 0)}
        )
    start = time.monotonic()
    plan = plan_query(query, opts)
    timings = {"plan": elapsed(start)}
    start = time.monotonic()
    limit = top_k
    for attempt in range(3):
        if scope.call:
            scope.call.check()
        version, channels, mode = recall(service, plan, limit, scope, timings)
        rows = candidates(db, version, channels, scope)
        available = Counter(r["doc_id"] for r in rows.values())
        capacity = sum(min(n, opts.max_chunks_per_doc) for n in available.values())
        # A long manual can occupy every slot in both channels. Refill only
        # saturated pools and reuse the cached query vector on subsequent passes.
        if capacity >= top_k or attempt == 2:
            break
        saturated = [
            len(ids)
            for name, ids in channels.items()
            if len(ids)
            >= max(
                limit,
                opts.vector_top_k
                if name == "vector" or name.startswith("semantic_")
                else opts.bm25_top_k,
            )
        ]
        if not saturated or max(saturated) >= 1000:
            break
        limit = min(1000, max(saturated) * 4)
    timings["recall"] = elapsed(start)
    start = time.monotonic()
    ranked, scores = fuse(plan, channels, rows, opts.rrf_k)
    ranked = shortlist(ranked, rows, max(opts.rrf_top_k, top_k), opts.max_chunks_per_doc)
    timings["fusion"] = elapsed(start)
    if scope.call:
        scope.call.check()
    if level >= 2:
        rerank_scores, warning = {}, None
    else:
        if service.models.use("reranker"):
            check_publication(db, version, scope, ranked)
        rerank_scores, warning = rerank(service, plan, ranked, rows, top_k, timings, scope)
    notice = "向量模型尚未就绪，已使用关键词检索。" if mode == "keyword" and level < 3 else None
    if scope.strategy in ("skip", "live", "keyword", "graph", "global"):
        notice = None
    if level:
        reasons = ("", "已减少查询扩展和重排候选。", "已暂停扩展与重排序。", "已切换为关键词检索。")
        notice = (notice or "") + "当前负载较高，" + reasons[level]
    if warning:
        notice = (notice or "") + warning
    start = time.monotonic()
    selected = select(ranked, rows, plan, top_k, opts)
    check_publication(db, version, scope, selected)
    vector_ids = {
        key
        for channel, ids in channels.items()
        if channel == "vector" or channel.startswith("semantic_")
        for key in ids
    }
    hits = []
    for key in selected:
        row = rows[key]
        row["score"] = rerank_scores.get(key, scores[key])
        if key in rerank_scores:
            row["rerank_score"] = rerank_scores[key]
        row["source"] = "vector" if key in vector_ids else "bm25"
        hits.append(row)
    timings["selection"] = elapsed(start)
    return Hits(plan, version, hits, mode, bool(rerank_scores), notice, timings, channels)


def finish(service, hits, started, record, *, gap=None):
    duration = elapsed(started)
    hits.timings["total"] = duration
    service.models.inference.observe(hits.timings, hits.mode, hits.reranked)
    if record:
        with service.db.transaction() as conn:
            row = conn.execute(
                "INSERT INTO history(query,count,latency_ms,created_at) VALUES(?,?,?,?)",
                (hits.plan.query, len(hits.rows), duration, time.time()),
            )
            if gap:
                conn.execute(
                    "INSERT INTO knowledge_gaps(history_id,kind,fields) VALUES(?,?,?)",
                    (row.lastrowid, gap["kind"], json.dumps(gap["fields"], ensure_ascii=False)),
                )
            conn.execute("DELETE FROM history WHERE id <= (SELECT max(id)-10000 FROM history)")
    return duration


def search(
    service,
    query,
    top_k,
    folder=None,
    legacy=False,
    record=True,
    debug=False,
    *,
    reader=FULL_READER,
    filters=None,
    call=None,
):
    started = time.monotonic()
    scope = SearchScope(service.db, folder, reader, filters, call=call)
    hits = retrieve(service, query, top_k, scope)
    if legacy:
        totals = chunk_totals(
            service.db, hits.version, list(dict.fromkeys(r["doc_id"] for r in hits.rows))
        )
    items = []
    pattern = None
    for r in hits.rows:
        if pattern is None:
            pattern = highlighter(query)
        plain, spans = snippet(r["body"], pattern)
        item = {
            k: r[k]
            for k in (
                "chunk_id",
                "doc_id",
                "section_id",
                "title",
                "doc_title",
                "format",
                "page_start",
                "purge_at",
            )
        }
        item.update(
            path=json.loads(r["path"]),
            book=reference(r),
            folder={"id": r["id"], "name": r["name"]},
            deleted=r["deleted_at"] is not None,
            snippet=plain,
            highlights=spans,
            score=r["score"],
        )
        if legacy:
            # The fields and their meaning are those of the first version of this API.
            meta = {
                "title": r["doc_title"],
                "source": str(Path(r["root"]) / r["relative_path"]),
                "format": r["format"],
                "relative_path": r["relative_path"],
                "source_name": r["name"],
                "weight": r["weight"],
                "position": r["position"],
                "total_chunks": totals.get(r["doc_id"], 0),
                "hash": (r["content"] or "")[:16],
                "content_hash": hashlib.sha256(r["text"].encode()).hexdigest()[:12],
                "modified_at": int(r["signature"].split(":")[1]) / 1e9,
            }
            item.update(
                text=r["text"],
                meta=meta,
                source=r["source"],
                source_name=r["name"],
                relative_path=r["relative_path"],
                title=r["doc_title"],
            )
            if "rerank_score" in r:
                item["rerank_score"] = r["rerank_score"]
        items.append(item)
    result = {
        "query": query,
        "count": len(items),
        "items": items,
        "latency_ms": finish(service, hits, started, record),
        "mode": hits.mode,
        "reranked": hits.reranked,
        "notice": hits.notice,
    }
    if debug and not reader.restricted:
        result["diagnostics"] = hits.diagnostics()
    return result
