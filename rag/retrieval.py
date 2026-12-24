import hashlib
import json
import re
import time
from collections import Counter, defaultdict

from .book_views import reference
from .config import Problem

# Remove real markup only. vector<int> and <name> are content.
MARKUP = re.compile(
    r"</?(?:br|hr|p|div|span|b|i|u|em|strong|su[bp]|code|pre|a|img|ul|ol|li|table|thead|tbody|t[rdh]|h[1-6])"
    r"(?:\s[^<>]*)?/?>",
    re.IGNORECASE,
)


COMMON = """
the and for with that this from are was were does did how many what which when where who why
is it in on of to an as at be by do or if can has have not between into about
什么 哪些 哪个 怎么 怎样 如何 为什 是什 么是 多少 用的 的是 了哪 可以 是否
"""
COMMON = set(COMMON.split())


def identifiers(text):
    # Keep structured literals as single BM25 terms in addition to their parts.
    # A prefix of a longer codec string or version is not an exact match.
    return set(
        re.findall(
            r"(?<![\w.])[a-z0-9]+(?:(?:[._]|->)[a-z0-9]+)+(?![a-z0-9_]|\.[a-z0-9])", text.casefold()
        )
    )


def terms(text):
    # FTS5 unicode61 otherwise treats an entire Chinese sentence as one term.
    return re.findall(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+", text.lower()) + sorted(identifiers(text))


def fuse(channels, k, weights):
    scores = defaultdict(float)
    for channel in channels:
        for rank, key in enumerate(channel, 1):
            scores[key] += weights.get(key, 1) / (k + rank)
    return sorted(scores, key=scores.get, reverse=True), scores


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


def snippet(body, query):
    body = re.sub(r"^#{1,6}[^\n]*\n+", "", body)
    text = re.sub(r"!?(?:\[([^\]]*)\])\([^)]+\)", r"\1", body)
    text = re.sub(r"(?m)^\s*(?:#{1,6}|[-+*>]|\d+\.)\s+|[*`$|]|~~|__|---+", " ", text)
    text = MARKUP.sub(" ", text)
    text = " ".join(text.split())
    pattern = highlighter(query)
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


def search(service, query, top_k, folder=None, legacy=False, record=True):
    started = time.monotonic()
    db = service.db
    cfg = service.settings.cfg
    opts = cfg.retrieval
    # A single snapshot always pairs the active collection with its own model.
    with db.lock:
        version = db.version()
        embed = service.models.use("embedding")
        # Disabled folders and vectors awaiting cleanup would crowd out usable hits.
        folders = [r["id"] for r in db.rows("SELECT id FROM folders WHERE enabled=1")]
        everything = len(folders) == db.count("folders") and not db.one(
            "SELECT 1 FROM documents WHERE folder_id IS NULL LIMIT 1"
        )
    if folder:
        folders = [folder] if folder in folders else []
        everything = False
    vector = []
    mode = "keyword"
    notice = "向量模型尚未就绪，已使用关键词检索。"
    if version != "keyword" and embed:
        from chromadb.errors import ChromaError

        try:
            v = embed.embed([query], True)[0]
            collection = service.index.collection(version)
            if folders and collection.count():
                vector = collection.query(
                    query_embeddings=[v],
                    n_results=min(collection.count(), max(top_k, opts.vector_top_k)),
                    where=None if everything else {"folder_id": {"$in": folders}},
                    include=[],
                )["ids"][0]
            mode = "hybrid"
            notice = None
        except (
            Problem,
            ChromaError,
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
        ) as exc:
            if not isinstance(exc, Problem):
                service.index.suspect = True
            service.db.log("向量检索失败，已切换为关键词检索。", "WARNING")
    # SQLite limits the size of an expression. Real questions stay far below this.
    tokens = list(dict.fromkeys(terms(query)))[:200]
    lexical = []
    if tokens:
        match = " OR ".join('"' + t + '"' for t in tokens)
        lexical = [
            r["chunk_id"]
            for r in db.rows(
                """SELECT c.chunk_id FROM keywords
          JOIN chunks c ON c.rowid=keywords.rowid JOIN documents d ON d.doc_id=c.doc_id
          JOIN folders f ON f.id=d.folder_id WHERE keywords MATCH ? AND c.version=? AND f.enabled=1
          AND (? IS NULL OR f.id=?) ORDER BY rank LIMIT ?""",
                (match, version, folder, folder, max(top_k, opts.bm25_top_k)),
            )
        ]
    keys = list(set(vector + lexical))
    rows = {}
    for pos in range(0, len(keys), 500):
        batch = keys[pos : pos + 500]
        for row in db.rows(
            """SELECT c.*,s.title,s.path,d.title doc_title,d.format,d.relative_path,d.purge_at,
            d.deleted_at,d.content,d.signature,f.name,f.path root,f.id,f.weight,d.book_id,b.title book_title FROM chunks c
            JOIN sections s ON s.section_id=c.section_id JOIN documents d ON d.doc_id=c.doc_id
            JOIN folders f ON f.id=d.folder_id LEFT JOIN books b ON b.book_id=d.book_id
            WHERE f.enabled=1 AND c.version=? AND c.chunk_id IN ("""
            + ",".join("?" * len(batch))
            + ")",
            [version, *batch],
        ):
            rows[row["chunk_id"]] = row
    ranked, scores = fuse([vector, lexical], opts.rrf_k, {k: r["weight"] for k, r in rows.items()})
    ranked = [key for key in ranked if key in rows]
    literals = identifiers(query)
    exact = {}
    if literals:
        for key in ranked:
            exact[key] = len(literals & identifiers(rows[key]["text"]))
        ranked.sort(key=exact.get, reverse=True)
    ranked = ranked[: max(opts.rrf_top_k, top_k)]
    rerank_scores = {}
    models = service.models
    reranker = models.use("reranker")
    if reranker and ranked:
        # After repeated failures searches stop waiting for the timeout for a while.
        result = None
        if models.circuit["until"] <= time.time():
            batch = ranked[: cfg.reranker.max_candidates]
            texts = [rows[k]["text"] for k in batch]
            limit = reranker.profile["max_input_tokens"]
            try:
                # Reject overlong pairs as a unit. Never silently score a prefix.
                if all(reranker.count(query + "\n" + t) <= limit for t in texts):
                    result = reranker.rank(query, texts)
                    models.circuit = {"failures": 0, "until": 0.0}
            except (Problem, OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError):
                models.rerank_failed()
        if result:
            # Beyond max_candidates the score is still the fusion score.
            rerank_scores = {k: result[i] for i, k in enumerate(batch)}
            scores.update(rerank_scores)
            ranked[: len(batch)] = sorted(batch, key=scores.get, reverse=True)
        else:
            notice = (notice or "") + "重排暂不可用，已保留融合排序。"
    if exact:
        # A cross-encoder may rate a different version highly. Keep exact identifiers
        # ahead of semantic neighbours and rerank within each group.
        ranked.sort(key=exact.get, reverse=True)
    items = []
    seen = Counter()
    for key in ranked:
        r = rows[key]
        if seen[r["doc_id"]] >= opts.max_chunks_per_doc:
            continue
        seen[r["doc_id"]] += 1
        plain, spans = snippet(r["body"], query)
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
            score=scores[key],
        )
        if legacy:
            from pathlib import Path

            # The fields and their meaning are those of the first version of this API.
            meta = {
                "title": r["doc_title"],
                "source": str(Path(r["root"]) / r["relative_path"]),
                "format": r["format"],
                "relative_path": r["relative_path"],
                "source_name": r["name"],
                "weight": r["weight"],
                "position": r["position"],
                "total_chunks": db.count("chunks", "version=? AND doc_id=?", (version, r["doc_id"])),
                "hash": (r["content"] or "")[:16],
                "content_hash": hashlib.sha256(r["text"].encode()).hexdigest()[:12],
                "modified_at": int(r["signature"].split(":")[1]) / 1e9,
            }
            item.update(
                text=r["text"],
                meta=meta,
                source="vector" if key in vector else "bm25",
                source_name=r["name"],
                relative_path=r["relative_path"],
                title=r["doc_title"],
            )
            if key in rerank_scores:
                item["rerank_score"] = rerank_scores[key]
        items.append(item)
        if len(items) >= top_k:
            break
    elapsed = round((time.monotonic() - started) * 1000, 2)
    if record:
        db.write(
            "INSERT INTO history(query,count,latency_ms,created_at) VALUES(?,?,?,?)",
            (query, len(items), elapsed, time.time()),
        )
        db.write("DELETE FROM history WHERE id <= (SELECT max(id)-10000 FROM history)")
    return {
        "query": query,
        "count": len(items),
        "items": items,
        "latency_ms": elapsed,
        "mode": mode,
        "reranked": bool(rerank_scores),
        "notice": notice,
    }
