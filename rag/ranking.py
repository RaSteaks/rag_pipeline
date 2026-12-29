"""Intent-aware reciprocal rank fusion, full-text reranking and selection."""

import time
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from .budgets import StopQuery
from .chunking import pieces
from .config import Problem
from .inference import fingerprint
from .queries import contains, normalize, units
from .recall import elapsed


def fuse(plan, channels, rows, k):
    # Expansions share one vote so a long alias list cannot drown out the query.
    weights = {"vector": 1.0, "bm25": 1.0, "document": 1.3, "heading": 1.2, "phrase": 1.6, "pairs": 0.7}
    if plan.intent == "navigate":
        weights.update(document=2.6, heading=2.0)
    elif plan.intent in ("fact", "troubleshoot"):
        weights.update(phrase=2.2, bm25=1.3)
    elif plan.intent == "concept":
        weights["vector"] = 1.4
    scores = defaultdict(float)
    for name, ids in channels.items():
        weight = weights.get(name, 0.9 / max(1, len(plan.variants)))
        for rank, key in enumerate(ids, 1):
            if key in rows:
                scores[key] += weight * rows[key]["weight"] / (k + rank)
    for key in scores:
        row = rows[key]
        text = normalize(
            " ".join(
                (
                    row["doc_title"],
                    Path(row["relative_path"]).stem,
                    row["title"],
                    row["book_title"] or "",
                    row["text"],
                )
            )
        )
        row["matches"] = plan.matches(text) if plan.literals or plan.aliases else set()
        row["coverage"] = len(plan.concepts.intersection(units(text))) / max(1, len(plan.concepts))
        row["facets"] = {
            i
            for i, part in enumerate(plan.parts)
            if contains(text, part)
            or any(g[0] in row["matches"] and any(contains(part, v) for v in g) for g in plan.aliases)
        }
        row["full_phrase"] = any(p in text for p in plan.phrases)
        scores[key] *= 1 + 0.4 * row["coverage"] + 0.6 * row["full_phrase"]
        row["fusion"] = scores[key]
    ranked = sorted(scores, key=lambda key: (len(rows[key]["matches"]), scores[key]), reverse=True)
    # When a short Chinese term has a verbatim hit, incidental single characters
    # (e.g. 行政管理 for 色彩管理) should not fill the rest of a lexical result page.
    if (
        len(plan.phrases) == 1
        and len(plan.phrases[0]) <= 8
        and any(rows[k]["full_phrase"] for k in ranked)
    ):
        semantic = set(channels.get("vector", ()))
        ranked = [
            k
            for k in ranked
            if k in semantic
            or rows[k]["matches"]
            or rows[k]["coverage"] >= 0.5
            or rows[k]["full_phrase"]
        ]
    return ranked, scores


def shortlist(ranked, rows, limit, per_doc):
    # Never truncate the fused pool before applying the document cap. Keep
    # overflow as reranking alternatives if there are fewer distinct documents.
    counts = Counter()
    chosen, overflow = [], []
    # A large number of passages about the first operand should not remove
    # the only hit for the second operand before the reranker can see it.
    covered = set()
    first = []
    for key in ranked:
        if rows[key]["facets"] - covered:
            first.append(key)
            covered.update(rows[key]["facets"])
    if first:
        ranked = first + [key for key in ranked if key not in first]
    for key in ranked:
        doc = rows[key]["doc_id"]
        if counts[doc] < per_doc:
            counts[doc] += 1
            chosen.append(key)
            if len(chosen) == limit:
                break
        else:
            overflow.append(key)
    return chosen + overflow[: limit - len(chosen)]


def score_pairs(service, model, query, batch, rows, timings, scope):
    cache = service.models.inference.scores
    query_id = fingerprint(query)
    limit = model.profile["max_input_tokens"]
    cache_keys = {k: (model, scope.key, query_id, fingerprint(rows[k]["text"]), limit) for k in batch}
    results = {}
    pending = []
    unique = {}
    for key in batch:
        if unique.setdefault(cache_keys[key], key) != key:
            continue
        score = cache.get(cache_keys[key])
        if score is None:
            pending.append(key)
        else:
            results[key] = score

    def scored():
        return {
            k: results[unique[token]] for k, token in cache_keys.items() if unique[token] in results
        }

    if not pending:
        return scored()
    start = time.monotonic()
    prefix = query + "\n"
    cfg = service.settings.cfg
    folders = {rows[k]["id"] for k in pending}

    def check():
        if service.models.use("reranker") is not model:
            raise Problem("重排模型已切换。")
        if service.settings.cfg is not cfg and not folders.issubset(scope.visible_ids(service.db)):
            raise Problem("搜索期间文档或可见范围已改变，请重试。", 409)

    def count(text):
        check()
        return model.count(text)

    if len(prefix) > limit * 16:
        return scored()
    lengths = {}
    for pos in range(0, len(pending), 32):
        keys = [k for k in pending[pos : pos + 32] if len(rows[k]["text"]) + len(prefix) <= limit * 16]
        pairs = [prefix + rows[k]["text"] for k in keys]
        if getattr(model, "batch_tokenize", False):
            sizes = model.count_many(pairs, check=check)
        else:
            sizes = map(count, pairs)
        lengths.update(zip(keys, sizes, strict=True))
    groups = {}
    prefix_size = None
    for key in pending:
        text = rows[key]["text"]
        if lengths.get(key, limit + 1) <= limit:
            groups[key] = [text]
            continue
        # Score every piece or leave this candidate at its fusion rank. Limit
        # pathological expansion for a very long query with little room left.
        if prefix_size is None:
            prefix_size = count(prefix)
        if prefix_size >= limit:
            continue
        try:
            parts = list(islice(pieces(text, prefix, count, limit), 9))
        except Problem as exc:
            if exc.status != 422:
                raise
            continue
        if 0 < len(parts) <= 8:
            groups[key] = parts
    timings["rerank_tokenize"] = elapsed(start)
    inputs = [(key, part) for key, group in groups.items() for part in group]
    start = time.monotonic()
    size = cfg.reranker.max_candidates
    for pos in range(0, len(inputs), size):
        check()
        request = inputs[pos : pos + size]
        if scope.call:
            scope.call.model_request()
        scores = model.rank(query, [part for _, part in request])
        for i, (key, _) in enumerate(request):
            results[key] = max(results.get(key, -float("inf")), scores[i])
    timings["rerank"] = elapsed(start)
    for key in groups:
        cache.put(cache_keys[key], results[key])
    return scored()


def rerank(service, plan, ranked, rows, top_k, timings, scope):
    models = service.models
    model = models.use("reranker")
    if not model or not ranked:
        return {}, None
    result = {}
    if models.circuit["until"] <= time.time():
        limit = service.settings.cfg.reranker.max_candidates
        if scope.call and scope.call.level:
            limit = min(limit, max(top_k, 4))
        if plan.intent == "fact" and rows[ranked[0]]["matches"]:
            limit = min(limit, max(8, top_k))
        try:
            result = score_pairs(service, model, plan.query, ranked[:limit], rows, timings, scope)
            if result:
                models.circuit = {"failures": 0, "until": 0.0}
        except StopQuery:
            raise
        except (Problem, OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError):
            if scope.call:
                scope.call.model_failed = True
            if models.use("reranker") is model:
                models.rerank_failed()
    if not result:
        return {}, "重排暂不可用，已保留融合排序。"
    # Only scored slots trade places. Fusion and cross-encoder scores have
    # unrelated scales, and a different version must not outrank an exact hit.
    ordered = iter(sorted(result, key=result.get, reverse=True))
    ranked[:] = [next(ordered) if k in result else k for k in ranked]
    ranked.sort(key=lambda k: len(rows[k]["matches"]), reverse=True)
    warning = None
    if len(result) < min(limit, len(ranked)):
        warning = "部分候选超过重排上限，已保留其融合排序。"
    return result, warning


def select(ranked, rows, plan, top_k, opts):
    """Greedy MMR using lexical Jaccard similarity, also available without a model."""
    selected = []
    counts = Counter()
    facets = set()
    # Bound quadratic work for bulk legacy requests. Even there the hard
    # per-document cap and the original rank order still apply.
    window = min(len(ranked), 100) if top_k <= 50 and opts.diversity else 0
    features = {k: units(rows[k]["body"]) for k in ranked[:window]}
    novelty = dict.fromkeys(features, 0.0)
    positions = {k: i for i, k in enumerate(ranked)}

    def priority(key):
        item = rows[key]
        relevance = 1 / (1 + positions[key] * 0.15)
        return (
            len(item["matches"]),
            bool(item["facets"] - facets),
            relevance - opts.diversity * novelty[key],
        )

    pool = list(features)
    while pool and len(selected) < top_k:
        key = max(pool, key=priority)
        selected.append(key)
        facets.update(rows[key]["facets"])
        counts[rows[key]["doc_id"]] += 1
        pool = [k for k in pool if k != key and counts[rows[k]["doc_id"]] < opts.max_chunks_per_doc]
        for k in pool:
            a, b = features[k], features[key]
            overlap = len(a & b)
            similarity = overlap / max(1, len(a) + len(b) - overlap)
            novelty[k] = max(novelty[k], similarity)
    for key in ranked[window:]:
        if len(selected) >= top_k:
            break
        doc = rows[key]["doc_id"]
        if counts[doc] < opts.max_chunks_per_doc:
            selected.append(key)
            counts[doc] += 1
    return selected
