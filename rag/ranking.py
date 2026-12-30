"""Intent-aware reciprocal rank fusion, full-text reranking and selection."""

import time
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from typing import NamedTuple

from . import native
from .budgets import StopQuery
from .chunking import pieces
from .config import Problem
from .inference import fingerprint
from .queries import normalize, normalized_identifiers, normalized_units, units
from .recall import elapsed


class FusionFeatures(NamedTuple):
    weight: float
    matches: int
    coverage: float
    phrase: bool
    semantic: bool


def fuse(plan, channels, rows, k):
    # Expansions share one vote so a long alias list cannot drown out the query.
    weights = {
        "vector": 1.0,
        "bm25": 1.0,
        "document": 1.3,
        "heading": 1.2,
        "phrase": 1.6,
        "pairs": 0.7,
        "joint": 2.6,
    }
    if plan.intent == "navigate":
        weights.update(document=2.6, heading=2.0)
    elif plan.intent in ("fact", "troubleshoot"):
        weights.update(phrase=2.2, bm25=1.3)
    elif plan.intent == "concept":
        weights["vector"] = 1.4
    expansion = 0.9 / max(1, len(plan.variants))
    votes = [(weights.get(name, expansion), ids) for name, ids in channels.items()]
    # Use the same entity and detail requirements as the evidence check.
    # At most four parts fit in a bit mask through both ranking passes.
    parts = [plan.requirement(part) for part in plan.parts]
    short = len(plan.phrases) == 1 and len(plan.phrases[0]) <= 8
    semantic = set(channels.get("vector", ())) if short else set()
    features = {}
    stems = {}
    for key, row in rows.items():
        path = row["relative_path"]
        if path not in stems:
            stems[path] = Path(path).stem
        text = normalize(
            " ".join(
                (
                    row["doc_title"],
                    stems[path],
                    row["title"],
                    row["book_title"] or "",
                    row["text"],
                )
            )
        )
        found = normalized_identifiers(text) if plan.literals or plan.aliases else None
        matches = plan.matches(text, found)
        row["matches"] = matches
        covered = normalized_units(text, plan.concepts)
        row["coverage"] = len(covered) / max(1, len(plan.concepts))
        row["facets"] = sum(
            1 << i for i, part in enumerate(parts) if part.covered(text, covered, matches)
        )
        row["full_phrase"] = any(p in text for p in plan.phrases)
        features[key] = FusionFeatures(
            row["weight"], len(matches), row["coverage"], row["full_phrase"], key in semantic
        )
    if native.core:
        ranked, scores = native.core.fuse(votes, features, k, short)
    else:
        ranked, scores = _fuse(votes, features, k, short)
    for key, score in scores.items():
        rows[key]["fusion"] = score
    return ranked, scores


def _fuse(votes, features, k, short):
    scores = defaultdict(float)
    for weight, ids in votes:
        for rank, key in enumerate(ids, 1):
            if key in features:
                scores[key] += weight * features[key].weight / (k + rank)
    for key in scores:
        item = features[key]
        scores[key] *= 1 + 0.4 * item.coverage + 0.6 * item.phrase
    ranked = sorted(scores, key=lambda key: (features[key].matches, scores[key]), reverse=True)
    # A short verbatim Chinese hit should suppress incidental single characters.
    if short and any(features[key].phrase for key in ranked):
        ranked = [
            key
            for key in ranked
            if (item := features[key]).matches or item.coverage >= 0.5 or item.phrase or item.semantic
        ]
    return ranked, scores


def shortlist(ranked, rows, limit, per_doc):
    counts = Counter()
    chosen, overflow = [], []
    # Only reserve a facet once its witness fits the document cap. Otherwise
    # an overflowing manual can hide the only eligible hit for a second product.
    covered = 0
    first = set()
    for key in ranked:
        row = rows[key]
        if row["facets"] & ~covered and counts[row["doc_id"]] < per_doc:
            first.add(key)
            chosen.append(key)
            covered |= row["facets"]
            counts[row["doc_id"]] += 1
            if len(chosen) == limit:
                return chosen
    for key in ranked:
        if key in first:
            continue
        doc = rows[key]["doc_id"]
        if counts[doc] < per_doc:
            counts[doc] += 1
            chosen.append(key)
            if len(chosen) == limit:
                return chosen
        else:
            overflow.append(key)
    # Keep alternatives for the reranker without relaxing the final hard cap.
    return chosen + overflow[: limit - len(chosen)]


def score_pairs(service, model, query, batch, rows, timings, scope, results):
    """Publish a candidate score only when all its parts have succeeded."""
    cache = service.models.inference.scores
    query_id = fingerprint(query)
    limit = model.profile["max_input_tokens"]
    duplicates = defaultdict(list)
    for key in batch:
        token = (model, scope.model_key, query_id, fingerprint(rows[key]["text"]), limit)
        duplicates[token].append(key)
    pending = []
    cache_keys = {}
    for token, keys in duplicates.items():
        score = cache.get(token)
        if score is not None:
            results.update(dict.fromkeys(keys, score))
            continue
        pending.append(keys[0])
        cache_keys[keys[0]] = token
    if not pending:
        return
    start = time.monotonic()
    prefix = query + "\n"
    cfg = service.settings.cfg
    folders = {rows[k]["id"] for k in pending}

    def check():
        if scope.call:
            scope.call.check()
        if service.models.use("reranker") is not model:
            raise Problem("重排模型已切换。", 409)
        if service.settings.cfg is not cfg and not folders.issubset(scope.visible_ids(service.db)):
            raise Problem("搜索期间文档或可见范围已改变，请重试。", 409)

    def count(text):
        check()
        return model.count(text)

    if len(prefix) > limit * 16:
        return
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
    best = -float("inf")
    try:
        for pos in range(0, len(inputs), size):
            check()
            request = inputs[pos : pos + size]
            if scope.call:
                scope.call.model_request()
            scores = model.rank(query, [part for _, part in request])
            for i, (key, _) in enumerate(request):
                best = max(best, scores[i])
                # Parts are contiguous but may span multiple model requests.
                following = pos + i + 1
                if following == len(inputs) or inputs[following][0] != key:
                    token = cache_keys[key]
                    cache.put(token, best)
                    results.update(dict.fromkeys(duplicates[token], best))
                    best = -float("inf")
    finally:
        timings["rerank"] = elapsed(start)


def rerank(service, plan, ranked, rows, top_k, timings, scope):
    models = service.models
    model = models.use("reranker")
    if not model or not ranked:
        return {}, None
    unavailable = "重排暂不可用，已保留融合排序。"
    if models.circuit["until"] > time.time():
        return {}, unavailable
    limit = service.settings.cfg.reranker.max_candidates
    if scope.call and scope.call.level:
        limit = min(limit, max(top_k, 4))
    if plan.intent == "fact" and rows[ranked[0]]["matches"]:
        limit = min(limit, max(8, top_k))
    result = {}
    warning = None
    try:
        score_pairs(service, model, plan.query, ranked[:limit], rows, timings, scope, result)
    except StopQuery:
        raise
    except (Problem, OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError) as exc:
        if isinstance(exc, Problem) and exc.status == 409:
            raise
        models.inference.record(rerank_failures=1)
        if scope.call:
            scope.call.model_failed = True
        if models.use("reranker") is model:
            models.rerank_failed()
        warning = "部分重排请求失败，未完整评分的候选已保留融合排序。"
    else:
        if result:
            models.circuit = {"failures": 0, "until": 0.0}
    if not result:
        return {}, unavailable
    # Only scored slots trade places. Fusion and cross-encoder scores have
    # unrelated scales, and a different version must not outrank an exact hit.
    # Ties follow fusion order even when cache hits completed first.
    ordered = iter(sorted((k for k in ranked if k in result), key=result.get, reverse=True))
    ranked[:] = [next(ordered) if k in result else k for k in ranked]
    ranked.sort(key=lambda k: len(rows[k]["matches"]), reverse=True)
    if not warning and len(result) < min(limit, len(ranked)):
        warning = "部分候选超过重排上限，已保留其融合排序。"
    return result, warning


def select(ranked, rows, plan, top_k, opts):
    """Greedy MMR using lexical Jaccard similarity, also available without a model."""
    # Bound quadratic work for bulk legacy requests. Even there the hard
    # per-document cap and the original rank order still apply.
    window = min(len(ranked), 100) if top_k <= 50 and opts.diversity else 0
    if native.core:
        docs = {}
        items = []
        for key in ranked:
            row = rows[key]
            doc = docs.setdefault(row["doc_id"], len(docs))
            items.append((doc, len(row["matches"]), row["facets"], row["body"]))
        order = native.core.select(
            tuple(items), top_k, opts.max_chunks_per_doc, window, opts.diversity, units
        )
        return [ranked[i] for i in order]
    selected = []
    counts = Counter()
    facets = 0
    features = {k: units(rows[k]["body"]) for k in ranked[:window]}
    novelty = dict.fromkeys(features, 0.0)
    positions = {k: i for i, k in enumerate(ranked)}

    def priority(key):
        item = rows[key]
        relevance = 1 / (1 + positions[key] * 0.15)
        return (
            len(item["matches"]),
            bool(item["facets"] & ~facets),
            relevance - opts.diversity * novelty[key],
        )

    pool = list(features)
    while pool and len(selected) < top_k:
        key = max(pool, key=priority)
        selected.append(key)
        facets |= rows[key]["facets"]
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
