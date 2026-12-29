"""End-to-end regressions for the public search and evidence contracts."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from test_index import Model

from rag.api.library import ContextRequest
from rag.blocks import block, sections
from rag.chunking import chunk
from rag.config import Problem
from rag.context import build_context
from rag.jobs import Progress
from rag.llama import Client
from rag.models import external
from rag.queries import identifiers
from rag.ranking import shortlist
from rag.retrieval import search
from rag.service import Service


def test_full_terms_and_their_fallbacks(books, service, job):
    (books / "manual.md").write_text(
        "# 版本7.2.5\n\nX-T5 的色彩管理功能。\n\n# 版本7.2.50\n\nX-T50 更新。", encoding="utf8"
    )
    (books / "office.txt").write_text("行政管理人员的工作流程。", encoding="utf8")
    (books / "codec.txt").write_text("HEVC encoding mode")
    service.watch.scan(job)
    assert identifiers("版本7.2.5修好了，检查X-T5。") == {"7.2.5", "x-t5"}
    assert "x-t5" not in identifiers("X-T50")
    assert "7.2.5" not in identifiers("a.7.2.5.1")
    hits = search(service, "色彩管理", 10, debug=True)
    assert [h["doc_title"] for h in hits["items"]] == ["manual"]
    assert "phrase" in hits["diagnostics"]["ranking"][0]["ranks"]
    assert search(service, "版本7.2.5修复了什么", 1)["items"][0]["title"] == "版本7.2.5"
    assert search(service, "H.265", 2)["items"][0]["doc_title"] == "codec"
    assert search(service, "X-T5", 1)["items"][0]["title"] == "版本7.2.5"
    assert search(service, "X-T50", 1)["items"][0]["title"] == "版本7.2.50"


def test_labels_follow_moves_book_renames_and_restarts(books, settings):
    file = books / "AX3000.txt"
    file.write_text("Hold reset for five seconds.")
    (books / "book").mkdir()
    (books / "book/SUMMARY.md").write_text("* [Intro](a.md)\n* [Details](b.md)")
    for name in ("a", "b"):
        (books / "book" / f"{name}.md").write_text("A chapter")
    service = Service(settings)
    try:
        service.watch.scan(service.models.progress())
        hit = search(service, "AX3000", 1, debug=True)
        assert hit["count"] == 1
        assert "document" in hit["diagnostics"]["ranking"][0]["ranks"]
        file.rename(books / "BX9000.txt")
        service.watch.scan(service.models.progress())
        assert not search(service, "AX3000", 1)["count"]
        assert search(service, "BX9000", 1)["items"][0]["doc_id"] == hit["items"][0]["doc_id"]
        service.db.write("UPDATE books SET title='UniqueBook'")
        assert search(service, "UniqueBook", 1)["items"][0]["book"]["title"] == "UniqueBook"
        # An upgrade with missing label rows needs neither a source scan nor inference.
        service.db.write("DELETE FROM doc_labels")
    finally:
        service.close()
    service = Service(settings)
    try:
        assert search(service, "BX9000", 1)["count"] == 1
        service.watch.change(service.watch.folders()[0]["id"], {"enabled": False})
        assert not search(service, "BX9000", 1)["count"]
        assert not search(service, "UniqueBook", 1)["count"]
    finally:
        service.close()


def test_refill_beyond_a_saturated_document(books, service, job):
    (books / "dense.md").write_text("\n\n".join(f"# Part {i}\n\nshared " * 2 for i in range(45)))
    for i in range(9):
        (books / f"notes{i}.txt").write_text(f"shared {i} " + "a longer description " * 30)
    service.watch.scan(job)
    data = search(service, "shared", 10, debug=True)
    assert len(data["items"]) == 10
    assert len({h["doc_id"] for h in data["items"]}) >= 9
    assert sum(item["doc_title"] == "dense" for item in data["items"]) <= 2
    assert data["diagnostics"]["candidates"]["bm25"] > 30


def test_query_expansion_is_bounded_and_optional(books, service, job):
    (books / "notes.txt").write_text("f-stop and aperture")
    service.watch.scan(job)
    service.settings.save(retrieval={"aliases": {"光圈": ["aperture", "f-stop"]}, "max_expansions": 1})
    hits = search(service, "光圈", 5, debug=True)
    assert hits["count"] == 1 and hits["diagnostics"]["expansions"] == ["aperture"]
    service.settings.save(retrieval={"max_expansions": 0})
    assert search(service, "光圈", 5)["count"] == 0


def test_reranking_splits_whole_pairs_and_caches_successes(service, job, books):
    for i, text in enumerate(["shared short", "shared second", "shared " + "x " * 100 + "finalword"]):
        (books / f"{i}.txt").write_text(text)
    service.watch.scan(job)
    model = Model()
    model.profile["max_input_tokens"] = 64
    service.models.clients["reranker"] = model
    data = search(service, "shared", 3, legacy=True, debug=True)
    assert data["reranked"] and all("rerank_score" in i for i in data["items"])
    assert len(model.ranked) > 3 and all(len("shared\n" + t) <= 64 for t in model.ranked)
    assert "finalword" in "".join(model.ranked)
    model.ranked.clear()
    assert search(service, "shared", 3)["reranked"] and not model.ranked
    assert service.models.inference.scores.stats()["hits"] == 3
    # Replacement clients cannot inherit the previous model's scores.
    other = Model()
    service.models.replace("reranker", other)
    assert search(service, "shared", 3)["reranked"] and len(other.ranked) == 3


def test_batch_tokenizer_checks_shape_and_falls_back(settings, monkeypatch):
    settings.save(reranker={"batch_tokenize": True})
    client = Client(settings, external("reranker", "http://localhost:9900", "test"))
    calls = []

    def request(path, payload):
        calls.append(payload["content"])
        if calls == [["alpha", "beta"]]:
            return {"tokens": [[10, 11], [12]]}
        return {"tokens": [10, 11, 12]}

    monkeypatch.setattr(client, "post", request)
    try:
        assert client.count_many(["alpha", "beta"]) == [2, 1]
        assert calls == [["alpha", "beta"]]
        assert client.count_many(["a", "b", "c"]) == [3, 3, 3]
        assert client.count_many(["d", "e"]) == [3, 3]
        assert calls[-5:] == ["a", "b", "c", "d", "e"]
    finally:
        client.close()


def test_parallel_recall_and_cached_vectors_still_respect_scope(books, service, job, monkeypatch):
    (books / "a.txt").write_text("needle")
    service.watch.scan(job)
    model = Model()
    service.models.clients["candidate"] = model
    service.index.build(job, 100)
    from rag import recall

    started = threading.Event()
    requested = threading.Event()
    lexical = recall.lexical
    embed = model.embed

    def slow_lexical(*args):
        started.set()
        assert requested.wait(3)
        return lexical(*args)

    def overlapping(texts, query=False):
        assert query and started.wait(3)
        requested.set()
        return embed(texts, query)

    monkeypatch.setattr(recall, "lexical", slow_lexical)
    monkeypatch.setattr(model, "embed", overlapping)
    assert search(service, "needle", 1)["mode"] == "hybrid"
    monkeypatch.setattr(model, "embed", lambda *a: pytest.fail("expected a cache hit"))
    assert search(service, "needle", 1)["count"] == 1
    service.watch.change(service.watch.folders()[0]["id"], {"enabled": False})
    assert not search(service, "needle", 1)["count"]


def test_disabling_a_folder_during_rerank_rejects_stale_hits(books, service, job):
    (books / "a.txt").write_text("needle")
    service.watch.scan(job)
    model = Model()
    started, release = threading.Event(), threading.Event()

    def pause(query, texts):
        started.set()
        assert release.wait(5)
        return {0: 1.0}

    model.rank = pause
    service.models.clients["reranker"] = model
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(search, service, "needle", 1)
        try:
            assert started.wait(5)
            service.watch.change(service.watch.folders()[0]["id"], {"enabled": False})
        finally:
            release.set()
        with pytest.raises(Problem) as error:
            result.result()
    assert error.value.status == 409


def test_adaptive_boundaries_keep_lists_and_code_whole():
    blocks = [
        block("Notes"),
        block("1. step one\n2. step two", "list"),
        block("x = 42", "code"),
        block("tail"),
    ]
    outline = sections(blocks)
    assert [c["body"] for c in chunk(outline, len, 256)] == [b["markdown"] for b in blocks]
    assert len(chunk(outline, len, 256, adaptive=False)) == 1


def test_incremental_reuse_rebases_ids_and_restores_missing_vectors(books, service, job):
    path = books / "guide.md"
    path.write_text("# Stable\n\nintro\n\n# Other\n\nsecond\n\n# Change\n\nold")
    service.watch.scan(job)

    class Counting(Model):
        def __init__(self):
            super().__init__()
            self.inputs = []
            self.tokens = []

        def count(self, text):
            self.tokens.append(text)
            return len(text)

        def embed(self, texts, query=False):
            self.inputs.extend(texts)
            return super().embed(texts, query)

    model = Counting()
    service.models.clients["candidate"] = model
    version = service.index.build(job, 200)["version"]
    collection = service.index.collection(version)
    old = service.db.rows("SELECT chunk_id,section_id FROM chunks ORDER BY position")
    collection.delete(ids=[old[1]["chunk_id"]])
    model.inputs.clear()
    model.tokens.clear()
    path.write_text(path.read_text().replace("old", "brand new"))
    assert service.watch.scan(job)["indexed_files"] == 1
    assert len(model.inputs) == 2 and any("second" in item for item in model.inputs)
    assert all("intro" not in item and "second" not in item for item in model.tokens)
    rows = service.db.rows("SELECT * FROM chunks ORDER BY position")
    assert all(row["section_id"] not in {r["section_id"] for r in old} for row in rows)
    assert set(collection.get()["ids"]) == {row["chunk_id"] for row in rows}
    for row in rows:
        for block_id in json.loads(row["block_ids"]):
            assert (
                service.db.one("SELECT section_id FROM blocks WHERE block_id=?", (block_id,))[
                    "section_id"
                ]
                == row["section_id"]
            )
    assert service.models.inference.counts["vectors_reused"] == 1
    assert service.models.inference.counts["sections_reused"] == 2


def test_document_format_belongs_to_the_index_version(books, service, job):
    path = books / "a.txt"
    path.write_text("a short text")
    service.watch.scan(job)
    model = Model("multilingual-e5-base")
    sent = []
    embed = model.embed

    def record(texts, query=False):
        sent.extend(texts)
        return embed(texts, query)

    model.embed = record
    service.models.clients["candidate"] = model
    first = service.index.build(job, 80)["version"]
    assert sent[0].startswith("passage: ")
    row = service.db.one("SELECT text,tokens FROM chunks")
    assert not row["text"].startswith("passage: ") and row["tokens"] == len(sent[0]) <= 80
    service.settings.save(embedding={"document_prefix": "item: "})
    assert service.index.plan(estimate=False)["needs_rebuild"]
    path.write_text("new text")
    service.watch.scan(job)
    assert sent[-1].startswith("passage: ")
    second = service.index.build(job, 80)["version"]
    assert first != second and sent[-1].startswith("item: ")
    path.write_text("different text")
    service.watch.scan(job)
    service.index.build(job, version=first)
    assert sent[-1].startswith("passage: ")


def test_context_restores_parent_and_neighbours_with_citations(books, service, job):
    (books / "manual.md").write_text(
        "# Root\n\nprerequisite\n\n## Setup\n\nintro\n\n- needle\n\nnext step\n\n## Other\n\nnot relevant"
    )
    service.watch.scan(job)
    ctx = build_context(service, ContextRequest(query="needle", top_k=1))
    assert ctx["answerable"] and len(ctx["evidence"]) == 2
    body, parent = ctx["evidence"]
    assert body["path"] == ["Root", "Setup"] and parent["path"] == ["Root"]
    assert [s["kind"] for s in body["sources"]] == ["neighbor", "hit", "neighbor"]
    assert "intro" in ctx["context"] and "next step" in ctx["context"]
    assert "prerequisite" in ctx["context"] and "not relevant" not in ctx["context"]
    assert body["section_id"] in body["url"] and len(body["chunk_ids"]) == 3
    assert body["url"].endswith("&chunk=" + body["sources"][1]["chunk_id"])
    assert "manual / Root / Setup" in ctx["context"]


def test_excluded_hit_cannot_leave_its_neighbors_or_parent_in_the_packet(books, service, job):
    for name in ("first", "other"):
        (books / f"{name}.md").write_text(
            f"# {name} root\n\n## Details\n\n{name} intro\n\n- needle {name} "
            + "x" * 120
            + f"\n\n{name} tail"
        )
    service.watch.scan(job)
    packet = build_context(service, ContextRequest(query="needle", top_k=2, max_tokens=240))
    assert packet["budget"]["truncated"]
    evidence = packet["evidence"]
    assert len({item["doc_id"] for item in evidence}) == 1
    assert [s["kind"] for item in evidence for s in item["sources"]] == [
        "neighbor",
        "hit",
        "neighbor",
        "parent",
    ]
    hit = evidence[0]["sources"][1]["chunk_id"]
    assert all(s["via"] == hit for item in evidence for s in item["sources"] if s["kind"] != "hit")


def test_context_budget_and_abstention(admin, books):
    (books / "manual.txt").write_text("测试材料" * 30 + "复位" + "内容" * 80, encoding="utf8")
    admin.post("/sync").raise_for_status()
    endpoint = "/api/v1/context"
    ctx = admin.post(endpoint, json={"query": "复位", "max_tokens": 64, "debug": True}).json()
    assert ctx["budget"]["used"] == len(ctx["context"].encode()) <= 64
    assert ctx["budget"]["truncated"] and "复位" in ctx["context"]
    assert ctx["evidence"][0]["sources"][0]["clipped"]
    assert ctx["status"] == "partial" and not ctx["answerable"]
    assert ctx["diagnostics"]["stages_ms"]["total"] == ctx["latency_ms"]
    empty = admin.post(endpoint, json={"query": "unknown9910"}).json()
    assert not empty["answerable"] and not empty["evidence"] and empty["status"] == "insufficient"
    assert admin.post(endpoint, json={"query": "复位", "max_tokens": -1}).status_code == 422
    assert admin.post(endpoint, json={"query": "复位", "folder_id": ""}).json()["evidence"] == []
    tiny = admin.post(endpoint, json={"query": "复位", "window_tokens": 9}).json()
    assert tiny["budget"]["truncated"] and tiny["budget"]["used"] == 0
    assert tiny["evidence"] == [] and tiny["status"] == "insufficient"


def test_context_cross_document_relation_scope_and_version(service, books, job, tmp_path):
    (books / "device.md").write_text("# Camera\n\nAX3000 采用 ZX900。", encoding="utf8")
    (books / "versions.md").write_text(
        "# 版本7.2.5\n\n修复播放。\n\n# 版本7.2.50\n\n修复导出。", encoding="utf8"
    )
    source = service.watch.folders()[0]["id"]
    other = tmp_path / "other"
    other.mkdir()
    (other / "codec.md").write_text("ZX900 支持 HEVC 视频编码。", encoding="utf8")
    (other / "unrelated.txt").write_text("AX6000 支持 H.264 视频编码。", encoding="utf8")
    target = service.watch.change(None, {"path": str(other)})
    service.watch.scan(job)
    question = ContextRequest(query="AX3000 支持哪些视频编码")
    data = build_context(service, question)
    assert data["answerable"] and "HEVC" in data["context"] and "AX6000" not in data["context"]
    first, second = data["evidence"]
    assert first["relations"][0]["object"] == "zx900"
    assert second["sources"][0]["via"] == first["chunk_ids"][0]
    for change in ({"folder_id": source}, {"follow_links": False}):
        result = build_context(service, question.model_copy(update=change))
        assert not result["answerable"] and "HEVC" not in result["context"]
    compare = build_context(service, ContextRequest(query="AX3000 vs AX6000", debug=True))
    assert compare["answerable"] and compare["diagnostics"]["subqueries"] == ["ax3000", "ax6000"]
    service.watch.change(target["id"], {"enabled": False})
    assert "HEVC" not in build_context(service, question)["context"]
    miss = build_context(service, ContextRequest(query="对比AX3000与AX6000"))
    assert not miss["answerable"] and "ax6000" in miss["missing"]
    version = build_context(service, ContextRequest(query="版本7.2.5修复了什么"))
    assert "修复播放" in version["context"] and "修复导出" not in version["context"]


def test_context_markdown_link_obeys_target_scope(books, service, job, tmp_path):
    source = service.watch.folders()[0]["id"]
    (books / "guide.md").write_text("Install instructions [read on](../other/device.md#setup)")
    other = tmp_path / "other"
    other.mkdir()
    (other / "device.md").write_text("# Intro\n\nfirst section\n\n# Setup\n\npress reset")
    service.watch.change(None, {"path": str(other)})
    service.watch.scan(job)
    query = ContextRequest(query="install")
    ctx = build_context(service, query)
    assert "press reset" in ctx["context"] and "first section" not in ctx["context"]
    assert (
        "press reset"
        not in build_context(service, query.model_copy(update={"folder_id": source}))["context"]
    )


def test_candidate_caches_coalesce_misses_and_refresh_after_replacement(books, service, job):
    file = books / "revised.txt"
    file.write_text("before")
    service.watch.scan(job)
    model = Model()
    service.models.clients["candidate"] = model
    service.index.build(job, 100)
    entered, release = threading.Event(), threading.Event()
    calls = []
    embed = model.embed

    def delayed(texts, query=False):
        if query:
            calls.append(texts)
            entered.set()
            assert release.wait(5)
        return embed(texts, query)

    model.embed = delayed
    with ThreadPoolExecutor(4) as pool:
        tasks = [pool.submit(search, service, "before", 1) for _ in range(4)]
        try:
            assert entered.wait(5)
        finally:
            release.set()
        assert all(f.result()["items"][0]["snippet"] == "before" for f in tasks)
    assert calls == [["before"]]
    file.write_text("replacement")
    service.watch.scan(job)
    result = search(service, "before", 1, debug=True)
    assert result["items"][0]["snippet"] == "replacement"
    # A new revision invalidates source IDs, not the query's model input.
    assert calls == [["before"]]
    assert "vector_cache" not in result["diagnostics"]["stages_ms"]
    assert "vector_cache" in search(service, "before", 1, debug=True)["diagnostics"]["stages_ms"]
    service.settings.save(embedding={"query_prefix": "query now: "})
    search(service, "before", 1)
    assert len(calls) == 2


def test_alias_settings_diagnostics_and_privacy(admin, books):
    (books / "demo.txt").write_text("aperture")
    admin.post("/sync").raise_for_status()
    url = "/api/v1/manager/settings"
    aliases = {"通光孔径": ["aperture"]}
    for invalid in ({"diversity": -1}, {"max_expansions": 7}, {"aliases": {" ": ["term"]}}):
        assert admin.patch(url, json={"retrieval": invalid}).status_code == 422
    response = admin.patch(
        url, json={"retrieval": {"aliases": aliases, "max_expansions": 2, "diversity": 0.3}}
    )
    assert response.json()["retrieval"]["aliases"] == aliases
    request = {"query": "通光孔径", "debug": True}
    result = admin.post("/api/v1/search", json=request).json()
    assert result["diagnostics"]["expansions"] == ["aperture"]
    assert result["items"][0]["snippet"] == "aperture"
    legacy = admin.post("/search", json=request).json()
    assert legacy["results"][0]["chunk_id"] == result["items"][0]["chunk_id"]
    assert legacy["diagnostics"]["ranking"][0]["ranks"]
    stats = admin.get("/api/v1/manager/retrieval").json()
    assert stats["compute_backend"] in {"c", "python"}
    assert stats["window"] == 2 and stats["candidate_ids"]["hits"] >= 1
    assert stats["counts"]["keyword"] == 2
    assert stats["stages_ms"]["total"]["p95"] >= stats["stages_ms"]["total"]["p50"]
    assert "通光孔径" not in json.dumps(stats, ensure_ascii=False)
    assert "aperture" not in json.dumps(stats)


def test_exact_identifiers_and_aliases_survive_opposing_reranker(books, service, job):
    (books / "versions.md").write_text("# 7.2.50\n\nnew fix\n\n# 7.2.5\n\nold fix")
    service.watch.scan(job)
    service.models.clients["reranker"] = Model()
    response = search(service, "7.2.5 fix", 2, legacy=True)
    assert response["reranked"] and "old fix" in response["items"][0]["text"]
    assert response["items"][0]["rerank_score"] < response["items"][1]["rerank_score"]


def test_old_index_repair_uses_legacy_chunk_rules_and_no_document_prefix(books, service, job):
    model = Model("multilingual-e5-base")
    service.models.clients["candidate"] = model
    service.index.build(job, 180)
    service.db.write(
        "UPDATE versions SET spec=?,version='old-version' WHERE state='active'",
        (json.dumps(model.spec),),
    )
    sent = []
    embed = model.embed

    def record(texts, query=False):
        sent.extend(texts)
        return embed(texts, query)

    model.embed = record
    (books / "manual.md").write_text("note\n\n- first\n- second\n\nend")
    assert service.watch.scan(job)["indexed_files"] == 1
    assert len(sent) == 1 and not sent[0].startswith("passage: ")
    assert service.index.plan(estimate=False)["needs_rebuild"]


def test_comparison_keeps_both_operands_when_only_aliases_are_indexed(books, service, job):
    for i in range(8):
        (books / f"avc{i}.txt").write_text(f"AVC recording profile {i}")
    (books / "other.txt").write_text("HEVC supports efficient video compression.")
    service.watch.scan(job)
    service.settings.save(retrieval={"rrf_top_k": 2, "max_expansions": 2})
    result = build_context(service, ContextRequest(query="H.264 vs H.265", top_k=2))
    assert result["answerable"]
    assert "AVC" in result["context"] and "HEVC" in result["context"]


def test_capped_witness_does_not_consume_a_comparison_slot():
    rows = {
        "left": {"doc_id": "manual", "facets": 1},
        "capped": {"doc_id": "manual", "facets": 2},
        "duplicate": {"doc_id": "other", "facets": 1},
        "right": {"doc_id": "guide", "facets": 2},
    }
    assert shortlist(list(rows), rows, limit=2, per_doc=1) == ["left", "right"]


def test_filtered_query_preserves_ownership_across_groups(service):
    class Collection:
        def query(self, query_embeddings, where, **kwargs):
            return {"ids": [[where["folder_id"], value] for value in query_embeddings]}

    runtime = service.models.inference
    collection = Collection()

    def request(i):
        folder = str(i % 2)
        values = [f"query-{i}", f"variant-{i}"]
        return runtime.scoped_query(collection, folder, values, {"folder_id": folder}, 2)

    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(request, range(12)))
    for i, result in enumerate(results):
        assert result == [[str(i % 2), f"query-{i}"], [str(i % 2), f"variant-{i}"]]


def test_compound_coverage_and_followup_references(books, admin):
    (books / "video.md").write_text(
        "# A 项目\n\n交付母版的视频编码必须使用 ProRes 422 HQ。", encoding="utf8"
    )
    admin.post("/sync").raise_for_status()
    endpoint = "/api/v1/context"
    body = {"query": "A 项目交付母版的视频编码和音频采样率分别是什么？", "top_k": 1}
    first = admin.post(endpoint, json=body).json()
    assert first["status"] == "partial" and not first["answerable"]
    assert [p["covered"] for p in first["coverage"]] == [True, False]
    assert any("音频采样率" in m for m in first["missing"])
    source = first["evidence"][0]
    (books / "audio.md").write_text("# A 项目\n\n音频采样率为 48 kHz。", encoding="utf8")
    admin.post("/sync").raise_for_status()
    previous = source["chunk_ids"] * 2 + ["0" * 32]
    merged = admin.post(endpoint, json=body | {"previous_chunk_ids": previous}).json()
    assert merged["answerable"] and merged["unavailable_previous"] == 1
    assert [c["citations"] for c in merged["coverage"]] == [[1], [2]]
    assert merged["context"].count("ProRes") == merged["context"].count("48 kHz") == 1
    assert merged["evidence"][0]["sources"][0]["kind"] == "previous"
    assert len(merged["context"].encode()) <= 4096
    limited = admin.post(
        endpoint, json=body | {"previous_chunk_ids": previous, "exclude_doc_ids": [source["doc_id"]]}
    ).json()
    assert "ProRes" not in limited["context"] and not limited["answerable"]
    assert admin.post(endpoint, json=body | {"previous_chunk_ids": ["not-an-id"]}).status_code == 422


@pytest.mark.parametrize("hybrid", [False, True])
def test_filters_are_applied_before_ranking_and_evidence_expansion(books, admin, hybrid):
    for name in ("first", "second"):
        (books / f"{name}.md").write_text(f"# A\n\nneedle {name}\n\n# B\n\nneedle another {name}")
    admin.post("/sync").raise_for_status()
    if hybrid:
        service = admin.app.state.service
        service.models.clients["candidate"] = Model()
        service.index.build(Progress(service.db), 100)
    search = "/api/v1/search"
    body = {"query": "needle", "top_k": 1}
    first = admin.post(search, json=body).json()["items"][0]
    folder = first["folder"]["id"]
    assert not admin.post(search, json=body | {"folder_ids": []}).json()["items"]
    scope = body | {"doc_ids": [first["doc_id"]], "folder_ids": [folder, "0" * 32]}
    for filt in ({"exclude_doc_ids": [first["doc_id"]]}, {"section_ids": []}):
        assert not admin.post(search, json=scope | filt).json()["items"]
    next_hit = admin.post(search, json=scope | {"exclude_chunk_ids": [first["chunk_id"]]}).json()
    assert next_hit["mode"] == ("hybrid" if hybrid else "keyword")
    second = next_hit["items"][0]
    assert second["doc_id"] == first["doc_id"] and second["section_id"] != first["section_id"]
    bound = scope | {"section_ids": [second["section_id"]], "previous_chunk_ids": [first["chunk_id"]]}
    result = admin.post("/api/v1/context", json=bound).json()
    assert {e["section_id"] for e in result["evidence"]} == {second["section_id"]}
    assert result["unavailable_previous"] == 1
