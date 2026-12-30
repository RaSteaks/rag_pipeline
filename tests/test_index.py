import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from rag.blocks import block, sections
from rag.config import Problem
from rag.retrieval import search


class Model:
    def __init__(self, name="fixture", dim=3):
        self.name = name
        self.spec = {"role": "embedding", "name": name, "runtime": "external", "model_id": name}
        self.profile = {"max_input_tokens": 2048, "n_embd": dim}
        self.process = self.down = None
        self.fail = False
        self.ranked = []

    def count(self, text):
        return len(text)

    def embed(self, texts, query=False):
        if self.fail:
            raise Problem("向量请求失败")
        return [[1.0] * self.profile["n_embd"] for _ in texts]

    def rank(self, query, texts):
        self.ranked = texts
        return {i: float(i) for i in range(len(texts))}

    def close(self):
        pass


def test_split_reuses_exact_counts_only_during_one_split(service, job):
    folder = service.watch.folders()[0]["id"]
    doc = {"folder_id": folder}
    outline = sections([block("开头"), block("alpha"), block("beta")])
    counted = []

    class Tokenizer:
        def count(self, text):
            counted.append(text)
            return len(text.encode()) + 2

    model = Tokenizer()
    (chunk,) = service.index.split(doc, outline, model, 80, job)
    assert chunk["body"] == "开头\n\nalpha\n\nbeta"
    assert chunk["tokens"] == len(chunk["text"].encode()) + 2
    # One heading prefix and three combined inputs, including the emitted text.
    assert len(counted) == len(set(counted)) == 4
    service.watch.change(folder, {"enabled": False})
    with pytest.raises(Problem, match="文件夹已停用"):
        service.index.split(doc, outline, model, 80, job)
    assert len(counted) == 4


def test_batch_tokenization_preserves_exact_cuts_while_reducing_short_section_requests(service, job):
    doc = {"folder_id": service.watch.folders()[0]["id"]}
    outline = sections(
        [item for i in range(32) for item in (block(f"Unit {i}", level=1), block(f"资料 {i}"))]
    )
    requests = []

    class Tokenizer(Model):
        batch_tokenize = False

        def count(self, text):
            requests.append([text])
            return len(text.encode()) + 2

        def count_many(self, texts, *, check):
            check()
            requests.append(texts)
            return [len(text.encode()) + 2 for text in texts]

    model = Tokenizer("multilingual-e5-base")
    serial = service.index.split(doc, outline, model, 128, job)
    singles = {text for batch in requests for text in batch}
    assert len(requests) == 96
    model.batch_tokenize = True
    requests.clear()
    assert service.index.split(doc, outline, model, 128, job) == serial
    assert {text for batch in requests for text in batch} == singles
    assert len(requests) == 3 and all(len(batch) == 32 for batch in requests)

    # Long headings may fall back to a shorter prefix. Never infer the packed
    # count by adding the counts of its parts.
    outline = sections(
        [block("long " * 25, level=1), block("正文" * 100), block("Other", level=1), block("next")]
    )
    batched = service.index.split(doc, outline, model, 64, job)
    model.batch_tokenize = False
    assert batched == service.index.split(doc, outline, model, 64, job)


def test_outline_reads_sections_and_ordered_blocks_in_bulk(books, service, job):
    (books / "parts.md").write_text(
        "\n\n".join(f"# Part {i}\n\nline {i}\n\nend {i}" for i in range(20))
    )
    service.watch.scan(job)
    doc = service.db.one("SELECT doc_id FROM documents")
    statements = []
    service.db.conn.set_trace_callback(statements.append)
    try:
        outline = service.index.outline(doc["doc_id"])
    finally:
        service.db.conn.set_trace_callback(None)
    assert len(outline) == 20
    assert len(statements) <= 2
    for i, section in enumerate(outline):
        assert section["path"] == [f"Part {i}"]
        assert [b["markdown"] for b in section["blocks"]] == [f"# Part {i}", f"line {i}", f"end {i}"]


def test_legacy_search_counts_all_chunks_for_selected_documents_in_bulk(books, service, job):
    for i in range(24):
        (books / f"{i}.md").write_text("# Intro\n\nshared\n\n# More\n\nshared\n\n# End\n\nother")
    service.watch.scan(job)
    statements = []
    service.db.conn.set_trace_callback(statements.append)
    try:
        result = search(service, "shared", 48, legacy=True)
    finally:
        service.db.conn.set_trace_callback(None)
    assert len(result["items"]) == 48
    assert len({item["doc_id"] for item in result["items"]}) == 24
    assert all(item["meta"]["total_chunks"] == 3 for item in result["items"])
    assert all(item["snippet"][slice(*item["highlights"][0])] == "shared" for item in result["items"])
    assert sum(sql.lstrip().upper().startswith("SELECT") for sql in statements) < 10
    assert service.db.one("SELECT query,count FROM history") == {"query": "shared", "count": 48}


def test_identity_diversity_full_rerank_and_source(books, service, job):
    for i in range(20):
        (books / f"{i}.txt").write_text("shared " + "a" * 620 + f" unique {i}")
    service.watch.scan(job)
    model = Model()
    service.models.clients.update(candidate=model, reranker=model)
    version = service.index.build(job, 900)["version"]
    rows = search(service, "shared", 10, legacy=True)["items"]
    assert len({row["doc_id"] for row in rows}) == 10
    assert all(row["text"] in model.ranked and len(row["text"]) > 620 for row in rows)
    assert len(model.ranked) == 20
    assert all("unique" in t for t in model.ranked)
    collection = service.index.collection(version)
    source = rows[0]["meta"]["source"]
    assert collection.get(where={"source": source})["ids"] == [rows[0]["chunk_id"]]
    service.index.purge(rows[0]["doc_id"])
    assert not collection.get(where={"source": source})["ids"]
    assert collection.count() == 19


def test_failure_never_published_backoff_and_retry(books, service, job):
    model = Model()
    service.models.clients["candidate"] = model
    service.index.build(job, 80)
    p = books / "doc.txt"
    p.write_text("old content")
    service.watch.scan(job)
    p.write_text("replacement text")
    model.fail = True
    assert service.watch.scan(job)["failed_files"] == 1
    row = service.db.one("SELECT * FROM documents")
    assert row["status"] == "failed" and row["retry_at"] > 0
    assert search(service, "old", 5)["items"][0]["snippet"] == "old content"
    assert service.watch.scan(job, automatic=True)["skipped_files"] == 1
    model.fail = False
    service.db.write("UPDATE documents SET retry_at=0")
    assert service.watch.scan(job, automatic=True)["indexed_files"] == 1
    assert service.db.one("SELECT status FROM documents")["status"] == "ready"
    assert service.index.collection(service.db.version()).count() == 1


def test_build_activation_changes_and_rollback(service, job, books, monkeypatch):
    first = Model("first")
    service.models.clients["candidate"] = first
    (books / "a.txt").write_text("old material")
    service.watch.scan(job)
    old = service.index.build(job, 150)["version"]
    other = Model("other", 4)
    service.models.clients["candidate"] = other
    other.fail = True
    with pytest.raises(Problem):
        service.index.build(job, 120)
    assert service.db.version() == old
    other.fail = False
    start = threading.Event()
    go = threading.Event()

    def pause(texts, query=False):
        start.set()
        assert go.wait(10)
        return [[1.0] * 4 for _ in texts]

    other.embed = pause
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(service.index.build, job, 120)
        assert start.wait(10)
        assert search(service, "old", 2)["mode"] == "hybrid"
        (books / "a.txt").write_text("new content here")
        (books / "second.txt").write_text("new arrival")
        assert service.watch.scan(job)["indexed_files"] == 2
        go.set()
        current = task.result()["version"]
    assert current != old
    assert service.index.collection(current).count() == 2
    assert service.index.collection(old).count() == 2
    assert len(search(service, "new", 5)["items"]) == 2

    class Reload(Model):
        def __init__(self, settings, spec):
            super().__init__(spec["name"])

        def launch(self, job):
            return self

    monkeypatch.setattr("rag.indexing.Client", Reload)
    service.index.build(job, version=old)
    assert service.db.version() == old and service.models.clients["embedding"].name == "first"
    assert all("new" in row["snippet"] for row in search(service, "new", 3)["items"])
    with pytest.raises(Problem):
        service.index.delete(old)
    service.index.delete(current)
    assert service.db.count("versions") == 1


def test_folder_edits_do_not_wait_for_a_running_scan(service, job, books, tmp_path, monkeypatch):
    """Adding or removing a folder must answer while a long import is running."""
    for name in ("a.txt", "b.txt"):
        (books / name).write_text("content " + name)
    entered, release = threading.Event(), threading.Event()
    ingest = service.index.ingest

    def slow(*args):
        entered.set()
        assert release.wait(10)
        return ingest(*args)

    monkeypatch.setattr(service.index, "ingest", slow)
    scan = threading.Thread(target=service.watch.scan, args=(job,), daemon=True)
    scan.start()
    assert entered.wait(5)
    (tmp_path / "more").mkdir()
    done = threading.Event()

    def edit():
        service.watch.change(None, {"path": str(tmp_path / "more")})
        service.watch.change(
            service.db.one("SELECT id FROM folders WHERE path=?", (str(books),))["id"], None
        )
        done.set()

    threading.Thread(target=edit, daemon=True).start()
    try:
        assert done.wait(5)
    finally:
        release.set()
        scan.join(10)
    # Results for the removed folder are discarded.
    assert not scan.is_alive()
    service.cleanup.drain()
    assert service.db.count("documents") == service.db.count("chunks") == 0


@pytest.fixture
def indexed(books, service, job):
    """Two documents in an active vector index."""
    for name in ("one", "two"):
        (books / f"{name}.txt").write_text(f"document {name}")
    service.watch.scan(job)
    model = Model()
    service.models.clients["candidate"] = model
    service.index.build(job, 100)
    return service


def vectors(service):
    return service.index.collection(service.db.version()).count()


def test_documents_saved_without_vectors_are_completed(indexed, books, job):
    model = indexed.models.clients["embedding"]
    indexed.models.paused = True
    (books / "three.txt").write_text("document three")
    assert indexed.watch.scan(job)["indexed_files"] == 1
    indexed.models.paused = False
    assert vectors(indexed) == 2
    # A broken model leaves a retry time instead of a busy loop.
    model.fail = True
    indexed.index.repair(job)
    assert indexed.db.count("documents", "status='failed'") == 1
    model.fail = False
    indexed.index.repair(job)
    assert vectors(indexed) == 2
    indexed.db.write("UPDATE documents SET retry_at=0")
    indexed.index.repair(job)
    assert vectors(indexed) == 3
    assert indexed.db.count("documents", "status='ready'") == 3


def test_lost_and_left_over_vectors_are_repaired(indexed, job):
    version = indexed.db.version()
    collection = indexed.index.collection(version)
    lost = collection.get()["ids"][0]
    collection.delete(ids=[lost])
    collection.upsert(ids=["left-over"], embeddings=[[1.0, 1.0, 1.0]], metadatas=[{"folder_id": "x"}])
    indexed.index.suspect = True
    indexed.index.repair(job)
    ids = indexed.index.collection(version).get()["ids"]
    assert lost in ids and "left-over" not in ids and len(ids) == 2

    indexed.index.chroma.delete_collection("rag-" + version)
    assert search(indexed, "document", 5)["mode"] == "keyword"
    assert indexed.index.suspect
    indexed.index.repair(job)
    result = search(indexed, "document", 5)
    assert (result["mode"], result["count"], vectors(indexed)) == ("hybrid", 2, 2)


def test_empty_live_collection_falls_back_and_triggers_repair(indexed, job):
    indexed.index.repair(job)
    collection = indexed.index.collection(indexed.db.version())
    collection.delete(ids=collection.get()["ids"])
    assert not indexed.index.suspect
    result = search(indexed, "document", 2)
    assert result["mode"] == "keyword" and result["count"] == 2
    assert indexed.index.suspect and indexed.models.inference.counts["vector_fallbacks"] == 1
    indexed.index.repair(job)
    assert not indexed.index.suspect and vectors(indexed) == 2
    assert search(indexed, "document", 2)["mode"] == "hybrid"


def test_disabled_folder_does_not_use_up_vector_candidates(indexed, tmp_path, job):
    more = tmp_path / "more"
    more.mkdir()
    for i in range(5):
        (more / f"{i}.txt").write_text(f"noise {i}")
    folder = indexed.watch.change(None, {"path": str(more)})
    indexed.watch.scan(job)
    indexed.watch.change(folder["id"], {"enabled": False})
    indexed.settings.save(retrieval={"vector_top_k": 2})
    # No common word with any document: only vectors can find something.
    result = search(indexed, "unrelated", 2)
    assert (result["mode"], result["count"]) == ("hybrid", 2)


def test_empty_vector_scope_skips_embedding(indexed, monkeypatch):
    def unused(*args):
        pytest.fail("an empty search scope cannot have any vector hits")

    monkeypatch.setattr(indexed.models.clients["embedding"], "embed", unused)
    folder = indexed.watch.folders()[0]["id"]
    for scope in ("", "missing"):
        assert search(indexed, "document", 2, folder=scope)["items"] == []
    indexed.watch.change(folder, {"enabled": False})
    for scope in (folder, None):
        result = search(indexed, "document", 2, folder=scope)
        assert result["items"] == [] and result["mode"] == "hybrid"


def test_switching_back_needs_a_model_with_enough_context(indexed, job, monkeypatch):
    old = indexed.db.version()
    indexed.index.build(job, 50)
    current = indexed.models.clients["embedding"]
    current.profile["max_input_tokens"] = 60
    started = []

    class Reload(Model):
        def __init__(self, settings, spec):
            super().__init__(spec["name"])

        def launch(self, job):
            started.append(self)

    monkeypatch.setattr("rag.indexing.Client", Reload)
    indexed.index.build(job, version=old)
    assert indexed.models.clients["embedding"] is started[0]


def test_plan_notices_a_new_chunker(indexed, monkeypatch):
    assert not indexed.index.plan()["needs_rebuild"]
    monkeypatch.setattr("rag.chunking.VERSION", 999)
    plan = indexed.index.plan()
    assert plan["needs_rebuild"] and plan["changes"]


def test_failing_reranker_is_left_alone_for_a_while(indexed, monkeypatch):
    model = Model()
    calls = []

    def rank(query, texts):
        calls.append(1)
        raise Problem("超时", 503)

    model.rank = rank
    indexed.models.clients["reranker"] = model
    for _ in range(5):
        assert not search(indexed, "document", 2)["reranked"]
    assert len(calls) == indexed.settings.cfg.reranker.circuit_breaker_failures == 3
    indexed.models.circuit["until"] = 0
    del model.rank
    assert search(indexed, "document", 2)["reranked"]
    assert indexed.models.circuit["failures"] == 0


def test_partial_rerank_only_marks_scored_results(indexed):
    model = Model()
    indexed.models.clients["reranker"] = model
    indexed.settings.save(reranker={"max_candidates": 1})
    result = search(indexed, "document", 2, legacy=True)
    assert result["reranked"] and result["count"] == 2
    scored, unscored = result["items"]
    assert model.ranked == [scored["text"]]
    assert scored["rerank_score"] == 0.0
    assert "rerank_score" not in unscored and unscored["score"] > 0
