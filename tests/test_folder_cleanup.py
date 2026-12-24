import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from threading import Event

import pytest
from test_books import mkdocs
from test_graph import Topics
from test_index import Model

from rag.config import Settings
from rag.jobs import Progress
from rag.retrieval import search
from rag.service import Service

M = "/api/v1/manager"
L = "/api/v1/library"


def wait_cleaned(service, count):
    message = f"已移除文件夹的索引数据清理完成，共 {count} 份文档，原文件不受影响。"
    for _ in range(500):
        if service.db.count("logs", "level='INFO' AND message=?", (message,)):
            return
        time.sleep(0.01)
    pytest.fail("The cleanup worker did not finish")


def test_removed_folder_is_hidden_before_cleanup(admin, books, tmp_path, monkeypatch):
    service = admin.app.state.service
    db = service.db
    job = Progress(db)
    removed = service.watch.folders()[0]["id"]
    other = tmp_path / "keep"
    other.mkdir()
    kept = service.watch.change(None, {"path": str(other)})["id"]
    for i in range(2):
        (books / f"old{i}.txt").write_text(f"camera {i}")
        (other / f"new{i}.txt").write_text(f"audio {i}")
    service.watch.scan(job)
    service.models.clients["candidate"] = Topics(dim=4)
    versions = [service.index.build(job, target)["version"] for target in (100, 80)]
    service.settings.save(retrieval={"vector_top_k": 2})
    docs = db.rows("SELECT doc_id FROM documents WHERE folder_id=?", (removed,))
    first, second = [d["doc_id"] for d in docs]
    db.write("UPDATE documents SET status='failed' WHERE doc_id=?", (first,))
    db.write(
        "UPDATE documents SET status='deleted',deleted_at=1,purge_at=? WHERE doc_id=?",
        (time.time() + 60, second),
    )
    db.write(
        """INSERT INTO block_meta SELECT block_id,'{}' FROM blocks JOIN sections USING(section_id)
           WHERE doc_id=?""",
        (first,),
    )
    assert db.count("block_meta") == 1
    assert {a["code"] for a in admin.get(M + "/overview").json()["alerts"]} == {
        "files_failed",
        "files_deleted",
    }
    assert {hit["doc_id"] for hit in search(service, "camera", 2)["items"]} == {first, second}
    assert admin.get(L + "/graph").json()["total"] == 4

    # Hold publication in another thread than the API. Removal must return
    # immediately even though no batch can have started deleting vectors yet.
    with ThreadPoolExecutor(1) as pool, service.index.publish:
        response = pool.submit(admin.delete, M + "/folders/" + removed).result(timeout=5)
        assert response.json() == {"status": "ok"}
        assert db.count("jobs") == 0
        assert db.count("documents", "folder_id IS NULL AND status='removed' AND purge_at IS NULL") == 2
        assert db.count("chunks") == 8
        assert [f["id"] for f in admin.get(M + "/folders").json()["items"]] == [kept]
        for path in (M + "/files", L + "/documents"):
            listing = admin.get(path).json()
            assert listing["total"] == 2 and all(d["folder"]["id"] == kept for d in listing["items"])
        assert admin.get(L + "/documents/" + first).status_code == 404
        home = admin.get(L + "/home").json()
        assert home["totals"] == {"documents": 2, "sections": 2, "chunks": 2, "books": 0}
        assert [f["id"] for f in home["folders"]] == [kept]
        assert {d["folder"]["id"] for d in home["recent"]} == {kept}
        graph = admin.get(L + "/graph").json()
        assert graph["total"] == 2 and all(d["folder_id"] == kept for d in graph["documents"])
        overview = admin.get(M + "/overview").json()
        assert overview["index"]["documents"] == 2 and not overview["alerts"]
        versions_pending = admin.get(M + "/indexes").json()["items"]
        assert [(v["documents"], v["chunks"]) for v in versions_pending] == [(2, 4), (2, 4)]
        stats = admin.get("/stats").json()
        assert stats["indexed_files"] == 2 and len(stats["knowledge_sources"]) == 1
        with monkeypatch.context() as patch:
            patch.setattr(service.models, "paused", True)
            result = admin.post("/api/v1/search", json={"query": "camera"}).json()
            assert result["mode"] == "keyword" and result["count"] == 0
        # The two closest vectors still belong to removed files. Only a
        # pre-filtered vector query can fill both slots with non-lexical hits.
        result = admin.post("/api/v1/search", json={"query": "camera", "top_k": 2}).json()
        assert result["mode"] == "hybrid" and result["count"] == 2
        assert all(hit["folder"]["id"] == kept for hit in result["items"])

    wait_cleaned(service, 2)
    assert [v["chunks"] for v in admin.get(M + "/indexes").json()["items"]] == [2, 2]
    for table, count in {
        "documents": 2,
        "sections": 2,
        "blocks": 2,
        "block_meta": 0,
        "chunks": 4,
        "keywords": 4,
    }.items():
        assert db.count(table) == count
    for version in versions:
        collection = service.index.collection(version)
        assert collection.count() == 2 and not collection.get(where={"folder_id": removed})["ids"]
    parsed = service.settings.data / "parsed"
    assert {p.name for p in parsed.iterdir()} == {
        r["cache"] for r in db.rows("SELECT cache FROM documents")
    }
    assert (books / "old0.txt").read_text() == "camera 0"


def test_restart_resumes_at_batch_boundary(settings, books, monkeypatch):
    first = Service(settings)
    try:
        for i in range(3):
            (books / f"{i}.txt").write_text(str(i))
        first.watch.scan(Progress(first.db))
        first.watch.change(first.watch.folders()[0]["id"], None)
        purge = first.index.purge_batch

        def stop_after_batch(*args, **kwargs):
            purge(*args, **kwargs)
            first.watch.stop.set()

        monkeypatch.setattr("rag.indexing.PURGE_WINDOW", 1)
        monkeypatch.setattr(first.index, "purge_batch", stop_after_batch)
        first.cleanup.worker.start()
        first.cleanup.worker.join(5)
        assert not first.cleanup.worker.is_alive()
        assert first.db.count("documents", "folder_id IS NULL") == first.db.count("keywords") == 2
    finally:
        first.close()
    second = Service(Settings(settings.path))
    try:
        second.start()
        wait_cleaned(second, 2)
        assert second.db.count("documents") == second.db.count("keywords") == 0
        assert not list((settings.data / "parsed").iterdir())
    finally:
        second.close()
    assert not second.cleanup.worker.is_alive()


@pytest.mark.parametrize("detach_other", [False, True])
def test_interrupted_document_delete_retries_shared_caches(service, books, job, tmp_path, detach_other):
    db = service.db
    removed = service.watch.folders()[0]["id"]
    other = tmp_path / "other"
    other.mkdir()
    kept = service.watch.change(None, {"path": str(other)})["id"]
    for name in ("a.txt", "b.txt"):
        (books / name).write_text("same batch")
    for root in (books, other):
        (root / "shared.txt").write_text("outside batch")
    service.watch.scan(job)
    service.models.clients["candidate"] = Model()
    collection = service.index.collection(service.index.build(job, 80)["version"])
    ids = [d["doc_id"] for d in db.rows("SELECT doc_id FROM documents WHERE folder_id=?", (removed,))]
    shared = db.one("SELECT cache FROM documents WHERE folder_id=?", (kept,))["cache"]
    parsed = service.settings.data / "parsed"
    assert len(list(parsed.iterdir())) == 2 and collection.count() == 4
    service.watch.change(removed, None)
    if detach_other:
        service.watch.change(kept, None)

    # Interrupt the real cascade before it can commit the removal of the retry records.
    db.write("""CREATE TRIGGER interrupt BEFORE DELETE ON documents BEGIN
                SELECT RAISE(ABORT, 'interrupted'); END""")
    with db.cleanup_writer() as writer, pytest.raises(sqlite3.IntegrityError, match="interrupted"):
        service.index.purge_batch(ids, writer=writer)
    assert db.count("documents") == db.count("chunks") == 4
    assert collection.count() == 1
    assert {p.name for p in parsed.iterdir()} == {shared}

    db.write("DROP TRIGGER interrupt")
    service.cleanup.drain()
    if not detach_other:
        assert (parsed / shared / "blocks.json").is_file()
        assert db.count("documents") == collection.count() == 1
        service.watch.change(kept, None)
        service.cleanup.drain()
    assert db.count("documents") == db.count("chunks") == db.count("keywords") == 0
    assert collection.count() == 0 and not list(parsed.iterdir())


def test_failed_cache_delete_does_not_block_cleanup(service, books, job, monkeypatch):
    monkeypatch.setattr("rag.indexing.PURGE_WINDOW", 2)
    for i in range(3):
        (books / f"{i}.txt").write_text(str(i))
    service.watch.scan(job)
    service.watch.change(service.watch.folders()[0]["id"], None)
    parsed = service.settings.data / "parsed"
    first = service.index.purge_batches()[0][0]
    cache = parsed / service.db.one("SELECT cache FROM documents WHERE doc_id=?", (first,))["cache"]
    rmdir = os.rmdir

    def locked(path, **kwargs):
        if Path(path) == cache:
            raise PermissionError("directory in use")
        return rmdir(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "rmdir", locked)
        service.cleanup.drain()
    assert service.db.count("documents") == service.db.count("keywords") == 0
    assert list(parsed.iterdir()) == [cache]
    service.index.sweep()
    assert cache.is_dir()
    old = time.time() - 8 * 86400
    os.utime(cache, (old, old))
    service.index.sweep()
    assert not cache.exists()


def test_failed_manual_purge_keeps_visible_document_resources(service, books, job):
    (books / "a.txt").write_text("retained")
    service.watch.scan(job)
    service.models.clients["candidate"] = Model()
    collection = service.index.collection(service.index.build(job, 80)["version"])
    (books / "a.txt").unlink()
    assert service.watch.scan(job)["deleted_files"] == 1
    doc = service.db.one("SELECT doc_id, cache FROM documents")
    service.db.write("""CREATE TRIGGER interrupt BEFORE DELETE ON documents BEGIN
                        SELECT RAISE(ABORT, 'interrupted'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
        service.index.purge(doc["doc_id"])
    assert (service.settings.data / "parsed" / doc["cache"] / "blocks.json").is_file()
    assert collection.count() == 1
    assert search(service, "retained", 1)["items"][0]["doc_id"] == doc["doc_id"]


def test_catalog_writes_wait_for_cleanup(service):
    db = service.db
    started = Event()

    def write_history():
        started.set()
        return db.write("INSERT INTO history(query) VALUES('query')")

    with ThreadPoolExecutor(1) as pool, db.cleanup_writer() as writer:
        for conn in (db.conn, writer):
            assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 60_000
        with writer:
            writer.execute("BEGIN IMMEDIATE")
            write = pool.submit(write_history)
            assert started.wait(5)
            with pytest.raises(TimeoutError):
                write.result(timeout=0.05)
        assert write.result(timeout=5) == 1
    assert db.count("history") == 1


def test_cleanup_recovers_when_logging_also_fails(service, books, job, monkeypatch):
    (books / "a.txt").write_text("retry")
    service.watch.scan(job)
    service.watch.change(service.watch.folders()[0]["id"], None)
    failed = Event()

    def full():
        raise sqlite3.OperationalError("database or disk is full")

    def log(*args):
        failed.set()
        full()

    with monkeypatch.context() as patch:
        patch.setattr(service.db, "cleanup_writer", full)
        patch.setattr(service.db, "log", log)
        service.cleanup.worker.start()
        assert failed.wait(5)
    assert service.cleanup.worker.is_alive()
    assert service.db.count("documents") == 1
    # A new removal must wake the worker well before its 30-second retry.
    service.cleanup.wake.set()
    wait_cleaned(service, 1)
    assert not service.db.count("documents")


def test_cleanup_backoff_caps_and_resets_after_success(service, monkeypatch):
    cleanup = service.cleanup
    waits = []
    failures = iter([True] * 9 + [False, True])

    def drain():
        failure = next(failures, None)
        if failure is None:
            cleanup.stop.set()
        elif failure:
            raise OSError("disk full")

    def wait(timeout=None):
        waits.append(timeout)
        # Simulate a new removal when idle and a timeout during retries.
        return timeout is None

    monkeypatch.setattr(cleanup, "drain", drain)
    monkeypatch.setattr(cleanup.wake, "wait", wait)
    monkeypatch.setattr(cleanup.stop, "wait", wait)
    cleanup.loop()
    assert waits == [None, 30, 60, 120, 240, 480, 960, 1920, 3600, 3600, None, 30]
    assert service.db.count("logs", "level='ERROR'") == 10


def test_cleanup_progress_resets_backoff(service, books, job, monkeypatch):
    monkeypatch.setattr("rag.indexing.PURGE_WINDOW", 1)
    for i in range(3):
        (books / f"{i}.txt").write_text(str(i))
    service.watch.scan(job)
    service.watch.change(service.watch.folders()[0]["id"], None)
    cleanup = service.cleanup
    purge = service.index.purge_batch
    waits = []
    # The third failure has no intervening progress, despite earlier successful batches.
    failures = iter([False, True, False, True, True, False])

    def intermittent(*args, **kwargs):
        if next(failures):
            raise OSError("disk full")
        purge(*args, **kwargs)

    def wait(timeout=None):
        waits.append(timeout)
        if len(waits) == 5:
            cleanup.stop.set()

    monkeypatch.setattr(service.index, "purge_batch", intermittent)
    monkeypatch.setattr(cleanup.wake, "wait", wait)
    cleanup.loop()
    assert waits == [None, 30, 30, 60, None]
    assert not service.db.count("documents")


def test_failed_vector_delete_retries_and_verify_ignores_detached(service, books, job, monkeypatch):
    (books / "a.txt").write_text("retry")
    service.watch.scan(job)
    service.models.clients["candidate"] = Model()
    version = service.index.build(job, 80)["version"]
    collection = service.index.collection(version)
    service.watch.change(service.watch.folders()[0]["id"], None)
    parsed = service.settings.data / "parsed"
    assert list(parsed.iterdir())
    delete = type(collection).delete
    retry, resume = Event(), Event()
    calls = []

    def fail_once(self, **kwargs):
        calls.append(time.monotonic())
        if len(calls) == 1:
            delete(self, **kwargs)
            raise RuntimeError("interrupted after vector deletion")
        retry.set()
        assert resume.wait(5)
        return delete(self, **kwargs)

    monkeypatch.setattr("rag.cleanup.RETRY_SECONDS", 0.05)
    monkeypatch.setattr(type(collection), "delete", fail_once)
    with service.watch.lock, service.watch.edit:
        service.cleanup.worker.start()
        try:
            assert retry.wait(5)
            assert calls[1] - calls[0] >= 0.05
            assert service.db.rows("SELECT message FROM logs WHERE level='ERROR'") == [
                {"message": "已移除文件夹的索引数据清理失败（RuntimeError），稍后重试。"}
            ]
            assert service.db.count("documents") == service.db.count("chunks") == 1
            assert not list(parsed.iterdir())
            assert collection.count() == 0
            service.index.verify(version)
            assert not service.db.count("logs", "message LIKE '%缺少向量%'")
            assert not service.db.count("chunks", "revision='deferred'")
        finally:
            resume.set()
        wait_cleaned(service, 1)
    assert service.cleanup.worker.is_alive()
    assert service.db.count("documents") == service.db.count("chunks") == 0


def test_verify_rechecks_membership_after_vector_read(service, books, job, monkeypatch):
    (books / "a.txt").write_text("race")
    service.watch.scan(job)
    service.models.clients["candidate"] = Model()
    version = service.index.build(job, 80)["version"]
    collection = service.index.collection(version)
    get = type(collection).get

    def remove_before_get(self, **kwargs):
        service.watch.change(service.watch.folders()[0]["id"], None)
        service.cleanup.drain()
        return get(self, **kwargs)

    monkeypatch.setattr(type(collection), "get", remove_before_get)
    service.index.verify(version)
    assert not service.db.count("logs", "message LIKE '%缺少向量%'")
    assert not service.db.count("documents")


def test_readded_folder_reuses_cache_while_cleanup_runs(service, books, job, tmp_path, monkeypatch):
    (books / "same.txt").write_text("shared")
    service.watch.scan(job)
    old = service.db.one("SELECT * FROM documents")
    cache = service.settings.data / "parsed" / old["cache"] / "blocks.json"
    service.watch.change(old["folder_id"], None)
    new = service.watch.change(None, {"path": str(books)})
    stage = service.index.stage

    def cleanup_after_parse(*args):
        service.cleanup.drain()
        assert cache.is_file()
        return stage(*args)

    with monkeypatch.context() as patch:
        patch.setattr(service.index, "stage", cleanup_after_parse)
        result = service.watch.scan(job)
        assert result["indexed_files"] == 1 and result["failed_files"] == 0
    assert (
        service.db.count("documents") == 1
        and service.db.one("SELECT doc_id FROM documents")["doc_id"] != old["doc_id"]
    )
    other = tmp_path / "other"
    other.mkdir()
    (other / "same.txt").write_text("shared")
    service.watch.change(None, {"path": str(other)})
    service.watch.scan(job)
    assert service.db.count("documents", "cache=?", (old["cache"],)) == 2
    service.watch.change(new["id"], None)
    service.cleanup.drain()
    assert cache.is_file() and search(service, "shared", 5)["count"] == 1


@pytest.mark.parametrize("build", [False, True])
def test_detach_while_staging_discards_vectors(service, job, books, monkeypatch, build):
    (books / "pending.txt").write_text("staged")
    if build:
        service.watch.scan(job)
    service.models.clients["candidate"] = Model()
    if not build:
        service.index.build(job, 80)
    stage = service.index.stage

    def detach_after_stage(*args):
        chunks = stage(*args)
        service.watch.change(service.watch.folders()[0]["id"], None)
        return chunks

    monkeypatch.setattr(service.index, "stage", detach_after_stage)
    if build:
        service.index.build(job, 80)
    else:
        result = service.watch.scan(job)
        assert result["indexed_files"] == result["failed_files"] == 0
        assert result["skipped_files"] == 1
    assert service.db.count("documents", "revision IS NULL AND status='removed'") == 1
    assert not service.db.count("logs", "level='ERROR'")
    assert not service.db.count("chunks")
    assert service.index.collection(service.db.version()).count() == 0
    service.cleanup.drain()
    assert not service.db.count("documents")
    assert not list((service.settings.data / "parsed").iterdir())


def test_purge_only_deletes_affected_empty_books(service, books, job):
    mkdocs(books / "one")
    mkdocs(books / "two")
    service.watch.scan(job)
    db = service.db
    first, second = db.rows("SELECT book_id FROM books")
    db.write("INSERT INTO books(book_id,folder_id) SELECT 'unused',id FROM folders")
    keep = db.one("SELECT doc_id FROM documents WHERE book_id=?", (second["book_id"],))["doc_id"]
    ids = [d["doc_id"] for d in db.rows("SELECT doc_id FROM documents WHERE doc_id<>?", (keep,))]
    service.index.purge(ids)
    assert db.count("documents") == 1
    assert not db.count("books", "book_id=?", (first["book_id"],))
    assert {b["book_id"] for b in db.rows("SELECT book_id FROM books")} == {"unused", second["book_id"]}


def test_unchanged_scope_skips_files_but_restart_checks_exclusions(
    settings, books, tmp_path, monkeypatch
):
    (books / "a.txt").write_text("existing")
    first = Service(settings)
    try:
        first.watch.scan(Progress(first.db))
        with monkeypatch.context() as patch:
            patch.setattr(first.watch, "wanted", lambda *_: pytest.fail("unchanged folder rechecked"))
            extra = first.watch.change(None, {"path": str(tmp_path / "more")})
            first.watch.change(extra["id"], None)
            first.watch.change(first.watch.folders()[0]["id"], {"weight": 2})
    finally:
        first.close()
    settings.save(exclude={"files": ["*.txt"]})
    second = Service(Settings(settings.path))
    try:
        assert not second.db.count("documents")
        assert not second.db.count("keywords")
    finally:
        second.close()
