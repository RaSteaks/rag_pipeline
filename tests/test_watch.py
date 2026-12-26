import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import yaml

from rag.config import Settings
from rag.jobs import Progress
from rag.parsing import content_hash
from rag.retrieval import search
from rag.service import Service


def test_legacy_sources_only_index_extra_types_when_selected(tmp_path, books):
    config = tmp_path / "old.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "knowledge_sources": [{"name": "books", "path": str(books)}],
                "watchdog": {"debounce_seconds": 0},
            }
        )
    )
    (books / "script.py").write_text("print('codeword')")
    (books / "app.yaml").write_text("setting: codeword")
    (books / "note.md").write_text("ordinary")
    service = Service(Settings(config))
    try:
        job = Progress(service.db)
        assert service.watch.scan(job, automatic=True)["indexed_files"] == 1
        assert search(service, "ordinary", 5)["count"] == 1
        assert search(service, "codeword", 5)["count"] == 0
        folder = service.watch.folders()[0]
        service.watch.change(folder["id"], {"file_types": [*folder["file_types"], "py", ".yaml"]})
        assert service.watch.scan(job, automatic=True)["indexed_files"] == 2
        assert search(service, "codeword", 5)["count"] == 2
    finally:
        service.close()


def test_legacy_directory_rules_prune_scans_and_existing_records(service, settings, job, books):
    for name in ("docs/private", "docs/private2", "nested/internal", "nested/docs/private", "other"):
        directory = books / name
        directory.mkdir(parents=True)
        (directory / "a.txt").write_text("example")
    settings.save(exclude={"dirs": ["docs/private", "internal/"]})
    service.watch.configure()
    assert service.watch.scan(job)["scanned_files"] == 2
    assert search(service, "example", 10)["count"] == 2

    settings.save(exclude={"dirs": [r"docs\private", "/internal/", r"docs\private2"]})
    service.watch.configure()
    hits = search(service, "example", 10, legacy=True)["items"]
    assert [hit["relative_path"] for hit in hits] == [str((books / "other/a.txt").relative_to(books))]
    assert service.watch.scan(job)["scanned_files"] == 1


def test_move_out_of_scope_during_walk_is_purged(service, job, books, monkeypatch):
    original = books / "a.txt"
    original.write_text("moved")
    service.watch.scan(job)
    sub = books / "sub"
    sub.mkdir()
    original.rename(sub / "a.txt")
    snapshot = service.watch.snapshot

    def narrow_after_walk(folder):
        files = snapshot(folder)
        service.watch.change(folder["id"], {"recursive": False})
        return files

    with monkeypatch.context() as patch:
        patch.setattr(service.watch, "snapshot", narrow_after_walk)
        assert service.watch.scan(job)["deleted_files"] == 0
    assert service.db.count("documents") == 0
    service.watch.scan(job)
    assert search(service, "moved", 1)["count"] == 0
    assert (sub / "a.txt").is_file()


def test_bulk_moves_with_same_signature_and_duplicate_contents(service, job, books, monkeypatch):
    stamp = 1_700_000_000_000_000_000
    for i in range(12):
        path = books / f"before-{i}.txt"
        path.write_text(f"Duplicate pair {i // 2}")
        os.utime(path, ns=(stamp, stamp))
    service.watch.scan(job)
    before = service.db.rows("SELECT doc_id,relative_path,revision,content FROM documents")
    for i, doc in enumerate(reversed(before)):
        (books / doc["relative_path"]).rename(books / f"after-{i}.txt")
    reads = Counter()

    def counted(path):
        reads[path] += 1
        return content_hash(path)

    monkeypatch.setattr("rag.watch.content_hash", counted)
    result = service.watch.scan(job)
    assert result["indexed_files"] == result["deleted_files"] == 0
    # A volume without change markers also needs a final unchanged-file check.
    assert len(reads) == len(before) and max(reads.values()) <= 2
    after = service.db.rows("SELECT doc_id,relative_path,revision FROM documents")
    assert {d["doc_id"]: d["revision"] for d in after} == {d["doc_id"]: d["revision"] for d in before}
    expected = {d["doc_id"]: d["content"] for d in before}
    assert all(content_hash(books / d["relative_path"]) == expected[d["doc_id"]] for d in after)


def test_new_file_excluded_before_claim_never_enters_catalogue(service, books):
    (books / "new.txt").write_text("pending")
    folder = service.watch.folders()[0]

    class ChangeScope(Progress):
        def __call__(self, stage, *args):
            if stage == "扫描文件":
                service.watch.change(folder["id"], {"file_types": ["pdf"]})

    assert service.watch.scan(ChangeScope(service.db))["indexed_files"] == 0
    assert service.db.count("documents") == 0


@pytest.mark.parametrize("rebuild, mode", [(False, "sync_source:books"), (True, "rebuild:books")])
def test_legacy_source_sync_reports_request_mode(web, books, monkeypatch, rebuild, mode):
    (books / "a.txt").write_text("same")
    assert web.post("/sync").json()["indexed_files"] == 1
    watch = web.app.state.service.watch
    snapshot = watch.snapshot
    scanning, release = Event(), Event()

    def pause(folder):
        scanning.set()
        assert release.wait(5)
        return snapshot(folder)

    monkeypatch.setattr(watch, "snapshot", pause)
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(web.post, "/sync", json={"source_name": "books", "rebuild": rebuild})
        try:
            assert scanning.wait(5)
            assert web.get("/status").json()["sync"]["mode"] == mode
            busy = web.post("/sync").json()
            assert (busy["status"], busy["mode"]) == ("busy", mode)
        finally:
            release.set()
        result = task.result().json()
    assert (result["mode"], result["indexed_files"]) == ("rebuild", 1)
