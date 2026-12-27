import json
import os
import time
from pathlib import Path
from threading import Event

import pytest
import yaml
from test_uploads import wait_job

from rag import legacy_indexes
from rag.retrieval import search

M = "/api/v1/manager"
URL = M + "/indexes/legacy"


def old_indexes(root, chroma="chromadb", bm25="bm25_index", manifest="index_manifest.json"):
    vector = root / chroma / "chroma.sqlite3"
    vector.parent.mkdir(parents=True)
    vector.write_bytes(b"old vector database")
    keywords = root / bm25 / "bm25_index.json"
    keywords.parent.mkdir(parents=True)
    keywords.write_bytes(b'{"docs": ["old search data"]}')
    paths = root / manifest
    paths.write_text(json.dumps({r"C:\docs\old.pdf": "0123456789abcdef"}))
    return vector, keywords, paths


def cached(admin, predicate):
    for _ in range(200):
        result = admin.get(URL).json()
        if predicate(result):
            return result
        time.sleep(0.01)
    pytest.fail(f"旧索引检查没有完成：{result}")


def test_default_and_configured_locations_read_only(admin, settings, books, tmp_path):
    cached(admin, lambda r: r["checked_at"] is not None)
    project = tmp_path / "project"
    project.mkdir()
    files = []
    for base in (tmp_path, project, books):
        files.extend(old_indexes(base))
    for base in (tmp_path, project):
        files.extend(old_indexes(base, "vectors.old", "text.old", "docs.json"))
    old_indexes(books / "unrelated")
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in files]
    current = admin.get(M + "/config").json()
    data = yaml.safe_load(current["yaml_text"])
    data["indexes"] = {
        "chroma_path": "vectors.old",
        "bm25_path": "text.old",
        "manifest_path": "docs.json",
    }
    saved = admin.put(M + "/config", json=current | {"yaml_text": yaml.safe_dump(data)})
    assert saved.json()["job_id"] is None
    result = cached(admin, lambda r: len(r["items"]) == 15)
    assert result["checked_at"]
    expected = {str(p if p.name in ("index_manifest.json", "docs.json") else p.parent) for p in files}
    assert {row["path"] for row in result["items"]} == expected
    folder = admin.get(M + "/folders").json()["items"][0]
    for item in result["items"]:
        assert set(item) == {"path", "kind", "size_bytes", "modified_at", "folder"}
        inside = Path(item["path"]).is_relative_to(books)
        assert item["folder"] == ({"id": folder["id"], "name": "books"} if inside else None)
        assert item["modified_at"] > 0
        assert item["size_bytes"] is None or item["size_bytes"] > 0
    assert {row["kind"] for row in result["items"]} == {"chroma", "bm25", "manifest"}
    logs = admin.app.state.service.db.rows("SELECT * FROM logs WHERE message LIKE '%旧版索引文件%'")
    assert len(logs) == 1 and logs[0]["level"] == "INFO"
    fresh = admin.post(URL + "/check").json()
    assert fresh["checked_at"] >= result["checked_at"] and fresh["items"] == result["items"]
    assert admin.get(URL).json() == fresh
    assert admin.app.state.service.db.count("logs", "message LIKE '%旧版索引文件%'") == 1
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in files] == before
    assert {
        "level": "info",
        "code": "legacy_index",
        "message": "发现 15 处旧版索引文件，新版不再使用。",
        "section": "indexes",
    } in admin.get(M + "/overview").json()["alerts"]


def test_no_false_positives_or_live_data(service, settings, books, tmp_path):
    (books / "chromadb").mkdir()
    (books / "bm25_index").mkdir()
    (books / "bm25_index" / "other.json").write_text("{}")
    manifest = books / "index_manifest.json"
    old_indexes(settings.data, "vectors")
    settings.save(
        indexes={
            "chroma_path": str(settings.data / "vectors"),
            "bm25_path": str(settings.data / "bm25_index"),
            "manifest_path": str(settings.data / "index_manifest.json"),
        }
    )
    for bad in (
        "[]",
        "{}",
        "{",
        '{"name": "document"}',
        '{"a.pdf": 2}',
        '{"a.pdf": "not a hash"}',
        '{"a.pdf": "0123456789abcdef", "b.pdf": {}}',
        "[" * 2000,
    ):
        manifest.write_text(bad)
        assert service.legacy.check()["items"] == []
    manifest.write_bytes(b" " * legacy_indexes.MAX_MANIFEST + b'{"/a.pdf": "0123456789abcdef"}')
    settings.save(
        indexes={"chroma_path": r"C:\Openclaw\chromadb", "manifest_path": 5, "bm25_path": ["missing"]}
    )
    if os.name != "nt":
        (tmp_path / "chromadb").symlink_to(settings.data / "vectors")
        (tmp_path / "bm25_index").symlink_to(tmp_path / "bm25_index")
    assert service.legacy.check()["items"] == []


@pytest.mark.skipif(os.name == "nt", reason="creating symlinks requires Windows privileges")
def test_alias_deduplication_and_unreadable_paths(service, settings, tmp_path, books, monkeypatch):
    _, _, manifest = old_indexes(books)
    (tmp_path / "chromadb").symlink_to(books / "chromadb")
    settings.save(indexes={"bm25_path": str(books / "bm25_index")})
    original = Path.open

    def deny(path, *args, **kwargs):
        if path == manifest:
            raise PermissionError
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny)
    items = service.legacy.check()["items"]
    assert len(items) == 2
    assert all(row["folder"]["name"] == "books" for row in items)
    assert {row["kind"] for row in items} == {"chroma", "bm25"}


def test_background_check_and_manual_folders(admin, tmp_path):
    startup = cached(admin, lambda r: r["checked_at"] is not None)
    assert startup["items"] == []
    root = tmp_path / "manual"
    old_indexes(root)
    folder = admin.post(M + "/folders", json={"path": str(root), "auto_index": False}).json()
    assert folder["job_id"] is None
    result = cached(admin, lambda r: len(r["items"]) == 3)
    assert all(item["folder"]["id"] == folder["id"] for item in result["items"])
    url = M + "/folders/" + folder["id"]
    assert admin.patch(url, json={"enabled": False}).json()["job_id"] is None
    cached(admin, lambda r: not r["items"])
    assert not any(a["code"] == "legacy_index" for a in admin.get(M + "/overview").json()["alerts"])
    assert admin.get(M + "/jobs").json()["total"] == 0


def test_failed_logging_keeps_scan_and_legacy_worker_usable(admin, tmp_path, caplog):
    service = admin.app.state.service
    cached(admin, lambda r: r["checked_at"] is not None)
    service.db.write("""CREATE TRIGGER reject_log BEFORE INSERT ON logs BEGIN
                        SELECT RAISE(ABORT, 'log unavailable'); END""")
    root = tmp_path / "new"
    old_indexes(root)
    (root / "note.txt").write_text("text")
    folder = admin.post(M + "/folders", json={"path": str(root)}).json()
    assert wait_job(admin, folder["job_id"])["state"] == "succeeded"
    cached(admin, lambda r: len(r["items"]) == 3)
    assert service.legacy.worker.is_alive()
    assert "无法写入数据库日志" in caplog.text
    service.db.write("DROP TRIGGER reject_log")
    assert admin.delete(M + "/folders/" + folder["id"]).is_success
    cached(admin, lambda r: not r["items"])


def test_scan_skips_only_confirmed_indexes_before_background_finishes(admin, tmp_path, monkeypatch):
    service = admin.app.state.service
    cached(admin, lambda r: r["checked_at"] is not None)
    root = tmp_path / "new"
    _, _, manifest = old_indexes(root)
    (root / "ordinary.json").write_text('{"topic":"hello"}')
    entered, release = Event(), Event()
    check = service.legacy.check

    def pause():
        entered.set()
        assert release.wait(5)
        return check()

    monkeypatch.setattr(service.legacy, "check", pause)
    try:
        added = admin.post(M + "/folders", json={"path": str(root), "file_types": ["json"]}).json()
        assert entered.wait(5)
        assert admin.get(M + "/overview").is_success
        assert admin.get(URL).json()["items"] == []
        assert wait_job(admin, added["job_id"])["result"]["indexed_files"] == 1
        assert service.db.one("SELECT relative_path FROM documents")["relative_path"] == "ordinary.json"
    finally:
        release.set()
    cached(admin, lambda r: len(r["items"]) == 3)
    manifest.write_text('{"title":"a regular document"}')
    job = admin.post(M + "/folders/" + added["id"] + "/scan").json()
    assert wait_job(admin, job["job_id"])["result"]["indexed_files"] == 1
    assert service.db.count("documents", "relative_path='index_manifest.json'") == 1
    assert len(admin.post(URL + "/check").json()["items"]) == 2


@pytest.mark.parametrize("name", ["index_manifest.json", "cafe\u0301.json"])
def test_confirmed_manifest_leaves_search_without_deletion_retention(service, job, books, name):
    folder = service.watch.folders()[0]
    service.watch.change(folder["id"], {"file_types": ["json"], "book_mode": "files"})
    manifest = books / name
    if name != "index_manifest.json":
        service.settings.save(indexes={"manifest_path": str(manifest)})
    manifest.write_text('{"topic":"orchid"}')
    assert service.watch.scan(job)["indexed_files"] == 1
    assert search(service, "orchid", 1)["count"] == 1

    manifest.write_text(json.dumps({"sample.pdf": "0123456789abcdef"}))
    result = service.watch.scan(job)
    assert result["deleted_files"] == 0
    assert not service.db.count("documents") and search(service, "orchid", 1)["count"] == 0
    assert manifest.is_file()


@pytest.mark.skipif(os.name == "nt", reason="creating symlinks requires Windows privileges")
def test_configured_alias_is_excluded_by_its_real_path(service, settings, job, tmp_path, books):
    alias = tmp_path / "alias"
    alias.symlink_to(books, target_is_directory=True)
    _, _, manifest = old_indexes(books, "custom-chroma", "custom-bm25", "custom.json")
    (books / "ordinary.json").write_text('{"title":"keep"}')
    settings.save(indexes={"manifest_path": "alias/custom.json", "bm25_path": "alias/custom-bm25"})
    service.watch.change(service.watch.folders()[0]["id"], {"file_types": ["json"]})
    assert {f["path"] for f in service.legacy.check()["items"]} == {
        str(manifest),
        str(books / "custom-bm25"),
    }
    service.watch.scan(job)
    assert service.db.rows("SELECT relative_path FROM documents") == [
        {"relative_path": "ordinary.json"}
    ]
