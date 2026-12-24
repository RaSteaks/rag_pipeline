import asyncio
import errno
import io
import os
import threading
import time
import unicodedata
import zipfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pymupdf
import pytest
from docx import Document
from starlette.requests import Request
from test_graph import Topics

from rag import upload_files
from rag.auth import COOKIE
from rag.config import Problem
from rag.jobs import Progress
from rag.upload_files import MIB
from rag.uploads import Uploads

BASE = "/api/v1/manager"
URL = BASE + "/uploads"
HEADERS = {"Content-Type": "application/octet-stream"}


def upload(admin, name="文档 甲.txt", data=b"example"):
    response = admin.post(URL, params={"name": name}, content=data, headers=HEADERS)
    assert response.status_code == 201, response.text
    return response.json()


def save(admin, row, **changes):
    body = changes.copy()
    if "folder_id" not in body:
        body["folder_id"] = admin.get(URL).json()["folders"][0]["id"]
    return admin.post(f"{URL}/{row['upload_id']}/save", json=body)


def wait_job(admin, job_id):
    for _ in range(200):
        job = admin.get(f"{BASE}/jobs/{job_id}").json()
        if job["state"] not in ("queued", "running"):
            return job
        time.sleep(0.02)
    pytest.fail("ingest did not finish")


def test_upload_requires_cookie_and_csrf_before_read(admin, settings):
    args = {"params": {"name": "ok.txt"}, "content": b"x" * (MIB + 1)}
    assert (
        admin.post(URL, **args, headers=HEADERS | {"Origin": "https://wrong.invalid"}).status_code
        == 403
    )
    del admin.headers["X-Requested-With"]
    assert admin.post(URL, **args, headers=HEADERS).status_code == 403
    settings.save(access=settings.cfg.access.model_dump() | {"api_token": "client"})
    admin.cookies.clear()
    for headers, status in [({}, 401), ({"Authorization": "Bearer client"}, 403)]:
        assert admin.get(URL, headers=headers).status_code == status
        assert admin.post(URL, **args, headers=headers | HEADERS).status_code == status
        assert admin.post(BASE + "/graph/arrange", headers=headers).status_code == status
    assert not list((settings.data / "uploads").iterdir())


def test_limits_types_and_options(admin, settings, books, tmp_path):
    assert admin.get(URL).json()["max_bytes"] == 512 * MIB
    for limit in (0, -1, 0.1, True, 16385):
        with pytest.raises(Problem):
            settings.save(uploads={"max_mb": limit})
    settings.save(uploads={"max_mb": 2})
    service = admin.app.state.service
    service.watch.change(None, {"path": str(tmp_path / "not-there")})
    service.watch.change(None, {"path": str(tmp_path / "disabled"), "enabled": False})
    info = admin.get(URL).json()
    assert info["max_bytes"] == 2 * MIB and ".docx" in info["types"]
    by_name = {f["name"]: f for f in info["folders"]}
    assert set(by_name) == {"books", "not-there"}
    assert by_name["books"]["writable"] and by_name["not-there"]["reason"]
    uploaded = upload(admin, data=b"x" * (2 * MIB))
    assert uploaded["size"] == 2 * MIB and not list(books.iterdir())
    assert (
        admin.post(
            URL, params={"name": "bad.txt"}, content=b"x" * (2 * MIB + 1), headers=HEADERS
        ).status_code
        == 413
    )
    assert admin.post(URL, params={"name": "bad.txt"}, json={}).status_code == 415
    assert admin.post(URL + "/other/save", content=b"x" * (MIB + 1)).status_code == 413
    assert admin.delete(URL + "/" + uploaded["upload_id"]).status_code == 200
    assert save(admin, uploaded).status_code == 404
    for bad in ("x", "a" * 49, "..%5Csecret"):
        assert admin.delete(URL + "/" + bad).status_code == 422


def test_stream_writes_before_next_chunk_and_cleans_up(admin, settings):
    settings.save(uploads={"max_mb": 1})
    root = settings.data / "uploads"

    async def stream(end):
        scope = {
            "type": "http",
            "path": URL,
            "query_string": b"name=x.txt",
            "method": "POST",
            "scheme": "http",
            "server": ("testserver", 80),
            "client": ("127.0.0.1", 0),
            "headers": [
                (b"host", b"testserver"),
                (b"x-requested-with", b"rag"),
                (b"cookie", f"{COOKIE}={admin.cookies.get(COOKIE)}".encode()),
                (b"content-type", b"application/octet-stream"),
            ],
        }
        messages = []
        first = True

        async def receive():
            nonlocal first
            if first:
                first = False
                return {"type": "http.request", "body": b"x" * MIB, "more_body": True}
            files = list(root.iterdir())
            assert len(files) == 1 and files[0].stat().st_size == MIB
            return end

        async def send(event):
            messages.append(event)

        await admin.app(scope, receive, send)
        assert not list(root.iterdir())
        return messages[0]["status"]

    assert asyncio.run(stream({"type": "http.request", "body": b"x", "more_body": False})) == 413
    assert asyncio.run(stream({"type": "http.disconnect"})) == 400


def test_concurrent_uploads_reserve_only_declared_bytes(service):
    async def run():
        release = asyncio.Event()
        ready = asyncio.Event()
        reading = 0

        async def stream(length):
            headers = [(b"content-type", b"application/octet-stream")]
            if length is not None:
                headers.append((b"content-length", length))

            async def receive():
                nonlocal reading
                reading += 1
                if reading == 8:
                    ready.set()
                await release.wait()
                return {"type": "http.request", "body": b"x"}

            request = Request({"type": "http", "headers": headers}, receive)
            return await service.uploads.receive(request, "file.txt")

        # Three unbounded streams plus five single-byte uploads fit in 2 GiB.
        # Another unbounded stream would push them past the quota.
        tasks = asyncio.gather(*(stream(size) for size in [None] * 3 + [b"1"] * 5))
        try:
            await asyncio.wait_for(ready.wait(), 5)
            with pytest.raises(Problem) as error:
                await asyncio.wait_for(stream(None), 5)
            assert error.value.status == 507
        finally:
            release.set()
            results = await tasks
        assert [r["size"] for r in results] == [1] * 8

    asyncio.run(run())


@pytest.mark.parametrize("length", [b"0", b"1", b"3"])
def test_stream_rejects_wrong_declared_length(service, length):
    headers = [(b"content-type", b"application/octet-stream"), (b"content-length", length)]
    sent = False

    async def receive():
        # A chunk larger than the reservation must fail before reading any more.
        nonlocal sent
        assert not sent
        sent = True
        return {"type": "http.request", "body": b"xx", "more_body": length != b"3"}

    request = Request({"type": "http", "headers": headers}, receive)
    with pytest.raises(Problem, match="上传长度不符"):
        asyncio.run(service.uploads.receive(request, "file.txt"))
    assert not list(service.uploads.root.iterdir()) and not service.uploads.pending


def test_names_and_content(admin, settings):
    for name in [
        "../a.txt",
        "a/b.txt",
        "a\\b.txt",
        "a..b.txt",
        "\x00.txt",
        "abc\n.txt",
        "\x7f.txt",
        ".test.txt",
        "x.txt.",
        "x.txt ",
        "con.txt",
        "nul.TXT",
        "Lpt2 .md",
        "COM1.backup.md",
        "com².txt",
        "a:b.txt",
        "a*.txt",
        "字" * 85 + ".txt",
        "a.exe",
    ]:
        result = admin.post(URL, params={"name": name}, content=b"test", headers=HEADERS)
        assert result.status_code == 422, name
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr("other.xml", "empty")
    for name, data in [
        ("a.pdf", b"hello"),
        ("a.docx", b"PK000"),
        ("b.docx", stream.getvalue()),
        ("x.txt", b""),
        ("x.md", b"test\0more"),
        ("x.py", b"\xff\x80\xff"),
    ]:
        assert admin.post(URL, params={"name": name}, content=data, headers=HEADERS).status_code == 422
    assert not list((settings.data / "uploads").iterdir())
    for encoding in ("utf-8", "gb18030", "utf-16"):
        item = upload(admin, "中文 имя.TXT", "正常文字".encode(encoding))
        assert item["format"] == "txt"
    with pymupdf.open() as pdf:
        pdf.new_page()
        upload(admin, "ok.pdf", pdf.tobytes())
    word = Document()
    word.add_paragraph("Word content")
    stream = io.BytesIO()
    word.save(stream)
    upload(admin, "ok.docx", stream.getvalue())


def test_folder_rules_and_name_conflict(admin, books):
    service = admin.app.state.service
    folder = service.watch.folders()[0]["id"]
    decomposed = unicodedata.normalize("NFD", "Café.txt")
    (books / decomposed).write_text("keep")
    (books / "Café (2).txt").write_text("keep too")
    row = upload(admin, decomposed.lower())
    assert row["name"] == "café.txt"
    response = save(admin, row)
    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "file_exists" and error["suggested_name"] == "café (3).txt"
    for name in ["../new.txt", "new.pdf", "~$draft.txt", "CON.TXT"]:
        assert save(admin, row, name=name).status_code == 422
    service.watch.change(folder, {"file_types": ["pdf"]})
    assert save(admin, row, name="new.txt").status_code == 422
    service.watch.change(folder, {"enabled": False})
    assert save(admin, row, folder_id=folder, name="new.txt").status_code == 409
    service.watch.change(folder, {"enabled": True, "file_types": ["txt"]})
    response = save(admin, row, name=error["suggested_name"])
    assert response.status_code == 201, response.text
    assert wait_job(admin, response.json()["job_id"])["state"] == "succeeded"
    assert (books / decomposed).read_text() == "keep"
    assert (books / "Café (2).txt").read_text() == "keep too"
    assert (books / error["suggested_name"]).read_bytes() == b"example"
    service.watch.scan(Progress(service.db))
    assert service.db.count("documents") == 3


def test_same_name_race_and_job_ownership(admin, books, monkeypatch):
    service = admin.app.state.service
    first = upload(admin, "same.txt", b"one")
    second = upload(admin, "SAME.txt", b"two")
    calls = []
    ingest = service.index.ingest

    def counted(doc, *args):
        calls.append(doc["doc_id"])
        return ingest(doc, *args)

    monkeypatch.setattr(service.index, "ingest", counted)
    with service.watch.lock:
        with ThreadPoolExecutor(2) as pool:
            responses = list(pool.map(lambda item: save(admin, item), [first, second]))
        saved, blocked = sorted(responses, key=lambda r: r.status_code)
        assert (saved.status_code, blocked.status_code) == (201, 409)
        assert blocked.json()["error"]["code"] == "file_exists"
        result = saved.json()
        docs = admin.get("/api/v1/library/graph").json()["documents"]
        assert [(d["doc_id"], d["status"], d["slot"]) for d in docs] == [
            (result["doc_id"], "processing", None)
        ]
        assert admin.post(BASE + "/service/shutdown").status_code == 409
        assert service.watch.scan(Progress(service.db), automatic=True)["indexed_files"] == 0
        assert not calls
    assert wait_job(admin, result["job_id"])["state"] == "succeeded"
    assert service.watch.scan(Progress(service.db), automatic=True)["indexed_files"] == 0
    assert calls == [result["doc_id"]]
    assert len(list(books.iterdir())) == 1
    data = (books / result["relative_path"]).read_bytes()
    assert data == (b"one" if result["relative_path"] == "same.txt" else b"two")
    duplicate = upload(admin, "copy.txt", data)["duplicate"]
    assert duplicate["doc_id"] == result["doc_id"] and duplicate["folder"]["name"] == "books"


@pytest.fixture
def retained(admin, books):
    service = admin.app.state.service
    path = books / "Café.txt"
    path.write_bytes(b"previous text")
    job = Progress(service.db)
    service.watch.scan(job)
    service.graph.snapshot()
    path.unlink()
    assert service.watch.scan(job)["deleted_files"] == 1
    return service.db.one("SELECT * FROM documents")


def test_restore_retained_upload_keeps_slot_and_ingests_once(admin, books, retained, monkeypatch):
    service = admin.app.state.service
    item = upload(admin, unicodedata.normalize("NFD", "CAFÉ.TXT"), b"replacement")
    calls = []
    ingest = service.index.ingest

    def counted(doc, *args):
        calls.append(doc["doc_id"])
        return ingest(doc, *args)

    monkeypatch.setattr(service.index, "ingest", counted)
    with service.watch.lock:
        response = save(admin, item)
        assert response.status_code == 201, response.text
        result = response.json()
        assert result["doc_id"] == retained["doc_id"] and result["relative_path"] == "CAFÉ.TXT"
        assert (books / "CAFÉ.TXT").read_bytes() == b"replacement"
        doc = service.watch.document(result["doc_id"])
        assert doc["status"] == "queued" and doc["deleted_at"] is doc["purge_at"] is None
        assert upload(admin, data=b"previous text")["duplicate"] is None
        (node,) = service.graph.snapshot()["documents"]
        assert node["status"] == "processing" and node["slot"] == retained["slot"] == 0
        assert service.watch.scan(Progress(service.db))["indexed_files"] == 0
        assert admin.delete(f"{BASE}/files/{result['doc_id']}").status_code == 409
    assert wait_job(admin, result["job_id"])["state"] == "succeeded"
    assert service.watch.scan(Progress(service.db))["indexed_files"] == 0
    assert calls == [retained["doc_id"]] and service.db.count("documents") == 1
    hits = admin.post("/api/v1/search", json={"query": "replacement"}).json()["items"]
    assert [hit["doc_id"] for hit in hits] == calls and not hits[0]["deleted"]


def test_unscanned_restored_source_still_blocks_upload(admin, books, retained):
    path = books / unicodedata.normalize("NFD", "CAFÉ.txt")
    path.write_bytes(b"manually restored")
    response = save(admin, upload(admin, "Café.txt"))
    assert response.status_code == 409 and response.json()["error"]["code"] == "file_exists"
    assert path.read_bytes() == b"manually restored" and len(list(books.iterdir())) == 1
    assert admin.app.state.service.db.one("SELECT * FROM documents") == retained


def test_duplicate_skips_deleted_sources_even_before_scan(admin, books, retained):
    service = admin.app.state.service
    assert upload(admin, data=b"previous text")["duplicate"] is None
    other = books / "other.txt"
    other.write_bytes(b"previous text")
    service.watch.scan(Progress(service.db))
    assert upload(admin, data=b"previous text")["duplicate"]["title"] == "other"
    other.unlink()
    assert upload(admin, data=b"previous text")["duplicate"] is None


@pytest.mark.parametrize("failure", ["publish", "submit"])
def test_restore_failure_keeps_readable_searchable_record(admin, books, retained, monkeypatch, failure):
    service = admin.app.state.service
    item = upload(admin, "Café.txt", b"replacement")

    def fail(*args):
        if failure == "publish":
            raise OSError(errno.ENOSPC, "full")
        raise RuntimeError("pool stopped")

    if failure == "publish":
        monkeypatch.setattr(upload_files, "publish", fail)
    else:
        monkeypatch.setattr(service.jobs.pool, "submit", fail)
    response = save(admin, item)
    assert response.status_code == (507 if failure == "publish" else 503)
    assert not list(books.iterdir()) and service.db.count("jobs") == 0
    assert (service.uploads.root / item["upload_id"]).read_bytes() == b"replacement"
    assert service.db.one("SELECT * FROM documents") == retained
    (hit,) = admin.post("/api/v1/search", json={"query": "previous"}).json()["items"]
    assert hit["doc_id"] == retained["doc_id"] and hit["deleted"]
    url = f"/api/v1/library/documents/{hit['doc_id']}/sections/{hit['section_id']}"
    assert "previous text" in admin.get(url).text


def test_expiry_list_does_not_purge_restored_upload(admin, retained, monkeypatch):
    service = admin.app.state.service
    item = upload(admin, "Café.txt")
    entered, release = threading.Event(), threading.Event()
    rows = service.db.rows

    def delayed(sql, args=()):
        result = rows(sql, args)
        if "WHERE purge_at<=" in sql and result:
            entered.set()
            assert release.wait(5)
        return result

    with service.watch.lock, ThreadPoolExecutor(1) as pool:
        service.db.write("UPDATE documents SET purge_at=0")
        monkeypatch.setattr(service.db, "rows", delayed)
        expiry = pool.submit(service.watch.expire)
        try:
            assert entered.wait(5)
            result = save(admin, item).json()
            assert result["doc_id"] == retained["doc_id"]
        finally:
            release.set()
        expiry.result()
    assert wait_job(admin, result["job_id"])["state"] == "succeeded"
    assert service.watch.document(retained["doc_id"])["status"] == "ready"


def test_scan_cannot_move_a_restored_upload_to_an_old_copy(admin, books, retained, monkeypatch):
    from rag.parsing import content_hash

    service = admin.app.state.service
    item = upload(admin, "Café.txt", b"new content")
    copy = books / "copy.txt"
    copy.write_bytes(b"previous text")
    modified = int(retained["signature"].split(":")[1])
    os.utime(copy, ns=(modified, modified))
    entered, release = threading.Event(), threading.Event()

    def delayed(path):
        entered.set()
        assert release.wait(5)
        return content_hash(path)

    monkeypatch.setattr("rag.watch.content_hash", delayed)
    with ThreadPoolExecutor(1) as pool:
        scan = pool.submit(service.watch.scan, Progress(service.db))
        try:
            assert entered.wait(5)
            result = save(admin, item).json()
            assert result["doc_id"] == retained["doc_id"]
        finally:
            release.set()
        assert scan.result()["indexed_files"] == 1
    assert wait_job(admin, result["job_id"])["state"] == "succeeded"
    assert service.watch.document(retained["doc_id"])["relative_path"] == "Café.txt"
    assert service.db.count("documents") == 2


@pytest.mark.parametrize("name", ["Café.txt", "new.txt"])
def test_save_during_scan_owns_even_an_identical_file_signature(admin, books, retained, name):
    service = admin.app.state.service
    item = upload(admin, name, b"new")
    path = books / name
    path.write_bytes(b"old")

    class ReplaceBeforeIngest(Progress):
        def __call__(self, stage, *args):
            if stage == "扫描文件":
                modified = path.stat().st_mtime_ns
                path.unlink()
                self.result = save(admin, item).json()
                os.utime(path, ns=(modified, modified))

    progress = ReplaceBeforeIngest(service.db)
    assert service.watch.scan(progress)["indexed_files"] == 0
    assert wait_job(admin, progress.result["job_id"])["state"] == "succeeded"
    assert path.read_bytes() == b"new"
    assert service.watch.scan(Progress(service.db))["indexed_files"] == 0


def test_watcher_snapshot_before_save_and_manual_folder(admin, books, monkeypatch):
    service = admin.app.state.service
    row = upload(admin)
    entered, release = threading.Event(), threading.Event()
    snapshot = service.watch.snapshot

    def delayed(folder):
        found = snapshot(folder)
        entered.set()
        assert release.wait(5)
        return found

    monkeypatch.setattr(service.watch, "snapshot", delayed)
    service.settings.save(watchdog={"enabled": True, "debounce_seconds": 0})
    service.watch.wake.set()
    assert entered.wait(5)
    try:
        response = save(admin, row)
        assert response.status_code == 201, response.text
    finally:
        release.set()
    assert wait_job(admin, response.json()["job_id"])["state"] == "succeeded"
    assert service.watch.last["result"]["deleted_files"] == 0
    service.watch.change(service.watch.folders()[0]["id"], {"auto_index": False})
    result = save(admin, upload(admin, "manual.txt")).json()
    assert wait_job(admin, result["job_id"])["state"] == "succeeded"
    assert service.db.count("documents", "status='ready'") == 2
    assert (books / "manual.txt").is_file()


def test_exclusive_publish_late_race_and_fallback(admin, books, monkeypatch):
    row = upload(admin, "new.txt")
    publish = upload_files.publish

    def race(*args):
        (books / "new.txt").write_text("other")
        publish(*args)

    monkeypatch.setattr(upload_files, "publish", race)
    response = save(admin, row)
    assert response.status_code == 409 and response.json()["error"]["code"] == "file_exists"
    assert (books / "new.txt").read_bytes() == b"other" and len(list(books.iterdir())) == 1
    service = admin.app.state.service
    assert service.db.count("documents") == service.db.count("jobs") == 0
    monkeypatch.setattr(upload_files, "publish", publish)

    def unsupported(*args, **kwargs):
        raise OSError(errno.ENOTSUP, "no hard links")

    monkeypatch.setattr(os, "link", unsupported)
    response = save(admin, row, name="safe.txt")
    assert response.status_code == 201, response.text
    assert wait_job(admin, response.json()["job_id"])["state"] == "succeeded"
    assert (books / "safe.txt").read_bytes() == b"example"
    assert len(list(books.iterdir())) == 2


def test_expiry_capacity_restart_and_disk(admin, settings, monkeypatch):
    service = admin.app.state.service
    row = upload(admin)
    root = settings.data / "uploads"
    monkeypatch.setattr("rag.uploads.MAX_FILES", 1)
    assert (
        admin.post(URL, params={"name": "extra.txt"}, content=b"a", headers=HEADERS).status_code == 507
    )
    service.db.write("UPDATE uploads SET created_at=0")
    assert save(admin, row).status_code == 404
    fresh = upload(admin)
    (root / ("a" * 48)).write_text("interrupted")
    Uploads(service)
    assert [f.name for f in root.iterdir()] == [fresh["upload_id"]]
    service.db.write("UPDATE uploads SET created_at=0")
    Uploads(service)
    assert not list(root.iterdir())
    row = upload(admin)
    monkeypatch.setattr("rag.upload_files.shutil.disk_usage", lambda path: SimpleNamespace(free=0))
    assert save(admin, row).status_code == 507
    admin.delete(URL + "/" + row["upload_id"])
    assert (
        admin.post(URL, params={"name": "extra.txt"}, content=b"a", headers=HEADERS).status_code == 507
    )
    assert not list(root.iterdir())


def test_offline_or_symlink_target(admin, books, tmp_path):
    folder = admin.get(URL).json()["folders"][0]["id"]
    row = upload(admin)
    moved = tmp_path / "moved"
    books.rename(moved)
    assert save(admin, row, folder_id=folder).status_code == 409
    try:
        books.symlink_to(moved, target_is_directory=True)
    except OSError:
        pytest.skip("directory links unavailable")
    assert save(admin, row, folder_id=folder).status_code == 409
    assert not list(moved.iterdir())


def test_suggestion_active_model_balanced_folders_and_no_model(admin, books, tmp_path, monkeypatch):
    service = admin.app.state.service
    row = upload(admin, "topic.txt", b"camera")
    url = URL + "/" + row["upload_id"] + "/suggestion"
    suggestion = admin.get(url).json()
    assert suggestion["folder_id"] is None and suggestion["reason"]
    (books / "camera.txt").write_text("camera")
    other = tmp_path / "large"
    other.mkdir()
    for i in range(12):
        (other / f"many-{i}.txt").write_text(f"display {i}")
    service.watch.change(None, {"path": str(other)})
    job = Progress(service.db)
    service.watch.scan(job)
    model = Topics(dim=4)
    service.models.clients["candidate"] = model
    service.index.build(job, 80)
    before = service.db.count("chunks")
    calls = model.calls
    suggestion = admin.get(url).json()
    assert suggestion["folder_id"] == service.watch.folders()[0]["id"]
    assert suggestion["similar"][0]["title"] == "camera" and not suggestion["reason"]
    assert model.calls == calls + 1 and service.db.count("chunks") == before
    unmatched = upload(admin, "other.txt", b"audio")
    result = admin.get(URL + "/" + unmatched["upload_id"] + "/suggestion").json()
    assert result["folder_id"] is None and result["reason"]

    def fail(texts):
        raise Problem("模型不可用")

    monkeypatch.setattr(model, "embed", fail)
    assert admin.get(url).json()["folder_id"] is None
    assert save(admin, row).status_code == 201


def test_suggestion_uses_a_modest_lead_but_declines_close_or_weak_matches(
    admin, books, tmp_path, monkeypatch
):
    service = admin.app.state.service
    camera = service.watch.folders()[0]["id"]
    (books / "camera.txt").write_text("camera")
    for topic in ("display", "audio"):
        folder = tmp_path / topic
        folder.mkdir()
        (folder / "sample.txt").write_text(topic)
        service.watch.change(None, {"path": str(folder)})
    job = Progress(service.db)
    service.watch.scan(job)
    model = Topics(dim=4)
    service.models.clients["candidate"] = model
    service.index.build(job, 80)
    # The first two queries both have similar documents in multiple folders.
    queries = {
        "modest": [-0.5, 0.54, 0.49, 0.0],
        "close": [-0.5, 0.54, 0.52, 0.0],
        "weak": [-0.5, 0.35, 0.30, 0.2],
    }
    monkeypatch.setattr(model, "embed", lambda texts: [queries[t] for t in texts])

    def suggest(text):
        item = upload(admin, data=text.encode())
        return admin.get(f"{URL}/{item['upload_id']}/suggestion").json()

    match = suggest("modest")
    assert match["folder_id"] == camera and match["reason"] is None
    assert [d["score"] for d in match["similar"]] == pytest.approx([0.288, 0.215], abs=0.001)
    close = suggest("close")
    assert close["folder_id"] is None and close["reason"] and len(close["similar"]) == 2
    weak = suggest("weak")
    assert weak["folder_id"] is None and weak["reason"] and not weak["similar"]


def test_shutdown_removes_active_stream(settings):
    from rag.service import Service

    service = Service(settings)
    root = settings.data / "uploads"

    async def receive():
        if list(root.iterdir()) and next(root.iterdir()).stat().st_size:
            service.close()
            assert not list(root.iterdir())
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.request", "body": b"a" * 65536, "more_body": True}

    request = Request(
        {"type": "http", "headers": [(b"content-type", b"application/octet-stream")]}, receive
    )
    with pytest.raises(Problem, match="停止"):
        asyncio.run(service.uploads.receive(request, "stream.txt"))
    assert not list(root.iterdir())


def test_save_error_preserves_staging_and_cleans_temp(admin, books, settings, monkeypatch):
    row = upload(admin, "new.txt")
    service = admin.app.state.service
    path = settings.data / "uploads" / row["upload_id"]
    path.write_bytes(b"changed")
    assert save(admin, row).status_code == 409
    assert not list(books.iterdir())
    path.write_bytes(b"example")

    def full(*args):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(upload_files, "publish", full)
    assert save(admin, row).status_code == 507
    assert not list(books.iterdir())
    assert path.read_bytes() == b"example"
    assert service.db.count("jobs") == service.db.count("documents") == 0


@pytest.mark.skipif(os.name == "nt", reason="Tests POSIX directory descriptor cleanup after a move")
def test_directory_moved_during_copy(admin, books, tmp_path, monkeypatch):
    service = admin.app.state.service
    row = upload(admin)
    moved = tmp_path / "moved"
    target = service.uploads.target

    def swap(folder, name):
        if list(books.glob(".rag-*.tmp")):
            books.rename(moved)
            books.mkdir()
            (books / "other.txt").write_text("keep")
        return target(folder, name)

    monkeypatch.setattr(service.uploads, "target", swap)
    assert save(admin, row).status_code == 409
    assert not list(moved.iterdir())
    assert [f.name for f in books.iterdir()] == ["other.txt"]


def test_slow_suggestion_does_not_block_manual_save(admin, books, monkeypatch):
    service = admin.app.state.service
    for word in ("camera", "display", "audio"):
        (books / f"{word}.txt").write_text(word)
    job = Progress(service.db)
    service.watch.scan(job)
    model = Topics(dim=4)
    service.models.clients["candidate"] = model
    service.index.build(job, 80)
    row = upload(admin, "new.txt", ("camera " + "字" * 8000 + " tail").encode())
    url = URL + "/" + row["upload_id"] + "/suggestion"
    entered, release = threading.Event(), threading.Event()
    embed = model.embed

    def slow(texts):
        assert len(texts) == 3 and "tail" not in "".join(texts)
        assert "".join(texts).startswith("camera 字")
        entered.set()
        assert release.wait(8)
        return embed(texts)

    with service.watch.lock, ThreadPoolExecutor(1) as pool, monkeypatch.context() as patch:
        patch.setattr(model, "embed", slow)
        task = pool.submit(admin.get, url)
        assert entered.wait(5)
        try:
            assert admin.get("/api/v1/library/graph").status_code == 200
            response = save(admin, row)
            assert response.status_code == 201, response.text
        finally:
            release.set()
        assert task.result().json()["folder_id"] is not None
    assert wait_job(admin, response.json()["job_id"])["state"] == "succeeded"


def test_sample_reads_only_first_pdf_pages_and_docx_text(tmp_path):
    from rag.suggestions import sample

    staged = tmp_path / "staged"
    with pymupdf.open() as pdf:
        for i in range(4):
            pdf.new_page().insert_text((30, 30), f"Topic {i}")
        pdf.save(staged)
    text = sample(staged, ".pdf")
    assert "Topic 0" in text and "Topic 2" in text and "Topic 3" not in text
    doc = Document()
    doc.add_paragraph("研究 & camera")
    doc.save(staged)
    assert sample(staged, ".docx") == "研究 & camera"


def test_suggestion_does_not_wait_for_another_pdf(tmp_path):
    from rag.pdf import PDF_LOCK
    from rag.suggestions import sample

    with ThreadPoolExecutor(1) as pool, PDF_LOCK, pytest.raises(Problem, match="正在解析其他 PDF"):
        pool.submit(sample, tmp_path / "any", ".pdf").result(timeout=8)


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_saved_file_follows_umask(admin, books, tmp_path):
    reference = tmp_path / "ordinary.txt"
    reference.write_bytes(b"example")
    assert save(admin, upload(admin)).status_code == 201
    assert (books / "文档 甲.txt").stat().st_mode & 0o777 == reference.stat().st_mode & 0o777
