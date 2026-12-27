import time
from threading import Barrier, Event

import pytest
import yaml
from test_index import Model
from test_uploads import wait_job

from rag.config import Settings
from rag.jobs import Progress
from rag.retrieval import search

M = "/api/v1/manager"
FOLDERS = M + "/folders"
CONFIG = M + "/config"


def source(path, **options):
    path.mkdir()
    (path / (path.name + ".txt")).write_text("new document")
    return {"path": str(path), **options}


def configure(admin, **changes):
    current = admin.get(CONFIG).json()
    data = yaml.safe_load(current["yaml_text"]) | changes
    response = admin.put(CONFIG, json=current | {"yaml_text": yaml.safe_dump(data)})
    assert response.status_code == 200, response.text
    return response.json()["job_id"]


@pytest.mark.parametrize("watchdog", [True, False])
def test_add_and_yaml_batch(admin, settings, tmp_path, watchdog):
    service = admin.app.state.service
    if watchdog:
        assert (
            configure(
                admin, watchdog={"enabled": True, "debounce_seconds": 0, "batch_interval_seconds": 3600}
            )
            is None
        )
        for _ in range(200):
            if service.watch.running:
                break
            time.sleep(0.01)
        assert service.watch.running
    folder = admin.post(FOLDERS, json=source(tmp_path / "one")).json()
    first = wait_job(admin, folder["job_id"])
    assert (first["kind"], first["title"], first["state"]) == ("scan", "收录新增文件夹", "succeeded")
    assert service.db.count("documents", "status='ready'") == 1
    existing = [f.model_dump() for f in settings.cfg.knowledge_sources]
    job = configure(
        admin,
        knowledge_sources=[
            *existing,
            source(tmp_path / "two"),
            source(tmp_path / "three"),
            source(tmp_path / "manual", auto_index=False),
            source(tmp_path / "disabled", enabled=False),
        ],
    )
    result = wait_job(admin, job)
    assert result["title"] == "收录新增文件夹"
    assert result["result"]["scanned_files"] == 2
    assert service.db.count("documents", "status='ready'") == 3
    assert configure(admin) is None
    assert service.db.count("jobs") == 2
    assert service.watch.thread.is_alive()


def test_scope_changes_only(admin, tmp_path):
    service = admin.app.state.service
    root = tmp_path / "manual"
    folder = admin.post(
        FOLDERS, json=source(root, auto_index=False, recursive=False, file_types=["md"])
    ).json()
    url = FOLDERS + "/" + folder["id"]
    assert folder["job_id"] is None
    assert admin.post(FOLDERS, json=source(tmp_path / "off", enabled=False)).json()["job_id"] is None
    assert admin.patch(url, json={"name": "New", "weight": 5}).json()["job_id"] is None
    assert service.db.count("jobs") == 0

    def update(**changes):
        job_id = admin.patch(url, json=changes).json()["job_id"]
        job = wait_job(admin, job_id)
        assert job["title"] == "更新文件夹索引" and job["state"] == "succeeded"
        return job["result"]["indexed_files"]

    assert update(auto_index=True) == 0
    assert update(file_types=["txt", "md"]) == 1
    alias = str(root / ".." / root.name)
    for body in ({"name": "alias"}, {"weight": 2}, {"path": alias}, {"file_types": ["MD", ".txt"]}):
        saved = admin.patch(url, json=body).json()
        assert saved["id"] == folder["id"] and saved["job_id"] is None
    source(root / "sub")
    assert update(recursive=True) == 1
    assert update(book_mode="files") == 0
    assert admin.patch(url, json={"enabled": False}).json()["job_id"] is None
    (root / "extra.txt").write_text("extra")
    assert update(enabled=True) == 1
    assert service.db.count("documents") == 3
    assert admin.delete(url).json() == {"status": "ok"}
    assert service.db.count("jobs") == 5


@pytest.mark.parametrize("auto_index", [True, False])
@pytest.mark.parametrize("watchdog", [True, False])
def test_reenable_repairs_existing_documents_before_next_periodic_scan(
    admin, books, tmp_path, auto_index, watchdog
):
    service = admin.app.state.service
    folder = service.watch.folders()[0]
    url = FOLDERS + "/" + folder["id"]
    (books / "known.txt").write_text("orchid")
    job = Progress(service.db)
    assert service.watch.scan(job)["indexed_files"] == 1
    assert admin.patch(url, json={"enabled": False, "auto_index": auto_index}).is_success
    other = tmp_path / "unrelated"
    other.mkdir()
    added = admin.post(FOLDERS, json={"path": str(other)}).json()
    assert wait_job(admin, added["job_id"])["state"] == "succeeded"
    if watchdog:
        before = service.watch.last
        configure(
            admin, watchdog={"enabled": True, "debounce_seconds": 0, "batch_interval_seconds": 3600}
        )
        # Wait for the initial round before adding an unrelated file.
        for _ in range(200):
            if service.watch.last is not before:
                break
            time.sleep(0.01)
        assert service.watch.last is not before
    service.models.clients["candidate"] = Model()
    service.index.build(job, 100)
    assert not service.db.count("chunks")
    (books / "another.txt").write_text("rose")
    (other / "not-due.txt").write_text("unrelated")
    saved = admin.patch(url, json={"enabled": True}).json()
    if auto_index:
        assert wait_job(admin, saved["job_id"])["state"] == "succeeded"
    else:
        assert saved["job_id"] is None
    for _ in range(100):
        if not service.index.missing(service.db.version()):
            break
        time.sleep(0.01)
    assert not service.index.missing(service.db.version())
    with service.watch.lock:
        assert not service.db.count("documents", "folder_id=?", (added["id"],))
        assert service.db.count("documents") == (2 if auto_index else 1)
    assert search(service, "orchid", 1)["items"][0]["snippet"] == "orchid"


def test_legacy_saves_reload_and_exclusion_changes(admin, settings, tmp_path):
    service = admin.app.state.service
    root = tmp_path / "old"
    body = admin.get(CONFIG).json()
    data = yaml.safe_load(body["yaml_text"])
    data["knowledge_sources"] = [source(root, name="docs")]
    data["exclude"]["files"] = ["*.txt", "*.tmp"]
    body["yaml_text"] = yaml.safe_dump(data)
    assert admin.post("/config/save-text", json=body).json()["reload"]["sources"] == 1
    assert configure(admin, exclude={"files": ["*.tmp", "*.txt"]}) is None
    updated = configure(admin, exclude={"files": ["*.tmp"]})
    assert wait_job(admin, updated)["title"] == "更新文件夹索引"
    assert service.db.count("documents", "relative_path='old.txt'") == 1
    changed = {"knowledge_sources": [source(tmp_path / "quick", name="docs")]}
    assert admin.post("/config/save-quick", json=changed).status_code == 200
    job = admin.get(M + "/jobs").json()["items"][0]
    assert wait_job(admin, job["job_id"])["result"]["indexed_files"] == 1
    assert service.db.count("documents", "relative_path='quick.txt'") == 1
    raw = yaml.safe_load(settings.path.read_text())
    raw["knowledge_sources"].append(source(tmp_path / "reload"))
    settings.path.write_text(yaml.safe_dump(raw))
    assert admin.post("/reload-config").json() == {"status": "reloaded", "sources": 2}
    job = admin.get(M + "/jobs").json()["items"][0]
    assert wait_job(admin, job["job_id"])["result"]["indexed_files"] == 1
    assert service.db.count("documents", "relative_path='reload.txt'") == 1
    replacement = admin.patch(
        FOLDERS + "/" + service.db.one("SELECT id FROM folders WHERE name='docs'")["id"],
        json=source(tmp_path / "replacement"),
    ).json()
    assert wait_job(admin, replacement["job_id"])["result"]["indexed_files"] == 1


def test_waiting_edits_share_one_worker_and_retry_the_whole_batch(admin, tmp_path):
    service = admin.app.state.service
    with service.watch.lock:
        folders = [admin.post(FOLDERS, json=source(tmp_path / str(i))).json() for i in range(7)]
        job_id = folders[0]["job_id"]
        assert job_id and {row["job_id"] for row in folders} == {job_id}
        url = M + "/jobs/" + job_id
        for _ in range(100):
            job = admin.get(url).json()
            if job["stage"] == "等待当前扫描完成":
                break
            time.sleep(0.01)
        assert job["cancellable"] and job["stage"] == "等待当前扫描完成"
        # Three unrelated tasks can still run concurrently in the four-worker pool.
        barrier = Barrier(4, timeout=4)
        workers = [service.jobs.pool.submit(barrier.wait) for _ in range(3)]
        barrier.wait()
        for worker in workers:
            worker.result()
        assert admin.delete(FOLDERS + "/" + folders[0]["id"]).is_success
        for i, key in enumerate(("enabled", "auto_index"), 1):
            assert (
                admin.patch(FOLDERS + "/" + folders[i]["id"], json={key: False}).json()["job_id"]
                is None
            )
        patched = admin.patch(FOLDERS + "/" + folders[3]["id"], json={"recursive": False})
        assert patched.json()["job_id"] == job_id
        assert admin.post(url + "/cancel").is_success
        assert wait_job(admin, job_id)["state"] == "cancelled"
        retry = admin.post(url + "/retry").json()["job_id"]
    result = wait_job(admin, retry)
    assert result["state"] == "succeeded" and result["title"] == "更新文件夹索引"
    assert result["result"]["indexed_files"] == 4
    assert {doc["relative_path"] for doc in service.db.rows("SELECT relative_path FROM documents")} == {
        "3.txt",
        "4.txt",
        "5.txt",
        "6.txt",
    }


def test_edit_during_scan_schedules_followup_and_rechecks_next_folder(admin, tmp_path, monkeypatch):
    service = admin.app.state.service
    entered, release = Event(), Event()
    snapshot = service.watch.snapshot

    def pause(folder):
        if folder["name"] == "first":
            entered.set()
            assert release.wait(5)
        return snapshot(folder)

    monkeypatch.setattr(service.watch, "snapshot", pause)
    try:
        first = configure(
            admin, knowledge_sources=[source(tmp_path / "first"), source(tmp_path / "second")]
        )
        assert entered.wait(5)
        second = service.db.one("SELECT id FROM folders WHERE name='second'")
        assert (
            admin.patch(FOLDERS + "/" + second["id"], json={"enabled": False}).json()["job_id"] is None
        )
        later = admin.post(FOLDERS, json=source(tmp_path / "third")).json()["job_id"]
        assert later and later != first
        assert admin.post(FOLDERS, json=source(tmp_path / "fourth")).json()["job_id"] == later
    finally:
        release.set()
    assert wait_job(admin, first)["result"]["scanned_files"] == 1
    assert wait_job(admin, later)["result"]["indexed_files"] == 2
    assert service.db.count("documents") == 3


def test_full_queue_does_not_undo_saved_folder(admin, settings, tmp_path):
    service = admin.app.state.service
    with service.watch.lock:
        for _ in range(64):
            service.jobs.submit("scan", "手动扫描")
        added = admin.post(FOLDERS, json=source(tmp_path / "new"))
        assert added.status_code == 200 and added.json()["job_id"] is None
        assert Settings(settings.path).cfg.knowledge_sources[-1].name == "new"
        assert service.db.count("logs", "level='WARNING' AND message LIKE '%自动扫描%'") == 1
        service.jobs.stop()


def test_failed_job_insert_does_not_report_a_failed_folder_save(admin, settings, tmp_path):
    service = admin.app.state.service
    service.db.write("""CREATE TRIGGER reject_job BEFORE INSERT ON jobs BEGIN
                        SELECT RAISE(ABORT, 'job unavailable'); END""")
    response = admin.post(FOLDERS, json=source(tmp_path / "saved"))
    assert response.status_code == 200 and response.json()["job_id"] is None
    assert Settings(settings.path).cfg.knowledge_sources[-1].name == "saved"
    assert service.db.count("jobs") == 0
    assert service.db.count("logs", "level='WARNING' AND message LIKE '%自动扫描%'") == 1
