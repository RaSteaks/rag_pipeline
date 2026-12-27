import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf
import pytest
from docx import Document
from test_uploads import BASE, wait_job

from rag import parsing
from rag.blocks import block, markdown, other, sections, table
from rag.catalog import Catalog
from rag.chunking import chunk
from rag.config import Problem
from rag.parsing import parse_file
from rag.pdf import join_lines
from rag.retrieval import search, snippet


@pytest.mark.parametrize("limit", [16, 63, 512])
def test_lossless_unicode_and_long_blocks(limit):
    rng = random.Random(17)
    texts = ["短", "a" * 13001 + "末尾", "\n".join(["print('hello')"] * 50)]
    texts.extend("".join(rng.choices("AZ漢字 🎨👩‍💻。!?\n", k=n)) for n in range(1, 900, 37))
    for text in texts:
        result = chunk(sections([block(text)]), len, limit)
        assert "".join(c["body"] for c in result) == text
        assert all(c["tokens"] == len(c["text"]) <= limit for c in result)
    outline = sections(list(markdown("start\n# Tiny\nx\n## Tail\ny\n# End")))
    rows = chunk(outline, len, limit)
    for section in outline:
        bodies = "\n\n".join(c["body"] for c in rows if c["section_id"] == section["section_id"])
        assert all(b["markdown"] in bodies for b in section["blocks"])


def test_table_repeats_header_and_snippet_offsets():
    body = table([["A", "B"]] + [[str(n), "hello"] for n in range(45)])
    chunks = chunk(sections([block(body, "table")]), len, 100)
    assert all(c["body"].startswith("| A | B |") for c in chunks)
    assert all(f"| {n} | hello |" in "".join(c["body"] for c in chunks) for n in range(45))
    plain, spans = snippet("# 标题\n🎨 **功率**" + "x" * 400, "功率")
    assert len(plain) <= 240 and "*" not in plain
    assert plain[slice(*spans[0])] == "功率"


def test_outline_and_formats(tmp_path):
    outline = sections(list(markdown("intro\n# 一级\n## 二级\n```\n# code\n```\n# 新章")))
    assert [s["title"] for s in outline] == ["开头", "一级", "二级", "新章"]
    assert outline[0]["synthetic"] and outline[1]["parent_id"] is None
    assert (
        outline[2]["path"] == ["一级", "二级"] and outline[2]["parent_id"] == outline[1]["section_id"]
    )
    assert outline[2]["blocks"][1]["type"] == "code"
    outline = sections([block("A", page=1), block("B", page=10), block("C", page=11)], 11)
    assert [s["title"] for s in outline] == ["第 1–10 页", "第 11–11 页"]
    doc = Document()
    doc.add_heading("标题", level=2)
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "Data"
    doc.save(tmp_path / "a.docx")
    html = tmp_path / "a.html"
    html.write_text("<h2>标题</h2><table><tr><td>Data</td></tr></table>", encoding="utf-8")
    for path in (html, tmp_path / "a.docx"):
        heading, grid = other(path)
        assert heading["level"] == 2 and grid["type"] == "table" and "Data" in grid["markdown"]
    notebook = tmp_path / "a.ipynb"
    notebook.write_text(json.dumps({"cells": [{"cell_type": "code", "source": ["x=1"]}]}))
    assert next(other(notebook))["type"] == "code"
    assert join_lines(["multi-", "column", "中文", "段落"]) == "multicolumn中文段落"


def test_pdf_and_scan_error(books, service, job):
    with pymupdf.open() as doc:
        for i in range(2):
            page = doc.new_page()
            page.insert_text((40, 30), "Running head")
            page.insert_text((40, 110), "Chapter " + str(i))
            for y in (180, 280):
                for x, label in ((40, "left"), (340, "right")):
                    page.insert_text((x, y), label + str(y))
        doc.set_toc([[1, "Chapter 0", 1], [2, "Chapter 1", 2]])
        doc.save(books / "columns.pdf")
        png = doc[0].get_pixmap().tobytes()
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_image(page.rect, stream=png)
        doc.save(books / "scan.pdf")
    result = service.watch.scan(job)
    assert result["failed_files"] == 1
    row = service.db.one("SELECT * FROM documents WHERE status='failed'")
    assert "OCR" in row["error"] and row["revision"] is None
    doc = service.db.one("SELECT * FROM documents WHERE status='ready'")
    first, second = service.index.outline(doc["doc_id"])
    assert second["parent_id"] == first["section_id"]
    assert [b["markdown"] for b in first["blocks"]] == [
        "# Chapter 0",
        "left180",
        "left280",
        "right180",
        "right280",
    ]


def test_retry_leaves_failed_list_while_waiting_and_reports_new_result(admin, books):
    service = admin.app.state.service
    path = books / "scan.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_image(page.rect, stream=page.get_pixmap().tobytes())
        pdf.save(path)
    assert admin.post("/sync").json()["failed_files"] == 1
    failed = BASE + "/files?status=failed"
    (original,) = admin.get(failed).json()["items"]
    assert "OCR" in original["error"]
    retry = f"{BASE}/files/{original['doc_id']}/retry"
    with service.watch.lock:
        first = admin.post(retry).json()
        assert admin.get(failed).json()["total"] == 0
        (queued,) = admin.get(BASE + "/files?status=queued").json()["items"]
        assert queued["doc_id"] == original["doc_id"] and queued["error"] is None
        assert admin.post(retry).json() == first
        assert admin.get(BASE + "/jobs").json()["total"] == 1
    job = wait_job(admin, first["job_id"])
    assert job["state"] == "failed"
    (again,) = admin.get(failed).json()["items"]
    assert again["updated_at"] > original["updated_at"] and again["error"] == job["error"]

    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 100), "Recovered searchable text")
        pdf.save(path)
    with service.watch.lock:
        second = admin.post(f"{BASE}/jobs/{job['job_id']}/retry").json()
        assert admin.post(retry).json() == second
        assert admin.get(failed).json()["total"] == 0
    assert wait_job(admin, second["job_id"])["state"] == "succeeded"
    assert admin.get(failed).json()["total"] == 0
    assert admin.get(BASE + "/files?status=queued").json()["total"] == 0
    assert admin.get(BASE + "/files?status=ready").json()["items"][0]["chunks"] > 0


def test_retry_cancel_or_missing_source_does_not_leave_queued_file(admin, books):
    service = admin.app.state.service
    path = books / "empty.txt"
    path.write_bytes(b"")
    assert admin.post("/sync").json()["failed_files"] == 1
    failed = BASE + "/files?status=failed"
    (doc,) = admin.get(failed).json()["items"]
    retry = f"{BASE}/files/{doc['doc_id']}/retry"
    with service.watch.lock:
        job = admin.post(retry).json()["job_id"]
        assert admin.post(f"{BASE}/jobs/{job}/cancel").is_success
        assert wait_job(admin, job)["state"] == "cancelled"
        assert admin.get(failed).json()["total"] == 1
    path.unlink()
    missing = wait_job(admin, admin.post(retry).json()["job_id"])
    assert missing["state"] == "failed" and "不存在" in missing["error"]
    assert admin.get(failed).json()["items"][0]["error"] == missing["error"]


def test_rejected_retry_keeps_original_failure(service, books, job):
    (books / "empty.txt").write_bytes(b"")
    assert service.watch.scan(job)["failed_files"] == 1
    doc = service.db.one("SELECT * FROM documents")
    service.jobs.close()
    with pytest.raises(Problem, match="无法启动后台任务"):
        service.jobs.submit("ingest", "处理文件", id=doc["doc_id"], force=False)
    assert service.db.one("SELECT * FROM documents") == doc
    assert service.db.count("jobs") == 0


def test_restart_recovers_interrupted_retry_but_keeps_new_files_pending(settings):
    db = Catalog(settings.data)
    db.write("""INSERT INTO documents(doc_id,status,retries) VALUES
                ('new','queued',0),('waiting','queued',1),('running','parsing',2)""")
    db.close()
    db = Catalog(settings.data)
    try:
        assert db.count("documents", "status='failed' AND error LIKE '%重启%'") == 2
        assert db.count("documents", "doc_id='new' AND status='queued'") == 1
    finally:
        db.close()


def test_move_delete_expiry_offline(books, service, job, tmp_path):
    directory = tmp_path / "batch"
    directory.mkdir()
    (directory / "in.txt").write_text("brown kiwi")
    (directory / "keep.txt").write_text("green kiwi fruit")
    directory.rename(books / "incoming")
    assert service.watch.scan(job)["indexed_files"] == 2
    (books / "incoming" / "in.txt").unlink()
    report = service.watch.scan(job)
    assert (report["indexed_files"], report["deleted_files"]) == (0, 1)
    rows = search(service, "kiwi", 10)["items"]
    assert {r["deleted"] for r in rows} == {True, False}
    deleted = service.db.one("SELECT * FROM documents WHERE status='deleted'")
    assert deleted["purge_at"] - deleted["deleted_at"] == 259200
    books.rename(tmp_path / "offline")
    service.watch.scan(job)
    assert service.watch.folders()[0]["status"] == "offline"
    assert service.db.count("documents", "status='ready'") == 1
    service.db.write("UPDATE documents SET purge_at=0 WHERE deleted_at IS NOT NULL")
    service.watch.expire()
    assert service.db.count("documents") == 1 and service.db.count("keywords") == 1


def test_unstable_and_manual_only(books, service, job):
    file = books / "grow.txt"
    file.write_text("first half")
    service.settings.cfg.watchdog.debounce_seconds = 0.25
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(service.watch.scan, job)
        time.sleep(0.1)
        file.write_text("first half last half")
        assert future.result()["indexed_files"] == 0
    service.watch.change(service.watch.folders()[0]["id"], {"auto_index": False})
    assert service.watch.scan(job, automatic=True)["indexed_files"] == 0
    assert service.watch.scan(job)["indexed_files"] == 1
    assert search(service, "last", 1)["count"] == 1


def test_read_api_and_path_protection(admin, books, tmp_path):
    file = books / "notes.md"
    file.write_text("intro\n# Topic\nUseful material")
    assert admin.post("/sync").json()["indexed_files"] == 1
    folder = admin.get("/api/v1/manager/folders").json()["items"][0]
    assert (
        admin.post("/api/v1/manager/folders", json={"path": str(books / "nested")}).status_code == 409
    )
    assert admin.get("/api/v1/manager/fs", params={"path": str(books / "..")}).status_code == 422
    item = admin.get("/api/v1/library/home").json()["recent"][0]
    url = "/api/v1/library/documents/" + item["doc_id"]
    outline = admin.get(url).json()["outline"]
    link = url + "/sections/" + outline[0]["section_id"]
    section = admin.get(link).json()
    assert section["next"]["title"] == "Topic" and section["blocks"][0]["chunk_ids"]
    assert admin.get(url + "/pages/1?width=9999").status_code == 422
    assert admin.get(url + "/assets/..%5Csecret").status_code == 404
    assert "attachment" in admin.get(url + "/original").headers["content-disposition"]
    file.unlink()
    if hasattr(file, "symlink_to"):
        try:
            file.symlink_to(tmp_path / "config.yaml")
        except OSError:
            pass
    assert admin.get(url + "/original").status_code == 404
    assert admin.delete("/api/v1/manager/folders/" + folder["id"]).status_code == 200
    assert admin.get(url).status_code == 404


def test_moved_file_keeps_its_document(service, job, books):
    (books / "old.txt").write_text("same words")
    service.watch.scan(job)
    before = service.db.one("SELECT * FROM documents")
    (books / "sub").mkdir()
    (books / "old.txt").rename(books / "sub" / "new.txt")
    result = service.watch.scan(job)
    after = service.db.rows("SELECT * FROM documents")
    assert len(after) == 1
    assert (after[0]["doc_id"], after[0]["revision"]) == (before["doc_id"], before["revision"])
    assert Path(after[0]["relative_path"]).as_posix() == "sub/new.txt"
    assert (after[0]["title"], after[0]["status"]) == ("new", "ready")
    assert result["deleted_files"] == result["indexed_files"] == 0


def test_equal_size_and_time_is_not_a_move(service, job, books):
    (books / "a.txt").write_text("first")
    stat = (books / "a.txt").stat()
    service.watch.scan(job)
    (books / "a.txt").unlink()
    (books / "b.txt").write_text("other")
    os.utime(books / "b.txt", ns=(stat.st_atime_ns, stat.st_mtime_ns))
    service.watch.scan(job)
    status = {r["relative_path"]: r["status"] for r in service.db.rows("SELECT * FROM documents")}
    assert status == {"a.txt": "deleted", "b.txt": "ready"}


def test_encodings_and_hidden_markup(tmp_path):
    path = tmp_path / "a.txt"
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "utf-16"):
        path.write_bytes("峰值亮度 1000 尼特".encode(encoding))
        assert [b["markdown"] for b in other(path)] == ["峰值亮度 1000 尼特"]
    path.write_bytes("un café à la carte".encode("cp1252"))
    assert next(other(path))["markdown"] == "un café à la carte"
    page = tmp_path / "a.html"
    page.write_bytes(
        '<!DOCTYPE html><meta charset="gbk"><body><!-- 内部备注 --><p>正文</p></body>'.encode("gbk")
    )
    assert [b["markdown"] for b in other(page)] == ["正文"]


def test_markdown_pictures_and_long_fences():
    blocks = list(markdown("![图](a.png)\n紧跟着的说明\n\n````\n```\ncode\n```\n````\n后文"))
    assert [(b["type"], b["markdown"]) for b in blocks] == [
        ("image", "![图](a.png)"),
        ("paragraph", "紧跟着的说明"),
        ("code", "````\n```\ncode\n```\n````"),
        ("paragraph", "后文"),
    ]


def test_long_rows_of_any_table_keep_header_and_key():
    body = table([["Version", "Changes"], ["4.2", "word " * 60], ["4.1", "short"]])
    chunks = chunk(sections([block(body, "table")]), len, 120)
    assert all("| Version | Changes |" in c["body"] for c in chunks)
    assert all("| 4.2 |" in c["body"] for c in chunks if "word" in c["body"])
    assert "".join(c["body"] for c in chunks).count("word") == 60


def test_footnotes_and_prose_beside_leaders_are_kept(books, service, job):
    with pymupdf.open() as doc:
        for i, word in enumerate(["alpha", "bravo", "carol", "delta"]):
            page = doc.new_page()
            for y in range(100, 700, 40):
                page.insert_text((50, y), f"Body text line {y} on page {word}")
            page.insert_text((50, 815), f"Footnote about {word}", fontsize=7)
            page.insert_text((400, 815), f"Report {i + 1}", fontsize=7)
        page.insert_text((50, 720), "Install ........ 3")
        page.insert_text((50, 740), "Remove ........ 4")
        page = doc.new_page()
        page.insert_text((50, 100), "Sensor one ........ 120")
        page.insert_text((50, 140), "Sensor two ........ 190")
        doc.save(books / "notes.pdf")
    service.watch.scan(job)
    text = "\n".join(r["markdown"] for r in service.db.rows("SELECT markdown FROM blocks"))
    assert all(f"Footnote about {word}" in text for word in ("alpha", "bravo", "carol", "delta"))
    assert "Body text line 100 on page delta" in text and "Report 2" not in text
    assert "Sensor two" in text


def test_one_failed_page_does_not_cost_the_other_descriptions(books, service, job, monkeypatch):
    with pymupdf.open() as doc:
        for i in range(3):
            doc.new_page().insert_text((50, 100), f"Page number {i + 1} text")
        doc.save(books / "a.pdf")
    service.settings.save(image_description={"enabled": True, "backend": "server"})
    calls = []

    def describe(png, vision, local):
        calls.append(len(calls))
        if len(calls) == 2:
            raise ValueError
        return f"picture {len(calls)}"

    monkeypatch.setattr("rag.pdf.describe", describe)
    service.watch.scan(job)
    row = service.db.one("SELECT * FROM documents")
    assert row["status"] == "ready" and "第 2 页的图像描述失败" in row["error"]
    # Another parse of the same content only asks for the page that is missing.
    path = books / "a.pdf"
    outline = parse_file(path, service.settings, job)[-1]
    assert len(calls) == 4
    text = "\n".join(b["markdown"] for s in outline for b in s["blocks"])
    assert all(f"picture {n}" in text for n in (1, 3, 4))


def test_changed_file_is_not_cached_under_its_old_content(books, settings, job, monkeypatch):
    path = books / "a.txt"
    path.write_text("before")
    read = parsing.other

    def slow(file):
        path.write_text("after!")
        return read(file)

    monkeypatch.setattr(parsing, "other", slow)
    with pytest.raises(Problem, match="写入"):
        parse_file(path, settings, job)
    monkeypatch.setattr(parsing, "other", read)
    path.write_text("before")
    assert parse_file(path, settings, job)[-1][0]["blocks"][0]["markdown"] == "before"


@pytest.mark.parametrize("unknown_marker", [False, True])
def test_replacement_with_equal_size_and_time_is_found(
    service, job, books, monkeypatch, unknown_marker
):
    if unknown_marker:
        # Some Windows volumes cannot supply a usable native change time.
        monkeypatch.setattr("rag.indexing.change_time", lambda path: None)
        monkeypatch.setattr("rag.watch.change_time", lambda path: None)
    path = books / "a.txt"
    path.write_text("first")
    stat = path.stat()
    service.watch.scan(job)
    assert service.watch.scan(job)["skipped_files"] == 1
    time.sleep(0.02)
    path.write_text("other")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert service.watch.scan(job)["indexed_files"] == 1
    assert search(service, "other", 1)["count"] == 1
    # The old parse result has no reader any more.
    assert len(list((service.settings.data / "parsed").iterdir())) == 1


def test_narrower_scope_removes_files_at_once(service, job, books):
    (books / "sub").mkdir()
    (books / "sub" / "a.txt").write_text("nested")
    (books / "b.md").write_text("markdown")
    (books / "c.txt").write_text("plain")
    service.watch.scan(job)
    folder = service.watch.folders()[0]["id"]

    def left():
        return {r["relative_path"] for r in service.db.rows("SELECT * FROM documents")}

    service.watch.change(folder, {"recursive": False})
    assert left() == {"b.md", "c.txt"}
    service.watch.change(folder, {"file_types": [".txt"]})
    assert left() == {"c.txt"}
    assert service.watch.scan(job)["deleted_files"] == 0


def test_watcher_survives_an_unexpected_error(service, books, monkeypatch):
    (books / "a.txt").write_text("text")
    service.settings.cfg.watchdog.enabled = True
    service.settings.cfg.watchdog.batch_interval_seconds = 0.25
    scan = service.watch.scan
    calls = []

    def broken(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise AttributeError
        return scan(*args, **kwargs)

    monkeypatch.setattr(service.watch, "scan", broken)
    service.watch.thread.start()
    for _ in range(100):
        if service.db.count("documents", "status='ready'"):
            break
        time.sleep(0.05)
    assert service.db.count("documents", "status='ready'") == 1
