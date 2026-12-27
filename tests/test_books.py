import os
import re
import sqlite3
from collections import Counter

import pytest
from test_graph import Topics
from test_uploads import save, upload, wait_job

from rag import book_views
from rag.catalog import Catalog
from rag.jobs import Progress
from rag.service import Service

L = "/api/v1/library"
M = "/api/v1/manager"


def mkdocs(root):
    docs = root / "docs"
    docs.mkdir(parents=True)
    (root / "mkdocs.yml").write_text(
        "site_name: 一本完整的书\nplugins: [!!python/name:missing.plugin '']\n"
        "nav:\n  - 首页: index.md\n  - 上篇:\n    - 第一章: one.md\n    - two.md\n",
        encoding="utf8",
    )
    (root / "README.md").write_text("project")
    (root / "export.pdf").write_bytes(b"ignore")
    (docs / "index.md").write_text("# 备用书名\n\n介绍", encoding="utf8")
    (docs / "one.md").write_text("没有一级标题\n\n## 实例\n\ncamera", encoding="utf8")
    (docs / "two.md").write_text("# 第二章\n\ncamera\n\n## 细节\n文字", encoding="utf8")
    (docs / "extra.md").write_text("reference")
    (docs / "blank.md").write_text("# Empty\n")
    return root / "mkdocs.yml"


def test_book_api_and_navigation(admin, books):
    mkdocs(books)
    assert admin.post("/sync").json()["indexed_files"] == 4
    folder = admin.get(M + "/folders").json()["items"][0]
    book = folder["books"][0]
    id = book["book_id"]
    assert (folder["book_mode"], folder["documents"], book["skipped"]) == ("auto", 4, 4)
    assert book["title"] == "一本完整的书" and book["whole_folder"]
    ref = {"book_id": id, "title": book["title"]}
    home = admin.get(L + "/home").json()
    assert home["folders"][0]["book"] == ref | {"chapters": 2}
    assert home["totals"] == {"books": 1, "documents": 0, "sections": 6, "chunks": 6}
    assert len(home["recent"]) == home["folders"][0]["added_today"] == 1
    assert home["recent"][0]["kind"] == "book"
    graph = admin.get(L + "/graph").json()
    assert graph["total"] == 0 and not graph["documents"]
    detail = admin.get(f"{L}/books/{id}").json()
    assert graph["books"] == [detail | {"slot": 0}]
    pages = detail["pages"]
    assert [(p["title"], p["depth"], p["kind"]) for p in pages] == [
        ("首页", 0, "index"),
        ("上篇", 0, "chapter"),
        ("第一章", 1, "chapter"),
        ("第二章", 1, "chapter"),
        ("extra", 0, "extra"),
    ]
    assert pages[1]["doc_id"] is pages[1]["status"] is None
    assert pages[3]["size"] == len("camera文字")
    one, two = pages[2]["doc_id"], pages[3]["doc_id"]
    for text in ("第一章", "one.md"):
        listing = admin.get(L + "/documents", params={"q": text}).json()
        assert listing["total"] == 1
        assert listing["items"][0]["matches"] == [{"doc_id": one, "title": "第一章"}]
    assert len(admin.get(L + "/documents?q=docs").json()["items"][0]["matches"]) == 3
    assert admin.get(L + "/documents?q=unknown").json()["total"] == 0
    files = admin.get(M + "/files").json()
    assert files["total"] == 1 and files["items"][0]["chunks"] == 6
    assert admin.get(M + "/files?status=ready").json()["total"] == 4
    chapters = admin.get(M + "/files?book=" + id).json()["items"]
    assert [r["doc_id"] for r in chapters] == [p["doc_id"] for p in pages if p["doc_id"]]
    assert all(r["book"] == ref for r in chapters)
    first = admin.get(f"{L}/documents/{one}").json()
    second = admin.get(f"{L}/documents/{two}").json()
    assert first["book"] == second["book"] == ref
    last_section = first["outline"][-1]["section_id"]
    first_section = second["outline"][0]["section_id"]
    end = admin.get(f"{L}/documents/{one}/sections/{last_section}").json()
    start = admin.get(f"{L}/documents/{two}/sections/{first_section}").json()
    assert end["next"] == {
        "doc_id": two,
        "doc_title": "第二章",
        "title": "第二章",
        "section_id": first_section,
    }
    assert end["prev"]["doc_id"] == one
    assert start["prev"]["doc_id"] == one and start["prev"]["section_id"] == last_section
    hits = admin.post("/api/v1/search", json={"query": "camera"}).json()["items"]
    assert {hit["doc_id"] for hit in hits} == {one, two}
    assert all(hit["book"] == ref for hit in hits)
    assert admin.get(M + "/uploads").json()["folders"][0]["writable"] is False
    assert save(admin, upload(admin, "new.md")).status_code == 409
    assert not (books / "new.md").exists()
    assert admin.patch(M + "/folders/" + folder["id"], json={"enabled": False}).is_success
    assert admin.get(L + "/books/" + id).status_code == 404
    assert admin.get(L + "/documents").json()["total"] == 0


def test_reorder_rename_embeddings_and_prefix(admin, books):
    nav = mkdocs(books)
    s = admin.app.state.service
    job = Progress(s.db)
    s.watch.scan(job)
    model = Topics(dim=4)
    s.models.clients["candidate"] = model
    s.index.build(job, 120)
    book = s.graph.snapshot()["books"][0]
    key = book["book_id"]
    first = book["pages"][2]["doc_id"]
    second = book["pages"][3]["doc_id"]
    texts = [r["text"] for r in s.db.rows("SELECT text FROM chunks")]
    assert any(t.startswith("一本完整的书 / 第一章 / 实例\n") for t in texts)
    assert any(t.startswith("一本完整的书 / 第二章 / 细节\n") for t in texts)
    assert not any("第二章 / 第二章" in t for t in texts)
    preview = admin.post(M + "/chunk-preview", json={"doc_id": second}).json()
    assert preview["items"][0]["path"] == ["一本完整的书", "第二章"]
    small = admin.post(M + "/chunk-preview", json={"doc_id": second, "target_tokens": 24}).json()
    assert all(
        item["text"].startswith("一本完整的书 / 第二章") and item["tokens"] <= 24
        for item in small["items"]
    )
    related = admin.get(
        f"{L}/documents/{second}/sections/" + s.index.outline(second)[0]["section_id"] + "/related"
    ).json()["items"]
    assert related and all(hit["book"]["book_id"] == key for hit in related)
    calls = model.calls
    before = {r["doc_id"]: r["revision"] for r in s.db.rows("SELECT doc_id,revision FROM documents")}

    def replace(old, new):
        stamp = nav.stat()
        nav.write_text(nav.read_text("utf8").replace(old, new), encoding="utf8")
        os.utime(nav, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert nav.stat().st_size == stamp.st_size
        return s.watch.scan(job, automatic=True)["indexed_files"]

    assert replace("- 第一章: one.md\n    - two.md", "- two.md\n    - 第一章: one.md") == 0
    assert model.calls == calls
    assert s.graph.snapshot()["books"][0]["pages"][2]["doc_id"] == second
    assert replace("第一章", "新一章") == 1
    assert model.calls == calls + 1
    after = {r["doc_id"]: r["revision"] for r in s.db.rows("SELECT doc_id,revision FROM documents")}
    assert [k for k in before if before[k] != after[k]] == [first]
    assert replace("一本完整的书", "新的完整书名") == 4
    for title, expected in (("指定标题", "指定标题"), (None, "新的完整书名")):
        assert admin.patch(M + "/books/" + key, json={"title": title}).json()["title"] == expected
        latest = s.db.one("SELECT job_id FROM jobs WHERE kind='book' ORDER BY created_at DESC")
        assert wait_job(admin, latest["job_id"])["state"] == "succeeded"
        assert all(r["text"].startswith(expected + " / ") for r in s.db.rows("SELECT text FROM chunks"))
    task = admin.post(f"{M}/books/{key}/reparse").json()
    assert wait_job(admin, task["job_id"])["state"] == "succeeded"
    assert s.graph.snapshot()["books"][0]["slot"] == book["slot"]


@pytest.mark.parametrize(
    "manifest,meta,title",
    [
        ("SUMMARY.md", "book.json", "GitBook"),
        ("_sidebar.md", None, "首页名"),
        ("SUMMARY.md", "book.toml", "mdBook"),
    ],
)
def test_external_summary(books, service, job, manifest, meta, title):
    body = books
    if meta == "book.toml":
        body = books / "content"
        body.mkdir()
        (books / meta).write_text('[book]\ntitle = "mdBook"\nsrc = "content"\n')
    if meta == "book.json":
        (books / meta).write_text('{"title": "GitBook"}')
    (body / "README.md").write_text("# 首页名\n\nintro", encoding="utf8")
    (body / "two.md").write_text("body")
    (body / manifest).write_text("# Summary\n* [Start](README.md)\n* Topic\n  * [Two](two.md)")
    assert service.watch.scan(job)["indexed_files"] == 2
    book = service.graph.snapshot()["books"][0]
    assert book["title"] == title and book["source"] == manifest
    assert [(p["title"], p["depth"]) for p in book["pages"]] == [("Start", 0), ("Topic", 0), ("Two", 1)]


def test_forced_book_toggle_and_moves(books, service, job):
    for name in ("10-end", "2-start"):
        (books / (name + ".md")).write_text(name)
    (books / "ignored.txt").write_text("note")
    folder = service.watch.folders()[0]["id"]
    service.watch.scan(job)
    ids = {d["doc_id"] for d in service.graph.snapshot()["documents"] if d["format"] == "md"}
    service.watch.change(folder, {"book_mode": "book"})
    service.watch.scan(job)
    book = service.graph.snapshot()["books"][0]
    assert book["source"] is None and book["title"] == books.name
    assert [p["title"] for p in book["pages"]] == ["2-start", "10-end"]
    assert {p["doc_id"] for p in book["pages"]} == ids
    (books / "10-end.md").rename(books / "3-next.md")
    service.watch.scan(job)
    assert {p["doc_id"] for p in service.graph.snapshot()["books"][0]["pages"]} == ids
    service.watch.change(folder, {"book_mode": "files"})
    assert service.watch.scan(job)["indexed_files"] == 3
    assert not service.graph.snapshot()["books"]
    assert not service.db.count("documents", "prefix IS NOT NULL")
    assert {d["doc_id"] for d in service.graph.snapshot()["documents"] if d["format"] == "md"} == ids
    service.watch.change(folder, {"book_mode": "auto"})
    nav = books / "mkdocs.yaml"
    nav.write_text("docs_dir: .\n")
    assert service.watch.scan(job)["indexed_files"] == 2
    assert service.graph.snapshot()["books"][0]["book_id"] == book["book_id"]
    nav.unlink()
    service.watch.scan(job)
    assert service.db.count("books") == 0 and service.db.count("documents") == 3


def test_bad_manifest_keeps_last_structure(books, service, job, tmp_path):
    nav = mkdocs(books)
    (books / "export.pdf").unlink()
    nav.write_text("nav: [")
    assert service.watch.scan(job)["indexed_files"] == 6
    assert not service.db.count("books")
    (tmp_path / "outside.md").write_text("outside")
    (books / "docs" / "link.md").symlink_to(tmp_path / "outside.md")
    nav.write_text(
        "nav:\n - Outside: ../../outside.md\n - Absolute: /outside.md\n - Windows: 'C:\\outside.md'\n"
        " - Link: link.md\n - Legit: one.md\n - Bad: ../docs/extra.md\n"
    )
    service.watch.scan(job)
    book = service.graph.snapshot()["books"][0]
    assert book["title"] == "备用书名"
    assert [p["title"] for p in book["pages"] if p["kind"] == "chapter"] == ["Legit"]
    assert not service.db.count("documents", "relative_path LIKE '%link.md'")
    for text in ("nav: [[[", "nav: " + "[" * 80 + "]" * 80, "x" * (1024 * 1024 + 1), "nav: &a [*a]"):
        nav.write_text(text)
        assert service.watch.scan(job)["indexed_files"] == 0
        assert service.graph.snapshot()["books"] == [book]
    assert service.db.count("logs", "message LIKE '%目录文件%'") >= 5


def test_graph_mixed_nodes_and_expiry(books, service, tmp_path, job):
    for name in ("first", "second"):
        mkdocs(books / name)
    for name in ("camera", "audio", "display", "camera2"):
        (books / (name + ".txt")).write_text(name)
    service.watch.scan(job)
    service.models.clients["candidate"] = Topics(dim=4)
    service.index.build(job, 120)
    graph = service.graph.snapshot()
    assert graph["total"] == 4 and len(graph["books"]) == 2
    slots = {d["slot"] for d in graph["documents"] + graph["books"]}
    assert len(slots) == 6 and slots <= set(range(12))
    assert not service.db.count("documents", "book_id IS NOT NULL AND slot IS NOT NULL")
    degree = Counter(k for a, b, _, _ in graph["links"] for k in (a, b))
    assert max(degree.values()) <= 3
    assert any(b["book_id"] in degree for b in graph["books"])
    assert not degree.keys() & {p["doc_id"] for b in graph["books"] for p in b["pages"]}
    assert service.graph.arrange() == {"documents": 6}
    (books / "first").rename(tmp_path / "removed")
    assert service.watch.scan(job)["deleted_files"] == 4
    retained = book_views.detail(service.db, graph["books"][0]["book_id"])
    assert all(p["status"] == "deleted" for p in retained["pages"] if p["doc_id"])
    service.db.write("UPDATE documents SET purge_at=0 WHERE deleted_at IS NOT NULL")
    service.watch.expire()
    assert len(service.graph.snapshot()["books"]) == 1


def test_links_and_media_scoped_to_referencing_document(admin, books, tmp_path):
    sub = books / "sub"
    sub.mkdir()
    (sub / "images").mkdir()
    png = sub / "images" / "a b.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nimage")
    (sub / "logo.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"><script/></svg>')
    (tmp_path / "secret.png").write_bytes(png.read_bytes())
    (sub / "unsafe.png").symlink_to(tmp_path / "secret.png")
    (sub / "intro.md").write_text(
        """# Intro

![pic](images/a%20b.png "caption") <img width="20" src='../images/a%20b.png'>
<img src="logo.svg"> [read](./target.md#custom) [heading](target.md#hello-world)
[bad](unknown.md) ![outside](../../../secret.png) ![unsafe](unsafe.png)
![other](../intro.md) ![external](https://example.org/img.png)

~~~md
![sample](logo.svg)
~~~
"""
    )
    (sub / "target.md").write_text('# Hello World\ntext\n## Second\n<a id="custom"></a>\nend')
    admin.post("/sync")
    data = admin.get(L + "/documents?sort=title").json()["items"]
    assert len(data) == 2 and all(d["book"] is None for d in data)
    intro, target = [f"{L}/documents/" + d["doc_id"] for d in data]
    outline = admin.get(target).json()["outline"]
    key = admin.get(intro).json()["outline"][0]["section_id"]
    blocks = admin.get(f"{intro}/sections/{key}").json()["blocks"]
    text = "\n".join(b["markdown"] for b in blocks)
    urls = re.findall(r"/api/v1/library/documents/\w+/media/[\w.-]+", text)
    assert len(urls) == 3
    for url in urls[:2]:
        assert admin.get(url).content == png.read_bytes()
        assert admin.get(url.replace(intro, target)).status_code == 404
    svg = admin.get(urls[2])
    assert (
        "sandbox" in svg.headers["content-security-policy"]
        and svg.headers["content-type"] == "image/svg+xml"
    )
    assert admin.get(intro + "/media/logo.svg").status_code == 404
    assert admin.get(intro + "/media/%2e%2e%2fsecret.png").status_code == 404
    assert "[bad](unknown.md)" in text and "![sample](logo.svg)" in text
    assert f"/read/{data[1]['doc_id']}?section={outline[1]['section_id']}" in text
    assert f"/read/{data[1]['doc_id']}?section={outline[0]['section_id']}" in text
    png.write_text("not a picture")
    assert admin.get(urls[0]).status_code == 404
    png.unlink()
    png.symlink_to(tmp_path / "secret.png")
    assert admin.get(urls[0]).status_code == 404


def test_upgrade_and_restart_preserve_ids(settings, books):
    with sqlite3.connect(settings.data / "catalog.sqlite") as conn:
        conn.executescript("""
            CREATE TABLE folders(id TEXT PRIMARY KEY,path TEXT UNIQUE,name TEXT,enabled INTEGER,
              recursive INTEGER,auto_index INTEGER,weight REAL,file_types TEXT,status TEXT,last_scan_at REAL);
            CREATE TABLE documents(doc_id TEXT PRIMARY KEY,folder_id TEXT,relative_path TEXT,
              title TEXT,format TEXT,added_at REAL,updated_at REAL,status TEXT,error TEXT,engine TEXT,pages INTEGER,
              deleted_at REAL,purge_at REAL,signature TEXT,changed INTEGER,content TEXT,cache TEXT,revision TEXT,
              slot INTEGER,ring TEXT,retries INTEGER DEFAULT 0,retry_at REAL DEFAULT 0, UNIQUE(folder_id,relative_path));
            INSERT INTO folders(id) VALUES('old');
            INSERT INTO documents(doc_id,folder_id,relative_path,status,slot,revision,ring)
              VALUES('doc','old','old.md','ready',7,'rev','[]');
        """)
    db = Catalog(settings.data)
    assert db.one("SELECT book_mode FROM folders")["book_mode"] == "auto"
    assert db.one("SELECT guest_access FROM folders")["guest_access"] == 0
    assert db.one("SELECT doc_id,revision,slot,prefix,book_id FROM documents") == {
        "doc_id": "doc",
        "revision": "rev",
        "slot": 7,
        "prefix": None,
        "book_id": None,
    }
    db.write("DELETE FROM documents")
    db.write("DELETE FROM folders")
    db.close()
    mkdocs(books)
    original = None
    for run in range(2):
        service = Service(settings)
        try:
            result = service.watch.scan(Progress(service.db))
            current = service.graph.snapshot()["books"][0]
            if run:
                assert current == original and result["indexed_files"] == 0
            else:
                original = current
        finally:
            service.close()


def test_manual_book_upload_and_config(admin, books):
    s = admin.app.state.service
    folder = s.watch.folders()[0]
    url = M + "/folders/" + folder["id"]
    assert admin.patch(url, json={"book_mode": "invalid"}).status_code == 422
    assert (
        admin.patch(url, json={"book_mode": "book", "auto_index": False}).json()["book_mode"] == "book"
    )
    (books / "2.md").write_text("# Start\n\nbody")
    (books / "10.md").write_text("end")
    s.watch.scan(Progress(s.db))
    before = s.graph.snapshot()["books"][0]
    (books / "manual.md").write_text("wait for manual scan")
    item = upload(admin, "3.md", b"# New\n\ncamera")
    with s.watch.lock:
        added = save(admin, item).json()
        graph = s.graph.snapshot()
        assert not graph["documents"]
        page = graph["books"][0]["pages"][1]
        assert page["doc_id"] == added["doc_id"] and page["status"] == "processing"
    assert wait_job(admin, added["job_id"])["state"] == "succeeded"
    book = s.graph.snapshot()["books"][0]
    assert [p["title"] for p in book["pages"]] == ["Start", "New", "10"]
    assert book["slot"] == before["slot"] and book["book_id"] == before["book_id"]
    assert s.db.one("SELECT text FROM chunks WHERE doc_id=?", (added["doc_id"],))["text"].startswith(
        "books / New\n"
    )


def test_mixed_lists_pagination_sources_and_processing(admin, books):
    mkdocs(books / "a")
    mkdocs(books / "b")
    (books / "notes.txt").write_text("notes")
    s = admin.app.state.service
    s.watch.scan(Progress(s.db))
    listing = admin.get(L + "/documents?sort=title").json()
    assert listing["total"] == 3
    assert [d["kind"] for d in listing["items"]] == ["document", "book", "book"]
    for i, entry in enumerate(listing["items"]):
        page = admin.get(f"{L}/documents?sort=title&limit=1&offset={i}").json()
        assert page == {"total": 3, "items": [entry]}
    folder = admin.get(L + "/home").json()["folders"][0]
    assert folder["book"] is None and (folder["books"], folder["documents"]) == (2, 1)
    key = listing["items"][1]["book_id"]
    s.db.write(
        "UPDATE documents SET status='failed',revision=NULL WHERE book_id=? AND title='第一章'", (key,)
    )
    partial = admin.get(L + "/books/" + key).json()
    assert partial["failed"] == 1 and partial["status"] == "ready"
    s.db.write("UPDATE documents SET status='failed',revision=NULL WHERE book_id=?", (key,))
    assert admin.get(L + "/books/" + key).json()["status"] == "failed"
    assert admin.get(M + "/files?status=failed").json()["total"] == 4
    assert admin.get(M + "/uploads").json()["folders"][0]["writable"]


def test_recent_mixed_pages_match_the_full_order_including_ties(admin, books):
    for name in ("a", "b"):
        mkdocs(books / name)
    for i in range(12):
        (books / f"note-{i}.txt").write_text(f"note {i}")
    service = admin.app.state.service
    service.watch.scan(Progress(service.db))
    service.db.write("UPDATE documents SET updated_at=rowid WHERE book_id IS NULL")
    service.db.write("UPDATE documents SET updated_at=0 WHERE book_id IS NOT NULL")
    service.db.write(
        "UPDATE books SET updated_at=(SELECT min(updated_at) FROM documents WHERE book_id IS NULL)"
    )
    for url in (L + "/documents", M + "/files"):
        result = admin.get(url).json()
        assert result["total"] == 14 and [item["kind"] for item in result["items"][-2:]] == [
            "book",
            "book",
        ]
        for offset in (0, 1, 6, 11, 12, 13, 14, 20):
            page = admin.get(url, params={"offset": offset, "limit": 3}).json()
            assert page == {"total": 14, "items": result["items"][offset : offset + 3]}


def test_default_mkdocs_and_retained_pages(service, books, job):
    body = books / "manual"
    body.mkdir()
    (books / "mkdocs.yaml").write_text("docs_dir: manual\n")
    (body / "index.md").write_text("# Author title\nintro")
    service.watch.scan(job)
    assert not service.db.count("books")
    (body / "2.md").write_text("two")
    (body / "10.md").write_text("ten")
    (body / "part").mkdir()
    (body / "part" / "z.md").write_text("nested")
    service.watch.scan(job)
    book = service.graph.snapshot()["books"][0]
    assert book["title"] == "Author title"
    assert [p["title"] for p in book["pages"]] == ["Author title", "10", "2", "part", "z"]
    assert book["pages"][-1]["depth"] == 1
    (body / "index.md").unlink()
    service.watch.scan(job)
    retained = service.graph.snapshot()["books"][0]["pages"][0]
    assert retained == book["pages"][0] | {"status": "deleted"}


def test_nested_manifests_and_retained_pages_stay_with_their_book(service, books, job):
    for name in ("outer", "other"):
        root = books / name
        child = root / "child"
        child.mkdir(parents=True)
        (root / "mkdocs.yml").write_text("docs_dir: child" if name == "outer" else "nav: [")
        (child / "SUMMARY.md").write_text("* [First](one.md)\n* [Second](two.md)")
        (child / "one.md").write_text(f"first in {name}")
        (child / "two.md").write_text(f"second in {name}")
    assert service.watch.scan(job)["indexed_files"] == 4
    # The valid outer manifest owns its subtree. A broken one allows the inner book.
    found = {b["relative_path"]: b for b in service.graph.snapshot()["books"]}
    other = os.path.join("other", "child")
    assert set(found) == {"outer", other}
    assert found["outer"]["source"] == "mkdocs.yml" and found[other]["source"] == "SUMMARY.md"
    (books / "outer/child/one.md").unlink()
    (books / "other/child/two.md").unlink()
    assert service.watch.scan(job)["deleted_files"] == 2
    for key, index in (("outer", 0), (other, 1)):
        updated = book_views.detail(service.db, found[key]["book_id"])
        assert updated["pages"][index] == found[key]["pages"][index] | {"status": "deleted"}
        assert updated["pages"][1 - index] == found[key]["pages"][1 - index]


def test_html_link_to_other_enabled_folder(admin, books, tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    (target / "intro.md").write_text("other")
    (books / "from.md").write_text('<a href="../target/intro.md">Text</a>')
    s = admin.app.state.service
    folder = s.watch.change(None, {"path": str(target)})
    s.watch.scan(Progress(s.db))
    start, end = admin.get(L + "/documents?sort=title").json()["items"]
    url = L + "/documents/" + start["doc_id"]
    section = admin.get(url).json()["outline"][0]["section_id"]
    url += "/sections/" + section
    assert f"/read/{end['doc_id']}" in admin.get(url).json()["blocks"][0]["markdown"]
    s.watch.change(folder["id"], {"enabled": False})
    assert "../target/intro.md" in admin.get(url).json()["blocks"][0]["markdown"]
