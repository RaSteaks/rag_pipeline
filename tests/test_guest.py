"""Guest visibility across the reader, retrieval and manager settings."""

import re
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pymupdf
import pytest
import yaml
from fastapi.testclient import TestClient
from test_graph import Topics
from test_index import Model

from rag.jobs import Progress

MANAGER = "/api/v1/manager"
FOLDERS = MANAGER + "/folders"
SETTINGS = MANAGER + "/settings"
LIBRARY = "/api/v1/library"
DOCUMENTS = LIBRARY + "/documents"
SESSION = "/api/v1/auth/session"
SEARCH = "/api/v1/search"
CONTEXT = "/api/v1/context"


@pytest.fixture
def guest(admin, tmp_path):
    public = admin.get(FOLDERS).json()["items"][0]
    private = tmp_path / "private"
    private.mkdir()
    hidden = admin.post(FOLDERS, json={"path": str(private), "auto_index": False}).json()
    assert public["guest_access"] is hidden["guest_access"] is False
    access = {"mode": "public", "public_read": True, "guest_folders": [public["id"]]}
    saved = admin.patch(SETTINGS, json={"access": access, "password": "long-password"})
    assert saved.json()["access"]["guest_folders"] == [public["id"]]
    # Share the running service, never the administrator's cookies.
    client = TestClient(admin.app)
    try:
        assert client.get(SESSION).json()["guest"]
        yield client
    finally:
        client.close()


def assert_hidden(guest, url, key):
    hidden = guest.get(url)
    missing = guest.get(url.replace(key, "missing"))
    assert hidden.status_code == missing.status_code == 404
    assert hidden.content == missing.content


def test_guest_home_books_documents_and_chapter_navigation(admin, guest, books, tmp_path):
    for root in (books, tmp_path / "private"):
        manual = root / "manual"
        manual.mkdir()
        (manual / "SUMMARY.md").write_text("* [One](one.md)\n* [Two](two.md)")
        (manual / "one.md").write_text(f"# One\n\nfirst {root.name}")
        (manual / "two.md").write_text(f"# Two\n\nsecond {root.name}")
        (root / "note.txt").write_text(f"note {root.name}")
    assert admin.post("/sync").json()["indexed_files"] == 6
    folders = {f["name"]: f for f in admin.get(FOLDERS).json()["items"]}
    public, hidden = folders["books"], folders["private"]
    home = guest.get(LIBRARY + "/home").json()
    assert home["totals"] == {"documents": 1, "books": 1, "sections": 3, "chunks": 3}
    assert [f["id"] for f in home["folders"]] == [public["id"]]
    assert home["folders"][0]["added_today"] == 2
    assert len(home["recent"]) == 2 and {r["folder"]["id"] for r in home["recent"]} == {public["id"]}
    assert admin.get(LIBRARY + "/home").json()["totals"]["books"] == 2
    assert (
        guest.get(DOCUMENTS, params={"folder": hidden["id"]}).json()
        == guest.get(DOCUMENTS + "?folder=missing").json()
        == {"items": [], "total": 0}
    )
    assert guest.get(DOCUMENTS + "?q=one").json()["total"] == 1
    assert guest.get(DOCUMENTS + "?offset=1&limit=1").json()["total"] == 2
    for folder in (public, hidden):
        key = folder["books"][0]["book_id"]
        url = LIBRARY + "/books/" + key
        book = admin.get(url).json()
        first, last = [p["doc_id"] for p in book["pages"] if p["doc_id"]]
        doc = DOCUMENTS + "/" + first
        start = doc + "/sections/" + admin.get(doc).json()["outline"][0]["section_id"]
        if folder == hidden:
            assert_hidden(guest, url, key)
            for path in (doc, start, start + "/related"):
                assert_hidden(guest, path, first)
            assert guest.get(doc + "/original").status_code == 401
            continue
        assert guest.get(url).json() == book
        assert not guest.get(doc).json()["has_original"]
        next_page = guest.get(start).json()["next"]
        assert next_page["doc_id"] == last
        end = DOCUMENTS + "/" + last + "/sections/" + next_page["section_id"]
        assert guest.get(end).json()["prev"]["doc_id"] == first


def test_guest_pdf_assets_and_markdown_media(admin, guest, books, tmp_path):
    for root in (books, tmp_path / "private"):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 80))
        pix.set_rect(pix.irect, (40, 60, len(root.name)))
        (root / "picture.png").write_bytes(pix.tobytes("png"))
        (root / "note.md").write_text("See this picture.\n\n![pic](picture.png)")
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((60, 150), f"Searchable body text from {root.name}")
            page.insert_image((60, 180, 120, 260), stream=pix.tobytes("png"))
            pdf.save(root / "page.pdf")
    assert admin.post("/sync").json()["indexed_files"] == 4
    for item in admin.get(DOCUMENTS).json()["items"]:
        key = item["doc_id"]
        doc = DOCUMENTS + "/" + key
        section = admin.get(doc).json()["outline"][0]["section_id"]
        blocks = admin.get(doc + "/sections/" + section).json()["blocks"]
        text = "\n".join(b["markdown"] for b in blocks)
        resource = re.search(r"/api/v1/library/documents/\w+/(?:assets|media)/[\w.-]+", text)[0]
        paths = [resource]
        if item["format"] == "pdf":
            paths.append(doc + "/pages/1")
        for path in paths:
            response = admin.get(path)
            assert response.status_code == 200 and response.headers["content-type"] == "image/png"
            if item["folder"]["name"] == "private":
                assert_hidden(guest, path, key)
            else:
                assert guest.get(path).content == response.content


def test_guest_standalone_picture_is_a_preview(admin, guest, books):
    folder = guest.get(LIBRARY + "/home").json()["folders"][0]["id"]
    admin.patch(
        FOLDERS + "/" + folder, json={"file_types": [".png"], "auto_index": False}
    ).raise_for_status()
    pix = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 2400, 120), 0)
    pix.clear_with(75)
    original = pix.tobytes("png") + b"source-only metadata"
    (books / "photo.png").write_bytes(original)
    admin.post("/sync").raise_for_status()
    doc = DOCUMENTS + "/" + guest.get(DOCUMENTS).json()["items"][0]["doc_id"]
    section = guest.get(doc).json()["outline"][0]["section_id"]
    page = guest.get(doc + "/sections/" + section)
    resource = re.search(r"/api/v1/library/documents/\w+/assets/[\w.-]+", page.text)[0]
    preview = guest.get(resource)
    assert preview.headers["content-type"] == "image/png"
    assert b"source-only metadata" not in preview.content
    assert pymupdf.Pixmap(preview.content).width == 2000
    assert guest.get(doc + "/original").status_code == 401
    assert admin.get(doc + "/original").content == original


def test_guest_links_relations_neighbors_and_parent(admin, guest, books, tmp_path):
    private = tmp_path / "private"
    (books / "guide.md").write_text(
        "# Guide\n\nprerequisite\n\n## Setup\n\nintro\n\n- needle\n\nnext step\n\n"
        "## Details\n\nInstall [more](../private/device.md#setup) [open](public.md)"
    )
    (books / "public.md").write_text("public explanation")
    (books / "model.md").write_text("AX3000 采用 ZX900。")
    (private / "device.md").write_text("# Setup\n\nclassified instructions")
    (private / "codec.md").write_text("ZX900 支持 HEVC 视频编码。")
    assert admin.post("/sync").json()["indexed_files"] == 5
    ids = {r["title"]: r["doc_id"] for r in admin.get(DOCUMENTS).json()["items"]}
    doc = DOCUMENTS + "/" + ids["guide"]
    section = doc + "/sections/" + guest.get(doc).json()["outline"][-1]["section_id"]
    assert "/read/" + ids["device"] in admin.get(section).text
    text = guest.get(section).text
    assert ids["device"] not in text and "../private/device.md#setup" in text
    assert "/read/" + ids["public"] in text
    ctx = guest.post(CONTEXT, json={"query": "needle", "top_k": 1, "debug": True}).json()
    assert "diagnostics" not in ctx
    assert [s["kind"] for e in ctx["evidence"] for s in e["sources"]] == [
        "neighbor",
        "hit",
        "neighbor",
        "parent",
    ]
    assert {e["doc_id"] for e in ctx["evidence"]} == {ids["guide"]}
    for query, secret in (("install", "classified instructions"), ("AX3000 支持哪些视频编码", "HEVC")):
        request = {"query": query, "debug": True, "top_k": 1}
        full = admin.post(CONTEXT, json=request).json()
        assert secret in full["context"] and "diagnostics" in full
        result = guest.post(CONTEXT, json=request).json()
        assert result["evidence"] and "diagnostics" not in result and secret not in result["context"]
        assert {e["folder"]["name"] for e in result["evidence"]} == {"books"}
        if query == "install":
            assert "public explanation" in result["context"]


def test_guest_graph_links_slots_and_related(admin, guest, books, tmp_path, monkeypatch):
    for root in (books, tmp_path / "private"):
        for name, word in (("a", "camera"), ("b", "camera"), ("c", "display"), ("d", "display")):
            (root / f"{name}.txt").write_text(f"{word} text {name} {root.name}")
        folder = root / "manual"
        folder.mkdir()
        (folder / "SUMMARY.md").write_text("* [One](a.md)\n* [Two](b.md)")
        (folder / "a.md").write_text("audio")
        (folder / "b.md").write_text("audio")
    assert admin.post("/sync").json()["indexed_files"] == 12
    service = admin.app.state.service
    service.models.clients["candidate"] = Topics(dim=4)
    service.index.build(Progress(service.db), 120)
    url = LIBRARY + "/graph"
    result = guest.get(url).json()
    full = admin.get(url).json()
    assert full["total"] == 8 and result["total"] == 4
    (folder,) = result["folders"]
    assert folder["name"] == "books" and folder["books"] == 1
    assert result["documents"] == [d for d in full["documents"] if d["folder_id"] == folder["id"]]
    assert result["books"] == [b for b in full["books"] if b["folder"]["id"] == folder["id"]]
    visible = {d["doc_id"] for d in result["documents"]}
    visible.add(result["books"][0]["book_id"])
    assert result["links"] and all(a in visible and b in visible for a, b, _, _ in result["links"])
    assert any(a not in visible or b not in visible for a, b, _, _ in full["links"])
    doc = DOCUMENTS + "/" + result["documents"][0]["doc_id"]
    related = (
        doc + "/sections/" + guest.get(doc).json()["outline"][0]["section_id"] + "/related?limit=20"
    )
    assert any(r["doc_id"] not in visible and not r["book"] for r in admin.get(related).json()["items"])
    recommendations = guest.get(related).json()["items"]
    visible.update(p["doc_id"] for p in result["books"][0]["pages"])
    assert recommendations and all(r["doc_id"] in visible for r in recommendations)

    # Switching readers must keep both expensive edge sets and all document means warm.
    def unexpected(*args):
        pytest.fail("graph cache was evicted")

    monkeypatch.setattr("rag.graph.alike", unexpected)
    monkeypatch.setattr(service.graph, "read_vectors", unexpected)
    assert admin.get(url).json() == full
    assert guest.get(url).json() == result


def test_guest_graph_limit_follows_visibility(admin, guest, books):
    (books / "visible.txt").write_text("first")
    assert admin.post("/sync").json()["indexed_files"] == 1
    db = admin.app.state.service.db
    hidden = db.one("SELECT id FROM folders WHERE name='private'")["id"]
    with db.transaction() as conn:
        conn.executemany(
            """INSERT INTO documents(doc_id,folder_id,relative_path,title,status,updated_at,ring)
               VALUES(?,?,?,?,'queued',9999999999,'[]')""",
            [(str(i), hidden, str(i), "private") for i in range(2000)],
        )
    graph = admin.get(LIBRARY + "/graph").json()
    assert graph["total"] == 2001 and len(graph["documents"]) == 2000
    page = guest.get(LIBRARY + "/graph").json()
    assert page["total"] == 1 and [d["title"] for d in page["documents"]] == ["visible"]


@pytest.mark.parametrize("hybrid", [False, True])
def test_guest_search_cache_isolated_in_both_directions(admin, guest, books, tmp_path, hybrid):
    (books / "visible.md").write_text("# Shared\n\nshared contrast public")
    (tmp_path / "private" / "hidden.md").write_text("# Shared\n\nshared contrast classified")
    assert admin.post("/sync").json()["indexed_files"] == 2
    service = admin.app.state.service
    model = Model()
    if hybrid:
        service.models.clients["candidate"] = model
        service.index.build(Progress(service.db), 120)
    service.models.clients["reranker"] = model
    folders = {f["name"]: f["id"] for f in admin.get(FOLDERS).json()["items"]}
    for query, readers in (("shared", [admin, guest]), ("contrast", [guest, admin])):
        for reader in readers:
            model.ranked.clear()
            body = {"query": query, "debug": True, "guest": False}
            result = reader.post(SEARCH, json=body).json()
            assert result["mode"] == ("hybrid" if hybrid else "keyword")
            assert result["reranked"] and model.ranked
            assert ("diagnostics" in result) is (reader is admin)
            assert {r["folder"]["name"] for r in result["items"]} == (
                {"books", "private"} if reader is admin else {"books"}
            )
            if reader is guest:
                assert "classified" not in str(result) and "classified" not in "".join(model.ranked)
            model.ranked.clear()
            ctx = reader.post(CONTEXT, json=body | {"top_k": 10}).json()
            assert ("diagnostics" in ctx) is (reader is admin)
            assert ("classified" in ctx["context"]) is (reader is admin)
            assert not model.ranked
    if hybrid:
        assert service.models.inference.vectors.stats()["misses"] == 4
    for url in (SEARCH, CONTEXT):
        results = []
        for folder in (folders["private"], "missing"):
            response = guest.post(url, json={"query": "shared", "folder_id": folder, "debug": True})
            assert response.status_code == 200
            data = response.json()
            assert not data["items" if url == SEARCH else "evidence"]
            del data["latency_ms"]
            results.append(data)
        assert results[0] == results[1]

    db = service.db
    state = db.rows("SELECT doc_id,revision,cache FROM documents ORDER BY doc_id")
    generation = db.search_generation
    assert db.count("jobs") == 0
    url = FOLDERS + "/" + folders["books"]
    saved = admin.patch(url, json={"guest_access": False}).json()
    assert saved["guest_access"] is False and saved["job_id"] is None
    assert db.search_generation > generation and db.count("jobs") == 0
    assert db.rows("SELECT doc_id,revision,cache FROM documents ORDER BY doc_id") == state
    assert not admin.get(SETTINGS).json()["access"]["guest_folders"]
    assert guest.get(LIBRARY + "/home").json()["folders"] == []
    assert not guest.post(SEARCH, json={"query": "shared"}).json()["items"]
    assert not guest.post(CONTEXT, json={"query": "contrast"}).json()["evidence"]
    assert admin.post(SEARCH, json={"query": "shared"}).json()["count"] == 2
    assert admin.patch(url, json={"guest_access": True}).json()["job_id"] is None
    assert guest.post(SEARCH, json={"query": "shared"}).json()["count"] == 1
    assert admin.patch(url, json={"enabled": False}).json()["guest_access"]
    assert not guest.get(LIBRARY + "/home").json()["folders"]
    assert not guest.post(SEARCH, json={"query": "shared"}).json()["items"]


def test_guest_filters_before_lexical_and_vector_limits(admin, guest, books, tmp_path):
    for i in range(24):
        (tmp_path / "private" / f"other{i}.txt").write_text("camera " * 6 + str(i))
    (books / "public.txt").write_text("camera " + "additional detail " * 10)
    assert admin.post("/sync").json()["indexed_files"] == 25
    options = {"bm25_top_k": 1, "vector_top_k": 1, "rrf_top_k": 1}
    admin.patch(SETTINGS, json={"retrieval": options}).raise_for_status()
    body = {"query": "camera", "top_k": 1}
    for mode in ("keyword", "hybrid"):
        if mode == "hybrid":
            service = admin.app.state.service

            class Preferred(Model):
                def embed(self, texts, query=False):
                    return [[1.0, float("additional detail" in text), 0.0] for text in texts]

            service.models.clients["candidate"] = Preferred()
            service.index.build(Progress(service.db), 512)
            # No lexical matches. Every private vector is closer than the public one.
            body["query"] = "unrelated"
        assert admin.post(SEARCH, json=body).json()["items"][0]["folder"]["name"] == "private"
        data = guest.post(SEARCH, json=body).json()
        assert data["mode"] == mode and data["count"] == 1
        assert data["items"][0]["folder"]["name"] == "books"


@pytest.mark.parametrize("stage", ["embedding", "reranker"])
def test_guest_revocation_during_inference_returns_conflict(admin, guest, books, stage):
    (books / "visible.txt").write_text("shared")
    admin.post("/sync").raise_for_status()
    service = admin.app.state.service
    paused, resume = Event(), Event()

    class SlowModel(Model):
        def embed(self, texts, query=False):
            if query and stage == "embedding":
                paused.set()
                assert resume.wait(5)
            return super().embed(texts, query)

        def rank(self, query, texts):
            paused.set()
            assert resume.wait(5)
            return super().rank(query, texts)

    model = SlowModel()
    if stage == "embedding":
        service.models.clients["candidate"] = model
        service.index.build(Progress(service.db), 100)
    else:
        service.models.clients["reranker"] = model
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(guest.post, SEARCH, json={"query": "shared"})
        try:
            assert paused.wait(5)
            admin.patch(SETTINGS, json={"access": {"guest_folders": []}}).raise_for_status()
        finally:
            resume.set()
        response = pending.result()
    assert response.status_code == 409 and "shared" not in response.text
    assert not guest.post(SEARCH, json={"query": "shared"}).json()["items"]


def test_guest_settings_replace_atomically_and_reject_stale_edits(admin, settings, tmp_path):
    public = admin.get(FOLDERS).json()["items"][0]
    other = tmp_path / "other"
    other.mkdir()
    hidden = admin.post(
        FOLDERS, json={"path": str(other), "guest_access": True, "auto_index": False}
    ).json()
    assert hidden["guest_access"] is True
    before = admin.get(SETTINGS).json()
    assert before["access"]["guest_folders"] == [hidden["id"]]
    file = settings.path.read_bytes()
    backup = settings.path.with_suffix(".yaml.bak")
    original_backup = backup.read_bytes()
    access = {"mode": "public", "public_read": True, "guest_folders": [public["id"], "missing"]}
    changes = {"access": access, "port": 9222, "password": "long-password"}
    assert admin.patch(SETTINGS, json=changes).status_code == 422
    assert admin.get(SETTINGS).json() == before
    assert settings.path.read_bytes() == file and backup.read_bytes() == original_backup
    access["guest_folders"] = [public["id"]]
    assert admin.patch(SETTINGS, json=changes | {"password": "wrong"}).status_code == 401
    assert admin.get(SETTINGS).json() == before
    saved = admin.patch(SETTINGS, json=changes).json()
    assert saved["access"] == access | {"trusted_proxies": []}
    assert saved["port"] == 9222 and backup.read_bytes() == file
    raw = yaml.safe_load(settings.path.read_text())
    assert "guest_folders" not in raw["access"]
    assert {f["name"]: f["guest_access"] for f in raw["knowledge_sources"]} == {
        "books": True,
        "other": False,
    }
    assert admin.patch(SETTINGS, json={"port": 9223}).json()["access"] == saved["access"]
    assert admin.app.state.service.db.count("jobs") == 0
    # A local YAML edit must also roll back the catalog, not just the in-memory model.
    settings.path.write_text(settings.path.read_text() + "\n# local edit\n")
    assert admin.patch(SETTINGS, json={"access": {"guest_folders": []}}).status_code == 409
    assert admin.get(SETTINGS).json()["access"] == saved["access"]
    assert admin.get(FOLDERS).json()["items"][0]["guest_access"] is True


def test_public_transition_local_and_api_read_scope(admin, settings, books):
    (books / "private.txt").write_text("classified")
    assert admin.post("/sync").json()["indexed_files"] == 1
    token = admin.post(MANAGER + "/api-token", json={"password": "long-password"}).json()["token"]
    settings.save(access=settings.cfg.access.model_dump() | {"public_read": True})
    admin.cookies.clear()
    assert not admin.get(SESSION).json()["guest"]
    assert admin.get(DOCUMENTS).json()["total"] == 1
    assert admin.post(SEARCH, json={"query": "classified"}).json()["count"] == 1
    # Config has switched to local, but the service still listens publicly until restart.
    settings.mode = "public"
    session = admin.get(SESSION).json()
    assert session["guest"] and session["access_mode"] == "public"
    assert not admin.get(DOCUMENTS).json()["total"]
    assert not admin.post(SEARCH, json={"query": "classified"}).json()["count"]
    assert admin.post("/search", json={"query": "classified"}).status_code == 401
    admin.headers["Authorization"] = "Bearer " + token
    assert not admin.get(SESSION).json()["guest"]
    assert admin.get(DOCUMENTS).json()["total"] == 1
    for url, key in ((SEARCH, "items"), ("/search", "results"), (CONTEXT, "evidence")):
        data = admin.post(url, json={"query": "classified", "debug": True}).json()
        assert "diagnostics" in data and "classified" in str(data[key])
