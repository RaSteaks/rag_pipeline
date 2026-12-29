import hashlib
import os
import sys

import pytest
import yaml
from test_uploads import wait_job

from rag.api.library import display
from rag.auth import COOKIE
from rag.config import Problem, Settings
from rag.retrieval import snippet

A = "/api/v1/auth"
M = "/api/v1/manager"
L = "/api/v1/library"


@pytest.mark.parametrize("mode", ["local", "public"])
@pytest.mark.parametrize("public_read", [False, True])
def test_access_matrix(admin, settings, mode, public_read):
    secret = admin.post(M + "/api-token", json={"password": "long-password"}).json()["token"]
    settings.save(access=settings.cfg.access.model_dump() | {"mode": mode, "public_read": public_read})
    cookie = admin.cookies.get(COOKIE)
    for role in ["anonymous", "api", "admin"]:
        admin.cookies.clear()
        admin.headers.pop("authorization", None)
        if role == "admin":
            admin.cookies.set(COOKIE, cookie)
        elif role == "api":
            admin.headers["authorization"] = "Bearer " + secret
        session = admin.get(A + "/session").json()
        assert session["role"] == role
        assert session["guest"] is (mode == "public" and public_read and role == "anonymous")
        denied = 401 if role == "anonymous" else 403
        read = mode == "local" or public_read or role != "anonymous"
        assert session["can_read"] is read
        legacy = mode == "local" or role != "anonymous"
        for path in ["/health", "/", "/library", "/read/42", "/login", "/manager", "/manager/jobs"]:
            response = admin.get(path)
            assert (
                response.status_code == 200
                and "frame-ancestors 'none'" in response.headers["content-security-policy"]
            )
        assert admin.get(L + "/home").status_code == (200 if read else denied)
        for path in ("/api/v1/search", "/api/v1/context"):
            assert admin.post(path, json={"query": "x"}).status_code == (200 if read else denied)
        assert admin.get(L + "/documents/missing/original").status_code == (
            404 if role == "admin" else denied
        )
        for path in ("/status", "/stats"):
            assert admin.get(path).status_code == (200 if legacy else denied)
        for path in ("/search", "/sync"):
            assert admin.post(path, json={"query": "x"}).status_code == (200 if legacy else denied)
        for path in (
            M + "/overview",
            M + "/retrieval",
            M + "/models",
            M + "/logs",
            M + "/indexes/legacy",
            "/config/editor",
            "/logs",
        ):
            response = admin.get(path)
            assert response.status_code == (200 if role == "admin" else denied), (path, response.text)
        assert admin.post(M + "/indexes/legacy/check").status_code == (
            200 if role == "admin" else denied
        )
        assert admin.post("/reload-config").status_code == (200 if role != "anonymous" else 401)
        # Invalid payload prevents an authorized test request actually stopping the service.
        assert admin.post("/shutdown", json={"timeout_seconds": -1}).status_code == (
            422 if role != "anonymous" else 401
        )


def test_config_secrets_roundtrip(admin, settings):
    settings.save(
        image_description={"api_key": "never-echo-this"},
        access=settings.cfg.access.model_dump()
        | {"session_secret": "another-secret", "api_token": "stored-secret"},
    )
    for path in (M + "/config", "/config/editor", M + "/logs", "/status"):
        response = admin.get(path)
        assert response.status_code == 200
        for secret in (
            "never-echo-this",
            "another-secret",
            "stored-secret",
            settings.cfg.access.password_hash,
        ):
            assert secret not in response.text
    current = admin.get(M + "/config").json()
    text = current["yaml_text"]
    assert yaml.safe_load(text)["image_description"]["api_key"] == "********"
    assert admin.put(M + "/config", json=current).status_code == 200
    assert settings.cfg.image_description.api_key == "never-echo-this"
    malicious = admin.put(M + "/config", json=current | {"yaml_text": "!!python/object:Never {}"})
    assert malicious.status_code == 422
    assert admin.put(
        M + "/config", json=current | {"yaml_text": "access: {mode: public}"}
    ).status_code in (
        409,
        422,
    )
    assert (
        admin.post(
            M + "/models/external",
            json={"endpoint": "http://foo:bad@host", "role": "embedding", "model": "x"},
        ).status_code
        == 422
    )


def test_csrf_limit_and_revoke(admin, settings):
    assert not (settings.data / "setup-code").exists()
    assert admin.get("/login?next=//evil.example").status_code == 422
    assert admin.post("/api/v1/search", json={"query": "x" * 1025}).status_code == 422
    assert admin.post("/api/v1/search", content=b"a" * 1048577).status_code == 413
    assert admin.post(A + "/logout", headers={"Origin": "https://other.invalid"}).status_code == 403
    assert admin.delete(M + "/history", headers={"X-Requested-With": "wrong"}).status_code == 403
    assert (
        admin.patch(M + "/settings", json={"access": {"mode": "public"}, "password": "bad"}).status_code
        == 401
    )
    assert admin.patch(
        M + "/settings", json={"access": {"mode": "public"}, "password": "long-password"}
    ).json()["restart_required"]
    old = admin.cookies.get(COOKIE)
    response = admin.post(
        M + "/account", json={"current_password": "long-password", "new_password": "another-pass"}
    )
    assert response.status_code == 200
    admin.cookies.set(COOKIE, old)
    assert admin.get(M + "/config").status_code == 401


def test_proxy_and_rate_limit(web):
    payload = {"username": "x", "password": "password"}
    for i in range(8):
        response = web.post(A + "/login", json=payload, headers={"X-Forwarded-For": f"192.0.2.{i}"})
        assert response.status_code == 401
    limited = web.post(A + "/login", json=payload)
    assert limited.status_code == 429 and limited.headers["Retry-After"]


def test_legacy_config_migration(tmp_path):
    path = tmp_path / "old.yaml"
    legacy = {
        "knowledge_sources": [
            {"name": "a", "path": str(tmp_path / "docs"), "file_types": ["md", "pdf"]}
        ],
        "indexes": {
            "manifest_path": "index_manifest.json",
            "chroma_path": "chromadb",
            "bm25_path": "bm25_index",
        },
        "embedding": {"endpoint": "http://localhost:8080", "model": "Qwen3-Embedding"},
        "chunking": {"chunk_overlap_tokens": 120},
        "server": {"host": "0.0.0.0", "port": 8085},
        "access": {"public_read": True, "guest_folders": ["a"]},
        "reranker": {"skip_if_unavailable": None},
        "custom": "keep",
    }
    text = yaml.safe_dump(legacy)
    path.write_text(text)
    settings = Settings(path)
    assert path.read_text() == text
    assert settings.cfg.server.host == "127.0.0.1"
    assert settings.cfg.knowledge_sources[0].file_types == [".md", ".pdf"]
    assert settings.cfg.knowledge_sources[0].guest_access is False
    assert "guest_folders" not in settings.cfg.access.model_dump()
    assert settings.cfg.embedding.endpoint == "http://localhost:8080"
    settings.save(pdf_engine="pymupdf")
    assert (tmp_path / "old.yaml.bak").read_text() == text
    assert Settings(path).cfg.indexes == legacy["indexes"]
    assert yaml.safe_load(path.read_text())["custom"] == "keep"
    path.write_text("access: {mode: public}")
    with pytest.raises(Problem):
        Settings(path)


def test_reader_markdown_keeps_literals_and_code():
    assert display("a < b, vector<int>", "paragraph", "txt") == "a &lt; b, vector&lt;int&gt;"
    assert display("| a<br><b> |", "table", "pdf") == "| a<br>&lt;b&gt; |"
    assert display("$$x < y$$", "formula", "pdf") == "$$x < y$$"
    assert display("# note\nx < 1", "code", "py") == "```\n# note\nx < 1\n```"
    assert display("```c\nx\n```", "code", "md") == "```c\nx\n```"
    assert display("a ``` b", "code", "py").startswith("````\n")


def test_snippet_removes_markup_but_not_literals():
    assert (
        snippet('a<br>b <span class="x">c</span> vector<int> <name>', "vector")[0]
        == "a b c vector<int> <name>"
    )


def test_highlights_are_words_not_fragments():
    text, spans = snippet("项目 值 Theory of the peak: 峰值亮度 100", "the peak 参考模式的峰值亮度")
    assert [text[a:b] for a, b in spans] == ["peak", "峰值亮度"]


def test_pages_work_behind_an_https_proxy(web):
    # An absolute http:// address would be blocked by the content policy of an HTTPS page.
    for path in ("/", "/login", "/manager"):
        assert web.get(path).text.endswith(" /static/app.js")


def test_wrong_password_is_not_an_expired_session(admin):
    response = admin.post(M + "/api-token", json={"password": "mistyped"})
    assert (response.status_code, response.json()["error"]["code"]) == (401, "wrong_password")
    assert admin.get(M + "/config").status_code == 200


def test_stale_config_editor_cannot_undo_other_changes(admin, settings, tmp_path):
    opened = admin.get(M + "/config").json()
    (tmp_path / "added").mkdir()
    assert admin.post(M + "/folders", json={"path": str(tmp_path / "added")}).status_code == 200
    assert admin.put(M + "/config", json=opened).status_code == 409
    assert len(settings.cfg.knowledge_sources) == 2
    assert admin.put(M + "/config", json=admin.get(M + "/config").json()).status_code == 200


def test_disk_edit_requires_reload_before_saving(admin, settings):
    url = M + "/config"
    opened = admin.get(url).json()
    backup = settings.path.with_name("config.yaml.bak")
    before = backup.read_bytes()
    data = yaml.safe_load(settings.path.read_text("utf-8"))
    data["server"]["port"] = 9157
    settings.path.write_text(yaml.safe_dump(data), encoding="utf-8")
    edited = settings.path.read_bytes()
    assert admin.put(url, json=opened).status_code == 409
    assert admin.patch(M + "/settings", json={"deleted_retention_days": 8}).status_code == 409
    assert settings.path.read_bytes() == edited and backup.read_bytes() == before
    assert admin.post("/reload-config").status_code == 200
    assert admin.put(url, json=opened).status_code == 409
    current = admin.get(url).json()
    assert yaml.safe_load(current["yaml_text"])["server"]["port"] == 9157
    assert admin.put(url, json=current).status_code == 200
    assert backup.read_bytes() == edited


def test_anonymous_reader_is_not_offered_a_download(admin, books):
    (books / "a.md").write_text("# Title\ntext")
    scan = admin.post(M + "/scan")
    assert scan.status_code == 202
    assert wait_job(admin, scan.json()["job_id"])["state"] == "succeeded"
    items = admin.get(L + "/documents").json()["items"]
    assert len(items) == 1
    url = L + "/documents/" + items[0]["doc_id"]
    assert admin.get(url).json()["has_original"]
    admin.cookies.clear()
    assert not admin.get(url).json()["has_original"]
    assert admin.get(url + "/original").status_code == 401


def test_legacy_api_keeps_its_meaning(web, books):
    raw = "apple tart recipe"
    (books / "a.txt").write_text(raw)
    os.utime(books / "a.txt", (1000, 1000))
    assert web.post("/sync", json={"source_name": "nowhere"}).json()["status"] == "error"
    assert web.post("/sync").json()["indexed_files"] == 1
    data = web.post("/search", json={"query": "apple " + "filler words " * 900, "top_k": 100}).json()
    meta = data["results"][0]["meta"]
    assert meta["hash"] == hashlib.sha256(raw.encode()).hexdigest()[:16]
    assert (meta["modified_at"], meta["total_chunks"], meta["position"]) == (1000, 1, 0)
    text = data["results"][0]["text"]
    assert meta["content_hash"] == hashlib.sha256(text.encode()).hexdigest()[:12]
    assert web.post("/search", json={"query": ""}).json()["count"] == 0
    status = web.get("/status").json()
    assert status["indexes"]["chroma_chunks"] == 0 and status["indexes"]["bm25_docs"] == 1


@pytest.mark.skipif(sys.platform not in ("darwin", "win32"), reason="Needs a case-insensitive disk")
def test_letter_case_cannot_add_a_folder_twice(admin, settings, books):
    alias = str(books).replace("books", "BOOKS")
    assert admin.post(M + "/folders", json={"path": alias}).status_code == 409
    # The configuration and the data directory stay excluded under any spelling.
    settings.save(knowledge_sources=[{"path": str(settings.path.parent).replace("test_", "TEST_")}])
    assert settings.path.is_relative_to(settings.cfg.knowledge_sources[0].path)


def test_empty_exclusion_is_ignored(settings, service, job, books):
    settings.save(exclude={"dirs": [""], "files": ["", "*.tmp"]})
    (books / "a.txt").write_text("text")
    assert service.watch.scan(job)["indexed_files"] == 1
