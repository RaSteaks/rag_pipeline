"""Agent Bearer permissions, including changes during retrieval."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pytest
from fastapi.testclient import TestClient
from test_index import Model

from rag.auth import digest
from rag.jobs import Progress

TOKENS = "/api/v1/manager/agent-tokens"
FOLDERS = "/api/v1/manager/folders"
HOME = "/api/v1/library/home"
DOCS = "/api/v1/library/documents"
SEARCH = "/api/v1/search"
CONTEXT = "/api/v1/context"
SESSION = "/api/v1/auth/session"
PASSWORD = {"password": "long-password"}
ALL = ["knowledge.search", "knowledge.context", "knowledge.read"]


@pytest.fixture
def grant(admin, books, tmp_path):
    folder = admin.get(FOLDERS).json()["items"][0]["id"]
    private = tmp_path / "private"
    private.mkdir()
    admin.post(FOLDERS, json={"path": str(private), "auto_index": False}).raise_for_status()
    (books / "guide.md").write_text("# Guide\n\nshared visible\n\nInstall [more](../private/device.md)")
    (private / "device.md").write_text("# Device\n\nshared classified")
    admin.post("/sync").raise_for_status()
    return PASSWORD | {"name": "editor", "permissions": ALL, "folder_ids": [folder]}


def bearer(issued):
    return {"Authorization": "Bearer " + issued["token"]}


def test_token_lifecycle_and_local_capabilities(admin, grant, settings):
    assert admin.post(TOKENS, json=grant | {"password": "wrong"}).status_code == 401
    for changes in (
        {"permissions": []},
        {"permissions": ["write"]},
        {"folder_ids": []},
        {"name": "  "},
    ):
        assert admin.post(TOKENS, json=grant | changes).status_code == 422
    assert admin.post(TOKENS, json=grant | {"folder_ids": ["missing"]}).status_code == 409
    issued = admin.post(TOKENS, json=grant).json()
    path = TOKENS + "/" + issued["id"]
    headers = bearer(issued)
    token = issued["token"]
    db = admin.app.state.service.db
    assert db.one("SELECT digest FROM agent_tokens")["digest"] == digest(token)
    listing = admin.get(TOKENS)
    assert listing.json()["items"][0]["folder_ids"] == grant["folder_ids"]
    assert token not in listing.text and digest(token) not in listing.text
    assert token not in settings.path.read_text()
    # A valid admin cookie and local anonymous access cannot override a bearer identity.
    assert admin.get(SESSION, headers=headers).json()["role"] == "agent"
    for url in [TOKENS, "/status", "/stats", "/api/v1/library/graph", DOCS + "/a/original"]:
        assert admin.get(url, headers=headers).status_code == 403
    for url in ["/shutdown", "/reload-config", "/sync", "/search", TOKENS, "/api/v1/auth/login"]:
        assert admin.post(url, json={}, headers=headers).status_code == 403
    assert admin.delete(path, headers=headers).status_code == 403
    assert admin.delete(path).status_code == 200
    assert admin.get(HOME, headers=headers).status_code == 401
    assert admin.get(HOME, headers={"authorization": "Bearer invalid"}).status_code == 401
    assert admin.get(SESSION).json()["role"] == "admin"
    assert not db.count("agent_folders")


@pytest.mark.parametrize("hybrid", [False, True])
def test_agent_folder_filters_permissions_and_cache(admin, grant, hybrid):
    if hybrid:
        service = admin.app.state.service
        service.models.clients["candidate"] = Model()
        service.index.build(Progress(service.db), 100)
    issued = admin.post(TOKENS, json=grant).json()
    path = TOKENS + "/" + issued["id"]
    folders = admin.get(FOLDERS).json()["items"]
    private = next(f["id"] for f in folders if f["name"] == "private")
    docs = {d["title"]: d["doc_id"] for d in admin.get(DOCS).json()["items"]}
    private_url = DOCS + "/" + docs["device"]
    chapter = private_url + "/sections/" + admin.get(private_url).json()["outline"][0]["section_id"]
    body = {"query": "shared", "debug": True}
    assert "classified" in admin.post(SEARCH, json=body).text
    with closing(TestClient(admin.app, headers=bearer(issued))) as client:
        home = client.get(HOME).json()
        assert [f["id"] for f in home["folders"]] == grant["folder_ids"] and not home["recent"]
        assert home["totals"]["documents"] == 1
        assert client.get(DOCS).json()["total"] == 1
        assert client.get(private_url).status_code == client.get(chapter).status_code == 404
        public_url = DOCS + "/" + docs["guide"]
        section = public_url + "/sections/" + client.get(public_url).json()["outline"][0]["section_id"]
        assert docs["device"] not in client.get(section).text
        for route, field in ((CONTEXT, "evidence"), (SEARCH, "items")):
            result = client.post(route, json=body).json()
            assert result["mode"] == ("hybrid" if hybrid else "keyword")
            assert result[field] and "diagnostics" not in result
            assert {row["doc_id"] for row in result[field]} == {docs["guide"]}
            assert not client.post(route, json=body | {"folder_id": private}).json()[field]
        assert "classified" not in client.post(CONTEXT, json={"query": "Install"}).text
        previous = client.post(CONTEXT, json=body).json()["evidence"][0]["chunk_ids"]
        change = grant | {"permissions": ["knowledge.context"], "folder_ids": [private]}
        assert admin.put(path, json=change).json() == {"id": issued["id"]}
        assert client.get(DOCS).status_code == client.get(chapter).status_code == 403
        assert client.post(SEARCH, json=body).status_code == 403
        result = client.post(CONTEXT, json=body | {"previous_chunk_ids": previous}).json()
        assert result["unavailable_previous"] == len(previous)
        assert "classified" in result["context"] and "visible" not in result["context"]
        admin.put(path, json=change | {"permissions": ["knowledge.read"]}).raise_for_status()
        assert client.get(chapter).status_code == 200 and client.get(section).status_code == 404
        assert client.post(CONTEXT, json=body).status_code == 403
        admin.put(path, json=grant | {"permissions": ["knowledge.search"]}).raise_for_status()
        assert client.post(SEARCH, json=body).status_code == 200
        assert client.post(CONTEXT, json=body).status_code == client.get(DOCS).status_code == 403


def test_revocation_during_rerank(admin, grant):
    issued = admin.post(TOKENS, json=grant).json()
    paused, resume = Event(), Event()

    class SlowModel(Model):
        def rank(self, query, texts):
            paused.set()
            assert resume.wait(5)
            return super().rank(query, texts)

    admin.app.state.service.models.clients["reranker"] = SlowModel()
    with (
        ThreadPoolExecutor(1) as pool,
        closing(TestClient(admin.app, headers=bearer(issued))) as client,
    ):
        pending = pool.submit(client.post, CONTEXT, json={"query": "shared"})
        try:
            assert paused.wait(5)
            admin.delete(TOKENS + "/" + issued["id"]).raise_for_status()
        finally:
            resume.set()
        response = pending.result()
        assert response.status_code == 409 and "visible" not in response.text
        assert client.get(HOME).status_code == 401


def test_disabled_and_recreated_folder_does_not_expand_grant(admin, grant, books):
    issued = admin.post(TOKENS, json=grant).json()
    headers = bearer(issued)
    folder = grant["folder_ids"][0]
    url = FOLDERS + "/" + folder
    assert admin.get(TOKENS).json()["mcp_url"] is None
    assert admin.post("/mcp", headers=headers, json={}).status_code == 404
    admin.patch(url, json={"enabled": False}).raise_for_status()
    assert not admin.get(HOME, headers=headers).json()["folders"]
    assert not admin.post(SEARCH, headers=headers, json={"query": "shared"}).json()["items"]
    admin.patch(url, json={"enabled": True}).raise_for_status()
    assert admin.get(HOME, headers=headers).json()["folders"][0]["id"] == folder
    admin.delete(url).raise_for_status()
    new = admin.post(FOLDERS, json={"path": str(books), "auto_index": False}).json()
    assert new["id"] != folder
    assert admin.get(TOKENS).json()["items"][0]["folder_ids"] == []
    assert not admin.get(HOME, headers=headers).json()["folders"]
    assert admin.put(TOKENS + "/" + issued["id"], json=grant).status_code == 409


def test_resource_limits_and_call_attribution(admin, grant):
    limits = {"per_minute": 2, "concurrent": 1, "context_bytes": 64}
    assert admin.post(TOKENS, json=grant | {"limits": {"concurrent": 0}}).status_code == 422
    issued = admin.post(TOKENS, json=grant | {"limits": limits}).json()
    headers = bearer(issued) | {"X-RAG-Task-ID": "delivery-review"}
    service = admin.app.state.service
    service.models.clients["reranker"] = Model()
    for _ in range(2):
        result = admin.post(CONTEXT, json={"query": "shared", "max_tokens": 8192}, headers=headers)
        assert result.json()["budget"]["limit"] == 64
        assert "x-rag-call-id" in result.headers
    refused = admin.post(CONTEXT, json={"query": "shared"}, headers=headers)
    assert refused.status_code == 429 and refused.headers["retry-after"]
    assert refused.json()["error"]["code"] == "agent_rate_limit"
    data = admin.get(
        "/api/v1/manager/agent-calls", params={"agent_id": issued["id"], "task_id": "delivery-review"}
    ).json()
    assert data["total"] == 3 and data["repeated"] == 1 and data["errors"] == 1
    assert data["model_calls"] >= 1
    assert data["items"][0]["status"] == 429
    assert data["items"][1]["call_id"] == result.headers["x-rag-call-id"]
    assert data["items"][1]["details"]["sources"][0]["citation"] == 1
    assert "visible" not in str(data) and issued["token"] not in str(data)
    second = admin.post(TOKENS, json=grant).json()
    assert admin.get(HOME, headers=bearer(second)).status_code == 200
    assert admin.get("/api/v1/manager/agent-calls", headers=bearer(second)).status_code == 403
    assert admin.get("/api/v1/manager/agent-calls").json()["items"][0]["status"] == 403


def test_concurrency_limit_released_after_completion(admin, grant):
    issued = admin.post(TOKENS, json=grant | {"limits": {"concurrent": 1}}).json()
    paused, resume = Event(), Event()

    class SlowModel(Model):
        def rank(self, query, texts):
            paused.set()
            assert resume.wait(5)
            return super().rank(query, texts)

    admin.app.state.service.models.clients["reranker"] = SlowModel()
    with (
        ThreadPoolExecutor(1) as pool,
        closing(TestClient(admin.app, headers=bearer(issued))) as client,
    ):
        pending = pool.submit(client.post, SEARCH, json={"query": "shared"})
        try:
            assert paused.wait(5)
            response = client.get(HOME)
            assert (
                response.status_code == 429
                and response.json()["error"]["code"] == "agent_concurrency_limit"
            )
        finally:
            resume.set()
        assert pending.result().status_code == 200
        assert client.get(HOME).status_code == 200


def test_memory_review_and_retrieval(admin, grant, books):
    from test_uploads import wait_job

    propose = "/api/v1/agent/memories"
    queue = "/api/v1/manager/agent-memories"
    body = {
        "folder_id": grant["folder_ids"][0],
        "title": "交付经验",
        "content": "HX7777 必须检查片尾字幕。",
    }
    issued = admin.post(TOKENS, json=grant).json()
    headers = bearer(issued)
    assert admin.post(propose, headers=headers, json=body).status_code == 403
    enable = grant | {"permissions": [*ALL, "knowledge.propose"]}
    admin.put(TOKENS + "/" + issued["id"], json=enable).raise_for_status()
    assert admin.post(propose, headers=headers, json=body | {"folder_id": "0" * 32}).status_code == 404
    assert (
        admin.post(propose, headers=headers, json=body | {"name": "../example.md"}).status_code == 422
    )
    response = admin.post(propose, headers=headers, json=body)
    assert response.status_code == 202 and response.json()["state"] == "pending"
    key = response.json()["id"]
    assert admin.post(propose, headers=headers, json=body).json()["id"] == key
    assert admin.get(queue).json()["total"] == 1
    assert admin.get(queue + "/" + key).json()["content"] == body["content"]
    assert not list(books.glob("记忆*.md"))
    assert not admin.post(CONTEXT, headers=headers, json={"query": "HX7777"}).json()["evidence"]
    review = queue + "/" + key + "/approve"
    assert admin.post(review, headers=headers).status_code == 403
    other = bearer(admin.post(TOKENS, json=enable).json())
    assert admin.get(propose + "/" + key, headers=other).status_code == 404
    saved = admin.post(review)
    assert saved.status_code == 202
    assert wait_job(admin, saved.json()["job_id"])["state"] == "succeeded"
    status = admin.get(propose + "/" + key, headers=headers).json()
    assert status["state"] == "approved" and status["document_status"] == "ready"
    assert admin.post(review).status_code == 404
    assert len(list(books.glob("记忆*.md"))) == 1
    assert (
        "片尾字幕" in admin.post(CONTEXT, headers=headers, json={"query": "HX7777"}).json()["context"]
    )
    assert admin.post(propose, headers=headers, json=body).json()["state"] == "approved"
    assert admin.get(queue).json()["total"] == 0
    assert body["content"] not in admin.get("/api/v1/manager/agent-calls").text


def test_memory_never_publishes_without_current_grant(admin, grant, books):
    enabled = grant | {"permissions": ["knowledge.propose"]}
    issued = admin.post(TOKENS, json=enabled).json()
    body = {"folder_id": grant["folder_ids"][0], "title": "测试", "content": "待审核内容"}
    result = admin.post("/api/v1/agent/memories", json=body, headers=bearer(issued)).json()
    path = "/api/v1/manager/agent-memories/" + result["id"]
    admin.put(TOKENS + "/" + issued["id"], json=grant).raise_for_status()
    assert admin.post(path + "/approve").status_code == 409
    assert not list(books.glob("记忆*.md"))
    assert admin.get(path).json()["content"] == "待审核内容"
    assert admin.post(path + "/reject").status_code == 200
    assert admin.post(path + "/approve").status_code == 404
    assert not list(books.glob("记忆*.md"))


def test_published_memory_survives_restart_and_author_revocation(settings, books, monkeypatch):
    from test_uploads import wait_job

    from rag.app import create_app
    from rag.auth import set_account

    set_account(settings, "owner", PASSWORD["password"])
    headers = {"X-Requested-With": "rag"}
    with TestClient(create_app(settings), headers=headers) as owner:
        owner.post("/api/v1/auth/login", json=PASSWORD | {"username": "owner"}).raise_for_status()
        folder = owner.get(HOME).json()["folders"][0]["id"]
        grant = PASSWORD | {
            "name": "writer",
            "folder_ids": [folder],
            "permissions": ["knowledge.propose"],
        }
        author = owner.post(TOKENS, json=grant).json()
        reader = owner.post(
            TOKENS, json=grant | {"name": "reader", "permissions": ["knowledge.context"]}
        ).json()
        note = {"title": "测试记忆", "content": "DX5420 需要复核交付标签。", "folder_id": folder}
        key = owner.post("/api/v1/agent/memories", headers=bearer(author), json=note).json()["id"]
        path = "/api/v1/manager/agent-memories/" + key
        pool = owner.app.state.service.jobs.pool
        with monkeypatch.context() as patch:

            def unavailable(*args):
                raise RuntimeError("job pool unavailable")

            patch.setattr(pool, "submit", unavailable)
            assert owner.post(path + "/approve").status_code == 503
        assert not list(books.iterdir()) and owner.get(path).json()["content"] == note["content"]
        job = owner.post(path + "/approve").json()["job_id"]
        assert wait_job(owner, job)["state"] == "succeeded"
        owner.delete(TOKENS + "/" + author["id"]).raise_for_status()
    with TestClient(create_app(settings)) as client:
        assert client.get(HOME, headers=bearer(author)).status_code == 401
        result = client.post(CONTEXT, headers=bearer(reader), json={"query": "DX5420"}).json()
        assert "交付标签" in result["context"]
