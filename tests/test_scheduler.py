"""Exercise admission, sharing and task budgets through the same HTTP routes as callers."""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier, Event
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from test_index import Model

from rag.agent import http_error
from rag.jobs import Progress

CONTEXT = "/api/v1/context"
SEARCH = "/api/v1/search"
HOME = "/api/v1/library/home"
TOKENS = "/api/v1/manager/agent-tokens"
MANAGER = "/api/v1/manager/scheduler"


def issue(admin, priority="interactive", name="test"):
    folder = admin.get("/api/v1/manager/folders").json()["items"][0]["id"]
    result = admin.post(
        TOKENS,
        json={
            "password": "long-password",
            "name": name,
            "folder_ids": [folder],
            "permissions": ["knowledge.search", "knowledge.context", "knowledge.read"],
            "limits": {"priority": priority, "concurrent": 12},
        },
    )
    result.raise_for_status()
    return {"Authorization": "Bearer " + result.json()["token"]}


def wait_for(condition):
    until = time.monotonic() + 4
    while not condition():
        if time.monotonic() > until:
            pytest.fail("condition did not become true")
        time.sleep(0.005)


@pytest.fixture
def blocked(admin, books, settings):
    settings.save(scheduling={"auto_degrade": False, "concurrent": 1})
    (books / "a.txt").write_text("needle one two three extra example")
    admin.post("/sync").raise_for_status()
    started, resume = Event(), Event()
    order = []

    class Slow(Model):
        def rank(self, query, texts):
            order.append(query)
            if query == "needle":
                started.set()
                assert resume.wait(8)
            return super().rank(query, texts)

    service = admin.app.state.service
    service.models.clients["reranker"] = Slow()
    with ThreadPoolExecutor(12) as pool:
        first = pool.submit(admin.post, SEARCH, json={"query": "needle"})
        try:
            assert started.wait(5)
            yield pool, resume, service.scheduler, first, order
        finally:
            resume.set()


def test_bounded_queue_timeout_and_light_read_isolation(blocked, admin, settings):
    pool, resume, scheduler, first, _ = blocked
    settings.save(
        scheduling={
            "concurrent": 1,
            "auto_degrade": False,
            "queue_sizes": [1, 1, 1],
            "wait_ms": [300, 300, 300],
        }
    )
    pending = pool.submit(admin.post, CONTEXT, json={"query": "one"})
    wait_for(lambda: scheduler.lanes[0].size == 1)
    refused = admin.post("/search", json={"query": "two"})
    assert refused.status_code == 503 and refused.json()["error"]["code"] == "queue_full"
    assert refused.headers["retry-after"] == "1"
    assert admin.get(HOME).status_code == admin.get("/health").status_code == 200
    expired = pending.result(timeout=2)
    assert expired.status_code == 503 and expired.json()["error"]["code"] == "queue_timeout"
    assert scheduler.lanes[0].size == 0
    resume.set()
    assert first.result().status_code == 200
    assert admin.post(CONTEXT, json={"query": "one"}).status_code == 200


def test_complete_query_is_shared_but_mount_filters_and_identity_are_separate(blocked, admin):
    pool, resume, scheduler, first, order = blocked
    others = [pool.submit(admin.post, SEARCH, json={"query": "needle"}) for _ in range(6)]
    wait_for(lambda: scheduler.load.counts["merged"] == 6)
    other_filter = pool.submit(admin.post, SEARCH, json={"query": "needle", "folder_ids": []})
    agent = pool.submit(admin.post, SEARCH, json={"query": "needle"}, headers=issue(admin))
    wait_for(lambda: sum(lane.size for lane in scheduler.lanes) == 2)
    resume.set()
    data = first.result().json()
    for other in others:
        result = other.result().json()
        assert result["items"] == data["items"] and result["scheduler"]["merged"]
    assert not other_filter.result().json()["items"]
    agent_result = agent.result().json()
    assert not agent_result["scheduler"]["merged"] and agent_result["scheduler"]["priority"] == "P1"
    assert len(order) == 2
    assert scheduler.load.counts["completed"] == 3


def test_weighted_dispatch_lets_another_owner_run(blocked, admin):
    pool, resume, scheduler, _, order = blocked
    a, b, batch = issue(admin, name="A"), issue(admin, name="B"), issue(admin, "batch", "research")
    futures = []
    for i, (actor, word) in enumerate(
        ((a, "one"), (a, "two"), (a, "three"), (b, "extra"), (batch, "example"))
    ):
        futures.append(pool.submit(admin.post, SEARCH, json={"query": word}, headers=actor))
        wait_for(lambda i=i: sum(lane.size for lane in scheduler.lanes) == i + 1)
    resume.set()
    responses = [f.result().json() for f in futures]
    assert responses[-1]["scheduler"]["priority"] == "P2"
    assert order.index("extra") < order.index("three")
    assert order.index("example") < order.index("three")


def test_shared_related_search_respects_each_readers_limit(admin, books):
    for i in range(24):
        (books / f"guide{i}.md").write_text(f"# Delivery\n\nDelivery note {i}")
    admin.post("/sync").raise_for_status()
    service = admin.app.state.service
    started, resume = Event(), Event()

    class Slow(Model):
        def embed(self, texts, query=False):
            if query:
                started.set()
                assert resume.wait(6)
            return super().embed(texts, query)

    service.models.clients["candidate"] = Slow()
    service.index.build(Progress(service.db), 100)
    section = service.db.one("SELECT doc_id,section_id FROM sections LIMIT 1")
    url = "/api/v1/library/documents/{doc_id}/sections/{section_id}/related".format(**section)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(admin.get, url, params={"limit": 17})
        try:
            assert started.wait(4)
            other = pool.submit(admin.get, url, params={"limit": 20})
            wait_for(lambda: service.scheduler.load.counts["merged"] == 1)
        finally:
            resume.set()
        short = first.result().json()["items"]
        long = other.result().json()["items"]
        assert len(long) == 20 and short == long[:17]


def test_duplicate_waiter_disconnect_does_not_cancel_other_callers(blocked, admin):
    _, resume, scheduler, first, _ = blocked

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=admin.app),
            base_url="http://testserver",
            cookies=dict(admin.cookies),
            headers={"X-Requested-With": "rag"},
        ) as client:
            assert (await client.get("/api/v1/auth/session")).json()["role"] == "admin"
            merged = asyncio.create_task(client.post(SEARCH, json={"query": "needle"}))
            queued = asyncio.create_task(client.post(SEARCH, json={"query": "one"}))
            await asyncio.to_thread(
                wait_for, lambda: scheduler.lanes[0].size == 1 and scheduler.load.counts["merged"] == 1
            )
            for request in (queued, merged):
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
            assert scheduler.lanes[0].size == 0

    asyncio.run(run())
    resume.set()
    assert first.result().status_code == 200


def test_per_task_budget_is_scoped_to_token_and_model_calls(admin, books, settings):
    (books / "data.txt").write_text("needle first second " + "text " * 100)
    admin.post("/sync").raise_for_status()
    settings.save(scheduling={"task_queries": 2, "task_bytes": 128, "auto_degrade": False})
    headers = issue(admin) | {"X-RAG-Task-ID": "same"}
    res = admin.post(CONTEXT, headers=headers, json={"query": "needle"}).json()
    assert res["budget"]["used"] <= 128 and res["task"]["new_evidence"] == 1
    refused = admin.post(CONTEXT, headers=headers, json={"query": "second"})
    assert refused.status_code == 429 and http_error(429, refused.content)["error"]["should_stop"]
    another = issue(admin) | {"X-RAG-Task-ID": "same"}
    assert admin.post(CONTEXT, headers=another, json={"query": "needle"}).status_code == 200

    settings.save(scheduling={"task_model_calls": 1, "auto_degrade": False})
    agent = headers | {"X-RAG-Task-ID": "model"}
    service = admin.app.state.service
    service.models.clients["reranker"] = Model()
    assert admin.post(SEARCH, headers=agent, json={"query": "needle"}).json()["task"]["should_stop"]
    assert (
        admin.post(SEARCH, headers=agent, json={"query": "second"}).json()["error"]["code"]
        == "task_model_limit"
    )


def test_expansion_batches_consume_task_budget_and_never_swallow_quota_errors(admin, books, settings):
    (books / "guide.txt").write_text("HEVC and AVC")
    admin.post("/sync").raise_for_status()
    settings.save(
        embedding={"batch_size": 1}, scheduling={"task_model_calls": 3, "auto_degrade": False}
    )
    service = admin.app.state.service
    service.models.clients["candidate"] = Model()
    service.index.build(Progress(service.db), 100)
    actor = issue(admin)
    headers = actor | {"X-RAG-Task-ID": "complete"}
    result = admin.post(SEARCH, headers=headers, json={"query": "H.265"}).json()
    assert result["mode"] == "hybrid"
    assert result["task"]["model_calls"] == 3 and result["task"]["reason"] == "task_model_limit"

    settings.save(scheduling={"task_model_calls": 2, "auto_degrade": False})
    headers = actor | {"X-RAG-Task-ID": "short"}
    error = admin.post(SEARCH, headers=headers, json={"query": "H.264"})
    assert error.status_code == 429 and error.json()["error"]["code"] == "task_model_limit"
    assert service.models.inference.counts["expansion_failures"] == 0


def test_stops_repetition_and_no_progress(admin, settings):
    actor = issue(admin)
    headers = actor | {"X-RAG-Task-ID": "empty"}
    for index in range(3):
        data = admin.post(CONTEXT, headers=headers, json={"query": f"unknown{index}"}).json()
    assert data["task"]["reason"] == "no_new_evidence"
    assert admin.post(SEARCH, headers=headers, json={"query": "more"}).status_code == 429
    headers = actor | {"X-RAG-Task-ID": "repeat"}
    settings.save(scheduling={"repeat_limit": 2})
    for _ in range(2):
        data = admin.post(SEARCH, headers=headers, json={"query": "example"}).json()
    assert data["task"]["reason"] == "repeat_limit"
    assert admin.post(SEARCH, headers=headers, json={"query": "example"}).status_code == 429
    assert admin.post(SEARCH, headers=headers, json={"query": "different"}).status_code == 200


def test_embedding_batches_and_demultiplexes(admin, books, settings):
    (books / "test.txt").write_text("one two three four")
    admin.post("/sync").raise_for_status()
    settings.save(scheduling={"batch_ms": 50, "auto_degrade": False})
    service = admin.app.state.service
    calls = []

    class Batch(Model):
        def embed(self, texts, query=False):
            if query:
                calls.append(texts)
            return super().embed(texts, query)

    service.models.clients["candidate"] = Batch()
    service.index.build(Progress(service.db), 100)
    gate = Barrier(4)

    def run(word):
        gate.wait(3)
        return admin.post(SEARCH, json={"query": word}).json()

    words = ["one", "two", "three", "four"]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(run, words))
    assert [r["query"] for r in results] == words
    assert all(r["mode"] == "hybrid" for r in results)
    assert len(calls) < 4 and sorted(t for batch in calls for t in batch) == sorted(words)


def test_operator_control_and_live_schedule(blocked, settings, admin):
    pool, resume, scheduler, first, _ = blocked
    grant = issue(admin)
    assert admin.get(MANAGER, headers=grant).status_code == 403
    queued = pool.submit(admin.post, CONTEXT, json={"query": "two"})
    wait_for(lambda: scheduler.lanes[0].size == 1)
    snapshot = admin.get(MANAGER).json()
    assert snapshot["waiting"] == snapshot["active"] == 1
    pending = next(row for row in snapshot["requests"] if row["state"] == "queued")
    cancelled = admin.post(MANAGER + "/" + pending["id"] + "/cancel")
    assert cancelled.json()["state"] == "cancelled"
    assert queued.result().json()["error"]["code"] == "query_cancelled"
    config = snapshot["config"]
    assert admin.put(MANAGER, json=config | {"busy_percent": 96}).status_code == 422
    assert settings.cfg.scheduling.busy_percent == 50
    queued = pool.submit(admin.post, CONTEXT, json={"query": "three"})
    wait_for(lambda: scheduler.lanes[0].size == 1)
    assert admin.put(MANAGER, json=config | {"concurrent": 2}).status_code == 200
    assert queued.result(timeout=2).status_code == 200
    running = admin.get(MANAGER).json()["requests"][0]
    assert admin.post(MANAGER + "/" + running["id"] + "/cancel").json()["state"] == "cancelling"
    resume.set()
    assert first.result().json()["error"]["code"] == "query_cancelled"
    assert not admin.get(MANAGER).json()["requests"]


def test_pressure_recovery_cache_and_strict_queries(admin, settings, books, monkeypatch):
    (books / "doc.txt").write_text("needle other words")
    admin.post("/sync").raise_for_status()
    service = admin.app.state.service
    service.models.clients["reranker"] = Model()
    actor = issue(admin, "batch")
    settings.save(scheduling={"recovery_seconds": 1})
    load = service.scheduler.load
    monkeypatch.setattr(load, "sample", lambda now: None)
    load.memory = 50
    assert admin.post(SEARCH, json={"query": "needle"}).json()["reranked"]
    load.memory = 92
    cached = admin.post(SEARCH, json={"query": "needle"}).json()
    assert cached["scheduler"]["cached"] and not cached["degraded"]
    high = admin.post(SEARCH, json={"query": "other"}).json()
    assert high["scheduler"]["level"] == 2 and high["degraded"] and not high["reranked"]
    assert "重排序" in high["notice"]
    assert admin.post(SEARCH, json={"query": "other", "allow_degrade": False}).status_code == 503
    assert admin.post(SEARCH, json={"query": "other"}, headers=actor).status_code == 503
    load.memory = 99
    assert admin.post(CONTEXT, json={"query": "words"}).status_code == 503
    assert admin.get(HOME).status_code == 503
    assert admin.get(MANAGER).json()["level"] == 4 and admin.get("/health").status_code == 200
    load.memory = 50
    assert admin.get(MANAGER).json()["level"] == 4
    load.relief -= 2
    assert admin.get(MANAGER).json()["level"] == 0
    assert not admin.post(SEARCH, json={"query": "other"}).json()["degraded"]


def test_task_status_batch_and_global_rate(admin, settings):
    a, b = issue(admin), issue(admin)
    settings.save(scheduling={"per_minute": 1})
    status_url = "/api/v1/agent/tasks/batch"
    body = {"ids": ["t1", "t1", "unknown"]}
    assert (
        admin.post(CONTEXT, headers=a | {"X-RAG-Task-ID": "t1"}, json={"query": "a"}).status_code == 200
    )
    assert admin.post(SEARCH, headers=b, json={"query": "b"}).status_code == 503
    data = admin.post(status_url, headers=a, json=body).json()
    assert data["total"] == 1 and data["items"][0]["queries"] == 1
    assert admin.post(status_url, headers=b, json=body).json()["items"] == []
    assert admin.post(status_url, headers=a, json={"ids": []}).status_code == 422


def test_job_batch_does_not_expose_payload_or_cross_roles(admin):
    db = admin.app.state.service.db
    with db.transaction() as conn:
        conn.executemany(
            "INSERT INTO jobs(job_id,kind,state,title,payload) VALUES(?,?,?,?,?)",
            [(id, "scan", "succeeded", id, "secret payload") for id in ("abc", "xyz")],
        )
    url = "/api/v1/manager/jobs/batch"
    body = {"ids": ["xyz", "missing", "abc", "xyz"]}
    result = admin.post(url, json=body)
    assert [row["job_id"] for row in result.json()["items"]] == ["xyz", "abc"]
    assert "secret payload" not in result.text
    assert admin.post(url, json={"ids": ["abc"] * 101}).status_code == 422
    assert admin.post(url, json=body, headers=issue(admin)).status_code == 403


def test_same_task_queues_but_another_task_uses_idle_capacity(admin, settings, books):
    actor = issue(admin)
    settings.save(
        scheduling={"concurrent": 2, "task_concurrent": 1, "task_queue": 1, "auto_degrade": False}
    )
    (books / "queries.txt").write_text("needle second third fourth")
    admin.post("/sync").raise_for_status()
    started, resume = Event(), Event()

    class Slow(Model):
        def rank(self, query, texts):
            if query == "needle":
                started.set()
                assert resume.wait(6)
            return super().rank(query, texts)

    service = admin.app.state.service
    service.models.clients["reranker"] = Slow()
    task = actor | {"X-RAG-Task-ID": "one"}
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(admin.post, SEARCH, json={"query": "needle"}, headers=task)
        try:
            assert started.wait(5)
            second = pool.submit(admin.post, SEARCH, json={"query": "second"}, headers=task)
            wait_for(lambda: service.scheduler.lanes[1].size == 1)
            denied = admin.post(SEARCH, json={"query": "third"}, headers=task)
            assert denied.status_code == 429 and denied.json()["error"]["code"] == "task_queue_limit"
            other = admin.post(
                SEARCH, json={"query": "fourth"}, headers=actor | {"X-RAG-Task-ID": "two"}
            )
            assert other.status_code == 200 and not second.done()
        finally:
            resume.set()
        assert first.result().status_code == second.result().status_code == 200


def test_load_levels_do_not_reuse_stale_evidence(admin, settings, books, monkeypatch):
    source = books / "a.txt"
    source.write_text("needle initial")
    admin.post("/sync").raise_for_status()
    service = admin.app.state.service
    service.models.clients["candidate"] = Model()
    service.index.build(Progress(service.db), 100)
    load = service.scheduler.load
    monkeypatch.setattr(load, "sample", lambda now: None)
    load.memory = 50
    body = {"query": "needle"}
    assert admin.post(CONTEXT, json=body).json()["mode"] == "hybrid"
    load.errors = 0.26
    busy = admin.post(SEARCH, json=body).json()
    assert busy["scheduler"]["level"] == 1 and busy["mode"] == "hybrid"
    source.write_text("needle replacement")
    admin.post("/sync").raise_for_status()
    load.errors = 0.5
    severe = admin.post(CONTEXT, json=body).json()
    assert severe["mode"] == "keyword" and severe["scheduler"]["level"] == 3
    assert "replacement" in severe["context"] and "initial" not in severe["context"]
    assert not severe["scheduler"]["cached"]


@pytest.mark.parametrize("capacity", [0, 1])
def test_light_read_capacity_is_separate(admin, settings, monkeypatch, capacity):
    from rag import book_views

    settings.save(
        scheduling={"read_concurrent": 1, "read_queue": capacity, "wait_ms": [2000, 3000, 15000]}
    )
    started, resume = Event(), Event()
    original = book_views.summaries

    def pause(*args, **kwargs):
        started.set()
        assert resume.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(book_views, "summaries", pause)
    # Use anonymous local calls so authentication doesn't itself need a catalogue read.
    scheduler = admin.app.state.service.scheduler
    with ThreadPoolExecutor(2) as pool, closing(TestClient(admin.app)) as local:
        active = pool.submit(local.get, HOME)
        try:
            assert started.wait(4)
            if capacity:
                queued = pool.submit(local.get, HOME)
                wait_for(lambda: scheduler.reads or queued.done())
                assert not queued.done()
            response = local.get(HOME)
            assert response.status_code == 503 and response.json()["error"]["code"] == "read_queue_full"
            assert local.get("/health").status_code == 200
        finally:
            resume.set()
        assert active.result().status_code == 200
        if capacity:
            assert queued.result(timeout=3).status_code == 200
        assert not scheduler.reads and scheduler.readers == 0
        assert local.get(HOME).status_code == 200


def test_invalid_queries_do_not_degrade_other_callers(admin, monkeypatch):
    actor = issue(admin)
    load = admin.app.state.service.scheduler.load
    monkeypatch.setattr("rag.load.psutil.virtual_memory", lambda: SimpleNamespace(percent=50))
    for _ in range(5):
        denied = admin.post(CONTEXT, headers=actor, json={"query": "topics", "route": "global"})
        assert denied.status_code == 403
    load.next_sample = 0
    result = admin.post(SEARCH, json={"query": "test", "allow_degrade": False})
    assert result.status_code == 200
    assert not result.json()["degraded"]
