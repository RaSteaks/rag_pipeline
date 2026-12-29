"""Drive the Agent tools over HTTP against an isolated library."""

import json
import subprocess
import sys

import pytest
import requests
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse

from examples.agent_chat import ask
from rag.agent import TOOLS, call_tool, tool_message


@pytest.fixture
def gateway(web):
    # The web fixture owns the service lifespan. A real mount exercises prefixed
    # requests and absolute reader links, including from a separate CLI process.
    app = FastAPI()
    app.mount("/kb", web.app)
    return app


def test_agent_retrieves_and_reads_cited_section(endpoint, books, web):
    body = "母版编码使用 ProRes 422 HQ。" + "示例内容" * 1100 + "请核对片尾。"
    (books / "交付规范.md").write_text("# 母版\n\n" + body, encoding="utf8")
    web.post("/sync").raise_for_status()
    names = {tool["function"]["name"] for tool in TOOLS}
    assert names == {"search_knowledge", "list_knowledge_folders", "read_knowledge_section"}
    home = call_tool("list_knowledge_folders", {})
    assert set(home) == {"folders"}
    folder = home["folders"][0]
    assert folder["documents"] == 1
    call = {
        "id": "call_1",
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "arguments": json.dumps({"query": "母版编码", "folder_id": folder["id"], "max_tokens": 64}),
        },
    }
    message = tool_message(call)
    assert message["role"] == "tool" and message["tool_call_id"] == "call_1"
    result = json.loads(message["content"])
    assert result["truncated"] and not result["answerable"] and result["status"] == "partial"
    assert result["mode"] == "keyword" and result["missing"]
    assert "[1]" in result["context"] and "母版编码" in result["context"]
    assert len(result["context"].encode()) <= 64
    source = result["sources"][0]
    assert source["citation"] == 1 and source["title"] == "交付规范"
    assert "content" not in source and "evidence" not in result
    assert source["url"].startswith(
        f"{endpoint}/read/{source['doc_id']}?section={source['section_id']}"
    )
    ids = {key: source[key] for key in ("doc_id", "section_id")}
    first = call_tool("read_knowledge_section", ids)
    second = call_tool("read_knowledge_section", ids | {"offset": first["next_offset"]})
    assert first["path"] == ["母版"] and first["next_offset"] == 4096
    assert second["next_offset"] is None
    assert body in first["content"] + second["content"]
    empty = call_tool("search_knowledge", {"query": "unknown9910"})
    assert empty["status"] == "insufficient" and empty["sources"] == []


def test_agent_respects_reader_scope_and_bearer(endpoint, admin, books, tmp_path, monkeypatch):
    (books / "manual.txt").write_text("private9910", encoding="utf8")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "public.txt").write_text("public9900", encoding="utf8")
    manager = "/api/v1/manager"
    folder = admin.post(manager + "/folders", json={"path": str(shared), "auto_index": False}).json()
    admin.post("/sync").raise_for_status()
    password = {"password": "long-password"}
    token = admin.post(manager + "/api-token", json=password).json()["token"]
    access = {"mode": "public", "public_read": False}
    admin.patch(manager + "/settings", json=password | {"access": access}).raise_for_status()
    query = {"query": "private9910"}
    assert call_tool("search_knowledge", query)["error"]["code"] == "http_401"
    monkeypatch.setenv("RAG_API_TOKEN", token)
    result = call_tool("search_knowledge", query)
    assert result["status"] == "sufficient" and "private9910" in result["context"]
    assert token not in json.dumps(result)
    ids = {key: result["sources"][0][key] for key in ("doc_id", "section_id")}
    assert call_tool("search_knowledge", query | {"folder_id": folder["id"]})["sources"] == []

    access.update(public_read=True, guest_folders=[folder["id"]])
    admin.patch(manager + "/settings", json=password | {"access": access}).raise_for_status()
    monkeypatch.delenv("RAG_API_TOKEN")
    assert [f["id"] for f in call_tool("list_knowledge_folders", {})["folders"]] == [folder["id"]]
    assert call_tool("search_knowledge", query)["sources"] == []
    assert "public9900" in call_tool("search_knowledge", {"query": "public9900"})["context"]
    assert call_tool("read_knowledge_section", ids)["error"]["code"] == "http_404"


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("shutdown", {}),
        ("search_knowledge", "invalid json"),
        ("search_knowledge", {"query": " "}),
        ("search_knowledge", {"query": "test", "folder_id": ""}),
        ("search_knowledge", {"query": "test", "top_k": True}),
        ("search_knowledge", {"query": "test", "max_tokens": 32769}),
        ("search_knowledge", {"query": "test", "debug": True}),
        ("list_knowledge_folders", {"base_url": "https://example.org"}),
        ("read_knowledge_section", {"doc_id": "../manager", "section_id": "a" * 32}),
    ],
)
def test_bad_calls_do_not_send_requests(monkeypatch, name, arguments):
    monkeypatch.setattr("rag.agent.request", lambda *a, **kw: pytest.fail("unexpected request"))
    result = call_tool(name, arguments)
    assert result["error"]["code"] == ("unknown_tool" if name == "shutdown" else "invalid_arguments")


def test_agent_distinguishes_upstream_errors_from_no_evidence(endpoint, gateway, monkeypatch):
    @gateway.post("/redirect/api/v1/context")
    def redirect():
        return RedirectResponse("/kb/api/v1/context")

    @gateway.post("/broken/api/v1/context")
    def broken():
        return {"internal": "unrelated-server-data"}

    for prefix, code in [("redirect", "http_307"), ("broken", "invalid_response")]:
        monkeypatch.setenv("RAG_BASE_URL", endpoint.removesuffix("/kb") + "/" + prefix)
        result = call_tool("search_knowledge", {"query": "needle"})
        assert result["error"]["code"] == code and "unrelated-server-data" not in str(result)
    monkeypatch.setenv("RAG_BASE_URL", "https://example.org/kb?token=secret")
    result = call_tool("list_knowledge_folders", {})
    assert result["error"]["code"] == "invalid_config" and "secret" not in str(result)


def test_agent_timeout_keeps_transport_details_private(monkeypatch):
    def timeout(*args, **kwargs):
        raise requests.Timeout("internal-details")

    monkeypatch.setenv("RAG_BASE_URL", "http://127.0.0.1:8900")
    monkeypatch.setattr("rag.agent.request", timeout)
    result = call_tool("list_knowledge_folders", {})
    assert result["error"]["code"] == "timeout" and "internal-details" not in str(result)


def test_agent_stdio_and_existing_cli(endpoint, books, web):
    (books / "guide.txt").write_text("示例测试：编码规范", encoding="utf8")
    web.post("/sync").raise_for_status()
    tool = [sys.executable, "-m", "rag.agent"]
    assert json.loads(subprocess.check_output(tool, timeout=15)) == TOOLS
    result = subprocess.check_output(
        [*tool, "search_knowledge"], input='{"query":"编码规范"}'.encode(), timeout=15
    )
    raw = subprocess.check_output([sys.executable, "cli.py", "context", "编码规范"], timeout=15)
    assert "编码规范" in json.loads(result)["context"] == json.loads(raw)["context"]
    invalid = subprocess.run(
        [*tool, "search_knowledge"], input=b"{}", capture_output=True, timeout=15, check=False
    )
    assert (
        invalid.returncode == 1 and json.loads(invalid.stdout)["error"]["code"] == "invalid_arguments"
    )


def test_chat_example_returns_tool_results_to_model(endpoint, gateway, books, admin, monkeypatch):
    (books / "交付规范.txt").write_text("母版编码使用 ProRes 422 HQ。", encoding="utf8")
    admin.post("/sync").raise_for_status()
    folder = admin.get("/api/v1/library/home").json()["folders"][0]
    token = admin.post(
        "/api/v1/manager/agent-tokens",
        json={
            "password": "long-password",
            "name": "example",
            "permissions": ["knowledge.context"],
            "folder_ids": [folder["id"]],
        },
    ).json()["token"]
    monkeypatch.setenv("AGENT_API_KEY", "test-model-key")
    monkeypatch.setenv("RAG_AGENT_TOKEN", token)
    monkeypatch.setenv("RAG_API_TOKEN", "unused-legacy-token")
    conversations = []
    calls = [
        {
            "id": "a",
            "type": "function",
            "function": {"name": "list_knowledge_folders", "arguments": "{}"},
        },
        {
            "id": "b",
            "type": "function",
            "function": {"name": "search_knowledge", "arguments": '{"query":"母版编码"}'},
        },
    ]

    # Only the model is scripted. The example and both tools use their real HTTP clients.
    @gateway.post("/chat")
    def chat(request: Request, body: dict):
        conversations.append((request.headers.get("authorization"), body))
        if len(conversations) == 1:
            message = {"role": "assistant", "content": None, "tool_calls": calls}
        else:
            message = {"role": "assistant", "content": "ProRes 422 HQ [1]"}
        return {"choices": [{"message": message}]}

    url = endpoint.removesuffix("/kb") + "/chat"
    answer = subprocess.check_output(
        [sys.executable, "-m", "examples.agent_chat", "--url", url, "--model", "test", "母版编码"],
        timeout=15,
    )
    assert answer.strip() == b"ProRes 422 HQ [1]"
    assert (
        len(conversations) == 2
        and token not in str(conversations)
        and "unused-legacy-token" not in str(conversations)
    )
    for authorization, body in conversations:
        assert authorization == "Bearer test-model-key"
        assert body["tools"] == TOOLS and body["model"] == "test"
    assistant, listing, search = conversations[1][1]["messages"][-3:]
    assert assistant["tool_calls"] == calls
    assert listing["tool_call_id"] == "a" and json.loads(listing["content"])["folders"]
    assert search["tool_call_id"] == "b" and "ProRes 422 HQ" in json.loads(search["content"])["context"]


def test_chat_stops_repeated_tool_calls(endpoint, gateway, monkeypatch):
    monkeypatch.delenv("AGENT_API_KEY", raising=False)
    rounds = []

    @gateway.post("/loop")
    def loop(body: dict):
        rounds.append(body["messages"])
        if len(rounds) > 4:
            return {"choices": [{"message": {"content": "unexpected extra round"}}]}
        calls = [
            {
                "id": f"{len(rounds)}-{i}",
                "type": "function",
                "function": {"name": "list_knowledge_folders", "arguments": "{}"},
            }
            for i in range(2)
        ]
        return {"choices": [{"message": {"role": "assistant", "tool_calls": calls}}]}

    with pytest.raises(RuntimeError, match="6 次工具调用上限"):
        ask(endpoint.removesuffix("/kb") + "/loop", "test", "重复调用")
    assert sum(message["role"] == "tool" for message in rounds[-1]) == 6


def test_http_tool_memory_opt_in_and_followup(endpoint, admin, books, monkeypatch):
    from test_uploads import wait_job

    from rag.agent import MEMORY_TOOLS

    folder = admin.get("/api/v1/library/home").json()["folders"][0]["id"]
    token = admin.post(
        "/api/v1/manager/agent-tokens",
        json={
            "password": "long-password",
            "name": "notes",
            "folder_ids": [folder],
            "permissions": ["knowledge.propose", "knowledge.context"],
        },
    ).json()["token"]
    assert len(TOOLS) == 3 and len(MEMORY_TOOLS) == 2
    draft = {"folder_id": folder, "title": "字幕", "content": "QC1234 检查片尾字幕。"}
    assert call_tool("propose_memory", draft)["error"]["code"] == "invalid_config"
    monkeypatch.setenv("RAG_AGENT_TOKEN", token)
    monkeypatch.setenv("RAG_TASK_ID", "qc")
    call = {"id": "note", "function": {"name": "propose_memory", "arguments": draft}}
    assert json.loads(tool_message(call)["content"])["error"]["code"] == "unknown_tool"
    assert admin.get("/api/v1/manager/agent-memories").json()["total"] == 0
    response = json.loads(tool_message(call, allow_memory=True)["content"])
    assert response["state"] == "pending" and not list(books.glob("*.md"))
    job = admin.post("/api/v1/manager/agent-memories/" + response["id"] + "/approve").json()
    assert wait_job(admin, job["job_id"])["state"] == "succeeded"
    status = call_tool("memory_status", {"id": response["id"]})
    assert status["state"] == "approved" and status["document_status"] == "ready"
    first = call_tool("search_knowledge", {"query": "QC1234"})
    source = first["sources"][0]
    followup = call_tool(
        "search_knowledge",
        {"query": "QC1234", "doc_ids": [status["doc_id"]], "previous_chunk_ids": source["chunk_ids"]},
    )
    assert followup["context"].count("片尾字幕") == 1
    assert followup["unavailable_previous"] == 0


def test_job_and_task_event_streams_use_distinct_owners(endpoint, admin):
    import httpx

    db = admin.app.state.service.db
    db.write(
        "INSERT INTO jobs(job_id,kind,state,title,payload) VALUES('testjob','scan','queued','sample','hidden')"
    )

    def event(lines):
        line = next(line for line in lines if line.startswith("data: "))
        return json.loads(line[6:])

    with httpx.Client(
        base_url=endpoint, cookies=dict(admin.cookies), trust_env=False, timeout=4
    ) as http:
        with http.stream("GET", "/api/v1/manager/jobs/events?ids=testjob") as stream:
            assert stream.status_code == 200 and "text/event-stream" in stream.headers["content-type"]
            lines = stream.iter_lines()
            queued = event(lines)
            assert queued["items"][0]["state"] == "queued" and "hidden" not in str(queued)
            db.write("UPDATE jobs SET state='succeeded' WHERE job_id='testjob'")
            assert event(lines)["items"][0]["state"] == "succeeded"
            assert not any(line for line in lines)
        folder = admin.get("/api/v1/manager/folders").json()["items"][0]["id"]
        issued = admin.post(
            "/api/v1/manager/agent-tokens",
            json={
                "name": "subscriber",
                "folder_ids": [folder],
                "permissions": ["knowledge.context"],
                "password": "long-password",
                "limits": {"concurrent": 1},
            },
        ).json()
        auth = {"Authorization": "Bearer " + issued["token"]}
        assert http.get("/api/v1/manager/jobs/events", headers=auth).status_code == 403
        with http.stream("GET", "/api/v1/agent/tasks/events?ids=probe", headers=auth) as stream:
            lines = stream.iter_lines()
            assert event(lines)["total"] == 0
            result = http.post(
                "/api/v1/context",
                headers=auth | {"X-RAG-Task-ID": "probe"},
                json={"query": "hidden words"},
            )
            assert result.status_code == 200
            payload = event(lines)
            assert payload["items"][0]["queries"] == 1 and "hidden words" not in str(payload)
            admin.delete("/api/v1/manager/agent-tokens/" + issued["id"]).raise_for_status()
            # Force another notification: the stream must end, not leak the new snapshot.
            admin.app.state.service.scheduler.changes.notify()
            assert not any(line for line in lines)
