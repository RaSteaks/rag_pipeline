"""Exercise both MCP transports with the official client and an isolated, mounted RAG server."""

import asyncio
import sys

import httpx
import pytest
from fastapi import FastAPI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from rag.app import create_app
from rag.auth import set_account

TOKENS = "/api/v1/manager/agent-tokens"
PASSWORD = "long-password"


@pytest.fixture
def gateway(settings, books, monkeypatch):
    monkeypatch.setenv("RAG_MCP_HTTP", "1")
    set_account(settings, "owner", PASSWORD)
    (books / "交付规范.md").write_text(
        "# 母版\n\n母版编码采用 ProRes 422 HQ。\n\n## 音频\n\n48 kHz。", encoding="utf8"
    )
    service = create_app(settings)
    app = FastAPI(lifespan=service.router.lifespan_context)
    app.mount("/kb", service)
    return app


@pytest.fixture
def owner(endpoint):
    with httpx.Client(
        base_url=endpoint, headers={"X-Requested-With": "rag"}, trust_env=False
    ) as client:
        client.post(
            "/api/v1/auth/login", json={"username": "owner", "password": PASSWORD}
        ).raise_for_status()
        client.post("/sync").raise_for_status()
        yield client


def issue(owner, permissions):
    folder = owner.get("/api/v1/library/home").json()["folders"][0]
    response = owner.post(
        TOKENS,
        json={
            "password": PASSWORD,
            "name": "client",
            "folder_ids": [folder["id"]],
            "permissions": permissions,
        },
    )
    response.raise_for_status()
    return response.json()


async def inspect_library(session, endpoint):
    await session.initialize()
    tools = (await session.list_tools()).tools
    assert {t.name for t in tools} == {
        "knowledge_context",
        "knowledge_search",
        "knowledge_list_folders",
        "knowledge_list_documents",
        "knowledge_get_outline",
        "knowledge_read_section",
    }
    assert all(t.annotations.readOnlyHint and not t.inputSchema["additionalProperties"] for t in tools)

    async def call(name, **params):
        result = await session.call_tool(name, params)
        assert not result.isError, result.content
        return result.structuredContent

    folder = (await call("knowledge_list_folders"))["folders"][0]
    listing = await call("knowledge_list_documents", folder_id=folder["id"], q="交付")
    assert listing["total"] == 1
    doc_id = listing["items"][0]["doc_id"]
    page = await call("knowledge_get_outline", doc_id=doc_id, limit=1)
    assert page["next_offset"] == 1
    section = await call(
        "knowledge_read_section", doc_id=doc_id, section_id=page["outline"][0]["section_id"]
    )
    assert "ProRes" in section["content"]
    hit = await call("knowledge_search", query="母版编码")
    assert hit["items"][0]["doc_id"] == doc_id
    ctx = await call("knowledge_context", query="母版编码")
    assert "ProRes" in ctx["context"] and ctx["sources"][0]["url"].startswith(endpoint + "/read/")
    assert ctx["scheduler"]["priority"] == "P1" and ctx["degraded"] is False
    invalid = await session.call_tool("knowledge_context", {"query": "test", "debug": True})
    assert invalid.isError and invalid.structuredContent["error"]["code"] == "invalid_arguments"


def test_mcp_stdio(owner, endpoint):
    issued = issue(owner, ["knowledge.search", "knowledge.context", "knowledge.read"])
    options = StdioServerParameters(
        command=sys.executable,
        args=["-m", "rag.mcp_server"],
        env={"RAG_BASE_URL": endpoint, "RAG_AGENT_TOKEN": issued["token"]},
    )

    async def run():
        async with stdio_client(options) as streams, ClientSession(*streams) as session:
            await inspect_library(session, endpoint)
            owner.delete(TOKENS + "/" + issued["id"]).raise_for_status()
            revoked = await session.call_tool("knowledge_context", {"query": "母版"})
            assert revoked.isError and "ProRes" not in str(revoked)

    asyncio.run(asyncio.wait_for(run(), 25))


def test_streamable_http_per_request_identity(owner, endpoint):
    issued = issue(owner, ["knowledge.search", "knowledge.context", "knowledge.read"])
    limited = issue(owner, ["knowledge.context"])
    url = endpoint + "/mcp"
    assert owner.get(TOKENS).json()["mcp_url"] == url
    headers = {"Authorization": "Bearer " + issued["token"]}
    assert owner.post(url, json={}).status_code == 403
    with httpx.Client(trust_env=False) as anonymous:
        assert anonymous.post(url, json={}).status_code == 401
        assert (
            anonymous.post(url, headers={"Origin": "https://wrong.invalid"}, json={}).status_code == 403
        )
    assert (
        owner.post(url, headers=headers | {"Origin": "https://wrong.invalid"}, json={}).status_code
        == 403
    )
    assert owner.get(url, headers=headers | {"Origin": "https://wrong.invalid"}).status_code == 403

    async def run():
        async with (
            httpx.AsyncClient(headers=headers, trust_env=False) as http,
            streamable_http_client(url, http_client=http) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await inspect_library(session, endpoint)
            http.headers["Authorization"] = "Bearer " + limited["token"]
            tools = (await session.list_tools()).tools
            assert {tool.name for tool in tools} == {"knowledge_context", "knowledge_list_folders"}
            denied = await session.call_tool("knowledge_list_documents", {})
            assert denied.isError and denied.structuredContent["error"]["code"] == "http_403"

    asyncio.run(asyncio.wait_for(run(), 25))
    owner.delete(TOKENS + "/" + issued["id"]).raise_for_status()
    assert owner.post(url, headers=headers, json={}).status_code == 401


def test_streamable_http_uses_trusted_proxy_origin(owner, endpoint):
    issued = issue(owner, ["knowledge.context"])
    owner.patch(
        "/api/v1/manager/settings", json={"access": {"mode": "proxy"}, "password": PASSWORD}
    ).raise_for_status()
    origin = "https://kb.example:8901"
    headers = {
        "Origin": origin,
        "X-Forwarded-Proto": "https",
        "X-Forwarded-Host": "kb.example:8901",
        "X-Forwarded-Prefix": "/kb",
    }
    assert owner.get(TOKENS, headers=headers).json()["mcp_url"] == origin + "/kb/mcp"
    headers["Authorization"] = "Bearer " + issued["token"]

    async def run():
        async with (
            httpx.AsyncClient(headers=headers, trust_env=False) as http,
            streamable_http_client(endpoint + "/mcp", http_client=http) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            result = await session.call_tool("knowledge_context", {"query": "母版编码"})
            assert not result.isError
            assert result.structuredContent["sources"][0]["url"].startswith(origin + "/kb/read/")

    asyncio.run(asyncio.wait_for(run(), 25))


def test_mcp_memory_permissions_and_usage(owner, endpoint):
    issued = issue(owner, ["knowledge.propose"])
    headers = {"Authorization": "Bearer " + issued["token"], "X-RAG-Task-ID": "field-notes"}
    folder = owner.get("/api/v1/library/home").json()["folders"][0]["id"]

    async def run():
        async with (
            httpx.AsyncClient(headers=headers, trust_env=False) as http,
            streamable_http_client(endpoint + "/mcp", http_client=http) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            tools = {t.name: t for t in (await session.list_tools()).tools}
            assert set(tools) == {
                "knowledge_list_folders",
                "knowledge_propose_memory",
                "knowledge_memory_status",
            }
            assert not tools["knowledge_propose_memory"].annotations.readOnlyHint
            draft = await session.call_tool(
                "knowledge_propose_memory",
                {"folder_id": folder, "title": "导出规范", "content": "区分交付和预览版本。"},
            )
            assert not draft.isError and draft.structuredContent["state"] == "pending"
            key = draft.structuredContent["id"]
            owner.post("/api/v1/manager/agent-memories/" + key + "/reject").raise_for_status()
            status = await session.call_tool("knowledge_memory_status", {"id": key})
            assert status.structuredContent["state"] == "rejected"
            denied = await session.call_tool("knowledge_context", {"query": "母版"})
            assert denied.isError and denied.structuredContent["error"]["code"] == "http_403"

    asyncio.run(asyncio.wait_for(run(), 25))
    data = owner.get("/api/v1/manager/agent-calls", params={"task_id": "field-notes"}).json()
    assert data["total"] == 3 and data["errors"] == 1
    assert "交付和预览" not in str(data)


def test_knowledge_tools_respect_new_scopes(owner, endpoint):
    permissions = ["knowledge.context", "knowledge.analyze", "knowledge.collaborate", "knowledge.audit"]
    issued = issue(owner, permissions)
    headers = {"Authorization": "Bearer " + issued["token"], "X-RAG-Task-ID": "knowledge"}
    folder = owner.get("/api/v1/library/home").json()["folders"][0]
    workspace = owner.post(
        "/api/v1/manager/knowledge/workspaces",
        json={"name": "research", "members": [issued["id"]], "folder_id": folder["id"]},
    ).json()

    async def run():
        async with (
            httpx.AsyncClient(headers=headers, trust_env=False) as http,
            streamable_http_client(endpoint + "/mcp", http_client=http) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            tools = {t.name: t for t in (await session.list_tools()).tools}
            assert (
                "knowledge_capture" in tools and not tools["knowledge_capture"].annotations.readOnlyHint
            )
            assert "knowledge_list_workspaces" in tools and "knowledge_propose_memory" not in tools

            async def execute(name, **params):
                result = await session.call_tool("knowledge_" + name, params)
                assert not result.isError, result.content
                return result.structuredContent

            ws = (await execute("list_workspaces"))["items"][0]["id"]
            assert ws == workspace["id"]
            packet = await execute("capture", query="母版编码", purpose="configure")
            assert packet["decision"]["can_prefill"] is False
            await execute(
                "share_evidence", workspace_id=ws, chunk_ids=packet["sources"][0]["chunk_ids"]
            )
            assert (await execute("read_workspace", workspace_id=ws))["pins"]
            assert (await execute("context", query="统计", route="global"))["analysis"]["totals"][
                "documents"
            ] == 1
            result = await execute(
                "record_decision",
                snapshot_id=packet["snapshot_id"],
                outcome="held",
                conclusion="等待批准",
            )
            assert result["status"] == "recorded"

    asyncio.run(asyncio.wait_for(run(), 25))
