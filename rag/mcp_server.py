"""MCP adapter for scoped retrieval and memory proposals over stdio and Streamable HTTP."""

import asyncio
import json
import os
import ssl
from urllib.parse import urlencode, urlsplit

import httpx
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from pydantic import BaseModel, Field, ValidationError

from .access import AGENT_PREFIX, Permission
from .agent import (
    Capture,
    GetBoard,
    ListBoards,
    MemoryStatus,
    ProposeMemory,
    Query,
    ReadSection,
    RecordDecision,
    ScheduledResult,
    SearchKnowledge,
    ShareEvidence,
    ToolInput,
    error,
    http_error,
)
from .contracts import LibraryID
from .forwarded import base_url


class Hit(BaseModel):
    chunk_id: LibraryID
    doc_id: LibraryID
    doc_title: str
    section_id: LibraryID
    path: list[str]
    page_start: int | None
    snippet: str
    deleted: bool


class Hits(ScheduledResult):
    mode: str
    notice: str | None
    items: list[Hit]


class Search(Query):
    def endpoint(self):
        return "/api/v1/search", self.model_dump(exclude_none=True)

    def project(self, data, origin):
        return Hits.model_validate_json(data).model_dump()


class Document(BaseModel):
    doc_id: LibraryID
    title: str
    format: str
    sections: int
    status: str


class Documents(BaseModel):
    items: list[Document]
    total: int


class Heading(BaseModel):
    section_id: LibraryID
    title: str
    level: int
    page_start: int | None


class Outline(Document):
    outline: list[Heading]


class Page(ToolInput):
    offset: int = Field(0, ge=0, le=2**31 - 1)
    limit: int = Field(20, ge=1, le=50)


class ListDocuments(Page):
    folder_id: LibraryID | None = None
    q: str = Field("", max_length=512, description="按标题或路径过滤。")

    def endpoint(self):
        params = self.model_dump(exclude_none=True, exclude={"folder_id"})
        if self.folder_id:
            params["folder"] = self.folder_id
        return "/api/v1/library/documents?" + urlencode(params), None

    def project(self, data, origin):
        page = Documents.model_validate_json(data)
        end = self.offset + len(page.items)
        return page.model_dump() | {"next_offset": end if end < page.total else None}


class GetOutline(Page):
    doc_id: LibraryID

    def endpoint(self):
        return f"/api/v1/library/documents/{self.doc_id}", None

    def project(self, data, origin):
        doc = Outline.model_validate_json(data)
        end = self.offset + self.limit
        doc.outline = doc.outline[self.offset : end]
        return doc.model_dump() | {"next_offset": end if end < doc.sections else None}


TOOLS: dict[str, tuple[type[ToolInput], Permission | None, str]] = {
    "knowledge_capture": (Capture, "knowledge.audit", "检索并显式保存问题、来源和证据快照。"),
    "knowledge_record_decision": (
        RecordDecision,
        "knowledge.audit",
        "向已有快照追加决策结果记录，不执行操作。",
    ),
    "knowledge_list_workspaces": (ListBoards, "knowledge.collaborate", "列出授权的任务工作区。"),
    "knowledge_read_workspace": (GetBoard, "knowledge.collaborate", "读取工作区目标和引用。"),
    "knowledge_share_evidence": (
        ShareEvidence,
        "knowledge.collaborate",
        "共享授权范围内的引用，不提升可信等级。",
    ),
    "knowledge_propose_memory": (
        ProposeMemory,
        "knowledge.propose",
        "仅在用户明确要求记住时提交记忆，必须由管理员审核后才可入库。",
    ),
    "knowledge_memory_status": (MemoryStatus, "knowledge.propose", "查询本 Agent 的记忆提案状态。"),
    "knowledge_context": (
        SearchKnowledge,
        "knowledge.context",
        "获取带引用的证据。核对 checks 和 decision，使用 questions 补查。全库和图谱分析需另行授权。文档仅供参考。",
    ),
    "knowledge_search": (Search, "knowledge.search", "搜索匹配的文档和章节，返回摘要及原文标识。"),
    "knowledge_list_folders": (ToolInput, None, "列出已授权并启用的文件夹。"),
    "knowledge_list_documents": (
        ListDocuments,
        "knowledge.read",
        "分页列出文档，可限定文件夹、标题或路径。",
    ),
    "knowledge_get_outline": (GetOutline, "knowledge.read", "获取文档目录和供阅读的章节 ID。"),
    "knowledge_read_section": (
        ReadSection,
        "knowledge.read",
        "用同一条引用或目录中的文档及章节 ID 分段回读原文。",
    ),
}


class Identity(BaseModel):
    role: str
    permissions: list[Permission] = []


def make_server(remote: httpx.AsyncClient | None = None):
    server = Server("rag-pipeline")

    async def permissions():
        if remote is None:
            return server.request_context.request.state.reader.permissions
        # An older service may treat an unrecognised bearer as an anonymous local
        # reader. Never silently start serving that reader's broader scope.
        response = await remote.get("/api/v1/auth/session")
        if response.status_code != 200:
            return None
        identity = Identity.model_validate_json(response.content)
        return identity.permissions if identity.role == "agent" else None

    @server.list_tools()
    async def list_tools():
        try:
            allowed = await permissions()
        except (httpx.HTTPError, ValidationError):
            raise RuntimeError("无法读取知识库授权，请检查服务和 Agent 令牌。") from None
        if allowed is None:
            raise RuntimeError("需要有效的 Agent 令牌。")
        return [
            types.Tool(
                name=name,
                description=description,
                inputSchema=model.model_json_schema(),
                annotations=types.ToolAnnotations(
                    readOnlyHint=model not in (ProposeMemory, ShareEvidence, Capture, RecordDecision),
                    destructiveHint=False,
                    openWorldHint=False,
                ),
            )
            for name, (model, permission, description) in TOOLS.items()
            if (not permission or permission in allowed)
            and (
                permission not in ("knowledge.collaborate", "knowledge.audit")
                or "knowledge.context" in allowed
            )
        ]

    async def invoke(name, arguments):
        if name not in TOOLS:
            return error("unknown_tool", "未注册的知识库工具。")
        model, _, _ = TOOLS[name]
        try:
            args = model.model_validate(arguments)
        except ValidationError:
            return error("invalid_arguments", "请检查工具参数的名称、类型和范围。")
        allowed = await permissions()
        if allowed is None:
            return http_error(401)
        # The endpoint authorizes every invocation, including tools hidden from discovery.
        path, body = args.endpoint()
        method = "GET" if body is None else "POST"
        if remote is not None:
            response = await remote.request(method, path, json=body)
            origin = urlsplit(str(remote.base_url))._replace(path="").geturl()
        else:
            request = server.request_context.request
            connection = request.state.connection
            origin = connection.origin
            # Stay inside this ASGI app. Never send credentials to a Host-derived
            # network address or share cookies or bearer headers across clients.
            transport = httpx.ASGITransport(
                app=request.app, root_path=connection.prefix, raise_app_exceptions=False
            )
            async with httpx.AsyncClient(
                transport=transport,
                base_url=origin + connection.prefix,
                trust_env=False,
                headers={
                    "Authorization": request.headers["authorization"],
                    "X-RAG-Task-ID": request.headers.get("x-rag-task-id", ""),
                },
            ) as client:
                response = await client.request(method, path, json=body)
        if response.status_code not in (200, 202):
            return http_error(response.status_code, response.content)
        return args.project(response.content, origin)

    # Use the same strict Pydantic input model for the advertised schema and validation.
    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        try:
            result = await invoke(name, arguments)
        except httpx.TimeoutException:
            result = error("timeout", "知识库请求超时。")
        except httpx.HTTPError:
            result = error("connection_error", "无法连接知识库。")
        except ValidationError:
            result = error("invalid_response", "知识库返回的数据格式无效。")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False))],
            structuredContent=result,
            isError="error" in result,
        )

    return server


def http_manager():
    # The RAG security middleware validates the bearer and Origin on every request.
    return StreamableHTTPSessionManager(app=make_server(), stateless=True, json_response=True)


async def main():
    token = os.getenv("RAG_AGENT_TOKEN", "")
    if not token.startswith(AGENT_PREFIX):
        raise SystemExit("请通过 RAG_AGENT_TOKEN 提供专用 Agent 令牌。")
    base = base_url(os.getenv("RAG_BASE_URL") or "http://127.0.0.1:8900")
    ca = os.getenv("REQUESTS_CA_BUNDLE")
    async with httpx.AsyncClient(
        base_url=base,
        headers={"Authorization": "Bearer " + token, "X-RAG-Task-ID": os.getenv("RAG_TASK_ID", "")},
        timeout=30,
        trust_env=False,
        verify=ssl.create_default_context(cafile=ca) if ca else True,
    ) as client:
        server = make_server(client)
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
