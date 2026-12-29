import json
import secrets
import time
from typing import Annotated

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field, StringConstraints, field_validator

from ..access import AGENT_PREFIX, AgentLimits, Permission
from ..auth import COOKIE, digest, set_account, setup_code
from ..catalog import encode, uid
from ..config import Problem
from ..events import events

Password = Annotated[str, Field(min_length=1, max_length=1024)]
Username = Annotated[str, Field(min_length=1, max_length=128)]


class TaskIDs(BaseModel, extra="forbid"):
    ids: list[Annotated[str, Field(pattern=r"^[a-zA-Z0-9._-]{1,96}$")]] = Field(
        min_length=1, max_length=100
    )


class Verify(BaseModel):
    password: Password


class AgentGrant(Verify, extra="forbid"):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    limits: AgentLimits = Field(default_factory=AgentLimits)
    permissions: set[Permission] = Field(min_length=1)
    folder_ids: set[str] = Field(min_length=1)

    @field_validator("permissions")
    @classmethod
    def needs_context(cls, permissions):
        if (
            permissions & {"knowledge.analyze", "knowledge.collaborate", "knowledge.audit"}
            and "knowledge.context" not in permissions
        ):
            raise ValueError("分析、协作和审计需同时授权获取上下文。")
        return permissions


class Login(Verify):
    username: Username


class Setup(Login):
    setup_code: str


class Change(BaseModel):
    current_password: Password
    username: Username | None = None
    new_password: Password | None = None


def router(s):
    api = APIRouter(prefix="/api/v1")
    auth = s.auth
    settings = s.settings

    @api.get("/auth/session")
    def session(request: Request):
        return auth.session(request.state.role, request.state.reader)

    @api.post("/auth/login")
    def login(body: Login, request: Request, response: Response):
        with settings.lock:
            auth.verify(request, body.password, body.username)
            return auth.issue(response, request)

    @api.post("/auth/setup")
    def setup(body: Setup, request: Request, response: Response):
        auth.rate(request)
        with settings.lock:
            if not secrets.compare_digest(setup_code(settings).encode(), body.setup_code.encode()):
                raise Problem("设置码不正确，请在本机查看一次性设置码。", 403)
            set_account(settings, body.username, body.password)
            return auth.issue(response, request)

    @api.post("/auth/logout")
    def logout(request: Request, response: Response):
        s.db.write("DELETE FROM sessions WHERE digest=?", (digest(request.cookies.get(COOKIE, "")),))
        response.delete_cookie(
            COOKIE,
            path=request.state.connection.prefix or "/",
            secure=request.state.connection.scheme == "https",
            httponly=True,
        )
        return auth.session("anonymous")

    @api.post("/manager/account")
    def change(body: Change, request: Request, response: Response):
        with settings.lock:
            auth.verify(request, body.current_password)
            set_account(
                settings,
                body.username or settings.cfg.access.username,
                body.new_password or body.current_password,
            )
            s.db.write("DELETE FROM sessions")
            response.delete_cookie(COOKIE)
        return {"status": "ok"}

    @api.get("/manager/api-token")
    def token():
        return {"configured": bool(settings.cfg.access.api_token)}

    @api.post("/manager/api-token")
    def rotate(body: Verify, request: Request):
        auth.verify(request, body.password)
        raw = secrets.token_urlsafe(32)
        with settings.lock:
            settings.save(
                access=settings.cfg.access.model_dump() | {"api_token": "sha256:" + digest(raw)}
            )
        return {"token": raw}

    @api.delete("/manager/api-token")
    def revoke():
        with settings.lock:
            settings.save(access=settings.cfg.access.model_dump() | {"api_token": ""})
        return token()

    @api.post("/agent/tasks/batch")
    def task_status(body: TaskIDs, request: Request):
        return s.scheduler.task_status(request.state.reader, body.ids)

    @api.get("/agent/tasks/events")
    def task_events(request: Request, ids: str):
        selected = TaskIDs(ids=ids.split(","))
        reader = request.state.reader
        return events(
            request, s, s.scheduler.changes, lambda: s.scheduler.task_status(reader, selected.ids)
        )

    @api.get("/manager/agent-tokens")
    def agents(request: Request):
        with s.db.lock:
            items = s.db.rows(
                "SELECT id,name,permissions,created_at,limits FROM agent_tokens ORDER BY created_at DESC"
            )
            grants = s.db.rows("SELECT token_id,folder_id FROM agent_folders ORDER BY folder_id")
        by_id = {item["id"]: item for item in items}
        for item in items:
            item.update(
                permissions=json.loads(item["permissions"]),
                folder_ids=[],
                limits=AgentLimits.model_validate_json(item["limits"]),
            )
        for grant in grants:
            by_id[grant["token_id"]]["folder_ids"].append(grant["folder_id"])
        connection = request.state.connection
        url = connection.origin + connection.prefix + "/mcp" if request.app.state.mcp_http else None
        return {
            "items": items,
            "mcp_url": url,
            "pending_memories": s.db.count("agent_memories", "state='pending'"),
        }

    def save_grant(body, request, token_id=None):
        auth.verify(request, body.password)
        permissions = encode(sorted(body.permissions))
        limits = body.limits.model_dump_json()
        result = {}
        with s.db.transaction() as db:
            # Validate against the same snapshot that owns the grants. Removing a folder
            # cascades to the grants, so reusing its path cannot restore access.
            if not body.folder_ids <= {row["id"] for row in db.execute("SELECT id FROM folders")}:
                raise Problem("文件夹列表已变化，请刷新后重新选择。", 409)
            if token_id is None:
                token_id = uid()
                raw = AGENT_PREFIX + secrets.token_urlsafe(32)
                db.execute(
                    "INSERT INTO agent_tokens(id,name,digest,permissions,revision,created_at,limits) VALUES(?,?,?,?,?,?,?)",
                    (token_id, body.name, digest(raw), permissions, uid(), time.time(), limits),
                )
                result["token"] = raw
            else:
                if not db.execute(
                    "UPDATE agent_tokens SET name=?,permissions=?,revision=?,limits=coalesce(?,limits) WHERE id=?",
                    (
                        body.name,
                        permissions,
                        uid(),
                        limits if "limits" in body.model_fields_set else None,
                        token_id,
                    ),
                ).rowcount:
                    raise Problem("该 Agent 令牌已撤销。", 404)
                db.execute("DELETE FROM agent_folders WHERE token_id=?", (token_id,))
            db.executemany(
                "INSERT INTO agent_folders(token_id,folder_id) VALUES(?,?)",
                [(token_id, folder) for folder in body.folder_ids],
            )
        return result | {"id": token_id}

    @api.post("/manager/agent-tokens")
    def issue_agent(body: AgentGrant, request: Request):
        return save_grant(body, request)

    @api.put("/manager/agent-tokens/{token_id}")
    def edit_agent(token_id: str, body: AgentGrant, request: Request):
        return save_grant(body, request, token_id)

    @api.delete("/manager/agent-tokens/{token_id}")
    def revoke_agent(token_id: str):
        if not s.db.write("DELETE FROM agent_tokens WHERE id=?", (token_id,)):
            raise Problem("该 Agent 令牌已撤销。", 404)
        auth.usage.revoke(token_id)
        s.scheduler.revoke(token_id)
        return {"status": "ok"}

    return api
