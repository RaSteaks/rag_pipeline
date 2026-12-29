import time

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from .. import workspaces
from ..catalog import encode, uid
from ..config import Problem
from ..contracts import LibraryID, Pin

ADMIN = "/api/v1/manager/knowledge/workspaces"
BOARDS = "/api/v1/agent/workspaces"


class Workspace(BaseModel, extra="forbid", str_strip_whitespace=True):
    name: str = Field(min_length=1, max_length=96)
    goal: str = Field("", max_length=1024)
    folder_id: LibraryID
    members: set[LibraryID] = Field(min_length=1, max_length=64)


def router(service):
    db = service.db
    api = APIRouter()

    @api.get(ADMIN)
    def list_all():
        with db.lock:
            rows = db.rows("SELECT * FROM knowledge_workspaces ORDER BY name")
            for row in rows:
                row["members"] = [
                    m["agent_id"]
                    for m in db.rows(
                        "SELECT agent_id FROM workspace_members WHERE workspace_id=?", (row["id"],)
                    )
                ]
                row["pins"] = db.count("workspace_pins", "workspace_id=?", (row["id"],))
            return {"items": rows}

    def save(body, key=None):
        with db.transaction() as conn:
            eligible = db.rows(
                """SELECT g.token_id FROM agent_folders g JOIN agent_tokens t ON t.id=g.token_id
                JOIN folders f ON f.id=g.folder_id WHERE f.enabled AND f.id=?
                AND 'knowledge.context' IN (SELECT value FROM json_each(t.permissions))
                AND 'knowledge.collaborate' IN (SELECT value FROM json_each(t.permissions))""",
                (body.folder_id,),
            )
            if not body.members <= {r["token_id"] for r in eligible}:
                raise Problem("每位成员都需要协作、上下文和目标文件夹权限。", 409)
            if key:
                if not conn.execute(
                    "UPDATE knowledge_workspaces SET name=?,goal=? WHERE id=? AND folder_id=?",
                    (body.name, body.goal, key, body.folder_id),
                ).rowcount:
                    raise Problem("工作区已移除或目标文件夹变化。", 409)
                conn.execute("DELETE FROM workspace_members WHERE workspace_id=?", (key,))
            else:
                key = uid()
                conn.execute(
                    "INSERT INTO knowledge_workspaces(id,name,goal,folder_id) VALUES(?,?,?,?)",
                    (key, body.name, body.goal, body.folder_id),
                )
            conn.executemany(
                "INSERT INTO workspace_members(workspace_id,agent_id) VALUES(?,?)",
                [(key, m) for m in body.members],
            )
        return {"id": key}

    @api.post(ADMIN)
    def create(body: Workspace):
        return save(body)

    @api.put(ADMIN + "/{key}")
    def update(key: LibraryID, body: Workspace):
        return save(body, key)

    @api.delete(ADMIN + "/{key}")
    def remove(key: LibraryID):
        if not db.write("DELETE FROM knowledge_workspaces WHERE id=?", (key,)):
            raise Problem("找不到工作区。", 404)
        return {"status": "ok"}

    @api.get(BOARDS)
    def list_mine(request: Request):
        return {"items": workspaces.boards(db, request.state.reader)}

    @api.get(BOARDS + "/{key}")
    def read(key: LibraryID, request: Request):
        return workspaces.board(db, request.state.reader, key)

    @api.post(BOARDS + "/{key}/pins")
    def pin(key: LibraryID, body: Pin, request: Request):
        reader = request.state.reader
        with db.transaction() as conn:
            item = workspaces.board(db, reader, key)
            keys = list(dict.fromkeys(body.chunk_ids))
            count = db.count(
                "chunks c JOIN documents d ON c.doc_id=d.doc_id",
                "c.version=? AND d.folder_id=? AND d.deleted_at IS NULL AND c.chunk_id IN (SELECT value FROM json_each(?))",
                (db.version(), item["folder_id"], encode(keys)),
            )
            if count != len(keys):
                raise Problem("引用不属于工作区或已失效。", 409)
            conn.executemany(
                """INSERT INTO workspace_pins(workspace_id,chunk_id,state,created_at) VALUES(?,?,?,?)
               ON CONFLICT(workspace_id,chunk_id) DO UPDATE SET state=excluded.state,created_at=excluded.created_at""",
                [(key, k, body.state, time.time()) for k in keys],
            )
            conn.execute(
                """DELETE FROM workspace_pins WHERE workspace_id=? AND rowid NOT IN
                (SELECT rowid FROM workspace_pins WHERE workspace_id=? ORDER BY created_at DESC LIMIT 128)""",
                (key, key),
            )
            return workspaces.board(db, reader, key)

    return api
