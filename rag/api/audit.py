import json

from fastapi import APIRouter, Request
from pydantic import BaseModel

from .. import audit, knowledge
from ..config import Problem
from ..context import build_context
from ..contracts import DecisionNote, LibraryID
from .library import ContextRequest, Limit, Offset

BASE = "/api/v1/manager/knowledge"


class Resolution(BaseModel):
    query: str
    kind: str
    fields: list[str]


def router(service):
    api = APIRouter()
    db = service.db

    @api.get(BASE + "/gaps")
    def gaps(limit: Limit = 50, offset: Offset = 0):
        return audit.gaps(db, limit, offset)

    @api.post(BASE + "/gaps/resolve")
    def resolve(body: Resolution):
        count = db.write(
            """UPDATE knowledge_gaps SET resolved=1 WHERE kind=? AND fields=? AND history_id IN
            (SELECT id FROM history WHERE query=?) AND resolved=0""",
            (body.kind, json.dumps(body.fields, ensure_ascii=False), body.query),
        )
        return {"resolved": count}

    @api.get(BASE + "/snapshots")
    def snapshots(task_id: str | None = None, limit: Limit = 30, offset: Offset = 0):
        return {
            "total": db.count("knowledge_snapshots", "(? IS NULL OR task_id=?)", (task_id, task_id)),
            "items": db.rows(
                """SELECT id,agent_id,task_id,created_at,json_extract(request,'$.query') query,
          json_extract(packet,'$.status') status FROM knowledge_snapshots WHERE (? IS NULL OR task_id=?)
          ORDER BY created_at DESC LIMIT ? OFFSET ?""",
                (task_id, task_id, limit, offset),
            ),
        }

    @api.get(BASE + "/snapshots/{key}")
    def snapshot(key: LibraryID):
        row = db.one("SELECT * FROM knowledge_snapshots WHERE id=?", (key,), True)
        for field in ("request", "packet", "models"):
            row[field] = json.loads(row[field])
        items = row["packet"]["evidence"]
        current = knowledge.profiles(db, {e["doc_id"] for e in items}, allow_missing=True)
        row["changed"] = sorted(
            {e["doc_id"] for e in items if audit.source_changed(e["source"], current.get(e["doc_id"]))}
        )
        # A task ID is local to the issuing credential and its revision.
        row["timeline"] = (
            db.rows(
                """SELECT id,created_at,json_extract(request,'$.query') query,
              json_extract(packet,'$.status') status FROM knowledge_snapshots
              WHERE task_id=? AND agent_id IS ? AND revision IS ? ORDER BY created_at""",
                (row["task_id"], row["agent_id"], row["revision"]),
            )
            if row["task_id"]
            else []
        )
        row["decisions"] = db.rows(
            "SELECT * FROM knowledge_decisions WHERE snapshot_id=? ORDER BY created_at", (key,)
        )
        return row

    def affected(request):
        rows = audit.affected(db, request.state.reader, limit=100)
        return {"items": rows, "total": len(rows)}

    @api.get("/api/v1/agent/changes")
    def changed_tasks(request: Request):
        return affected(request)

    @api.get("/api/v1/agent/changes/events")
    def subscribe(request: Request):
        from ..events import events

        return events(request, service, db.knowledge_changed, lambda: affected(request))

    @api.post("/api/v1/agent/snapshots/{key}/decision")
    @api.post(BASE + "/snapshots/{key}/decision")
    def record(key: LibraryID, body: DecisionNote, request: Request):
        return audit.record(db, key, body, request.state.reader)

    @api.post(BASE + "/snapshots/{key}/replay")
    async def replay(key: LibraryID, request: Request):
        from starlette.concurrency import run_in_threadpool

        row = await run_in_threadpool(snapshot, key)
        body = ContextRequest.model_validate(row["request"])

        def execute(work):
            reader = audit.reader_for(db, row)
            result = build_context(
                service, body, reader=reader, prefix=request.state.connection.prefix, call=work
            )
            audit.reader_for(db, row)
            return result

        current = await service.scheduler.run(request, body, execute, cacheable=False)
        previous = row["packet"]
        return {
            "snapshot_id": key,
            "changed": row["changed"],
            "before": previous["checks"],
            "after": current["checks"],
            "context_changed": previous["context"] != current["context"],
            "current": current,
        }

    @api.delete(BASE + "/snapshots/{key}")
    def discard(key: LibraryID):
        if not db.write("DELETE FROM knowledge_snapshots WHERE id=?", (key,)):
            raise Problem("找不到快照。", 404)
        return {"status": "ok"}

    return api
