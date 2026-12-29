"""Administrative knowledge operations. Reader-facing evidence is served by /context."""

import json

from fastapi import APIRouter, Request

from .. import audit, knowledge, provenance
from ..contracts import LibraryID
from ..events import events
from .library import Limit, Offset


class Review(knowledge.Profile):
    revision: LibraryID
    stamp: LibraryID | None = None


def router(service):
    api = APIRouter(prefix="/api/v1/manager/knowledge")
    db = service.db

    @api.get("/sources")
    def sources(q: str = "", limit: Limit = 30, offset: Offset = 0):
        where = """ FROM documents d JOIN folders f ON f.id=d.folder_id
                WHERE d.revision IS NOT NULL AND (?='' OR instr(lower(d.title),lower(?)))"""
        with db.lock:
            rows = db.rows(
                """SELECT d.doc_id,d.title,f.name folder,d.updated_at,d.status"""
                + where
                + " ORDER BY d.updated_at DESC,d.doc_id LIMIT ? OFFSET ?",
                (q, q, limit, offset),
            )
            data = knowledge.profiles(db, [r["doc_id"] for r in rows])
            return {
                "pending_chunks": db.count("knowledge_pending"),
                "items": [row | {"profile": data[row["doc_id"]]} for row in rows],
                "total": db.one("SELECT count(*) n" + where, (q, q))["n"],
            }

    @api.put("/sources/{key}")
    def save(key: LibraryID, body: Review):
        profile = knowledge.Profile.model_validate(body.model_dump(exclude={"revision", "stamp"}))
        return knowledge.save_profile(db, key, profile, body.revision, body.stamp)

    @api.get("/sources/{key}/history")
    def history(key: LibraryID):
        rows = db.rows(
            "SELECT * FROM source_history WHERE doc_id=? ORDER BY created_at DESC LIMIT 100", (key,)
        )
        return {"items": [row | {"profile": json.loads(row["profile"])} for row in rows]}

    @api.get("/changes")
    def changes():
        return provenance.changes(db) | {"tasks": audit.affected(db)}

    @api.get("/changes/events")
    def change_events(request: Request):
        return events(request, service, db.knowledge_changed, changes)

    @api.post("/backfill", status_code=202)
    def backfill():
        return service.jobs.submit("knowledge_backfill", "补齐知识条目")

    return api
