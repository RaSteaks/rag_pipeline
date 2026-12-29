"""An Agent can propose a note. Only an administrator can publish a reviewed copy."""

import hashlib
import json
import re
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Request

from .. import provenance
from ..catalog import encode, uid
from ..config import Problem
from ..contracts import MemoryDraft
from ..knowledge import Profile, profiles
from ..upload_files import filename, storage_errors, validate_content
from .library import Limit, Offset

SUBMISSIONS = "/api/v1/agent/memories"
QUEUE = "/api/v1/manager/agent-memories"


def router(service):
    api = APIRouter()
    db = service.db

    @api.post(SUBMISSIONS, status_code=202)
    def propose(body: MemoryDraft, request: Request):
        reader = request.state.reader
        visible, params = reader.folders
        if any(c in body.title for c in "\n\r") or re.search(r"[\x00-\x08\x0e-\x1f]", body.content):
            raise Problem("标题须为单行，正文不能包含控制字符。")
        meta = body.model_dump(exclude={"title", "content", "folder_id"}, exclude_defaults=True)
        with db.transaction() as conn:
            folder = db.one(
                f"SELECT file_types FROM folders f WHERE f.id=? AND {visible}",
                (body.folder_id, *params),
                True,
            )
            if ".md" not in json.loads(folder["file_types"]):
                raise Problem("目标文件夹不收录 Markdown 文档。")
            replaces = set(body.merge_from)
            if body.supersedes:
                replaces.add(body.supersedes)
            if replaces:
                current = db.rows(
                    """SELECT m.doc_id,d.revision,p.stamp FROM agent_memories m
                    JOIN documents d ON m.doc_id=d.doc_id JOIN source_profiles p ON d.doc_id=p.doc_id
                    WHERE m.state='approved' AND m.agent_id=? AND d.folder_id=? AND d.status='ready'
                    AND json_extract(p.profile,'$.source_type')='memory'
                    AND m.doc_id IN (SELECT value FROM json_each(?))""",
                    (reader.agent_id, body.folder_id, encode(sorted(replaces))),
                )
                if len(current) != len(replaces):
                    raise Problem("只允许合并或修订自己在目标文件夹内的有效记忆。", 409)
                meta["revisions"] = {r["doc_id"]: [r["revision"], r["stamp"]] for r in current}
            if body.evidence_chunk_ids and "knowledge.context" not in reader.permissions:
                raise Problem("关联引用需要上下文权限。", 403)
            if body.evidence_chunk_ids:
                meta["dependencies"] = provenance.memory_evidence(
                    conn, body.folder_id, body.evidence_chunk_ids
                )
            if body.memory_kind in ("session", "working") and not body.expires_on:
                meta["expires_on"] = (date.today() + timedelta(days=1)).isoformat()
            # A review can invalidate the pending proposal without changing its
            # chunk IDs. Deduplicate only against the same evidence and expiry.
            fingerprint = hashlib.sha256(
                (body.title + "\n" + body.content + (encode(meta) if meta else "")).encode()
            ).hexdigest()
            previous = db.one(
                "SELECT id,state FROM agent_memories WHERE agent_id=? AND folder_id=? AND fingerprint=?",
                (reader.agent_id, body.folder_id, fingerprint),
            )
            if previous:
                return previous
            if db.count("agent_memories", "agent_id=? AND state='pending'", (reader.agent_id,)) >= 50:
                raise Problem("待审核记忆已满，请等待管理员处理。", 429, "memory_queue_full")
            key = uid()
            conn.execute(
                """INSERT INTO agent_memories(id,agent_id,folder_id,title,content,fingerprint,state,created_at,metadata)
                   VALUES(?,?,?,?,?,?,'pending',?,?)""",
                (
                    key,
                    reader.agent_id,
                    body.folder_id,
                    body.title,
                    body.content,
                    fingerprint,
                    time.time(),
                    encode(meta),
                ),
            )
        return {"id": key, "state": "pending"}

    @api.get(SUBMISSIONS + "/{key}")
    def status(key: str, request: Request):
        reader = request.state.reader
        visible, params = reader.folders
        result = db.one(
            f"""SELECT m.id,m.state,m.doc_id,d.status AS document_status
                FROM agent_memories m JOIN folders f ON f.id=m.folder_id
                LEFT JOIN documents d ON d.doc_id=m.doc_id AND d.folder_id=m.folder_id
                WHERE m.id=? AND m.agent_id=? AND {visible}""",
            (key, reader.agent_id, *params),
            True,
        )

        if result["doc_id"] and result["document_status"]:
            result["effective"] = profiles(db, [result["doc_id"]])[result["doc_id"]]["effective"]
        return result

    @api.get(QUEUE)
    def list_memories(
        state: Literal["pending", "approved", "rejected"] = "pending",
        limit: Limit = 20,
        offset: Offset = 0,
    ):
        with db.lock:
            items = db.rows(
                """SELECT m.id,m.title,m.created_at,m.reviewed_at,m.state,m.doc_id,
                          t.name agent,f.name folder,d.status document_status
                   FROM agent_memories m JOIN agent_tokens t ON m.agent_id=t.id JOIN folders f ON f.id=m.folder_id
                   LEFT JOIN documents d ON d.doc_id=m.doc_id
                   WHERE m.state=? ORDER BY m.created_at DESC LIMIT ? OFFSET ?""",
                (state, limit, offset),
            )
            return {"items": items, "total": db.count("agent_memories", "state=?", (state,))}

    @api.get(QUEUE + "/{key}")
    def review(key: str):
        row = db.one(
            """SELECT m.id,m.title,m.metadata,m.content,m.folder_id,f.name folder,t.name agent,f.guest_access
               FROM agent_memories m JOIN folders f ON f.id=m.folder_id JOIN agent_tokens t ON t.id=m.agent_id
               WHERE m.id=? AND m.state='pending'""",
            (key,),
            True,
        )

        return row | {"metadata": json.loads(row["metadata"])}

    @api.post(QUEUE + "/{key}/reject")
    def reject(key: str):
        if not db.write(
            "UPDATE agent_memories SET state='rejected',content=NULL,reviewed_at=? WHERE id=? AND state='pending'",
            (time.time(), key),
        ):
            raise Problem("该记忆已处理或已撤回。", 409)
        return {"state": "rejected"}

    @api.post(QUEUE + "/{key}/approve", status_code=202)
    def approve(key: str):
        note = review(key)
        title = re.sub(r"[^\w -]", "-", note["title"])[:24]
        name = filename(f"记忆-{title}-{note['id'][:12]}.md")
        content = f"# {note['title']}\n\n{note['content']}\n".encode()
        row = {"size": len(content), "content": hashlib.sha256(content).hexdigest()}

        def complete(conn, doc_id):
            # The grant may have been edited after the reviewer opened the dialog.
            # Final validation and state change share the file publication transaction.
            grant = db.one(
                """SELECT t.permissions FROM agent_memories m JOIN agent_tokens t ON t.id=m.agent_id
                   JOIN agent_folders g ON g.token_id=t.id AND g.folder_id=m.folder_id
                   WHERE m.id=? AND m.state='pending'""",
                (key,),
            )
            permissions = json.loads(grant["permissions"]) if grant else []
            if "knowledge.propose" not in permissions:
                raise Problem("记忆已处理或提交权限已变更，请刷新。", 409)
            meta = note["metadata"]
            if meta.get("expires_on") and meta["expires_on"] < date.today().isoformat():
                raise Problem("提案已过期，请重新提交。", 409)
            if meta.get("evidence_chunk_ids") and "knowledge.context" not in permissions:
                raise Problem("引用权限已撤销，请重新提交。", 409)
            for key_id, expected in meta.get("revisions", {}).items():
                current = db.one(
                    """SELECT d.revision,p.stamp FROM documents d JOIN source_profiles p ON d.doc_id=p.doc_id
                    WHERE d.doc_id=? AND d.folder_id=? AND d.status='ready'""",
                    (key_id, note["folder_id"]),
                )
                if not current or [current["revision"], current["stamp"]] != expected:
                    raise Problem("待合并的记忆已发生变化。", 409)
            profile = Profile(
                source_type="memory",
                status="approved",
                authority=0,
                project_id=meta.get("project_id", ""),
                memory_kind=meta.get("memory_kind", "semantic"),
                effective_until=meta.get("expires_on"),
                supersedes=meta.get("supersedes"),
                dependencies=list(meta.get("dependencies", {})),
            )
            provenance.publish_memory(conn, note, doc_id, row["content"], profile)
            conn.execute(
                """UPDATE agent_memories SET state='approved',content=NULL,reviewed_at=?,doc_id=?
                   WHERE id=?""",
                (time.time(), doc_id, key),
            )

        with storage_errors(), tempfile.TemporaryDirectory(dir=service.settings.data) as staging:
            source = Path(staging) / "note.md"
            source.write_bytes(content)
            validate_content(source, name)
            return service.uploads.publish_document(source, row, note["folder_id"], name, complete)

    return api
