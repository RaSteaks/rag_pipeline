"""A board stores references only. Every read rechecks membership and live publication."""

from .config import Problem


def boards(db, reader, key=None):
    if (
        not reader.agent_id
        or "knowledge.collaborate" not in reader.permissions
        or "knowledge.context" not in reader.permissions
    ):
        raise Problem("共享工作区需要 Agent 协作和上下文权限。", 403)
    visible, params = reader.folders
    return db.rows(
        f"""SELECT w.id,w.name,w.goal,w.folder_id FROM knowledge_workspaces w
       JOIN workspace_members m ON w.id=m.workspace_id JOIN folders f ON f.id=w.folder_id
       WHERE m.agent_id=? AND {visible} AND (? IS NULL OR w.id=?) ORDER BY w.name""",
        (reader.agent_id, *params, key, key),
    )


def board(db, reader, key):
    with db.lock:
        rows = boards(db, reader, key)
        if not rows:
            raise Problem("找不到工作区。", 404)
        item = rows[0]
        pins = db.rows(
            """SELECT p.chunk_id,p.state,p.created_at,c.doc_id,c.section_id,d.title
            FROM workspace_pins p JOIN chunks c ON c.chunk_id=p.chunk_id
            JOIN documents d ON d.doc_id=c.doc_id WHERE p.workspace_id=? AND d.folder_id=?
            AND c.version=? AND d.deleted_at IS NULL ORDER BY p.created_at DESC LIMIT 128""",
            (key, item["folder_id"], db.version()),
        )
        return item | {"pins": pins}


def apply(db, reader, body):
    data = board(db, reader, body.workspace_id)
    if body.folder_id is not None and data["folder_id"] != body.folder_id:
        raise Problem("查询范围与工作区不一致。", 409)
    ids = [r["chunk_id"] for r in data["pins"]]
    return body.model_copy(
        update={
            "folder_id": data["folder_id"],
            "previous_chunk_ids": list(dict.fromkeys([*body.previous_chunk_ids, *ids]))[:128],
        }
    )
