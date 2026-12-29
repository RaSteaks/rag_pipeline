"""Knowledge maintenance signals and explicitly requested, immutable evidence snapshots."""

import json
import time

from . import knowledge
from .access import Reader
from .catalog import encode, uid
from .config import Problem

SUGGESTIONS = {
    "missing": "检查授权范围与解析状态，再补充缺少的资料。",
    "scope": "仅在当前范围未找到资料，先核对项目和授权。",
    "conflict": "核对适用对象、审批、替代关系和生效日期。",
    "stale": "检查版本及上游依赖，必要时重新审核。",
    "unverified": "查找正式来源，核实条件和例外。",
    "budget": "调整上下文预算或按章节回读原文。",
    "degraded": "服务恢复后重试完整检索。",
    "partial": "拆分尚未解决的问题并补查。",
    "unknown": "原文尚未确定，向负责方确认。",
}


def gap(body, strategy, checks, missing, status, reader, truncated, call):
    if strategy in ("skip", "live") or (
        not missing and not truncated and all(c["verified"] for c in checks)
    ):
        return None
    states = {c["status"] for c in checks}
    kind = "partial"
    if status == "insufficient":
        scoped = (
            reader.restricted
            or body.folder_id is not None
            or any(v is not None for v in (body.doc_ids, body.folder_ids, body.section_ids))
        )
        kind = "scope" if scoped else "missing"
    if truncated:
        kind = "budget"
    if call and call.level:
        kind = "degraded"
    for value, label in (
        ("unverified", "unverified"),
        ("explicitly_unknown", "unknown"),
        ("out_of_scope", "scope"),
        ("outdated", "stale"),
        ("conflicting", "conflict"),
    ):
        if value in states:
            kind = label
    return {"kind": kind, "fields": [c["property"] for c in checks if not c["verified"]]}


def gaps(db, limit, offset):
    rows = db.rows(
        """SELECT h.query,g.kind,g.fields,count(*) occurrences,max(h.created_at) last
        FROM knowledge_gaps g JOIN history h ON g.history_id=h.id WHERE g.resolved=0
        GROUP BY h.query,g.kind,g.fields ORDER BY occurrences DESC,last DESC LIMIT ? OFFSET ?""",
        (limit, offset),
    )
    for row in rows:
        row.update(fields=json.loads(row["fields"]), suggestion=SUGGESTIONS[row["kind"]])
    # Keep the aggregate independent of individual query text previews.
    counts = db.rows("SELECT kind,count(*) n FROM knowledge_gaps WHERE resolved=0 GROUP BY kind")
    return {"items": rows, "counts": counts}


def capture(service, request, body, result):
    key = uid()
    reader = request.state.reader
    call = request.state.agent_call
    cfg = service.settings.cfg
    # Never serialize model configuration, API keys, cookies, or authorization headers.
    models = {
        "index": result["version"],
        "retrieval": cfg.retrieval.model_dump(include=set(type(cfg.retrieval).model_fields)),
        "models": {
            name: c.name
            for name, c in service.models.clients.copy().items()
            if name in ("embedding", "reranker")
        },
    }
    packet = encode(result)
    if len(packet.encode()) > 1_048_576:
        raise Problem("证据快照超过 1 MiB，请缩小查询范围。", 413)
    with service.db.transaction() as conn:
        conn.execute(
            """INSERT INTO knowledge_snapshots(id,agent_id,revision,task_id,created_at,request,packet,models)
          VALUES(?,?,?,?,?,?,?,?)""",
            (
                key,
                reader.agent_id,
                reader.revision,
                call.task if call else None,
                time.time(),
                body.model_dump_json(),
                packet,
                encode(models),
            ),
        )
        references = {item["doc_id"]: item["source"] for item in result["evidence"]}
        conn.executemany(
            "INSERT INTO snapshot_sources(snapshot_id,doc_id,revision,stamp,effective) VALUES(?,?,?,?,?)",
            [
                (key, doc_id, source["revision"], source["stamp"], source["effective"])
                for doc_id, source in references.items()
            ],
        )
        conn.execute(
            "DELETE FROM knowledge_snapshots WHERE rowid<=(SELECT max(rowid)-500 FROM knowledge_snapshots)"
        )
    return key


def source_changed(saved, current):
    # A replacement or an expiry can change applicability even when the
    # original document and its review record have not been edited.
    return current is None or any(saved[k] != current[k] for k in ("revision", "stamp", "effective"))


def affected(db, reader=None, limit=50):
    scope, params = "", ()
    if reader is not None:
        visible, grants = reader.folders
        scope = f"""JOIN documents d ON s.doc_id=d.doc_id JOIN folders f ON d.folder_id=f.id
            WHERE a.agent_id=? AND a.revision=? AND {visible}"""
        params = (reader.agent_id, reader.revision, *grants)
    with db.lock:
        rows = db.rows(
            f"""SELECT a.id,a.task_id,a.created_at,s.doc_id,s.revision,s.stamp,s.effective
                FROM snapshot_sources s JOIN knowledge_snapshots a ON a.id=s.snapshot_id
                {scope} ORDER BY a.created_at DESC,a.id""",
            params,
        )
        current = knowledge.profiles(db, {r["doc_id"] for r in rows}, allow_missing=True)
    tasks = {}
    for row in rows:
        if source_changed(row, current.get(row["doc_id"])):
            tasks[row["id"]] = {key: row[key] for key in ("id", "task_id", "created_at")}
            if len(tasks) == limit:
                break
    return list(tasks.values())


def reader_for(db, row):
    if not row["agent_id"]:
        return Reader()
    token = db.one(
        "SELECT * FROM agent_tokens WHERE id=? AND revision=?", (row["agent_id"], row["revision"])
    )
    if not token:
        raise Problem("原 Agent 已撤销或权限已变更，不能重放。", 409)
    return Reader.from_token(token)


def record(db, key, body, reader):
    with db.transaction() as conn:
        row = db.one("SELECT agent_id,revision FROM knowledge_snapshots WHERE id=?", (key,), True)
        if reader.agent_id and (
            reader.agent_id != row["agent_id"] or reader.revision != row["revision"]
        ):
            raise Problem("找不到快照。", 404)
        if db.count("knowledge_decisions", "snapshot_id=?", (key,)) >= 20:
            raise Problem("该快照已达到决策记录上限。", 409)
        conn.execute(
            "INSERT INTO knowledge_decisions VALUES(?,?,?,?,?,?,?)",
            (
                uid(),
                key,
                time.time(),
                reader.agent_id or "admin",
                body.model,
                body.outcome,
                body.conclusion,
            ),
        )
    return {"id": key, "status": "recorded"}
