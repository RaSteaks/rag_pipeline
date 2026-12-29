"""Per-token admission and bounded, body-free accounting for Agent API calls."""

import hashlib
import json
import logging
import math
import re
import sqlite3
import threading
import time
from collections import Counter, defaultdict, deque

from .access import DOCUMENT
from .catalog import encode, uid
from .config import Problem

OPERATIONS = {
    "/api/v1/context": "knowledge_context",
    "/api/v1/search": "knowledge_search",
    "/api/v1/library/home": "knowledge_list_folders",
    "/api/v1/library/documents": "knowledge_list_documents",
    "/api/v1/agent/tasks/batch": "task_status",
    "/api/v1/agent/tasks/events": "task_events",
    "/api/v1/agent/changes": "knowledge_changes",
    "/api/v1/agent/changes/events": "knowledge_events",
    "/api/v1/agent/memories": "knowledge_propose_memory",
}


class AgentCall:
    def __init__(self, reader, path, task):
        self.reader = reader
        self.id = uid()
        self.task = task if re.fullmatch(r"[a-zA-Z0-9._-]{1,96}", task) else None
        self.operation = OPERATIONS.get(path, "other")
        if path.startswith("/api/v1/agent/workspaces"):
            self.operation = (
                "knowledge_share_evidence" if path.endswith("/pins") else "knowledge_workspace"
            )
        if path.startswith("/api/v1/agent/snapshots/"):
            self.operation = "knowledge_record_decision"
        if path.startswith("/api/v1/agent/memories/"):
            self.operation = "knowledge_memory_status"
        if self.operation == "other" and DOCUMENT.fullmatch(path):
            self.operation = (
                "knowledge_read_section" if "/sections/" in path else "knowledge_get_outline"
            )
        self.started = time.monotonic()
        self.created = time.time()
        self.status = 500
        self.size = 0
        self.active = False
        self.query_hash = None
        self.model_calls = 0
        self.details = {}

    def retrieval(self, body, result):
        # The existing search history owns query text. Fingerprint all filters
        # as well, so moving to a new section is not counted as a repeated call.
        self.query_hash = hashlib.sha256(encode(body.model_dump()).encode()).hexdigest()
        rows = result.get("evidence", result.get("items", []))
        self.details.update(
            {
                "mode": result["mode"],
                "route": result.get("route"),
                "reranked": result["reranked"],
                "evidence_status": result.get("status"),
                "budget": result.get("budget"),
                "sources": [
                    {
                        k: item[k]
                        for k in ("doc_id", "section_id", "citation", "page_start")
                        if k in item
                    }
                    for item in rows
                ],
            }
        )


class AgentUsage:
    def __init__(self, db):
        self.db = db
        self.lock = threading.Lock()
        self.active = Counter()
        self.recent = defaultdict(deque)

    def admit(self, call):
        key = call.reader.agent_id
        limits = call.reader.limits
        with self.lock:
            starts = self.recent[key]
            while starts and starts[0] <= call.started - 60:
                starts.popleft()
            if len(starts) >= limits.per_minute:
                raise Problem(
                    "已达到 Agent 每分钟调用上限。",
                    429,
                    "agent_rate_limit",
                    retry_after=max(1, math.ceil(starts[0] + 60 - call.started)),
                )
            # Long-lived subscriptions have their own connection cap.
            if call.operation in ("task_events", "knowledge_events"):
                starts.append(call.started)
                return
            if self.active[key] >= limits.concurrent:
                raise Problem("已达到 Agent 并发上限。", 429, "agent_concurrency_limit", retry_after=1)
            starts.append(call.started)
            self.active[key] += 1
            call.active = True

    def revoke(self, key):
        with self.lock:
            self.recent.pop(key, None)

    def release(self, call):
        # Free a slot even if the request task is cancelled before the log write.
        if call.active:
            key = call.reader.agent_id
            with self.lock:
                self.active[key] -= 1
                if not self.active[key]:
                    del self.active[key]

    def record(self, call):
        key = call.reader.agent_id
        try:
            with self.db.transaction() as db:
                repeated = bool(
                    call.query_hash
                    and db.execute(
                        """SELECT 1 FROM agent_calls WHERE agent_id=? AND query_hash=?
                       AND created_at>=? AND operation=? LIMIT 1""",
                        (key, call.query_hash, call.created - 60, call.operation),
                    ).fetchone()
                )
                db.execute(
                    """INSERT INTO agent_calls(call_id,agent_id,name,task_id,operation,created_at,status,
                    latency_ms,response_bytes,model_calls,query_hash,repeated,details)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        call.id,
                        key,
                        call.reader.name,
                        call.task,
                        call.operation,
                        call.created,
                        call.status,
                        round((time.monotonic() - call.started) * 1000),
                        call.size,
                        call.model_calls,
                        call.query_hash,
                        repeated,
                        encode(call.details),
                    ),
                )
                db.execute(
                    "DELETE FROM agent_calls WHERE rowid <= (SELECT max(rowid)-10000 FROM agent_calls)"
                )
        except sqlite3.Error:
            # A completed read or publication cannot be rolled back by its audit record.
            logging.getLogger(__name__).exception("无法保存 Agent 调用记录")

    def page(self, agent_id, task_id, limit, offset):
        conditions, params = [], []
        if agent_id:
            conditions.append("agent_id=?")
            params.append(agent_id)
        if task_id:
            conditions.append("task_id=?")
            params.append(task_id)
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with self.db.lock:
            stats = self.db.one(
                """SELECT count(*) total,count(*) FILTER(WHERE status>=400) errors,
                    total(repeated) repeated,total(response_bytes) response_bytes,
                    total(model_calls) model_calls FROM agent_calls"""
                + where,
                params,
            )
            items = self.db.rows(
                """SELECT call_id,agent_id,name,task_id,operation,created_at,status,latency_ms,
                   response_bytes,model_calls,repeated,details FROM agent_calls"""
                + where
                + " ORDER BY rowid DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            )
        for item in items:
            item["repeated"] = bool(item["repeated"])
            item["details"] = json.loads(item["details"])
        return stats | {"items": items}
